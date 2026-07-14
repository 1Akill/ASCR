"""Paired-ASCR counterfactual construction and pair loss utilities."""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from dmgr_medical.patch_models import SmallPatchCNN


PAIR_MANIFEST_COLUMNS = {
    "sample_id", "base_path", "low_path", "lesion_mask_path", "ring_mask_path",
    "source_image_path", "source_mask_path", "top", "left", "patch_size",
    "epsilon", "pgd_steps", "probe_checkpoint_sha256", "source_manifest_sha256",
    "base_sha256", "low_sha256", "lesion_mask_sha256", "ring_mask_sha256",
}


@dataclass(frozen=True)
class PairedSample:
    sample_id: str
    base_path: str
    low_path: str
    lesion_mask_path: str
    ring_mask_path: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_gray_unit(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.float32).copy() / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def load_binary_mask(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.uint8).copy()
    return torch.from_numpy((array > 0).astype(np.float32)).unsqueeze(0)


def crop_tensor(tensor: torch.Tensor, *, top: int, left: int, size: int) -> torch.Tensor:
    if tensor.ndim != 3:
        raise ValueError("expected CHW tensor")
    height, width = tensor.shape[-2:]
    if top < 0 or left < 0 or top + size > height or left + size > width:
        raise ValueError("crop is outside the source image")
    return tensor[:, top:top + size, left:left + size].clone()


def dilated_ring(mask: torch.Tensor, width: int) -> torch.Tensor:
    """Return a binary outer ring with the lesion pixels excluded."""
    if mask.ndim not in (3, 4):
        raise ValueError("mask must be CHW or NCHW")
    if width <= 0:
        raise ValueError("ring width must be positive")
    batched = mask.unsqueeze(0) if mask.ndim == 3 else mask
    binary = (batched > 0.5).float()
    if not bool(binary.any()):
        raise ValueError("lesion mask is empty")
    kernel = 2 * int(width) + 1
    dilated = F.max_pool2d(binary, kernel_size=kernel, stride=1, padding=width)
    ring = (dilated - binary).clamp_(0.0, 1.0)
    if not bool(ring.any()):
        raise ValueError("ring mask is empty")
    return ring.squeeze(0) if mask.ndim == 3 else ring


def _feature_masks(mask: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    pooled = F.adaptive_max_pool2d((mask > 0.5).float(), size)
    return (pooled > 0).float()


def masked_feature_vector(features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    resized = _feature_masks(mask, features.shape[-2:])
    denominator = resized.sum(dim=(-2, -1)).clamp_min(1.0)
    return (features * resized).sum(dim=(-2, -1)) / denominator


def attraction(features: torch.Tensor, lesion_mask: torch.Tensor, ring_mask: torch.Tensor) -> torch.Tensor:
    lesion = F.normalize(masked_feature_vector(features, lesion_mask), dim=1, eps=1e-8)
    ring = F.normalize(masked_feature_vector(features, ring_mask), dim=1, eps=1e-8)
    return (lesion * ring).sum(dim=1)


def pair_attraction_loss(
    base_features: torch.Tensor,
    low_features: torch.Tensor,
    lesion_mask: torch.Tensor,
    ring_mask: torch.Tensor,
    is_paired: torch.Tensor,
    *,
    delta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    active = is_paired.bool()
    if not bool(active.any()):
        zero = base_features.sum() * 0.0
        return zero, torch.empty(0, device=base_features.device)
    base_similarity = attraction(base_features[active], lesion_mask[active], ring_mask[active])
    low_similarity = attraction(low_features[active], lesion_mask[active], ring_mask[active])
    margin = low_similarity - base_similarity
    return F.relu(margin + float(delta)).mean(), margin


def small_cnn_feature_layer(model: nn.Module) -> nn.Module:
    if not isinstance(model, SmallPatchCNN):
        raise TypeError("Paired-ASCR v1 currently supports SmallPatchCNN only")
    return model.features[-2]


@contextmanager
def capture_features(model: nn.Module) -> Iterator[list[torch.Tensor]]:
    captured: list[torch.Tensor] = []
    handle = small_cnn_feature_layer(model).register_forward_hook(
        lambda _module, _inputs, output: captured.append(output)
    )
    try:
        yield captured
    finally:
        handle.remove()


@contextmanager
def freeze_batchnorm_stats(model: nn.Module) -> Iterator[None]:
    """Use stored BatchNorm statistics without disabling autograd.

    Only BatchNorm modules are temporarily put in evaluation mode. Their
    original training states are restored even if the forward pass fails.
    """
    states = [
        (module, module.training)
        for module in model.modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm)
    ]
    try:
        for module, _ in states:
            module.eval()
        yield
    finally:
        for module, training in states:
            module.train(training)


def construct_ring_counterfactual(
    base_unit: torch.Tensor,
    lesion_mask: torch.Tensor,
    ring_mask: torch.Tensor,
    probe: nn.Module,
    *,
    epsilon: float,
    steps: int,
) -> tuple[torch.Tensor, list[float]]:
    """Minimize lesion-ring similarity while modifying only the ring."""
    if base_unit.ndim != 4 or base_unit.shape[0] != 1:
        raise ValueError("base image must have shape 1xCxHxW")
    if lesion_mask.shape != base_unit.shape or ring_mask.shape != base_unit.shape:
        raise ValueError("image and masks must have identical shapes")
    if epsilon <= 0 or epsilon > 1:
        raise ValueError("epsilon must be in (0, 1]")
    if steps <= 0:
        raise ValueError("steps must be positive")
    if bool(((lesion_mask > 0.5) & (ring_mask > 0.5)).any()):
        raise ValueError("lesion and ring masks overlap")
    for parameter in probe.parameters():
        parameter.requires_grad_(False)
    probe.eval()
    delta = torch.zeros_like(base_unit, requires_grad=True)
    history: list[float] = []
    step_size = float(epsilon) / 5.0
    with capture_features(probe) as captured:
        for _ in range(int(steps)):
            low = (base_unit + delta * ring_mask).clamp(0.0, 1.0)
            captured.clear()
            probe(low.mul(2.0).sub(1.0))
            objective = attraction(captured[-1], lesion_mask, ring_mask).mean()
            history.append(float(objective.detach().cpu()))
            gradient = torch.autograd.grad(objective, delta)[0]
            with torch.no_grad():
                delta.sub_(step_size * gradient.sign())
                delta.clamp_(-float(epsilon), float(epsilon))
                delta.mul_(ring_mask)
            delta.requires_grad_(True)
    result = (base_unit + delta.detach() * ring_mask).clamp(0.0, 1.0)
    return result, history


def validate_pair_invariants(
    base: torch.Tensor,
    low: torch.Tensor,
    lesion_mask: torch.Tensor,
    ring_mask: torch.Tensor,
    *,
    epsilon: float,
    tolerance: float = 1e-6,
) -> None:
    if not (base.shape == low.shape == lesion_mask.shape == ring_mask.shape):
        raise ValueError("paired image and mask shapes differ")
    difference = (low - base).abs()
    if float((difference * lesion_mask).max()) > tolerance:
        raise ValueError("lesion pixels changed")
    if float((difference * (1.0 - ring_mask)).max()) > tolerance:
        raise ValueError("pixels outside the ring changed")
    if float(difference.max()) > float(epsilon) + tolerance:
        raise ValueError("counterfactual exceeds epsilon")


def read_pair_manifest(path: Path, *, limit: int | None = None) -> list[PairedSample]:
    frame = pd.read_csv(path)
    if missing := PAIR_MANIFEST_COLUMNS - set(frame.columns):
        raise ValueError(f"paired manifest missing columns: {sorted(missing)}")
    if frame.empty or frame["sample_id"].duplicated().any():
        raise ValueError("paired manifest must contain unique samples")
    if limit is not None:
        frame = frame.head(int(limit))
    samples: list[PairedSample] = []
    for _, row in frame.iterrows():
        paths = {
            name: Path(str(row[name])) if Path(str(row[name])).is_absolute()
            else (path.parent / str(row[name])).resolve()
            for name in ("base_path", "low_path", "lesion_mask_path", "ring_mask_path")
        }
        if missing_files := [str(value) for value in paths.values() if not value.is_file()]:
            raise FileNotFoundError(f"paired manifest files missing: {missing_files[:3]}")
        samples.append(PairedSample(
            sample_id=str(row["sample_id"]),
            base_path=str(paths["base_path"]), low_path=str(paths["low_path"]),
            lesion_mask_path=str(paths["lesion_mask_path"]),
            ring_mask_path=str(paths["ring_mask_path"]),
        ))
    return samples
