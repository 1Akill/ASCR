"""Paired detector-response primitives for STRC certificate construction."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn

from dmgr_medical.evaluation.froc import _nms
from dmgr_medical.patch_models import build_patch_model


FP_TARGETS = (0.25, 0.5, 1.0, 2.0, 4.0)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_dict_sha256(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def stable_order(values: Iterable[str], *, salt: str) -> list[str]:
    return sorted(
        (str(value) for value in values),
        key=lambda value: hashlib.sha256(f"{salt}:{value}".encode()).hexdigest(),
    )


def load_detector(checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, dict]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(f"Invalid detector checkpoint: {checkpoint_path}")
    arguments = dict(payload.get("args", {}))
    model = build_patch_model(
        str(arguments.get("model_arch", "small_cnn")),
        mixstyle_probability=float(arguments.get("mixstyle_probability", 0.0)),
        mixstyle_alpha=float(arguments.get("mixstyle_alpha", 0.1)),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    return model, payload


def freeze_batch_norm(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def apply_virtual_update(
    model: nn.Module,
    real_images: torch.Tensor,
    real_labels: torch.Tensor,
    *,
    candidate_image: torch.Tensor | None,
    learning_rate: float,
) -> float:
    """Apply one fixed-SGD update, optionally including one positive candidate."""

    if learning_rate <= 0.0:
        raise ValueError("STRC virtual-update learning rate must be positive")
    if real_images.ndim != 4 or real_labels.shape != (len(real_images),):
        raise ValueError("STRC real minibatch has invalid shapes")
    if candidate_image is not None and candidate_image.shape != real_images.shape[1:]:
        raise ValueError("STRC candidate tensor does not match the real minibatch")
    model.train()
    freeze_batch_norm(model)
    images = real_images
    labels = real_labels
    if candidate_image is not None:
        images = torch.cat((images, candidate_image.unsqueeze(0)), dim=0)
        labels = torch.cat((labels, labels.new_ones(1)), dim=0)
    optimizer = torch.optim.SGD(model.parameters(), lr=float(learning_rate))
    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu())


def apply_balanced_carrier_update(
    model: nn.Module,
    real_images: torch.Tensor,
    real_labels: torch.Tensor,
    *,
    candidate_positive: torch.Tensor | None,
    carrier_negative: torch.Tensor | None,
    learning_rate: float,
) -> float:
    """Apply a class-balanced candidate-pair update with a fixed N+2 divisor.

    The control branch passes both candidate tensors as ``None``. Its two
    candidate slots then contribute exactly zero loss, so the shared real-batch
    gradient and normalization are identical to the treated branch. The treated
    branch adds a positive synthetic patch and its lesion-null carrier as a
    negative, avoiding the one-sided class-prior shift of positive addition.
    """

    if learning_rate <= 0.0:
        raise ValueError("STRC virtual-update learning rate must be positive")
    if real_images.ndim != 4 or real_labels.shape != (len(real_images),):
        raise ValueError("STRC real minibatch has invalid shapes")
    paired = candidate_positive is not None or carrier_negative is not None
    if paired and (candidate_positive is None or carrier_negative is None):
        raise ValueError("STRC balanced update requires both carrier-twin tensors")
    for tensor in (candidate_positive, carrier_negative):
        if tensor is not None and tensor.shape != real_images.shape[1:]:
            raise ValueError("STRC carrier-twin tensor does not match the real minibatch")
    model.train()
    freeze_batch_norm(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=float(learning_rate))
    optimizer.zero_grad(set_to_none=True)
    real_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        model(real_images), real_labels, reduction="sum"
    )
    loss_sum = real_loss
    if paired:
        pair = torch.stack((candidate_positive, carrier_negative))
        pair_labels = real_labels.new_tensor([1.0, 0.0])
        loss_sum = loss_sum + torch.nn.functional.binary_cross_entropy_with_logits(
            model(pair), pair_labels, reduction="sum"
        )
    loss = loss_sum / float(len(real_images) + 2)
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu())


def apply_carrier_ranking_update(
    model: nn.Module,
    real_images: torch.Tensor,
    real_labels: torch.Tensor,
    *,
    candidate_positive: torch.Tensor | None,
    carrier_negative: torch.Tensor | None,
    learning_rate: float,
    ranking_margin: float = 0.0,
    ranking_weight: float = 1.0,
) -> float:
    """Apply a carrier-contrast ranking update with zero classifier-bias gradient."""

    if learning_rate <= 0.0:
        raise ValueError("STRC virtual-update learning rate must be positive")
    if ranking_margin < 0.0 or ranking_weight <= 0.0:
        raise ValueError("STRC ranking margin/weight must be non-negative/positive")
    if real_images.ndim != 4 or real_labels.shape != (len(real_images),):
        raise ValueError("STRC real minibatch has invalid shapes")
    paired = candidate_positive is not None or carrier_negative is not None
    if paired and (candidate_positive is None or carrier_negative is None):
        raise ValueError("STRC ranking update requires both carrier-twin tensors")
    for tensor in (candidate_positive, carrier_negative):
        if tensor is not None and tensor.shape != real_images.shape[1:]:
            raise ValueError("STRC carrier-twin tensor does not match the real minibatch")
    model.train()
    freeze_batch_norm(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=float(learning_rate))
    optimizer.zero_grad(set_to_none=True)
    divisor = float(len(real_images) + 2)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        model(real_images), real_labels, reduction="sum"
    ) / divisor
    if paired:
        logits = model(torch.stack((candidate_positive, carrier_negative)))
        ranking = torch.nn.functional.softplus(
            logits.new_tensor(float(ranking_margin)) - (logits[0] - logits[1])
        )
        loss = loss + float(ranking_weight) * ranking / divisor
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu())


def apply_tail_orthogonal_ranking_update(
    model: nn.Module,
    real_images: torch.Tensor,
    real_labels: torch.Tensor,
    *,
    candidate_positive: torch.Tensor | None,
    carrier_negative: torch.Tensor | None,
    learning_rate: float,
    ranking_margin: float = 0.0,
    ranking_weight: float = 1.0,
    tail_fraction: float = 0.25,
    diagnostics: dict[str, float] | None = None,
) -> float:
    """Project carrier-ranking gradients away from train-negative tail conflict."""

    if learning_rate <= 0.0:
        raise ValueError("STRC virtual-update learning rate must be positive")
    if ranking_margin < 0.0 or ranking_weight <= 0.0:
        raise ValueError("STRC ranking margin/weight must be non-negative/positive")
    if not 0.0 < tail_fraction <= 1.0:
        raise ValueError("STRC tail fraction must be in (0, 1]")
    if real_images.ndim != 4 or real_labels.shape != (len(real_images),):
        raise ValueError("STRC real minibatch has invalid shapes")
    paired = candidate_positive is not None or carrier_negative is not None
    if paired and (candidate_positive is None or carrier_negative is None):
        raise ValueError("STRC tail-orthogonal update requires both carrier-twin tensors")
    for tensor in (candidate_positive, carrier_negative):
        if tensor is not None and tensor.shape != real_images.shape[1:]:
            raise ValueError("STRC carrier-twin tensor does not match the real minibatch")
    negative_mask = real_labels < 0.5
    if int(negative_mask.sum()) < 1:
        raise ValueError("STRC tail-orthogonal update requires real negative examples")

    model.train()
    freeze_batch_norm(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=float(learning_rate))
    optimizer.zero_grad(set_to_none=True)
    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    real_logits = model(real_images)
    divisor = float(len(real_images) + 2)
    common_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        real_logits, real_labels, reduction="sum"
    ) / divisor
    if not paired:
        common_loss.backward()
        optimizer.step()
        if diagnostics is not None:
            diagnostics.update({
                "candidate_tail_dot_before": 0.0,
                "candidate_tail_dot_after": 0.0,
                "tail_projection_coefficient": 0.0,
                "tail_proxy_count": 0.0,
            })
        return float(common_loss.detach().cpu())

    pair_logits = model(torch.stack((candidate_positive, carrier_negative)))
    ranking_loss = float(ranking_weight) * torch.nn.functional.softplus(
        pair_logits.new_tensor(float(ranking_margin))
        - (pair_logits[0] - pair_logits[1])
    ) / divisor
    negative_logits = real_logits[negative_mask]
    tail_count = max(1, int(math.ceil(len(negative_logits) * float(tail_fraction))))
    tail_proxy = torch.topk(negative_logits, tail_count).values.mean()
    common_gradients = torch.autograd.grad(
        common_loss, parameters, retain_graph=True, allow_unused=True
    )
    candidate_gradients = torch.autograd.grad(
        ranking_loss, parameters, retain_graph=True, allow_unused=True
    )
    tail_gradients = torch.autograd.grad(
        tail_proxy, parameters, allow_unused=True
    )
    dot = common_loss.new_zeros(())
    tail_norm = common_loss.new_zeros(())
    for candidate_gradient, tail_gradient in zip(
        candidate_gradients, tail_gradients, strict=True
    ):
        if candidate_gradient is not None and tail_gradient is not None:
            dot = dot + (candidate_gradient * tail_gradient).sum()
            tail_norm = tail_norm + tail_gradient.square().sum()
    coefficient = torch.minimum(
        dot / tail_norm.clamp_min(1e-20), dot.new_zeros(())
    )
    dot_after = dot - coefficient * tail_norm
    for parameter, common_gradient, candidate_gradient, tail_gradient in zip(
        parameters,
        common_gradients,
        candidate_gradients,
        tail_gradients,
        strict=True,
    ):
        gradient = torch.zeros_like(parameter)
        if common_gradient is not None:
            gradient.add_(common_gradient)
        if candidate_gradient is not None:
            gradient.add_(candidate_gradient)
        if tail_gradient is not None:
            gradient.add_(tail_gradient, alpha=-float(coefficient.detach().cpu()))
        parameter.grad = gradient
    optimizer.step()
    if diagnostics is not None:
        diagnostics.update({
            "candidate_tail_dot_before": float(dot.detach().cpu()),
            "candidate_tail_dot_after": float(dot_after.detach().cpu()),
            "tail_projection_coefficient": float(coefficient.detach().cpu()),
            "tail_proxy_count": float(tail_count),
        })
    return float((common_loss + ranking_loss).detach().cpu())


def threshold_for_fp(per_image_scores: list[np.ndarray], target: float) -> float:
    scores = np.concatenate(per_image_scores) if per_image_scores else np.empty(0)
    if not len(scores):
        return float("inf")
    values, counts = np.unique(scores, return_counts=True)
    order = np.argsort(values)[::-1]
    values, counts = values[order], counts[order]
    valid = np.flatnonzero(np.cumsum(counts) <= target * len(per_image_scores) + 1e-9)
    if not len(valid):
        return float(np.nextafter(values[0], np.inf))
    return float(values[int(valid[-1])])


def cvar_top(scores: np.ndarray, fraction: float = 0.01) -> float:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("CVaR fraction must be in (0, 1]")
    if not len(scores):
        return 0.0
    count = max(1, int(math.ceil(len(scores) * fraction)))
    return float(np.partition(scores, len(scores) - count)[-count:].mean())


@dataclass(frozen=True)
class AuditPrediction:
    patient_ids: np.ndarray
    positive_patient_ids: np.ndarray
    soft_sensitivity: np.ndarray
    tail_scores: np.ndarray
    tail_patient_ids: np.ndarray

    @property
    def sensitivity(self) -> float:
        return float(self.soft_sensitivity.mean())

    @property
    def tail(self) -> float:
        return cvar_top(self.tail_scores)


@torch.no_grad()
def score_audit_cache(
    model: nn.Module,
    cache: dict,
    *,
    device: torch.device,
    batch_size: int,
    thresholds: tuple[float, ...] | None = None,
    smoothing_width: float | None = None,
) -> tuple[list[np.ndarray], AuditPrediction | None]:
    """Score cached candidate windows and optionally compute locked soft endpoints."""

    if batch_size < 1:
        raise ValueError("STRC audit batch size must be positive")
    model.eval()
    normal_scores: list[np.ndarray] = []
    positive_maxima: list[float] = []
    positive_patients: list[str] = []
    tail_scores: list[np.ndarray] = []
    tail_patients: list[np.ndarray] = []
    all_patients: list[str] = []
    for item in cache["images"]:
        crops = item["crops"]
        chunks: list[np.ndarray] = []
        for start in range(0, len(crops), batch_size):
            batch = crops[start : start + batch_size].to(device=device, dtype=torch.float32)
            batch = batch.div(127.5).sub(1.0)
            chunks.append(torch.sigmoid(model(batch)).cpu().numpy())
        scores = np.concatenate(chunks).astype(np.float64) if chunks else np.empty(0)
        boxes = item["boxes"].numpy()
        keep = _nms(boxes, scores, float(cache["nms_iou"])) if len(scores) else np.empty(0, dtype=np.int64)
        scores = scores[keep]
        hits = item["hits"].numpy().astype(bool, copy=False)[keep]
        patient_id = str(item["patient_id"])
        all_patients.append(patient_id)
        if bool(item["positive"]):
            positive_patients.append(patient_id)
            positive_maxima.append(float(scores[hits].max()) if bool(hits.any()) else 0.0)
            non_hit = scores[~hits]
            if len(non_hit):
                tail_scores.append(non_hit)
                tail_patients.append(np.repeat(patient_id, len(non_hit)))
        else:
            normal_scores.append(scores)
            if len(scores):
                tail_scores.append(scores)
                tail_patients.append(np.repeat(patient_id, len(scores)))
    if thresholds is None:
        return normal_scores, None
    if smoothing_width is None or smoothing_width <= 0.0:
        raise ValueError("STRC smoothing width must be positive")
    maxima = np.asarray(positive_maxima, dtype=np.float64)
    threshold_array = np.asarray(thresholds, dtype=np.float64)
    logits = (maxima[:, None] - threshold_array[None, :]) / smoothing_width
    logits = np.clip(logits, -40.0, 40.0)
    soft = (1.0 / (1.0 + np.exp(-logits))).mean(axis=1)
    return normal_scores, AuditPrediction(
        patient_ids=np.asarray(sorted(set(all_patients))),
        positive_patient_ids=np.asarray(positive_patients),
        soft_sensitivity=soft,
        tail_scores=np.concatenate(tail_scores) if tail_scores else np.empty(0),
        tail_patient_ids=np.concatenate(tail_patients) if tail_patients else np.empty(0, dtype=str),
    )


def bootstrap_baseline_scales(
    prediction: AuditPrediction,
    *,
    replicates: int,
    seed: int,
    floor: float = 1e-6,
) -> tuple[float, float]:
    """Estimate context-level endpoint SEs by patient-cluster bootstrap."""

    if replicates < 2:
        raise ValueError("STRC bootstrap requires at least two replicates")
    patients = prediction.patient_ids
    if len(patients) < 2:
        raise ValueError("STRC audit requires at least two patients")
    rng = np.random.default_rng(seed)
    sensitivity_values = np.empty(replicates, dtype=np.float64)
    tail_values = np.empty(replicates, dtype=np.float64)
    positive_by_patient = {
        patient: prediction.soft_sensitivity[prediction.positive_patient_ids == patient]
        for patient in patients
    }
    tail_by_patient = {
        patient: prediction.tail_scores[prediction.tail_patient_ids == patient]
        for patient in patients
    }
    for index in range(replicates):
        selected = patients[rng.integers(0, len(patients), size=len(patients))]
        positive = [positive_by_patient[value] for value in selected if len(positive_by_patient[value])]
        tail = [tail_by_patient[value] for value in selected if len(tail_by_patient[value])]
        sensitivity_values[index] = float(np.concatenate(positive).mean()) if positive else 0.0
        tail_values[index] = cvar_top(np.concatenate(tail)) if tail else 0.0
    return (
        max(float(sensitivity_values.std(ddof=1)), floor),
        max(float(tail_values.std(ddof=1)), floor),
    )
