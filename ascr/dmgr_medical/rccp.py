"""Real-reference carrier-compatible projection for ASCR residuals.

RCCP changes the representation passed from the Local DDPM to the Global
DDPM.  A conditional low-rank bank is fitted only on real CBIS development
lesion residuals.  At sampling time the Local--Global x0 residual is projected
onto the matching real-reference subspace before the existing ASCR objective
sees it.  No detector score is used by this module.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


RCCP_MODES = {"off", "project", "random_basis", "norm_only"}


@dataclass(frozen=True)
class RCCPGroup:
    """One conditional real-reference residual subspace on a target device."""

    key: str
    mean: torch.Tensor
    scale: torch.Tensor
    basis: torch.Tensor
    random_basis: torch.Tensor
    norm_quantiles: torch.Tensor

    @property
    def dimension(self) -> int:
        return int(self.mean.numel())

    @property
    def rank(self) -> int:
        return int(self.basis.shape[0])


class RCCPReferenceBank:
    """CPU representation of a fitted RCCP bank with deterministic routing."""

    def __init__(self, *, metadata: dict[str, Any], arrays: dict[str, np.ndarray]):
        self.metadata = metadata
        self.arrays = arrays
        self.patch_size = int(metadata["patch_size"])
        self.area_edges = tuple(float(value) for value in metadata["area_edges"])
        self.background_std_edges = tuple(
            float(value) for value in metadata["background_std_edges"]
        )
        self.group_keys = tuple(str(value) for value in metadata["group_keys"])
        if "global" not in self.group_keys:
            raise ValueError("RCCP bank must contain a global fallback group")

    @classmethod
    def load(cls, path: Path) -> "RCCPReferenceBank":
        path = Path(path)
        metadata_path = path.with_suffix(".json")
        if not path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(
                f"RCCP bank requires {path} and sidecar {metadata_path}"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        with np.load(path, allow_pickle=False) as package:
            arrays = {name: package[name].copy() for name in package.files}
        bank = cls(metadata=metadata, arrays=arrays)
        bank._validate()
        return bank

    def _validate(self) -> None:
        dimension = self.patch_size * self.patch_size
        for index, key in enumerate(self.group_keys):
            prefix = f"group_{index:03d}"
            mean = self.arrays.get(f"{prefix}_mean")
            scale = self.arrays.get(f"{prefix}_scale")
            basis = self.arrays.get(f"{prefix}_basis")
            random_basis = self.arrays.get(f"{prefix}_random_basis")
            quantiles = self.arrays.get(f"{prefix}_norm_quantiles")
            if any(value is None for value in (mean, scale, basis, random_basis, quantiles)):
                raise ValueError(f"RCCP group {key!r} is incomplete")
            assert mean is not None and scale is not None
            assert basis is not None and random_basis is not None
            assert quantiles is not None
            if mean.shape != (dimension,) or scale.shape != (dimension,):
                raise ValueError(f"RCCP group {key!r} has the wrong feature dimension")
            if basis.ndim != 2 or basis.shape[1] != dimension:
                raise ValueError(f"RCCP group {key!r} has an invalid basis")
            if random_basis.shape != basis.shape:
                raise ValueError(f"RCCP group {key!r} random basis shape mismatch")
            if quantiles.shape != (101,):
                raise ValueError(f"RCCP group {key!r} must store 101 norm quantiles")
            if not all(
                np.isfinite(value).all()
                for value in (mean, scale, basis, random_basis, quantiles)
            ):
                raise ValueError(f"RCCP group {key!r} contains non-finite values")
            if np.any(scale <= 0.0) or np.any(np.diff(quantiles) < -1e-7):
                raise ValueError(f"RCCP group {key!r} has invalid scale or quantiles")

    @staticmethod
    def _bin(value: float, edges: tuple[float, ...]) -> int:
        return int(np.searchsorted(np.asarray(edges), float(value), side="right"))

    def select_key(
        self,
        *,
        breast_density: str | int | None,
        lesion_area: float,
        background_std: float,
    ) -> str:
        density = str(breast_density or "unknown").strip() or "unknown"
        area_bin = self._bin(lesion_area, self.area_edges)
        std_bin = self._bin(background_std, self.background_std_edges)
        candidates = (
            f"density={density}|area={area_bin}|std={std_bin}",
            f"density={density}|area={area_bin}",
            f"density={density}",
            "global",
        )
        available = set(self.group_keys)
        return next(key for key in candidates if key in available)

    def materialize(
        self,
        keys: Iterable[str],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> list[RCCPGroup]:
        index_by_key = {key: index for index, key in enumerate(self.group_keys)}
        groups: list[RCCPGroup] = []
        cache: dict[str, RCCPGroup] = {}
        for key in keys:
            if key not in cache:
                index = index_by_key[key]
                prefix = f"group_{index:03d}"

                def tensor(name: str) -> torch.Tensor:
                    return torch.from_numpy(self.arrays[f"{prefix}_{name}"]).to(
                        device=device, dtype=dtype
                    )

                cache[key] = RCCPGroup(
                    key=key,
                    mean=tensor("mean"),
                    scale=tensor("scale"),
                    basis=tensor("basis"),
                    random_basis=tensor("random_basis"),
                    norm_quantiles=tensor("norm_quantiles"),
                )
            groups.append(cache[key])
        return groups


def _project_standardized(
    residual_flat: torch.Tensor,
    group: RCCPGroup,
    basis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    standardized = (residual_flat - group.mean) / group.scale
    coefficients = torch.matmul(basis, standardized)
    projected_standardized = torch.matmul(basis.transpose(0, 1), coefficients)
    reconstructed = group.mean + group.scale * projected_standardized
    return reconstructed, standardized, projected_standardized


def _interpolate_quantile(values: torch.Tensor, quantile: float) -> torch.Tensor:
    position = min(max(float(quantile), 0.0), 1.0) * 100.0
    lower = int(np.floor(position))
    upper = min(lower + 1, 100)
    weight = position - float(lower)
    return values[lower] * (1.0 - weight) + values[upper] * weight


def project_rccp_residual(
    global_crop: torch.Tensor,
    local_prediction: torch.Tensor,
    guide_mask: torch.Tensor,
    group: RCCPGroup,
    *,
    mode: str,
    reference_quantile: float,
    amplitude_min: float = 0.8,
    amplitude_max: float = 1.2,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Project one Local--Global x0 residual and return a new Local target.

    ``norm_only`` is a matched shrinkage control: it keeps the raw residual
    direction but uses exactly the norm that the true RCCP projection would
    have produced.  ``random_basis`` uses a deterministic Haar basis of equal
    rank.  Both controls therefore isolate subspace structure from magnitude.
    """
    if mode not in RCCP_MODES - {"off"}:
        raise ValueError(f"Unsupported active RCCP mode: {mode}")
    if global_crop.shape != local_prediction.shape or global_crop.shape != guide_mask.shape:
        raise ValueError("RCCP global, local, and guide tensors must have equal shapes")
    if global_crop.shape[0] != 1 or global_crop.shape[1] != 1:
        raise ValueError("RCCP currently expects one single-channel crop at a time")
    if not 0.0 < float(amplitude_min) <= float(amplitude_max):
        raise ValueError("RCCP amplitude bounds must satisfy 0 < min <= max")
    if global_crop.shape[-1] * global_crop.shape[-2] != group.dimension:
        raise ValueError("RCCP crop size does not match the reference bank")

    mask = guide_mask.clamp(0.0, 1.0)
    raw = ((local_prediction - global_crop) * mask).flatten()
    true_projection, standardized, projected_standardized = _project_standardized(
        raw, group, group.basis
    )
    true_projection = true_projection.reshape_as(global_crop) * mask
    raw_norm = torch.linalg.vector_norm(raw)
    true_norm = torch.linalg.vector_norm(true_projection.flatten())
    target_norm = _interpolate_quantile(group.norm_quantiles, reference_quantile)
    true_amplitude = (target_norm / true_norm.clamp_min(eps)).clamp(
        float(amplitude_min), float(amplitude_max)
    )
    matched_norm = true_norm * true_amplitude

    if mode == "project":
        selected = true_projection * true_amplitude
        applied_amplitude = true_amplitude
    elif mode == "random_basis":
        random_projection, _, _ = _project_standardized(
            raw, group, group.random_basis
        )
        random_projection = random_projection.reshape_as(global_crop) * mask
        random_norm = torch.linalg.vector_norm(random_projection.flatten())
        applied_amplitude = matched_norm / random_norm.clamp_min(eps)
        selected = random_projection * applied_amplitude
    else:  # norm_only
        applied_amplitude = matched_norm / raw_norm.clamp_min(eps)
        selected = raw.reshape_as(global_crop) * applied_amplitude

    selected = selected * mask
    perpendicular = standardized - projected_standardized
    rho_perp = perpendicular.square().sum() / standardized.square().sum().clamp_min(eps)
    diagnostics = {
        "rccp_rho_perp": rho_perp.detach(),
        "rccp_raw_norm": raw_norm.detach(),
        "rccp_true_projected_norm": true_norm.detach(),
        "rccp_output_norm": torch.linalg.vector_norm(selected.flatten()).detach(),
        "rccp_target_norm": target_norm.detach(),
        "rccp_amplitude": applied_amplitude.detach(),
        "rccp_rank": torch.as_tensor(
            float(group.rank), device=global_crop.device, dtype=global_crop.dtype
        ),
    }
    return (global_crop + selected).clamp(-1.0, 1.0), diagnostics
