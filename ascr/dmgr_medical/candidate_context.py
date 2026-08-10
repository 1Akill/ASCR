"""Dual-scale image context for candidate false-positive suppression."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset


def conservative_residual_score(
    base_score: np.ndarray,
    retention_probability: np.ndarray,
    *,
    risk_threshold: float,
    max_logit_penalty: float,
) -> np.ndarray:
    """Apply a one-sided, capped negative-risk penalty in log-odds space.

    Candidates below the configured negative-risk threshold are unchanged. The
    score can only decrease, and the largest possible change is
    ``max_logit_penalty`` in log-odds space.
    """

    if not 0.0 <= risk_threshold < 1.0:
        raise ValueError("risk_threshold must be in [0, 1)")
    if max_logit_penalty < 0.0:
        raise ValueError("max_logit_penalty must be non-negative")
    base = np.asarray(base_score, dtype=np.float64)
    retention = np.asarray(retention_probability, dtype=np.float64)
    if base.shape != retention.shape:
        raise ValueError("base_score and retention_probability must have equal shape")
    if not np.isfinite(base).all() or not np.isfinite(retention).all():
        raise ValueError("scores and probabilities must be finite")
    clipped_base = np.clip(base, 1e-8, 1.0 - 1e-8)
    clipped_retention = np.clip(retention, 0.0, 1.0)
    negative_risk = 1.0 - clipped_retention
    veto_strength = np.clip(
        (negative_risk - float(risk_threshold)) / (1.0 - float(risk_threshold)),
        0.0,
        1.0,
    )
    base_logit = np.log(clipped_base) - np.log1p(-clipped_base)
    adjusted_logit = base_logit - float(max_logit_penalty) * veto_strength
    return 1.0 / (1.0 + np.exp(-adjusted_logit))


def image_relative_risk_percentile(
    retention_probability: np.ndarray,
    image_ids: np.ndarray,
    *,
    min_candidates: int = 3,
) -> np.ndarray:
    """Convert absolute negative risk to a within-image percentile."""

    if min_candidates < 2:
        raise ValueError("min_candidates must be at least 2")
    retention = np.asarray(retention_probability, dtype=np.float64)
    keys = np.asarray(image_ids, dtype=object)
    if retention.shape != keys.shape:
        raise ValueError("retention_probability and image_ids must have equal shape")
    if retention.ndim != 1:
        raise ValueError("retention_probability and image_ids must be one-dimensional")
    if not np.isfinite(retention).all():
        raise ValueError("retention probabilities must be finite")
    negative_risk = pd.Series(
        1.0 - np.clip(retention, 0.0, 1.0),
        dtype=np.float64,
    )
    groups = pd.Series(keys, dtype=object)
    grouped = negative_risk.groupby(groups, sort=False, dropna=False)
    sizes = grouped.transform("size").to_numpy(dtype=np.int64)
    ranks = grouped.rank(method="average").to_numpy(dtype=np.float64)
    percentile = np.zeros(len(retention), dtype=np.float64)
    eligible = sizes >= int(min_candidates)
    percentile[eligible] = (
        (ranks[eligible] - 1.0) / (sizes[eligible].astype(np.float64) - 1.0)
    )
    return np.clip(percentile, 0.0, 1.0)


def image_relative_residual_score(
    base_score: np.ndarray,
    retention_probability: np.ndarray,
    image_ids: np.ndarray,
    *,
    activation_quantile: float,
    max_logit_penalty: float,
    min_candidates: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a capped penalty driven by within-image negative-risk rank."""

    if not 0.0 <= activation_quantile < 1.0:
        raise ValueError("activation_quantile must be in [0, 1)")
    percentile = image_relative_risk_percentile(
        retention_probability,
        image_ids,
        min_candidates=min_candidates,
    )
    score = conservative_residual_score(
        base_score,
        1.0 - percentile,
        risk_threshold=activation_quantile,
        max_logit_penalty=max_logit_penalty,
    )
    return score, percentile


class _ConvEncoder(nn.Module):
    def __init__(self, in_channels: int, channels: tuple[int, ...]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current = int(in_channels)
        for output in channels:
            groups = min(8, int(output))
            while int(output) % groups:
                groups -= 1
            layers.extend(
                [
                    nn.Conv2d(current, output, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(groups, output),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(
                        output,
                        output,
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        bias=False,
                    ),
                    nn.GroupNorm(groups, output),
                    nn.SiLU(inplace=True),
                ]
            )
            current = int(output)
        layers.append(nn.AdaptiveAvgPool2d(1))
        self.layers = nn.Sequential(*layers)
        self.output_channels = int(channels[-1])

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.layers(image).flatten(1)


class DualScaleCandidateGate(nn.Module):
    """Predict a candidate-retention gate from local and marked global views."""

    def __init__(self, scalar_features: int = 2) -> None:
        super().__init__()
        if scalar_features <= 0:
            raise ValueError("scalar_features must be positive")
        self.local_encoder = _ConvEncoder(1, (16, 32, 64))
        self.context_encoder = _ConvEncoder(2, (16, 32, 64, 96))
        fused = (
            self.local_encoder.output_channels
            + self.context_encoder.output_channels
            + int(scalar_features)
        )
        self.classifier = nn.Sequential(
            nn.Linear(fused, 96),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.10),
            nn.Linear(96, 1),
        )
        nn.init.constant_(self.classifier[-1].bias, 2.0)

    def forward(
        self,
        local: torch.Tensor,
        context: torch.Tensor,
        scalar: torch.Tensor,
    ) -> torch.Tensor:
        features = torch.cat(
            [
                self.local_encoder(local),
                self.context_encoder(context),
                scalar,
            ],
            dim=1,
        )
        return self.classifier(features).squeeze(1)


def scalar_standardization(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    values = frame.loc[:, list(columns)].to_numpy(dtype=np.float64)
    mean = values.mean(axis=0)
    scale = values.std(axis=0, ddof=0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    return mean.astype(np.float32), scale.astype(np.float32)


class CandidateContextDataset(Dataset):
    """Load an 80-pixel candidate and a marked full-patch context view."""

    def __init__(
        self,
        frame: pd.DataFrame,
        *,
        scalar_columns: tuple[str, ...],
        scalar_mean: np.ndarray,
        scalar_scale: np.ndarray,
        label_column: str | None,
        local_size: int = 80,
        context_resolution: int = 128,
        train: bool = False,
        return_reference: bool = False,
        seed: int = 0,
    ) -> None:
        if frame.empty:
            raise ValueError("candidate frame must not be empty")
        if local_size <= 0 or context_resolution <= 0:
            raise ValueError("image sizes must be positive")
        if len(scalar_columns) != len(scalar_mean) or len(scalar_columns) != len(
            scalar_scale
        ):
            raise ValueError("scalar statistics do not match scalar columns")
        self.frame = frame.reset_index(drop=False).rename(
            columns={"index": "source_row_index"}
        )
        self.scalar_columns = tuple(scalar_columns)
        self.scalar_mean = np.asarray(scalar_mean, dtype=np.float32)
        self.scalar_scale = np.asarray(scalar_scale, dtype=np.float32)
        self.label_column = label_column
        self.local_size = int(local_size)
        self.context_resolution = int(context_resolution)
        self.train = bool(train)
        self.return_reference = bool(return_reference)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.frame)

    @lru_cache(maxsize=1024)
    def _load_image(self, path: str) -> np.ndarray:
        with Image.open(Path(path)) as image:
            return np.asarray(image.convert("L"), dtype=np.uint8).copy()

    @lru_cache(maxsize=1024)
    def _load_context_image(self, path: str) -> torch.Tensor:
        image = self._load_image(path)
        height, width = image.shape
        full = torch.from_numpy(image.astype(np.float32)).view(1, 1, height, width)
        if (height, width) != (self.context_resolution, self.context_resolution):
            full = F.interpolate(
                full,
                size=(self.context_resolution, self.context_resolution),
                mode="bilinear",
                align_corners=False,
            )
        return full.squeeze(0).div(127.5).sub(1.0)

    def _views(self, row: pd.Series) -> tuple[torch.Tensor, torch.Tensor]:
        image_path = str(row["image_path"])
        image = self._load_image(image_path)
        height, width = image.shape
        left = int(np.clip(int(row["left"]), 0, width))
        top = int(np.clip(int(row["top"]), 0, height))
        right = int(np.clip(int(row["right"]), left, width))
        bottom = int(np.clip(int(row["bottom"]), top, height))
        local_array = image[top:bottom, left:right]
        if not local_array.size:
            raise ValueError(f"empty candidate crop: {row['image_path']}")
        local = torch.from_numpy(local_array.astype(np.float32)).view(
            1, *local_array.shape
        )
        if local_array.shape != (self.local_size, self.local_size):
            local = F.interpolate(
                local.unsqueeze(0),
                size=(self.local_size, self.local_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        local = local.div(127.5).sub(1.0)

        full = self._load_context_image(image_path)
        marker = torch.zeros(
            (1, self.context_resolution, self.context_resolution),
            dtype=torch.float32,
        )
        scale_x = self.context_resolution / float(width)
        scale_y = self.context_resolution / float(height)
        marker_left = int(np.clip(np.floor(left * scale_x), 0, self.context_resolution))
        marker_top = int(np.clip(np.floor(top * scale_y), 0, self.context_resolution))
        marker_right = int(
            np.clip(np.ceil(right * scale_x), marker_left, self.context_resolution)
        )
        marker_bottom = int(
            np.clip(np.ceil(bottom * scale_y), marker_top, self.context_resolution)
        )
        marker[:, marker_top:marker_bottom, marker_left:marker_right] = 1.0
        return local, torch.cat([full, marker], dim=0)

    def _augment(
        self,
        local: torch.Tensor,
        context: torch.Tensor,
        *,
        index: int,
        draw_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.train:
            return local, context
        generator = torch.Generator().manual_seed(
            self.seed + int(index) * 1009 + int(draw_index) * 9176
        )
        if torch.rand((), generator=generator).item() < 0.5:
            local = local.flip(-1)
            context = context.flip(-1)
        factor = 1.0 + (
            torch.rand((), generator=generator).item() * 2.0 - 1.0
        ) * 0.10
        shift = (
            torch.rand((), generator=generator).item() * 2.0 - 1.0
        ) * 0.05
        local = local * factor + shift
        context_image = context[:1] * factor + shift
        local = local + torch.randn(
            local.shape, generator=generator, dtype=local.dtype
        ) * 0.02
        context_image = context_image + torch.randn(
            context_image.shape,
            generator=generator,
            dtype=context_image.dtype,
        ) * 0.02
        context = torch.cat([context_image.clamp(-1.0, 1.0), context[1:]], dim=0)
        return local.clamp(-1.0, 1.0), context

    def __getitem__(self, index: int | tuple[int, int]) -> dict[str, object]:
        if isinstance(index, tuple):
            record_index, draw_index = int(index[0]), int(index[1])
        else:
            record_index, draw_index = int(index), 0
        row = self.frame.iloc[record_index]
        reference_local, reference_context = self._views(row)
        local, context = reference_local, reference_context
        local, context = self._augment(
            local,
            context,
            index=record_index,
            draw_index=draw_index,
        )
        scalar_values = row.loc[list(self.scalar_columns)].to_numpy(dtype=np.float32)
        scalar = (scalar_values - self.scalar_mean) / self.scalar_scale
        label = (
            0.0
            if self.label_column is None
            else float(row[self.label_column])
        )
        result: dict[str, object] = {
            "local": local,
            "context": context,
            "scalar": torch.from_numpy(scalar.astype(np.float32)),
            "label": torch.tensor(label, dtype=torch.float32),
            "source_row_index": int(row["source_row_index"]),
        }
        if self.return_reference:
            result["reference_local"] = reference_local
            result["reference_context"] = reference_context
        return result
