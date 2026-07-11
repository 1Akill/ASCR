"""Leakage-safe fixed multi-crop and hard-negative selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


@torch.no_grad()
def ensemble_probabilities(models: list[nn.Module], batch: torch.Tensor) -> np.ndarray:
    if not models:
        raise ValueError("ensemble requires at least one model")
    probabilities = [torch.sigmoid(model(batch)) for model in models]
    return torch.stack(probabilities).mean(dim=0).detach().cpu().numpy()


def grid_coordinates(
    height: int,
    width: int,
    crop_size: int = 80,
    grid_size: int = 4,
) -> list[tuple[int, int]]:
    if height < crop_size or width < crop_size:
        raise ValueError("source image is smaller than the requested crop")
    if grid_size < 1:
        raise ValueError("grid_size must be positive")
    tops = np.linspace(0, height - crop_size, grid_size).round().astype(int)
    lefts = np.linspace(0, width - crop_size, grid_size).round().astype(int)
    return [(int(top), int(left)) for top in tops for left in lefts]


def build_candidate_frame(global_manifest: Path, crop_size: int = 80) -> pd.DataFrame:
    frame = pd.read_csv(global_manifest)
    required = {"patch_id", "kind", "split", "image_path", "height", "width", "foreground_pixels"}
    if missing := required - set(frame.columns):
        raise ValueError(f"global manifest missing columns: {sorted(missing)}")
    valid = (
        frame["kind"].eq("global")
        & frame["split"].eq("train")
        & frame["foreground_pixels"].fillna(0).eq(0)
    )
    frame = frame[valid].copy()
    if frame.empty:
        raise ValueError("manifest contains no training-normal global rows")
    if frame["patch_id"].duplicated().any():
        raise ValueError("global manifest contains duplicate patch_id values")
    rows: list[dict[str, object]] = []
    for _, source in frame.iterrows():
        source_patch_id = str(source["patch_id"])
        image_path = Path(str(source["image_path"]))
        if not image_path.is_absolute():
            image_path = (global_manifest.parent / image_path).resolve()
        height = int(source["height"])
        width = int(source["width"])
        for candidate_index, (top, left) in enumerate(
            grid_coordinates(height, width, crop_size=crop_size)
        ):
            rows.append(
                {
                    "sample_id": f"{source_patch_id}__neg_r{top:03d}_c{left:03d}",
                    "source_patch_id": source_patch_id,
                    "patient_id": str(source.get("patient_id", "")),
                    "image_path": str(image_path),
                    "split": "train",
                    "height": height,
                    "width": width,
                    "crop_top": top,
                    "crop_left": left,
                    "crop_size": int(crop_size),
                    "candidate_index": candidate_index,
                }
            )
    result = pd.DataFrame(rows)
    if result.empty or result["sample_id"].duplicated().any():
        raise ValueError("candidate generation produced empty or duplicate sample IDs")
    return result


def _validate_candidate_groups(candidates: pd.DataFrame) -> None:
    required = {"source_patch_id", "candidate_index", "sample_id"}
    if missing := required - set(candidates.columns):
        raise ValueError(f"candidate frame missing columns: {sorted(missing)}")
    if candidates["sample_id"].duplicated().any():
        raise ValueError("candidate sample IDs must be unique")
    counts = candidates.groupby("source_patch_id").size()
    if not bool(counts.eq(16).all()):
        raise ValueError("every source patch must contain exactly 16 candidates")


def select_fixed_multicrop(candidates: pd.DataFrame) -> pd.DataFrame:
    _validate_candidate_groups(candidates)
    selected = candidates[candidates["candidate_index"].isin([0, 5, 10, 15])].copy()
    selected = selected.sort_values(["source_patch_id", "candidate_index"]).reset_index(drop=True)
    selected["selection_rank"] = selected.groupby("source_patch_id").cumcount() + 1
    return selected


def select_hard_negatives(scored: pd.DataFrame, per_image: int = 4) -> pd.DataFrame:
    _validate_candidate_groups(scored)
    if "ensemble_probability" not in scored:
        raise ValueError("scored candidates require ensemble_probability")
    if per_image < 1 or per_image > 16:
        raise ValueError("per_image must be between 1 and 16")
    ordered = scored.sort_values(
        ["source_patch_id", "ensemble_probability", "candidate_index"],
        ascending=[True, False, True],
    )
    selected = ordered.groupby("source_patch_id", sort=False).head(per_image).copy()
    selected["selection_rank"] = selected.groupby("source_patch_id").cumcount() + 1
    return selected.reset_index(drop=True)


def select_top_hard_negative(scored: pd.DataFrame) -> pd.DataFrame:
    return select_hard_negatives(scored, per_image=1)
