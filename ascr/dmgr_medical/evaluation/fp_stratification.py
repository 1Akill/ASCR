"""Helpers for auditing fixed-threshold false-positive candidates."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def load_locked_thresholds(
    frame: pd.DataFrame,
    *,
    seeds: Sequence[int],
    fp_target: float,
    group: str = "ascr",
) -> dict[int, float]:
    """Return one normal-validation threshold for every requested seed."""
    required = {"seed", "group", "fp_target", "dataset_type", "threshold"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Threshold table missing columns: {sorted(missing)}")
    selected = frame[
        (frame["group"] == str(group))
        & (frame["dataset_type"] == "normal")
        & np.isclose(frame["fp_target"].astype(float), float(fp_target))
    ]
    result: dict[int, float] = {}
    for seed in seeds:
        rows = selected[selected["seed"].astype(int) == int(seed)]
        if len(rows) != 1:
            raise ValueError(
                f"Expected exactly one locked {group} threshold for seed {seed}; "
                f"found {len(rows)}"
            )
        result[int(seed)] = float(rows.iloc[0]["threshold"])
    return result


def source_coordinates(
    row: pd.Series,
    box: np.ndarray,
) -> tuple[int, int, int, int]:
    """Translate a candidate box from patch space to source-image space."""
    left, top, right, bottom = (int(value) for value in box)
    patch_left, patch_top = int(row["left"]), int(row["top"])
    return (
        patch_left + left,
        patch_top + top,
        patch_left + right,
        patch_top + bottom,
    )


def check_fp_reproduction(
    candidates: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    normal_images: int,
    tolerance: float,
) -> pd.DataFrame:
    """Require exported candidate counts to reproduce fixed-threshold FP/image."""
    if normal_images <= 0:
        raise ValueError("normal_images must be positive")
    required = {"seed", "group", "normal_fp_per_image"}
    missing = required - set(reference.columns)
    if missing:
        raise ValueError(f"Reference table missing columns: {sorted(missing)}")
    expected = reference[reference["group"] == "ascr"][
        ["seed", "normal_fp_per_image"]
    ].drop_duplicates("seed")
    counts = candidates.groupby("seed").size().rename("candidate_count").reset_index()
    checked = expected.merge(counts, on="seed", how="left").fillna(
        {"candidate_count": 0}
    )
    checked["candidate_count"] = checked["candidate_count"].astype(int)
    checked["reproduced_fp_per_image"] = checked["candidate_count"] / int(
        normal_images
    )
    checked["absolute_error"] = (
        checked["reproduced_fp_per_image"] - checked["normal_fp_per_image"]
    ).abs()
    failed = checked[checked["absolute_error"] > float(tolerance)]
    if not failed.empty:
        raise ValueError(
            "FP/image reproduction failed: "
            + repr(failed.to_dict(orient="records"))
        )
    return checked.sort_values("seed").reset_index(drop=True)


def normalized_threshold_margin(score: float, threshold: float) -> float:
    """Normalize a score's distance above threshold by the remaining range."""
    denominator = 1.0 - float(threshold)
    if denominator <= 0:
        raise ValueError("threshold must be below 1")
    return float((float(score) - float(threshold)) / denominator)


def appearance_descriptors(crop: np.ndarray) -> dict[str, float | int]:
    """Return deterministic, non-semantic appearance descriptors."""
    source = np.asarray(crop, dtype=np.uint8)
    if source.ndim != 2 or source.size == 0:
        raise ValueError("crop must be a non-empty 2D grayscale array")
    normalized = source.astype(np.float32) / 255.0
    median = float(np.median(normalized))
    mad = float(np.median(np.abs(normalized - median)))
    max_value = float(normalized.max())
    robust_threshold = median + 3.5 * 1.4826 * mad
    percentile_threshold = float(np.percentile(normalized, 99))
    threshold = max(robust_threshold, percentile_threshold)
    if threshold >= max_value:
        threshold = max_value - 1e-6
    bright = (normalized > threshold).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    component_areas = [
        int(stats[label, cv2.CC_STAT_AREA])
        for label in range(1, count)
        if 1 <= int(stats[label, cv2.CC_STAT_AREA]) <= 128
    ]
    blurred = cv2.GaussianBlur(normalized, (0, 0), sigmaX=1.2, sigmaY=1.2)
    laplacian = cv2.Laplacian(normalized, cv2.CV_32F)
    return {
        "mean_intensity": float(normalized.mean()),
        "std_intensity": float(normalized.std()),
        "max_intensity": max_value,
        "p95_intensity": float(np.percentile(normalized, 95)),
        "p99_intensity": percentile_threshold,
        "laplacian_var": float(laplacian.var()),
        "high_frequency_energy": float(np.mean(np.abs(normalized - blurred))),
        "bright_component_count": len(component_areas),
        "largest_bright_component_area": max(component_areas, default=0),
    }


def aggregate_consensus(frame: pd.DataFrame) -> pd.DataFrame:
    """Merge identical sliding-window candidates across detector seeds."""
    keys = ["image_path", "left", "top", "right", "bottom"]
    missing = set(keys + ["seed", "score", "threshold"]) - set(frame.columns)
    if missing:
        raise ValueError(f"Candidate table missing columns: {sorted(missing)}")
    if frame.empty:
        return frame.copy()
    working = frame.copy()
    working["normalized_threshold_margin"] = [
        normalized_threshold_margin(score, threshold)
        for score, threshold in zip(working["score"], working["threshold"], strict=True)
    ]
    rows: list[dict[str, object]] = []
    for _, group in working.groupby(keys, sort=False, dropna=False):
        first = group.iloc[0].to_dict()
        seeds = sorted({int(value) for value in group["seed"]})
        first.update(
            {
                "seed_consensus": len(seeds),
                "detecting_seeds": ";".join(str(seed) for seed in seeds),
                "score_mean": float(group["score"].mean()),
                "score_max": float(group["score"].max()),
                "normalized_threshold_margin_mean": float(
                    group["normalized_threshold_margin"].mean()
                ),
            }
        )
        first.pop("seed", None)
        first.pop("score", None)
        first.pop("threshold", None)
        first.pop("normalized_threshold_margin", None)
        rows.append(first)
    return pd.DataFrame(rows)


def rank_consensus(frame: pd.DataFrame) -> pd.DataFrame:
    """Rank repeatable candidates before manual review."""
    required = {
        "seed_consensus",
        "normalized_threshold_margin_mean",
        "image_path",
        "left",
        "top",
        "right",
        "bottom",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Consensus table missing columns: {sorted(missing)}")
    ranked = frame.sort_values(
        [
            "seed_consensus",
            "normalized_threshold_margin_mean",
            "image_path",
            "left",
            "top",
            "right",
            "bottom",
        ],
        ascending=[False, False, True, True, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranked.insert(0, "consensus_rank", np.arange(1, len(ranked) + 1))
    return ranked


def render_context(image: np.ndarray, box: np.ndarray) -> Image.Image:
    """Draw a red candidate rectangle on an RGB copy of a grayscale patch."""
    source = np.asarray(image, dtype=np.uint8)
    if source.ndim != 2:
        raise ValueError("context image must be a 2D grayscale array")
    rendered = Image.fromarray(source).convert("RGB")
    left, top, right, bottom = (int(value) for value in box)
    ImageDraw.Draw(rendered).rectangle(
        [left, top, right - 1, bottom - 1],
        outline=(255, 0, 0),
        width=1,
    )
    return rendered
