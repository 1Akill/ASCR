#!/usr/bin/env python
"""Compose Global backgrounds and Local lesions into synthetic patches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from dmgr_medical.stratification import (
    CLINICAL_METADATA_COLUMNS,
    clinical_metadata_from_row,
)


_MANIFEST_COLUMNS = {"kind", "split", "image_path"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.uint8)
    if array.ndim != 2:
        raise ValueError(f"Expected grayscale image: {path}")
    return array


def _save_gray(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8), mode="L").save(path)


def _manifest_paths(manifest: Path, kind: str, split: str) -> list[Path]:
    frame = pd.read_csv(manifest)
    missing = _MANIFEST_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    selected = frame.loc[
        (frame["kind"] == kind) & (frame["split"] == split), "image_path"
    ]
    if selected.empty:
        raise ValueError(f"Manifest has no {kind!r} rows for split {split!r}")
    paths: list[Path] = []
    for value in selected:
        path = Path(str(value))
        if not path.is_absolute():
            path = manifest.parent / path
        if not path.is_file():
            raise FileNotFoundError(f"Manifest image does not exist: {path}")
        paths.append(path)
    return paths


def _manifest_source_records(
    manifest: Path,
    kind: str,
    split: str,
) -> list[dict[str, Any]]:
    frame = pd.read_csv(manifest)
    missing = _MANIFEST_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    selected = frame.loc[(frame["kind"] == kind) & (frame["split"] == split)]
    if selected.empty:
        raise ValueError(f"Manifest has no {kind!r} rows for split {split!r}")
    records: list[dict[str, Any]] = []
    for _, row in selected.iterrows():
        path = Path(str(row["image_path"]))
        if not path.is_absolute():
            path = manifest.parent / path
        if not path.is_file():
            raise FileNotFoundError(f"Manifest image does not exist: {path}")
        records.append({"path": path.resolve(), "metadata": clinical_metadata_from_row(row)})
    return records


def _directory_paths(directory: Path) -> list[Path]:
    samples_dir = directory / "samples"
    root = samples_dir if samples_dir.is_dir() else directory
    paths = sorted(root.glob("*.png"))
    if not paths:
        raise ValueError(f"No PNG files found in {directory}")
    return paths


def _directory_source_records(directory: Path) -> list[dict[str, Any]]:
    return [{"path": path.resolve(), "metadata": {}} for path in _directory_paths(directory)]


def _source_paths(
    *,
    directory: Path | None,
    manifest: Path | None,
    kind: str,
    split: str,
) -> list[Path]:
    if directory is not None and manifest is not None:
        raise ValueError("Use either directory or manifest, not both")
    if directory is not None:
        return _directory_paths(directory)
    if manifest is not None:
        return _manifest_paths(manifest, kind, split)
    raise ValueError("A directory or manifest source is required")


def _source_records(
    *,
    directory: Path | None,
    manifest: Path | None,
    kind: str,
    split: str,
) -> list[dict[str, Any]]:
    if directory is not None and manifest is not None:
        raise ValueError("Use either directory or manifest, not both")
    if directory is not None:
        return _directory_source_records(directory)
    if manifest is not None:
        return _manifest_source_records(manifest, kind, split)
    raise ValueError("A directory or manifest source is required")


def _composite_clinical_metadata(
    *,
    background_metadata: dict[str, str],
    local_metadata: dict[str, str],
) -> dict[str, str]:
    metadata = {name: local_metadata.get(name, "") for name in CLINICAL_METADATA_COLUMNS}
    for name in ("breast_density", "laterality", "view"):
        metadata[name] = background_metadata.get(name, "") or local_metadata.get(name, "")
    return metadata


def _lesion_mask(local: np.ndarray) -> np.ndarray:
    local_float = local.astype(np.float32) / 255.0
    median = float(np.median(local_float))
    mad = float(np.median(np.abs(local_float - median)))
    threshold = max(
        float(np.percentile(local_float, 99.0)),
        median + 4.0 * 1.4826 * mad,
    )
    if threshold >= float(local_float.max()):
        threshold = float(np.percentile(local_float, 99.5))
    mask = local_float > threshold
    if not mask.any():
        cutoff = float(np.percentile(local_float, 99.8))
        mask = local_float >= cutoff
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    filtered = np.zeros(mask.shape, dtype=np.uint8)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if 1 <= area <= 256:
            filtered[labels == label] = 1
    if not filtered.any():
        filtered = mask.astype(np.uint8)
    return filtered.astype(bool)


def _soft_alpha(mask: np.ndarray, *, dilate: int, blur_sigma: float) -> np.ndarray:
    kernel_size = max(1, dilate * 2 + 1)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    dilated = cv2.dilate(mask.astype(np.uint8), kernel)
    alpha = cv2.GaussianBlur(
        dilated.astype(np.float32),
        (0, 0),
        sigmaX=blur_sigma,
        sigmaY=blur_sigma,
    )
    maximum = float(alpha.max())
    if maximum > 0:
        alpha /= maximum
    return np.clip(alpha, 0.0, 1.0)


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    kernel_size = max(1, radius * 2 + 1)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def _restore_core_contrast(
    candidate: np.ndarray,
    reference: np.ndarray,
    lesion: np.ndarray,
    background_ring: np.ndarray,
) -> np.ndarray:
    if not lesion.any() or not background_ring.any():
        return candidate
    candidate_values = candidate[lesion]
    reference_values = reference[lesion]
    candidate_bg = float(np.median(candidate[background_ring]))
    reference_bg = float(np.median(reference[background_ring]))
    candidate_contrast = float(np.mean(candidate_values) - candidate_bg)
    reference_contrast = float(np.mean(reference_values) - reference_bg)
    if candidate_contrast >= reference_contrast:
        return candidate
    lift = reference_contrast - candidate_contrast
    restored = candidate.copy()
    restored[lesion] = restored[lesion] + lift
    return restored


def _restore_core_high_frequency(
    candidate: np.ndarray,
    reference: np.ndarray,
    lesion: np.ndarray,
    background_ring: np.ndarray,
) -> np.ndarray:
    if not lesion.any():
        return candidate
    reference_float = reference.astype(np.float32)
    reference_low = cv2.GaussianBlur(reference_float, (0, 0), sigmaX=1.2, sigmaY=1.2)
    reference_residual = reference_float - reference_low
    reference_hf = float(np.mean(np.abs(reference_residual[lesion])))
    candidate_float = candidate.astype(np.float32)
    candidate_low = cv2.GaussianBlur(candidate_float, (0, 0), sigmaX=1.2, sigmaY=1.2)
    candidate_abs = np.abs(candidate_float - candidate_low)
    candidate_hf = float(np.mean(candidate_abs[lesion]))
    if candidate_hf >= reference_hf:
        return candidate
    if background_ring.any():
        ring_weight = float(np.clip(np.mean(candidate_abs[background_ring]) / (candidate_hf + 1e-6), 0.0, 1.0))
    else:
        ring_weight = 0.0
    best = candidate.copy()
    best_hf = candidate_hf
    residual = reference_residual[lesion] * (1.0 - 0.25 * ring_weight)
    for scale in (0.25, 0.50, 0.75, 1.00, 1.25, 1.50):
        restored = candidate.copy()
        restored[lesion] = restored[lesion] + residual * scale
        restored_float = restored.astype(np.float32)
        restored_low = cv2.GaussianBlur(restored_float, (0, 0), sigmaX=1.2, sigmaY=1.2)
        restored_hf = float(np.mean(np.abs(restored_float - restored_low)[lesion]))
        if restored_hf > best_hf:
            best = restored
            best_hf = restored_hf
        if restored_hf >= reference_hf:
            return restored
    return best


def _signal_preserving_rectification_v3(
    simple_region: np.ndarray,
    lesion: np.ndarray,
    support: np.ndarray,
    *,
    cleanup_weight: float,
    ring_width: int,
    restore_contrast: bool,
    restore_high_frequency: bool,
) -> np.ndarray:
    core = lesion
    outer = _dilate(lesion, radius=max(1, ring_width))
    ring = outer & support & ~core
    cleaned = cv2.GaussianBlur(simple_region, (0, 0), sigmaX=0.75, sigmaY=0.75)
    ring_weight = np.where(ring, cleanup_weight, 0.0).astype(np.float32)
    composed = simple_region * (1.0 - ring_weight) + cleaned * ring_weight

    if restore_contrast or restore_high_frequency:
        background_ring = ring & ~lesion
        if restore_contrast:
            composed = _restore_core_contrast(
                composed,
                simple_region,
                lesion,
                background_ring,
            )
        if restore_high_frequency:
            composed = _restore_core_high_frequency(
                composed,
                simple_region,
                lesion,
                background_ring,
            )
    return composed


def _mask_inpaint_baseline_region(
    region: np.ndarray,
    adjusted_local: np.ndarray,
    lesion: np.ndarray,
    support: np.ndarray,
) -> np.ndarray:
    """Classical mask-conditioned inpaint baseline for a synthetic positive."""
    inpaint_mask = support.astype(np.uint8) * 255
    region_u8 = np.round(region).clip(0, 255).astype(np.uint8)
    inpainted = cv2.inpaint(region_u8, inpaint_mask, 3.0, cv2.INPAINT_TELEA).astype(np.float32)

    local_bg = (
        float(np.median(adjusted_local[~lesion]))
        if (~lesion).any()
        else float(np.median(adjusted_local))
    )
    lesion_response = np.maximum(adjusted_local - local_bg, 0.0)
    core_alpha = _soft_alpha(lesion, dilate=1, blur_sigma=0.8).astype(np.float32)
    core_alpha = np.where(lesion, np.maximum(core_alpha, 0.85), core_alpha * 0.25)

    composed = inpainted + lesion_response * core_alpha
    return np.clip(composed, 0, 255)


def _valid_insert_locations(
    background: np.ndarray,
    patch_size: int,
    rng: np.random.Generator,
    *,
    tissue_threshold: int,
    min_tissue_fraction: float,
    attempts: int,
) -> tuple[int, int]:
    height, width = background.shape
    if height < patch_size or width < patch_size:
        raise ValueError("Background must be at least as large as the Local patch")
    tissue = background > tissue_threshold
    ys = np.arange(0, height - patch_size + 1)
    xs = np.arange(0, width - patch_size + 1)
    for _ in range(attempts):
        top = int(rng.choice(ys))
        left = int(rng.choice(xs))
        fraction = float(tissue[top : top + patch_size, left : left + patch_size].mean())
        if fraction >= min_tissue_fraction:
            return top, left
    # Deterministic fallback chooses the highest-tissue window on a coarse grid.
    best: tuple[float, int, int] | None = None
    stride = max(1, patch_size // 4)
    for top in range(0, height - patch_size + 1, stride):
        for left in range(0, width - patch_size + 1, stride):
            fraction = float(tissue[top : top + patch_size, left : left + patch_size].mean())
            if best is None or fraction > best[0]:
                best = (fraction, top, left)
    if best is None:
        return 0, 0
    return best[1], best[2]


def _bbox(mask: np.ndarray) -> list[int]:
    coords = np.argwhere(mask)
    if not len(coords):
        return [0, 0, 0, 0]
    top, left = coords.min(axis=0)
    bottom, right = coords.max(axis=0)
    return [int(left), int(top), int(right - left + 1), int(bottom - top + 1)]


def _match_local_intensity(local: np.ndarray, region: np.ndarray, lesion: np.ndarray) -> np.ndarray:
    local_float = local.astype(np.float32)
    region_float = region.astype(np.float32)
    background = ~lesion
    if background.any():
        local_bg = float(np.median(local_float[background]))
        region_bg = float(np.median(region_float[background]))
    else:
        local_bg = float(np.median(local_float))
        region_bg = float(np.median(region_float))
    local_std = float(np.std(local_float[background])) if background.any() else float(np.std(local_float))
    region_std = float(np.std(region_float[background])) if background.any() else float(np.std(region_float))
    scale = region_std / (local_std + 1e-6)
    scale = float(np.clip(scale, 0.75, 1.25))
    adjusted = (local_float - local_bg) * scale + region_bg
    return np.clip(adjusted, 0, 255)


def _compose(
    background: np.ndarray,
    local: np.ndarray,
    *,
    mode: str,
    rng: np.random.Generator,
    tissue_threshold: int,
    min_tissue_fraction: float,
    max_location_attempts: int,
    alpha_dilate: int,
    alpha_blur_sigma: float,
    v2d_cleanup_weight: float,
    v2d_ring_width: int,
) -> dict[str, Any]:
    lesion = _lesion_mask(local)
    alpha = _soft_alpha(lesion, dilate=alpha_dilate, blur_sigma=alpha_blur_sigma)
    support = alpha > 0.01
    patch_size = local.shape[0]
    top, left = _valid_insert_locations(
        background,
        patch_size,
        rng,
        tissue_threshold=tissue_threshold,
        min_tissue_fraction=min_tissue_fraction,
        attempts=max_location_attempts,
    )
    region = background[top : top + patch_size, left : left + patch_size].astype(np.float32)
    adjusted_local = _match_local_intensity(local, region, lesion)
    alpha3 = alpha.astype(np.float32)

    simple_region = region * (1.0 - alpha3) + adjusted_local * alpha3

    if mode in {"copy_paste", "simple_insert"}:
        composed_region = simple_region
    elif mode == "mask_inpaint_baseline":
        composed_region = _mask_inpaint_baseline_region(
            region,
            adjusted_local,
            lesion,
            support,
        )
    elif mode == "rectification_v1":
        local_low = cv2.GaussianBlur(adjusted_local, (0, 0), sigmaX=2.0, sigmaY=2.0)
        local_detail = adjusted_local - local_low
        local_bg = float(np.median(adjusted_local[~lesion])) if (~lesion).any() else float(np.median(adjusted_local))
        lesion_residual = np.maximum(adjusted_local - local_bg, 0.0)
        composed_region = region + alpha3 * (0.75 * lesion_residual + 0.35 * local_detail)
        composed_region = region * (1.0 - alpha3) + composed_region * alpha3
    elif mode == "rectification_v2_a":
        # Boundary-only rectification: keep the lesion core from simple insert
        # and smooth only the low-frequency transition ring.
        core = _dilate(lesion, radius=1)
        ring = support & ~core
        local_low = cv2.GaussianBlur(adjusted_local, (0, 0), sigmaX=1.4, sigmaY=1.4)
        smooth_boundary = region * (1.0 - alpha3) + local_low * alpha3
        ring_weight = np.where(ring, 0.55, 0.0).astype(np.float32)
        composed_region = simple_region * (1.0 - ring_weight) + smooth_boundary * ring_weight
    elif mode == "rectification_v2_d":
        # Simple insert + boundary cleanup: preserve lesion-core signal and
        # apply a light denoising pass only in the seam ring.
        core = _dilate(lesion, radius=1)
        if v2d_ring_width > 0:
            outer = _dilate(lesion, radius=v2d_ring_width)
            ring = outer & support & ~core
        else:
            ring = support & ~core
        cleaned = cv2.GaussianBlur(simple_region, (0, 0), sigmaX=0.75, sigmaY=0.75)
        ring_weight = np.where(ring, v2d_cleanup_weight, 0.0).astype(np.float32)
        composed_region = simple_region * (1.0 - ring_weight) + cleaned * ring_weight
    elif mode in {
        "v3_a_core_preserve",
        "v3_b_contrast_restore",
        "v3_c_hf_restore",
        "v3_d_contrast_hf_restore",
        "realbg_local_v3_a",
        "realbg_local_v3_d",
    }:
        restore_contrast = mode in {
            "v3_b_contrast_restore",
            "v3_d_contrast_hf_restore",
            "realbg_local_v3_d",
        }
        restore_high_frequency = mode in {
            "v3_c_hf_restore",
            "v3_d_contrast_hf_restore",
            "realbg_local_v3_d",
        }
        composed_region = _signal_preserving_rectification_v3(
            simple_region,
            lesion,
            support,
            cleanup_weight=v2d_cleanup_weight,
            ring_width=v2d_ring_width if v2d_ring_width > 0 else 5,
            restore_contrast=restore_contrast,
            restore_high_frequency=restore_high_frequency,
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    output = background.astype(np.float32).copy()
    output[top : top + patch_size, left : left + patch_size] = np.clip(
        composed_region,
        0,
        255,
    )
    hard_canvas = np.zeros(background.shape, dtype=np.uint8)
    support_canvas = np.zeros(background.shape, dtype=np.uint8)
    alpha_canvas = np.zeros(background.shape, dtype=np.uint8)
    hard_canvas[top : top + patch_size, left : left + patch_size] = lesion.astype(np.uint8) * 255
    support_canvas[top : top + patch_size, left : left + patch_size] = support.astype(np.uint8) * 255
    alpha_canvas[top : top + patch_size, left : left + patch_size] = np.round(alpha * 255).astype(np.uint8)
    return {
        "image": np.round(output).clip(0, 255).astype(np.uint8),
        "lesion_mask": hard_canvas,
        "support_mask": support_canvas,
        "alpha_mask": alpha_canvas,
        "bbox": _bbox(hard_canvas > 0),
        "top": top,
        "left": left,
        "patch_size": patch_size,
    }


def _write_grid(paths: list[Path], destination: Path, max_images: int = 256) -> None:
    selected = paths[:max_images]
    if not selected:
        return
    with Image.open(selected[0]) as first:
        width, height = first.size
    side = math.ceil(math.sqrt(len(selected)))
    grid = Image.new("L", (side * width, side * height))
    for index, path in enumerate(selected):
        with Image.open(path).convert("L") as image:
            grid.paste(image, ((index % side) * width, (index // side) * height))
    destination.parent.mkdir(parents=True, exist_ok=True)
    grid.save(destination)


def compose_dataset(
    *,
    mode: str,
    output_dir: Path,
    count: int,
    seed: int,
    background_records: list[dict[str, Any]],
    local_records: list[dict[str, Any]],
    overwrite: bool,
    tissue_threshold: int,
    min_tissue_fraction: float,
    max_location_attempts: int,
    alpha_dilate: int,
    alpha_blur_sigma: float,
    v2d_cleanup_weight: float,
    v2d_ring_width: int,
) -> dict[str, Any]:
    supported_modes = {
        "copy_paste",
        "simple_insert",
        "mask_inpaint_baseline",
        "rectification_v1",
        "rectification_v2_a",
        "rectification_v2_d",
        "v3_a_core_preserve",
        "v3_b_contrast_restore",
        "v3_c_hf_restore",
        "v3_d_contrast_hf_restore",
        "realbg_local_v3_a",
        "realbg_local_v3_d",
    }
    if mode not in supported_modes:
        raise ValueError(f"mode must be one of {sorted(supported_modes)}")
    if count <= 0:
        raise ValueError("count must be positive")
    output_dir = Path(output_dir)
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {output_dir}")
        shutil.rmtree(output_dir)
    images_dir = output_dir / "images"
    masks_dir = output_dir / "masks"
    support_dir = output_dir / "support_masks"
    alpha_dir = output_dir / "alpha_masks"
    for directory in (images_dir, masks_dir, support_dir, alpha_dir):
        directory.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    image_paths: list[Path] = []
    for index in range(count):
        background_record = background_records[index % len(background_records)]
        local_record = local_records[int(rng.integers(0, len(local_records)))]
        background_path = Path(background_record["path"])
        local_path = Path(local_record["path"])
        background = _read_gray(background_path)
        local = _read_gray(local_path)
        if local.shape[0] != local.shape[1]:
            raise ValueError(f"Local patch must be square: {local_path}")
        result = _compose(
            background,
            local,
            mode=mode,
            rng=rng,
            tissue_threshold=tissue_threshold,
            min_tissue_fraction=min_tissue_fraction,
            max_location_attempts=max_location_attempts,
            alpha_dilate=alpha_dilate,
            alpha_blur_sigma=alpha_blur_sigma,
            v2d_cleanup_weight=v2d_cleanup_weight,
            v2d_ring_width=v2d_ring_width,
        )
        filename = f"sample_{index:05d}.png"
        image_path = images_dir / filename
        mask_path = masks_dir / filename
        support_path = support_dir / filename
        alpha_path = alpha_dir / filename
        _save_gray(image_path, result["image"])
        _save_gray(mask_path, result["lesion_mask"])
        _save_gray(support_path, result["support_mask"])
        _save_gray(alpha_path, result["alpha_mask"])
        image_paths.append(image_path)
        records.append(
            {
                "sample_id": Path(filename).stem,
                "mode": mode,
                "seed": seed,
                "image_path": str(image_path.resolve()),
                "mask_path": str(mask_path.resolve()),
                "support_mask_path": str(support_path.resolve()),
                "alpha_mask_path": str(alpha_path.resolve()),
                "background_path": str(background_path.resolve()),
                "local_path": str(local_path.resolve()),
                "top": result["top"],
                "left": result["left"],
                "patch_size": result["patch_size"],
                "bbox_left": result["bbox"][0],
                "bbox_top": result["bbox"][1],
                "bbox_width": result["bbox"][2],
                "bbox_height": result["bbox"][3],
                "image_sha256": _sha256(image_path),
                "mask_sha256": _sha256(mask_path),
                **_composite_clinical_metadata(
                    background_metadata=background_record.get("metadata", {}),
                    local_metadata=local_record.get("metadata", {}),
                ),
            }
        )

    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    _write_grid(image_paths, output_dir / "grid.png")
    metadata = {
        "mode": mode,
        "count": count,
        "seed": seed,
        "background_count": len(background_records),
        "local_count": len(local_records),
        "tissue_threshold": tissue_threshold,
        "min_tissue_fraction": min_tissue_fraction,
        "alpha_dilate": alpha_dilate,
        "alpha_blur_sigma": alpha_blur_sigma,
        "v2d_cleanup_weight": v2d_cleanup_weight,
        "v2d_ring_width": v2d_ring_width,
        "manifest": str(manifest_path.resolve()),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=(
            "copy_paste",
            "simple_insert",
            "mask_inpaint_baseline",
            "rectification_v1",
            "rectification_v2_a",
            "rectification_v2_d",
            "v3_a_core_preserve",
            "v3_b_contrast_restore",
            "v3_c_hf_restore",
            "v3_d_contrast_hf_restore",
            "realbg_local_v3_a",
            "realbg_local_v3_d",
        ),
        required=True,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--background-dir", type=Path)
    parser.add_argument("--background-manifest", type=Path)
    parser.add_argument("--background-kind", default="global")
    parser.add_argument("--background-split", default="train")
    parser.add_argument("--local-dir", type=Path)
    parser.add_argument("--local-manifest", type=Path)
    parser.add_argument("--local-kind", default="local")
    parser.add_argument("--local-split", default="train")
    parser.add_argument("--tissue-threshold", type=int, default=5)
    parser.add_argument("--min-tissue-fraction", type=float, default=0.70)
    parser.add_argument("--max-location-attempts", type=int, default=500)
    parser.add_argument("--alpha-dilate", type=int, default=4)
    parser.add_argument("--alpha-blur-sigma", type=float, default=2.0)
    parser.add_argument("--v2d-cleanup-weight", type=float, default=0.30)
    parser.add_argument(
        "--v2d-ring-width",
        type=int,
        default=0,
        help="0 preserves the current v2-d support-ring behavior; positive values use an explicit lesion boundary ring.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    background_records = _source_records(
        directory=args.background_dir,
        manifest=args.background_manifest,
        kind=args.background_kind,
        split=args.background_split,
    )
    local_records = _source_records(
        directory=args.local_dir,
        manifest=args.local_manifest,
        kind=args.local_kind,
        split=args.local_split,
    )
    metadata = compose_dataset(
        mode=args.mode,
        output_dir=args.output_dir,
        count=args.count,
        seed=args.seed,
        background_records=background_records,
        local_records=local_records,
        overwrite=args.overwrite,
        tissue_threshold=args.tissue_threshold,
        min_tissue_fraction=args.min_tissue_fraction,
        max_location_attempts=args.max_location_attempts,
        alpha_dilate=args.alpha_dilate,
        alpha_blur_sigma=args.alpha_blur_sigma,
        v2d_cleanup_weight=args.v2d_cleanup_weight,
        v2d_ring_width=args.v2d_ring_width,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
