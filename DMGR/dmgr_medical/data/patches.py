"""Materialize anatomy and calcification patches from a CBIS-DDSM manifest."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from dmgr_medical.stratification import CLINICAL_METADATA_COLUMNS


@dataclass(frozen=True)
class PatchConfig:
    global_size: int = 256
    local_size: int = 96
    global_per_image: int = 4
    local_per_lesion: int = 2
    lesion_margin: int = 16
    mask_threshold: int = 127
    tissue_threshold: int = 5
    min_tissue_fraction: float = 0.7
    max_sampling_attempts: int = 500
    local_min_bright_components: int = 0
    local_min_peak_contrast: float = 0.0
    local_max_component_area: int = 256
    local_max_center_offset: int | None = None
    seed: int = 42


def _safe_name(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def _clinical_metadata(row: pd.Series) -> dict[str, object]:
    """Carry CBIS clinical fields into derived patch manifests when available."""
    return {name: row.get(name, "") for name in CLINICAL_METADATA_COLUMNS}


def _global_clinical_metadata(row: pd.Series) -> dict[str, object]:
    """Keep only patient/image-level fields for lesion-free anatomy patches."""
    metadata = {name: "" for name in CLINICAL_METADATA_COLUMNS}
    for name in ("breast_density", "laterality", "view"):
        metadata[name] = row.get(name, "")
    return metadata


def _read_gray(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def _aligned_mask(
    path: str | Path,
    shape: tuple[int, int],
    threshold: int,
) -> np.ndarray:
    mask = _read_gray(path)
    if mask.shape != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask > threshold


def _salient_lesion_centers(
    image: np.ndarray,
    lesion_mask: np.ndarray,
    count: int,
    patch_size: int,
    rng: np.random.Generator,
    min_peak_contrast: float = 0.0,
    max_component_area: int = 256,
    strict_bright_components: bool = False,
) -> list[tuple[int, int]]:
    """Choose bright high-frequency centers inside a coarse CBIS ROI mask."""
    coords = np.argwhere(lesion_mask)
    if not len(coords) or count <= 0:
        return []
    if strict_bright_components:
        return _small_bright_component_centers(
            image=image,
            lesion_mask=lesion_mask,
            count=count,
            patch_size=patch_size,
            min_peak_contrast=min_peak_contrast,
            max_component_area=max_component_area,
        )

    min_y, min_x = coords.min(axis=0)
    max_y, max_x = coords.max(axis=0)
    region = image[min_y : max_y + 1, min_x : max_x + 1].astype(np.float32)
    region_mask = lesion_mask[min_y : max_y + 1, min_x : max_x + 1]
    blurred = cv2.GaussianBlur(region, (0, 0), sigmaX=1.2, sigmaY=1.2)
    saliency = np.maximum(region - blurred, 0.0)
    saliency[~region_mask] = 0.0

    candidate_count = min(int(region_mask.sum()), max(1000, count * 200))
    flat = saliency.ravel()
    if candidate_count and float(flat.max()) > 0:
        indices = np.argpartition(flat, -candidate_count)[-candidate_count:]
        indices = indices[np.argsort(flat[indices])[::-1]]
        candidates = np.column_stack(np.unravel_index(indices, saliency.shape))
    else:
        candidates = np.empty((0, 2), dtype=int)

    centers: list[tuple[int, int]] = []
    min_distance_sq = max(1, patch_size // 2) ** 2
    for local_y, local_x in candidates:
        if not region_mask[local_y, local_x]:
            continue
        center = (int(local_y + min_y), int(local_x + min_x))
        if all((center[0] - y) ** 2 + (center[1] - x) ** 2 >= min_distance_sq for y, x in centers):
            centers.append(center)
            if len(centers) == count:
                return centers

    # Uniform foreground fallback keeps behavior defined for low-contrast ROIs.
    shuffled = coords[rng.permutation(len(coords))]
    for y, x in shuffled:
        center = (int(y), int(x))
        if all((center[0] - cy) ** 2 + (center[1] - cx) ** 2 >= min_distance_sq for cy, cx in centers):
            centers.append(center)
            if len(centers) == count:
                break
    return centers


def _bright_components(
    image: np.ndarray,
    lesion_mask: np.ndarray,
    *,
    min_peak_contrast: float,
    max_component_area: int,
) -> list[dict[str, float | int]]:
    if image.shape != lesion_mask.shape:
        raise ValueError("image and lesion_mask must have the same shape")
    if max_component_area <= 0:
        raise ValueError("max_component_area must be positive")
    if not lesion_mask.any():
        return []

    image_float = image.astype(np.float32)
    blurred = cv2.GaussianBlur(image_float, (0, 0), sigmaX=1.2, sigmaY=1.2)
    saliency = np.maximum(image_float - blurred, 0.0)
    masked_saliency = saliency[lesion_mask]
    max_saliency = float(masked_saliency.max(initial=0.0))
    if max_saliency < min_peak_contrast:
        return []

    percentile = float(np.percentile(masked_saliency, 99.0))
    threshold = max(float(min_peak_contrast), percentile)
    component_mask = (saliency >= threshold) & lesion_mask
    if not component_mask.any():
        return []

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        component_mask.astype(np.uint8), connectivity=8
    )
    components: list[dict[str, float | int]] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < 1 or area > max_component_area:
            continue
        mask = labels == label
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        pad = 4
        y0 = max(0, top - pad)
        y1 = min(image.shape[0], top + height + pad)
        x0 = max(0, left - pad)
        x1 = min(image.shape[1], left + width + pad)
        local_image = image_float[y0:y1, x0:x1]
        local_mask = mask[y0:y1, x0:x1]
        background = local_image[~local_mask]
        background_median = (
            float(np.median(background))
            if background.size
            else float(np.median(image_float[lesion_mask]))
        )
        peak_value = float(image_float[mask].max())
        peak_contrast = peak_value - background_median
        if peak_contrast < min_peak_contrast:
            continue
        peak_locations = np.argwhere(mask & (image_float == peak_value))
        center_y, center_x = peak_locations.mean(axis=0)
        components.append(
            {
                "area": area,
                "center_y": float(center_y),
                "center_x": float(center_x),
                "peak_contrast": float(peak_contrast),
                "peak_value": float(peak_value),
            }
        )
    return components


def _small_bright_component_centers(
    image: np.ndarray,
    lesion_mask: np.ndarray,
    *,
    count: int,
    patch_size: int,
    min_peak_contrast: float,
    max_component_area: int,
) -> list[tuple[int, int]]:
    components = _bright_components(
        image,
        lesion_mask,
        min_peak_contrast=min_peak_contrast,
        max_component_area=max_component_area,
    )
    components = sorted(
        components,
        key=lambda row: (
            -float(row["peak_contrast"]),
            int(row["area"]),
            float(row["center_y"]),
            float(row["center_x"]),
        ),
    )
    centers: list[tuple[int, int]] = []
    min_distance_sq = max(1, patch_size // 2) ** 2
    for component in components:
        center = (int(round(float(component["center_y"]))), int(round(float(component["center_x"]))))
        if all((center[0] - y) ** 2 + (center[1] - x) ** 2 >= min_distance_sq for y, x in centers):
            centers.append(center)
            if len(centers) == count:
                break
    return centers


def _accepted_local_patch(
    image_patch: np.ndarray,
    mask_patch: np.ndarray,
    config: PatchConfig,
) -> bool:
    if config.local_min_bright_components <= 0:
        return True
    components = _bright_components(
        image_patch,
        mask_patch > 0,
        min_peak_contrast=config.local_min_peak_contrast,
        max_component_area=config.local_max_component_area,
    )
    if len(components) < config.local_min_bright_components:
        return False
    if config.local_max_center_offset is None:
        return True

    center_y = (image_patch.shape[0] - 1) / 2.0
    center_x = (image_patch.shape[1] - 1) / 2.0
    centered_components = 0
    for component in components:
        distance = float(
            np.hypot(
                float(component["center_y"]) - center_y,
                float(component["center_x"]) - center_x,
            )
        )
        if distance <= config.local_max_center_offset:
            centered_components += 1
    return centered_components >= config.local_min_bright_components


def _crop_with_padding(
    array: np.ndarray,
    center_y: int,
    center_x: int,
    size: int,
) -> tuple[np.ndarray, int, int]:
    top = int(center_y) - size // 2
    left = int(center_x) - size // 2
    bottom = top + size
    right = left + size
    output = np.zeros((size, size), dtype=array.dtype)
    src_top, src_left = max(0, top), max(0, left)
    src_bottom, src_right = min(array.shape[0], bottom), min(array.shape[1], right)
    dst_top, dst_left = src_top - top, src_left - left
    output[
        dst_top : dst_top + (src_bottom - src_top),
        dst_left : dst_left + (src_right - src_left),
    ] = array[src_top:src_bottom, src_left:src_right]
    return output, top, left


def _save_gray(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8), mode="L").save(path)


def _sample_global_locations(
    image: np.ndarray,
    lesion_mask: np.ndarray,
    config: PatchConfig,
    rng: np.random.Generator,
) -> list[tuple[int, int, float]]:
    size = config.global_size
    if min(image.shape) < size:
        return []
    tissue = image > config.tissue_threshold
    if not tissue.any():
        return []
    if config.lesion_margin > 0:
        kernel_size = config.lesion_margin * 2 + 1
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        excluded = cv2.dilate(lesion_mask.astype(np.uint8), kernel) > 0
    else:
        excluded = lesion_mask

    tissue_rows = np.flatnonzero(tissue.any(axis=1))
    tissue_cols = np.flatnonzero(tissue.any(axis=0))
    max_top = image.shape[0] - size
    max_left = image.shape[1] - size
    top_low = max(0, int(tissue_rows[0]) - size + 1)
    top_high = min(max_top, int(tissue_rows[-1]))
    left_low = max(0, int(tissue_cols[0]) - size + 1)
    left_high = min(max_left, int(tissue_cols[-1]))
    if top_low > top_high or left_low > left_high:
        return []

    accepted: list[tuple[int, int, float]] = []
    used: set[tuple[int, int]] = set()
    top_count = top_high - top_low + 1
    left_count = left_high - left_low + 1
    window_count = top_count * left_count
    for _ in range(config.max_sampling_attempts):
        if len(accepted) >= config.global_per_image:
            break
        window_index = int(rng.integers(0, window_count))
        top = int(top_low + window_index // left_count)
        left = int(left_low + window_index % left_count)
        if (top, left) in used:
            continue
        tissue_fraction = float(tissue[top : top + size, left : left + size].mean())
        has_lesion = bool(excluded[top : top + size, left : left + size].any())
        if tissue_fraction >= config.min_tissue_fraction and not has_lesion:
            accepted.append((top, left, tissue_fraction))
            used.add((top, left))
    return accepted


def generate_training_patches(
    manifest_path: Path,
    output_dir: Path,
    splits: Iterable[str] = ("train", "val"),
    config: PatchConfig = PatchConfig(),
) -> pd.DataFrame:
    """Generate raw grayscale global/local patches and return their manifest."""
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(manifest_path)
    manifest["is_complete"] = _as_bool(manifest["is_complete"])
    split_set = {str(split) for split in splits}
    selected = manifest[manifest["split"].isin(split_set)].copy()
    rng = np.random.default_rng(config.seed)
    records: list[dict[str, object]] = []

    # Anatomy patches are sampled once per mammogram. If any lesion annotation
    # for that mammogram is incomplete, skip it rather than risk a false normal.
    if config.global_per_image > 0:
        for full_path, group in selected.groupby("full_image_path", sort=True):
            if not full_path or not group["is_complete"].all():
                continue
            image = _read_gray(full_path)
            union_mask = np.zeros(image.shape, dtype=bool)
            for mask_path in group["roi_mask_path"].dropna().unique():
                if str(mask_path):
                    union_mask |= _aligned_mask(mask_path, image.shape, config.mask_threshold)
            first = group.iloc[0]
            base_name = _safe_name(f"{first['patient_id']}_{first['laterality']}_{first['view']}")
            for patch_index, (top, left, tissue_fraction) in enumerate(
                _sample_global_locations(image, union_mask, config, rng)
            ):
                patch = image[top : top + config.global_size, left : left + config.global_size]
                path = output_dir / "global" / str(first["split"]) / f"{base_name}_g{patch_index:03d}.png"
                _save_gray(patch, path)
                foreground = int(union_mask[top : top + config.global_size, left : left + config.global_size].sum())
                records.append(
                    {
                        "patch_id": path.stem,
                        "kind": "global",
                        "split": first["split"],
                        "patient_id": first["patient_id"],
                        "case_id": "",
                        "image_path": str(path.resolve()),
                        "mask_path": "",
                        "source_image_path": str(Path(full_path).resolve()),
                        "source_mask_path": "",
                        "top": top,
                        "left": left,
                        "height": config.global_size,
                        "width": config.global_size,
                        "foreground_pixels": foreground,
                        "tissue_fraction": tissue_fraction,
                        **_global_clinical_metadata(first),
                    }
                )

    # Lesion patches are centered on the mask bounding box first; additional
    # patches use deterministic random foreground pixels to capture large ROIs.
    complete = selected[selected["is_complete"]]
    for _, row in complete.sort_values("case_id").iterrows() if config.local_per_lesion > 0 else []:
        image = _read_gray(row["full_image_path"])
        lesion_mask = _aligned_mask(
            row["roi_mask_path"], image.shape, config.mask_threshold
        )
        coords = np.argwhere(lesion_mask)
        if not len(coords):
            continue
        centers = _salient_lesion_centers(
            image=image,
            lesion_mask=lesion_mask,
            count=config.local_per_lesion,
            patch_size=config.local_size,
            rng=rng,
            min_peak_contrast=config.local_min_peak_contrast,
            max_component_area=config.local_max_component_area,
            strict_bright_components=config.local_min_bright_components > 0,
        )
        base_name = _safe_name(row["case_id"])
        for patch_index, (center_y, center_x) in enumerate(centers):
            image_patch, top, left = _crop_with_padding(
                image, center_y, center_x, config.local_size
            )
            mask_patch, _, _ = _crop_with_padding(
                lesion_mask.astype(np.uint8) * 255,
                center_y,
                center_x,
                config.local_size,
            )
            if not mask_patch.any():
                continue
            if not _accepted_local_patch(image_patch, mask_patch, config):
                continue
            image_path = output_dir / "local" / str(row["split"]) / "images" / f"{base_name}_l{patch_index:03d}.png"
            mask_path = output_dir / "local" / str(row["split"]) / "masks" / f"{base_name}_l{patch_index:03d}.png"
            _save_gray(image_patch, image_path)
            _save_gray(mask_patch, mask_path)
            records.append(
                {
                    "patch_id": image_path.stem,
                    "kind": "local",
                    "split": row["split"],
                    "patient_id": row["patient_id"],
                    "case_id": row["case_id"],
                    "image_path": str(image_path.resolve()),
                    "mask_path": str(mask_path.resolve()),
                    "source_image_path": str(Path(row["full_image_path"]).resolve()),
                    "source_mask_path": str(Path(row["roi_mask_path"]).resolve()),
                    "top": top,
                    "left": left,
                    "height": config.local_size,
                    "width": config.local_size,
                    "foreground_pixels": int((mask_patch > 0).sum()),
                    "tissue_fraction": float((image_patch > config.tissue_threshold).mean()),
                    **_clinical_metadata(row),
                }
            )

    patch_manifest = pd.DataFrame.from_records(records)
    patch_manifest.to_csv(output_dir / "patch_manifest.csv", index=False)
    return patch_manifest
