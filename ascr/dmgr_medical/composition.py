"""Image composition utilities used by ASCR generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from dmgr_medical.stratification import clinical_metadata_from_row


_MANIFEST_COLUMNS = {"kind", "split", "image_path"}


def read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.uint8)
    if array.ndim != 2:
        raise ValueError(f"Expected grayscale image: {path}")
    return array


def save_gray(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8)).save(path)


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


def source_records(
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


def generated_source_records(
    *,
    directory: Path | None,
    manifest: Path | None,
    kind: str,
    split: str,
) -> list[dict[str, Any]]:
    if directory is None:
        return source_records(
            directory=None,
            manifest=manifest,
            kind=kind,
            split=split,
        )
    records = source_records(
        directory=directory,
        manifest=None,
        kind=kind,
        split=split,
    )
    if manifest is None:
        return records
    metadata_records = source_records(
        directory=None,
        manifest=manifest,
        kind=kind,
        split=split,
    )
    for index, record in enumerate(records):
        record["metadata"] = metadata_records[index % len(metadata_records)]["metadata"]
    return records


def _composite_clinical_metadata(
    *,
    background_metadata: dict[str, str],
    local_metadata: dict[str, str],
) -> dict[str, str]:
    metadata = {name: local_metadata.get(name, "") for name in CLINICAL_METADATA_COLUMNS}
    for name in ("breast_density", "laterality", "view"):
        metadata[name] = background_metadata.get(name, "") or local_metadata.get(name, "")
    return metadata


def lesion_mask(local: np.ndarray) -> np.ndarray:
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


def soft_alpha(mask: np.ndarray, *, dilate: int, blur_sigma: float) -> np.ndarray:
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


def valid_insert_locations(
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


def bbox(mask: np.ndarray) -> list[int]:
    coords = np.argwhere(mask)
    if not len(coords):
        return [0, 0, 0, 0]
    top, left = coords.min(axis=0)
    bottom, right = coords.max(axis=0)
    return [int(left), int(top), int(right - left + 1), int(bottom - top + 1)]


def match_local_intensity(local: np.ndarray, region: np.ndarray, lesion: np.ndarray) -> np.ndarray:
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
