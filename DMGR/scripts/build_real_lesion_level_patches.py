#!/usr/bin/env python
"""Build real 256x256 lesion-level patches from the CBIS manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from dmgr_medical.stratification import clinical_metadata_from_row


def _read_gray(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def _save_gray(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8), mode="L").save(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def _first_existing_column(frame: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    for column in candidates:
        if column in frame.columns:
            return column
    raise ValueError(f"Manifest missing all source columns: {list(candidates)}")


def _valid_path_series(series: pd.Series) -> pd.Series:
    return series.notna() & (series.astype(str).str.len() > 0)


def _aligned_mask(path: str | Path, shape: tuple[int, int], threshold: int) -> np.ndarray:
    mask = _read_gray(path)
    if mask.shape != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask > threshold


def _crop_with_padding(array: np.ndarray, *, top: int, left: int, size: int) -> np.ndarray:
    bottom = top + size
    right = left + size
    output = np.zeros((size, size), dtype=array.dtype)
    src_top = max(0, top)
    src_left = max(0, left)
    src_bottom = min(array.shape[0], bottom)
    src_right = min(array.shape[1], right)
    dst_top = src_top - top
    dst_left = src_left - left
    if src_bottom > src_top and src_right > src_left:
        output[
            dst_top : dst_top + (src_bottom - src_top),
            dst_left : dst_left + (src_right - src_left),
        ] = array[src_top:src_bottom, src_left:src_right]
    return output


def _safe_top_left(
    center_y: float,
    center_x: float,
    *,
    height: int,
    width: int,
    size: int,
) -> tuple[int, int]:
    if height >= size:
        top = int(np.clip(round(center_y - size / 2), 0, height - size))
    else:
        top = int(round(center_y - size / 2))
    if width >= size:
        left = int(np.clip(round(center_x - size / 2), 0, width - size))
    else:
        left = int(round(center_x - size / 2))
    return top, left


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    coords = np.argwhere(mask)
    if not len(coords):
        return 0, 0, 0, 0
    top, left = coords.min(axis=0)
    bottom, right = coords.max(axis=0)
    return int(left), int(top), int(right - left + 1), int(bottom - top + 1)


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


def build_real_lesion_patches(
    *,
    manifest: Path,
    output_dir: Path,
    split: str,
    patch_size: int,
    mask_threshold: int,
    tissue_threshold: int,
    overwrite: bool,
) -> dict[str, object]:
    frame = pd.read_csv(manifest)
    image_column = _first_existing_column(
        frame,
        ("full_image_path", "source_image_path", "image_path"),
    )
    mask_column = _first_existing_column(
        frame,
        ("roi_mask_path", "source_mask_path", "mask_path"),
    )
    if "is_complete" in frame.columns:
        complete = _as_bool(frame["is_complete"])
    else:
        complete = _valid_path_series(frame[image_column]) & _valid_path_series(frame[mask_column])
    selected = frame[
        (frame["split"] == split)
        & complete
        & _valid_path_series(frame[image_column])
        & _valid_path_series(frame[mask_column])
    ].copy()
    if selected.empty:
        raise ValueError(f"No complete records found for split={split!r}")
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {output_dir}")
        shutil.rmtree(output_dir)
    images_dir = output_dir / "images"
    masks_dir = output_dir / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, object]] = []
    image_paths: list[Path] = []
    for index, row in selected.sort_values(["patient_id", "case_id", "abnormality_id"]).iterrows():
        source_image_path = Path(str(row[image_column]))
        source_mask_path = Path(str(row[mask_column]))
        image = _read_gray(source_image_path)
        lesion_mask = _aligned_mask(source_mask_path, image.shape, mask_threshold)
        coords = np.argwhere(lesion_mask)
        if not len(coords):
            continue
        min_y, min_x = coords.min(axis=0)
        max_y, max_x = coords.max(axis=0)
        center_y = float((min_y + max_y) / 2.0)
        center_x = float((min_x + max_x) / 2.0)
        top, left = _safe_top_left(
            center_y,
            center_x,
            height=image.shape[0],
            width=image.shape[1],
            size=patch_size,
        )
        image_patch = _crop_with_padding(image, top=top, left=left, size=patch_size)
        mask_patch = _crop_with_padding(lesion_mask.astype(np.uint8) * 255, top=top, left=left, size=patch_size)
        if not mask_patch.any():
            # Use the median foreground coordinate as a deterministic fallback
            # for very large or border-adjacent masks.
            center_y = float(np.median(coords[:, 0]))
            center_x = float(np.median(coords[:, 1]))
            top, left = _safe_top_left(
                center_y,
                center_x,
                height=image.shape[0],
                width=image.shape[1],
                size=patch_size,
            )
            image_patch = _crop_with_padding(image, top=top, left=left, size=patch_size)
            mask_patch = _crop_with_padding(lesion_mask.astype(np.uint8) * 255, top=top, left=left, size=patch_size)
        if not mask_patch.any():
            continue
        sample_id = f"real_{len(records):05d}_{row['case_id']}"
        filename = f"{sample_id}.png"
        image_path = images_dir / filename
        mask_path = masks_dir / filename
        _save_gray(image_path, image_patch)
        _save_gray(mask_path, mask_patch)
        image_paths.append(image_path)
        bbox_left, bbox_top, bbox_width, bbox_height = _bbox(mask_patch > 0)
        records.append(
            {
                "sample_id": sample_id,
                "split": split,
                "patient_id": row["patient_id"],
                "case_id": row["case_id"],
                "abnormality_id": row["abnormality_id"],
                **clinical_metadata_from_row(row),
                "image_path": str(image_path.resolve()),
                "mask_path": str(mask_path.resolve()),
                "top": top,
                "left": left,
                "patch_size": patch_size,
                "bbox_left": bbox_left,
                "bbox_top": bbox_top,
                "bbox_width": bbox_width,
                "bbox_height": bbox_height,
                "foreground_pixels": int((mask_patch > 0).sum()),
                "tissue_fraction": float((image_patch > tissue_threshold).mean()),
                "roi_bbox_width_full": int(max_x - min_x + 1),
                "roi_bbox_height_full": int(max_y - min_y + 1),
                "source_full_image_path": str(source_image_path.resolve()),
                "source_roi_mask_path": str(source_mask_path.resolve()),
                "image_sha256": _sha256(image_path),
                "mask_sha256": _sha256(mask_path),
            }
        )

    if not records:
        raise ValueError("No lesion patches were written")
    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    _write_grid(image_paths, output_dir / "grid.png")
    metadata = {
        "split": split,
        "patch_size": patch_size,
        "count": len(records),
        "patients": int(pd.DataFrame(records)["patient_id"].nunique()),
        "source_manifest_rows": int(len(selected)),
        "mask_threshold": mask_threshold,
        "tissue_threshold": tissue_threshold,
        "manifest": str(manifest_path.resolve()),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--mask-threshold", type=int, default=127)
    parser.add_argument("--tissue-threshold", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = build_real_lesion_patches(
        manifest=args.manifest,
        output_dir=args.output_dir,
        split=args.split,
        patch_size=args.patch_size,
        mask_threshold=args.mask_threshold,
        tissue_threshold=args.tissue_threshold,
        overwrite=args.overwrite,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
