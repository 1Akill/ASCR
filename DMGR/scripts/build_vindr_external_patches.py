#!/usr/bin/env python
"""Build and cryptographically freeze VinDr 256x256 external evaluation patches."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pydicom
import yaml
from PIL import Image


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_index(rows: list[dict[str, Any]]) -> str:
    """Hash an ordered file identity index without depending on CSV rendering."""
    digest = hashlib.sha256()
    for row in rows:
        digest.update(f"{row['relative_path']}\0{row['bytes']}\0{row['sha256']}\n".encode())
    return digest.hexdigest()


def _scalar(value: Any, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        value = value[0]
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_dicom_pixels(
    pixels: np.ndarray,
    *,
    photometric: str,
    padding_value: float | None,
    padding_limit: float | None,
    slope: float,
    intercept: float,
    lower_percentile: float,
    upper_percentile: float,
) -> tuple[np.ndarray, float]:
    """Convert stored DICOM pixels to uint8 while excluding padding from scaling."""
    raw = np.asarray(pixels)
    if raw.ndim != 2:
        raise ValueError(f"Expected 2D mammogram pixels, got shape={raw.shape}")
    valid = np.isfinite(raw)
    if padding_value is not None:
        low = padding_value if padding_limit is None else min(padding_value, padding_limit)
        high = padding_value if padding_limit is None else max(padding_value, padding_limit)
        valid &= ~((raw >= low) & (raw <= high))
    values = raw.astype(np.float32) * float(slope) + float(intercept)
    foreground = values[valid]
    if not len(foreground):
        raise ValueError("DICOM contains no finite non-padding pixels")
    low_value, high_value = np.percentile(foreground, [lower_percentile, upper_percentile])
    if high_value <= low_value:
        high_value = low_value + 1.0
    scaled = np.clip((values - low_value) / (high_value - low_value), 0.0, 1.0)
    image = np.rint(scaled * 255.0).astype(np.uint8)
    photometric = str(photometric).upper()
    if photometric == "MONOCHROME1":
        image = 255 - image
    elif photometric != "MONOCHROME2":
        raise ValueError(f"Unsupported PhotometricInterpretation={photometric!r}")
    image[~valid] = 0
    return image, float(valid.mean())


def load_dicom(path: Path, lower_percentile: float, upper_percentile: float) -> tuple[np.ndarray, dict[str, Any]]:
    dataset = pydicom.dcmread(path)
    padding = getattr(dataset, "PixelPaddingValue", None)
    padding_limit = getattr(dataset, "PixelPaddingRangeLimit", None)
    image, valid_fraction = normalize_dicom_pixels(
        dataset.pixel_array,
        photometric=str(getattr(dataset, "PhotometricInterpretation", "")),
        padding_value=None if padding is None else float(padding),
        padding_limit=None if padding_limit is None else float(padding_limit),
        slope=_scalar(getattr(dataset, "RescaleSlope", None), 1.0),
        intercept=_scalar(getattr(dataset, "RescaleIntercept", None), 0.0),
        lower_percentile=lower_percentile,
        upper_percentile=upper_percentile,
    )
    spacing = getattr(dataset, "PixelSpacing", getattr(dataset, "ImagerPixelSpacing", None))
    return image, {
        "rows": int(image.shape[0]),
        "columns": int(image.shape[1]),
        "photometric": str(getattr(dataset, "PhotometricInterpretation", "")),
        "bits_stored": int(getattr(dataset, "BitsStored", 0)),
        "pixel_spacing": "" if spacing is None else "\\".join(str(float(v)) for v in spacing),
        "valid_pixel_fraction": valid_fraction,
    }


def safe_top_left(center_y: float, center_x: float, height: int, width: int, size: int) -> tuple[int, int]:
    if height < size or width < size:
        raise ValueError(f"Source image {height}x{width} is smaller than patch size {size}")
    top = int(np.clip(round(center_y - size / 2), 0, height - size))
    left = int(np.clip(round(center_x - size / 2), 0, width - size))
    return top, left


def clipped_bbox_mask(
    shape: tuple[int, int], xmin: float, ymin: float, xmax: float, ymax: float
) -> tuple[np.ndarray, tuple[int, int, int, int], bool]:
    height, width = shape
    raw = (int(np.floor(xmin)), int(np.floor(ymin)), int(np.ceil(xmax)), int(np.ceil(ymax)))
    left = int(np.clip(raw[0], 0, width))
    top = int(np.clip(raw[1], 0, height))
    right = int(np.clip(raw[2], 0, width))
    bottom = int(np.clip(raw[3], 0, height))
    if right <= left or bottom <= top:
        raise ValueError(f"Bounding box is empty after clipping: {(xmin, ymin, xmax, ymax)}")
    mask = np.zeros(shape, dtype=np.uint8)
    mask[top:bottom, left:right] = 255
    return mask, (left, top, right, bottom), raw != (left, top, right, bottom)


def best_tissue_patch(image: np.ndarray, size: int, stride: int, threshold: int) -> tuple[np.ndarray, int, int, float]:
    if image.shape[0] < size or image.shape[1] < size:
        raise ValueError("Normal source image is smaller than patch size")
    tops = list(range(0, image.shape[0] - size + 1, stride))
    lefts = list(range(0, image.shape[1] - size + 1, stride))
    if tops[-1] != image.shape[0] - size:
        tops.append(image.shape[0] - size)
    if lefts[-1] != image.shape[1] - size:
        lefts.append(image.shape[1] - size)
    tissue = (image > threshold).astype(np.int64)
    integral = np.pad(tissue, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    best: tuple[int, int, int] | None = None
    for top in tops:
        bottom = top + size
        for left in lefts:
            right = left + size
            count = int(integral[bottom, right] - integral[top, right] - integral[bottom, left] + integral[top, left])
            candidate = (count, -top, -left)
            if best is None or candidate > best:
                best = candidate
    assert best is not None
    count, neg_top, neg_left = best
    top, left = -neg_top, -neg_left
    return image[top : top + size, left : left + size].copy(), top, left, count / float(size * size)


def _save_gray(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8)).save(path)


def _config_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _assert_count(name: str, actual: int, expected: int) -> None:
    if actual != expected:
        raise ValueError(f"Locked {name} count changed: expected {expected}, found {actual}")


def build(protocol_path: Path, *, output_override: Path | None = None) -> dict[str, Any]:
    protocol = yaml.safe_load(protocol_path.read_text())
    if protocol.get("model_outputs_seen") is not False or protocol.get("created_before_model_evaluation") is not True:
        raise ValueError("Protocol does not certify a pre-evaluation external freeze")
    source_root = Path(protocol["sources"]["root"])
    output_dir = output_override or Path(protocol["output"]["root"])
    if output_dir.exists():
        raise FileExistsError(f"Frozen output already exists: {output_dir}")
    staging = output_dir.with_name(output_dir.name + ".building")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    source_names = ["cohort", "finding_annotations", "breast_annotations", "metadata"]
    source_paths = {name: _config_path(source_root, protocol["sources"][name]) for name in source_names}
    cohort = pd.read_csv(source_paths["cohort"], dtype=str).fillna("")
    findings = pd.read_csv(source_paths["finding_annotations"])
    breasts = pd.read_csv(source_paths["breast_annotations"], dtype=str).fillna("")
    locked = protocol["cohort"]
    positive_role, normal_role = locked["positive_role"], locked["normal_role"]
    positives = cohort[cohort.cohort_role.eq(positive_role)].copy()
    normals = cohort[cohort.cohort_role.eq(normal_role)].copy()
    calc = findings[
        findings.image_id.astype(str).isin(set(positives.image_id))
        & findings.finding_categories.astype(str).str.contains("calcification", case=False, na=False)
    ].copy()
    calc = calc.sort_values(["study_id", "image_id", "ymin", "xmin"]).reset_index(drop=True)
    _assert_count("total image", len(cohort), int(locked["required_total_images"]))
    _assert_count("positive image", len(positives), int(locked["required_positive_images"]))
    _assert_count("positive study", positives.study_id.nunique(), int(locked["required_positive_studies"]))
    _assert_count("normal image", len(normals), int(locked["required_normal_images"]))
    _assert_count("normal study", normals.study_id.nunique(), int(locked["required_normal_studies"]))
    _assert_count("calcification annotation", len(calc), int(locked["required_calcification_annotations"]))
    if set(positives.study_id) & set(normals.study_id):
        raise ValueError("Positive and normal study sets overlap")
    if cohort.image_id.duplicated().any():
        raise ValueError("Locked cohort contains duplicate image IDs")

    breast_by_image = breasts.drop_duplicates("image_id").set_index("image_id").to_dict("index")
    prep = protocol["preprocessing"]
    size = int(prep["patch_size"])
    lower, upper = float(prep["lower_percentile"]), float(prep["upper_percentile"])
    normal_rule = protocol["normal_patches"]
    dicom_pattern = protocol["sources"]["dicom_pattern"]
    # Positive annotations are sorted by image, so a one-image cache avoids
    # duplicate decoding without retaining hundreds of full mammograms.
    image_cache: dict[str, tuple[np.ndarray, dict[str, Any], Path]] = {}
    indexed_dicoms: set[str] = set()
    dicom_index: list[dict[str, Any]] = []

    def get_image(study_id: str, image_id: str) -> tuple[np.ndarray, dict[str, Any], Path]:
        if image_id not in image_cache:
            image_cache.clear()
            path = source_root / dicom_pattern.format(study_id=study_id, image_id=image_id)
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(path)
            image, meta = load_dicom(path, lower, upper)
            image_cache[image_id] = (image, meta, path)
            relative = str(path.relative_to(source_root))
            if relative not in indexed_dicoms:
                dicom_index.append({"relative_path": relative, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
                indexed_dicoms.add(relative)
        return image_cache[image_id]

    positive_rows: list[dict[str, Any]] = []
    clipped_boxes = 0
    for ann_index, row in calc.iterrows():
        study_id, image_id = str(row.study_id), str(row.image_id)
        image, meta, dicom_path = get_image(study_id, image_id)
        if (int(row.height), int(row.width)) != image.shape:
            raise ValueError(f"Annotation/DICOM shape mismatch for {image_id}: CSV={(row.height, row.width)}, DICOM={image.shape}")
        full_mask, clipped, was_clipped = clipped_bbox_mask(
            image.shape, float(row.xmin), float(row.ymin), float(row.xmax), float(row.ymax)
        )
        clipped_boxes += int(was_clipped)
        bbox_left, bbox_top, bbox_right, bbox_bottom = clipped
        center_x = (bbox_left + bbox_right) / 2.0
        center_y = (bbox_top + bbox_bottom) / 2.0
        top, left = safe_top_left(center_y, center_x, *image.shape, size)
        image_patch = image[top : top + size, left : left + size].copy()
        mask_patch = full_mask[top : top + size, left : left + size].copy()
        sample_id = f"vindr_{study_id}_{image_id}_calc_{ann_index:03d}"
        image_path = staging / "positive/images" / f"{sample_id}.png"
        mask_path = staging / "positive/masks" / f"{sample_id}.png"
        _save_gray(image_path, image_patch)
        _save_gray(mask_path, mask_patch)
        visible = int((mask_patch > 0).sum())
        official_area = (bbox_right - bbox_left) * (bbox_bottom - bbox_top)
        positive_rows.append({
            "sample_id": sample_id, "split": protocol["output"]["normal_split"],
            "patient_id": study_id, "case_id": image_id, "study_id": study_id, "image_id": image_id,
            "annotation_index": ann_index, "image_path": str((output_dir / image_path.relative_to(staging)).resolve()),
            "mask_path": str((output_dir / mask_path.relative_to(staging)).resolve()),
            "mask_type": "official_bounding_box_weak_label", "finding_categories": row.finding_categories,
            "assessment": row.finding_birads, "breast_birads": row.breast_birads,
            "breast_density": row.breast_density, "laterality": row.laterality, "view": row.view_position,
            "top": top, "left": left, "patch_size": size,
            "official_xmin": float(row.xmin), "official_ymin": float(row.ymin),
            "official_xmax": float(row.xmax), "official_ymax": float(row.ymax),
            "clipped_bbox_left": bbox_left, "clipped_bbox_top": bbox_top,
            "clipped_bbox_right": bbox_right, "clipped_bbox_bottom": bbox_bottom,
            "official_bbox_clipped_to_image": was_clipped, "visible_bbox_pixels": visible,
            "visible_bbox_fraction": visible / float(official_area), "foreground_pixels": visible,
            "source_dicom_path": str(dicom_path.resolve()), **meta,
            "image_sha256": sha256_file(image_path), "mask_sha256": sha256_file(mask_path),
        })

    normal_rows: list[dict[str, Any]] = []
    for _, row in normals.sort_values(["study_id", "image_id"]).iterrows():
        study_id, image_id = str(row.study_id), str(row.image_id)
        image, meta, dicom_path = get_image(study_id, image_id)
        breast = breast_by_image.get(image_id, {})
        if breast and (int(breast["height"]), int(breast["width"])) != image.shape:
            raise ValueError(f"Breast annotation/DICOM shape mismatch for {image_id}")
        patch, top, left, tissue_fraction = best_tissue_patch(
            image, size, int(normal_rule["grid_stride"]), int(normal_rule["tissue_threshold_uint8"])
        )
        sample_id = f"vindr_{study_id}_{image_id}_normal"
        image_path = staging / "normal/images" / f"{sample_id}.png"
        mask_path = staging / "normal/masks" / f"{sample_id}.png"
        _save_gray(image_path, patch)
        _save_gray(mask_path, np.zeros((size, size), dtype=np.uint8))
        normal_rows.append({
            "patch_id": sample_id, "sample_id": sample_id, "kind": "global",
            "split": protocol["output"]["normal_split"], "patient_id": study_id,
            "case_id": image_id, "study_id": study_id, "image_id": image_id,
            "image_path": str((output_dir / image_path.relative_to(staging)).resolve()),
            "mask_path": str((output_dir / mask_path.relative_to(staging)).resolve()),
            "mask_type": "empty_normal", "top": top, "left": left, "height": size, "width": size,
            "foreground_pixels": 0, "tissue_fraction": tissue_fraction,
            "assessment": breast.get("breast_birads", "BI-RADS 1"),
            "breast_density": breast.get("breast_density", row.study_density),
            "laterality": breast.get("laterality", ""), "view": breast.get("view_position", ""),
            "source_dicom_path": str(dicom_path.resolve()), **meta,
            "image_sha256": sha256_file(image_path), "mask_sha256": sha256_file(mask_path),
        })

    positive_manifest = staging / protocol["output"]["positive_manifest"]
    normal_manifest = staging / protocol["output"]["normal_manifest"]
    pd.DataFrame(positive_rows).to_csv(positive_manifest, index=False)
    pd.DataFrame(normal_rows).to_csv(normal_manifest, index=False)
    dicom_index.sort(key=lambda row: row["relative_path"])
    pd.DataFrame(dicom_index).to_csv(staging / "source_dicom_provenance.csv", index=False)
    source_records = [
        {"name": name, "path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for name, path in source_paths.items()
    ]
    pd.DataFrame(source_records).to_csv(staging / "source_table_provenance.csv", index=False)
    audit = {
        "schema": "dmgr.vindr_external_patch256.audit.v1", "status": "passed",
        "source_images": len(cohort), "source_studies": int(cohort.study_id.nunique()),
        "positive_source_images": len(positives), "positive_studies": int(positives.study_id.nunique()),
        "positive_patches": len(positive_rows), "normal_source_images": len(normals),
        "normal_studies": int(normals.study_id.nunique()), "normal_patches": len(normal_rows),
        "clipped_official_boxes": clipped_boxes, "dicom_decode_errors": 0,
        "positive_normal_study_overlap": 0, "patch_size": size,
        "normal_split": protocol["output"]["normal_split"],
        "fp_unit": "FP per 256x256 evaluation patch",
    }
    (staging / "audit_report.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    shutil.copy2(protocol_path, staging / "protocol.yml")
    lock = {
        "schema": "dmgr.vindr_external_patch256.freeze.v1", "freeze_status": "locked",
        "created_before_model_evaluation": True, "model_outputs_seen": False,
        "vindr_parameter_selection_forbidden": True, "protocol_sha256": sha256_file(protocol_path),
        "generator_path": str(Path(__file__).resolve()), "generator_sha256": sha256_file(Path(__file__)),
        "source_table_files": source_records, "source_dicom_count": len(dicom_index),
        "source_dicom_index_sha256": sha256_index(dicom_index),
        "positive_manifest_sha256": sha256_file(positive_manifest),
        "normal_manifest_sha256": sha256_file(normal_manifest),
        "positive_patch_image_index_sha256": sha256_index(sorted([
            {"relative_path": str(p.relative_to(staging)), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in (staging / "positive/images").glob("*.png")], key=lambda x: x["relative_path"])),
        "positive_patch_mask_index_sha256": sha256_index(sorted([
            {"relative_path": str(p.relative_to(staging)), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in (staging / "positive/masks").glob("*.png")], key=lambda x: x["relative_path"])),
        "normal_patch_image_index_sha256": sha256_index(sorted([
            {"relative_path": str(p.relative_to(staging)), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in (staging / "normal/images").glob("*.png")], key=lambda x: x["relative_path"])),
        "audit": audit,
    }
    (staging / "freeze_lock.json").write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    staging.rename(output_dir)
    return audit | {"output_dir": str(output_dir), "freeze_lock": str(output_dir / "freeze_lock.json")}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Test/smoke override; production uses the protocol output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(json.dumps(build(args.protocol, output_override=args.output_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
