"""Build a patient-safe CBIS-DDSM calcification manifest.

The Kaggle JPEG conversion renames DICOM instances. The annotation CSV paths
still retain the original Study/Series UIDs, so SeriesInstanceUID is the stable
join key. Some test masks have no SeriesDescription; those are recovered as the
largest image in the ROI series while the described/smallest image is the crop.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


UID_PATTERN = re.compile(r"1\.3\.6\.1\.4\.1\.9590\.100\.1\.2\.\d+")


def extract_series_uid(raw_path: Any) -> str | None:
    """Return the final CBIS-DDSM UID embedded in an annotation path."""
    if raw_path is None or pd.isna(raw_path):
        return None
    matches = UID_PATTERN.findall(str(raw_path).strip())
    return matches[-1] if matches else None


def _local_image_path(data_root: Path, raw_path: Any) -> Path | None:
    if raw_path is None or pd.isna(raw_path):
        return None
    normalized = str(raw_path).replace("\\", "/")
    marker = "CBIS-DDSM/jpeg/"
    relative = normalized.split(marker, 1)[1] if marker in normalized else normalized
    candidate = Path(relative)
    if candidate.is_absolute():
        return candidate
    return data_root / "jpeg" / candidate


def _area(row: pd.Series) -> int:
    try:
        return int(float(row["Rows"])) * int(float(row["Columns"]))
    except (KeyError, TypeError, ValueError):
        return -1


def _dimensions(row: pd.Series | None) -> tuple[int | None, int | None]:
    if row is None:
        return None, None
    try:
        return int(float(row["Rows"])), int(float(row["Columns"]))
    except (KeyError, TypeError, ValueError):
        return None, None


def _description(row: pd.Series) -> str:
    value = row.get("SeriesDescription")
    return "" if value is None or pd.isna(value) else str(value).strip().lower()


def _series_rows(dicom_info: pd.DataFrame, raw_paths: Iterable[Any]) -> pd.DataFrame:
    uids = {uid for raw in raw_paths if (uid := extract_series_uid(raw)) is not None}
    if not uids:
        return dicom_info.iloc[0:0].copy()
    rows = dicom_info[dicom_info["SeriesInstanceUID"].isin(uids)].copy()
    if "image_path" in rows:
        rows = rows.drop_duplicates(subset="image_path")
    return rows


def _select_roi_images(candidates: pd.DataFrame) -> tuple[pd.Series | None, pd.Series | None, list[str]]:
    notes: list[str] = []
    if candidates.empty:
        return None, None, ["roi_series_missing"]

    described_crop = candidates[candidates.apply(lambda row: _description(row) == "cropped images", axis=1)]
    described_mask = candidates[candidates.apply(lambda row: _description(row) == "roi mask images", axis=1)]

    crop: pd.Series | None = None
    mask: pd.Series | None = None
    if len(described_crop) == 1:
        crop = described_crop.iloc[0]
        notes.append("crop_by_description")
    if len(described_mask) == 1:
        mask = described_mask.iloc[0]
        notes.append("mask_by_description")

    remaining = candidates
    if crop is not None:
        remaining = remaining[remaining.index != crop.name]
    if mask is not None:
        remaining = remaining[remaining.index != mask.name]

    if crop is None and not remaining.empty:
        crop = remaining.loc[remaining.apply(_area, axis=1).idxmin()]
        remaining = remaining[remaining.index != crop.name]
        notes.append("crop_by_area")
    if mask is None and not remaining.empty:
        mask = remaining.loc[remaining.apply(_area, axis=1).idxmax()]
        notes.append("mask_by_area")

    return crop, mask, notes


def resolve_annotation(
    annotation: pd.Series,
    source_split: str,
    dicom_info: pd.DataFrame,
    data_root: Path,
) -> dict[str, Any]:
    """Resolve one calcification annotation to full, crop, and mask JPEGs."""
    data_root = Path(data_root)
    full_candidates = _series_rows(dicom_info, [annotation.get("image file path")])
    roi_candidates = _series_rows(
        dicom_info,
        [annotation.get("cropped image file path"), annotation.get("ROI mask file path")],
    )

    full: pd.Series | None = None
    notes: list[str] = []
    if not full_candidates.empty:
        full = full_candidates.loc[full_candidates.apply(_area, axis=1).idxmax()]
        notes.append("full_by_series_uid")
    else:
        notes.append("full_series_missing")

    crop, mask, roi_notes = _select_roi_images(roi_candidates)
    notes.extend(roi_notes)

    full_path = _local_image_path(data_root, None if full is None else full.get("image_path"))
    crop_path = _local_image_path(data_root, None if crop is None else crop.get("image_path"))
    mask_path = _local_image_path(data_root, None if mask is None else mask.get("image_path"))
    full_h, full_w = _dimensions(full)
    crop_h, crop_w = _dimensions(crop)
    mask_h, mask_w = _dimensions(mask)
    mask_requires_resize = bool(
        full_h is not None
        and mask_h is not None
        and (full_h != mask_h or full_w != mask_w)
    )
    if mask_requires_resize:
        notes.append("mask_requires_resize")

    paths = (full_path, crop_path, mask_path)
    is_complete = bool(all(path is not None and path.is_file() for path in paths))
    if not is_complete:
        notes.append("incomplete")

    patient_id = str(annotation.get("patient_id", "")).strip()
    laterality = str(annotation.get("left or right breast", "")).strip()
    view = str(annotation.get("image view", "")).strip()
    abnormality_id = str(annotation.get("abnormality id", "")).strip()
    case_id = f"{source_split}_{patient_id}_{laterality}_{view}_{abnormality_id}"

    return {
        "case_id": case_id,
        "source_split": source_split.lower(),
        "split": "test" if source_split.lower() == "test" else "train",
        "patient_id": patient_id,
        "breast_density": annotation.get("breast density"),
        "laterality": laterality,
        "view": view,
        "abnormality_id": abnormality_id,
        "abnormality_type": annotation.get("abnormality type"),
        "calc_type": annotation.get("calc type"),
        "calc_distribution": annotation.get("calc distribution"),
        "assessment": annotation.get("assessment"),
        "pathology": annotation.get("pathology"),
        "subtlety": annotation.get("subtlety"),
        "full_image_path": "" if full_path is None else str(full_path.resolve()),
        "cropped_image_path": "" if crop_path is None else str(crop_path.resolve()),
        "roi_mask_path": "" if mask_path is None else str(mask_path.resolve()),
        "full_height": full_h,
        "full_width": full_w,
        "crop_height": crop_h,
        "crop_width": crop_w,
        "mask_height": mask_h,
        "mask_width": mask_w,
        "mask_requires_resize": mask_requires_resize,
        "is_complete": is_complete,
        "mapping_notes": ";".join(notes),
    }


def assign_patient_splits(
    manifest: pd.DataFrame,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a deterministic validation split without patient leakage."""
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must satisfy 0 <= value < 1")
    result = manifest.copy()
    result["split"] = np.where(result["source_split"].str.lower() == "test", "test", "train")
    train_patients = np.array(
        sorted(result.loc[result["source_split"].str.lower() == "train", "patient_id"].unique())
    )
    if val_fraction > 0 and len(train_patients):
        rng = np.random.default_rng(seed)
        rng.shuffle(train_patients)
        val_count = max(1, math.ceil(len(train_patients) * val_fraction))
        val_patients = set(train_patients[:val_count].tolist())
        is_val = (result["source_split"].str.lower() == "train") & result["patient_id"].isin(val_patients)
        result.loc[is_val, "split"] = "val"
    return result


def build_manifest(
    data_root: Path,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> pd.DataFrame:
    """Build the complete calcification manifest from a Kaggle CBIS-DDSM export."""
    data_root = Path(data_root).resolve()
    csv_root = data_root / "csv"
    dicom_info = pd.read_csv(csv_root / "dicom_info.csv", dtype=str)
    records: list[dict[str, Any]] = []
    sources = {
        "train": csv_root / "calc_case_description_train_set.csv",
        "test": csv_root / "calc_case_description_test_set.csv",
    }
    for source_split, csv_path in sources.items():
        annotations = pd.read_csv(csv_path, dtype=str)
        records.extend(
            resolve_annotation(row, source_split, dicom_info, data_root)
            for _, row in annotations.iterrows()
        )
    manifest = pd.DataFrame.from_records(records)
    return assign_patient_splits(manifest, val_fraction=val_fraction, seed=seed)
