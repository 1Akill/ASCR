"""Build a normalized, read-only catalog over project dataset manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


CATALOG_COLUMNS = [
    "dataset", "dataset_version", "sample_id", "split", "sample_role",
    "patient_id", "study_id", "image_id", "lesion_id", "image_path",
    "mask_path", "source_image_path", "label_type", "patch_height",
    "patch_width", "top", "left", "image_sha256", "mask_sha256",
    "manifest_path",
]


def _value(row: pd.Series, name: str, default: Any = "") -> Any:
    value = row.get(name, default)
    return default if pd.isna(value) else value


def _record(
    *,
    dataset: str,
    version: str,
    manifest: Path,
    row: pd.Series,
    sample_role: str,
) -> dict[str, Any]:
    if dataset == "cbis-ddsm":
        return {
            "dataset": dataset, "dataset_version": version,
            "sample_id": _value(row, "case_id"), "split": _value(row, "split"),
            "sample_role": "lesion_source", "patient_id": _value(row, "patient_id"),
            "study_id": "", "image_id": _value(row, "case_id"),
            "lesion_id": _value(row, "abnormality_id"),
            "image_path": _value(row, "full_image_path"),
            "mask_path": _value(row, "roi_mask_path"),
            "source_image_path": _value(row, "full_image_path"),
            "label_type": "pixel_mask", "patch_height": _value(row, "full_height"),
            "patch_width": _value(row, "full_width"), "top": "", "left": "",
            "image_sha256": "", "mask_sha256": "", "manifest_path": str(manifest),
        }

    if dataset == "inbreast":
        positive = sample_role == "positive"
        return {
            "dataset": dataset, "dataset_version": version,
            "sample_id": _value(row, "sample_id"), "split": "inbreast_external",
            "sample_role": sample_role, "patient_id": _value(row, "patient_id"),
            "study_id": _value(row, "case_id"), "image_id": _value(row, "case_id"),
            "lesion_id": _value(row, "cluster_index") if positive else "",
            "image_path": _value(row, "image_path"),
            "mask_path": _value(row, "mask_path"),
            "source_image_path": _value(row, "source_dicom_path"),
            "label_type": "pixel_mask" if positive else "empty_mask",
            "patch_height": 256, "patch_width": 256,
            "top": _value(row, "top"), "left": _value(row, "left"),
            "image_sha256": _value(row, "image_sha256"),
            "mask_sha256": _value(row, "mask_sha256"),
            "manifest_path": str(manifest),
        }

    if dataset == "vindr-mammo":
        positive = sample_role == "positive"
        patch_height = _value(row, "patch_size") if positive else _value(row, "height")
        patch_width = _value(row, "patch_size") if positive else _value(row, "width")
        return {
            "dataset": dataset, "dataset_version": version,
            "sample_id": _value(row, "sample_id"), "split": _value(row, "split"),
            "sample_role": sample_role, "patient_id": _value(row, "patient_id"),
            "study_id": _value(row, "study_id"), "image_id": _value(row, "image_id"),
            "lesion_id": _value(row, "annotation_index") if positive else "",
            "image_path": _value(row, "image_path"),
            "mask_path": _value(row, "mask_path"),
            "source_image_path": _value(row, "source_dicom_path"),
            "label_type": _value(row, "mask_type"), "patch_height": patch_height,
            "patch_width": patch_width, "top": _value(row, "top"),
            "left": _value(row, "left"),
            "image_sha256": _value(row, "image_sha256"),
            "mask_sha256": _value(row, "mask_sha256"),
            "manifest_path": str(manifest),
        }

    raise ValueError(f"Unsupported dataset in registry: {dataset}")


def build_dataset_catalog(registry_path: Path) -> pd.DataFrame:
    """Normalize registered manifests without modifying their source files."""
    registry = pd.read_csv(registry_path.resolve()).fillna("")
    records: list[dict[str, Any]] = []
    for _, dataset_row in registry.iterrows():
        dataset = str(dataset_row["dataset"])
        version = str(dataset_row["version"])
        for field, role in (
            ("canonical_manifest", "lesion_source"),
            ("positive_manifest", "positive"),
            ("normal_manifest", "normal"),
        ):
            value = str(dataset_row.get(field, ""))
            if not value:
                continue
            manifest = Path(value)
            if not manifest.is_file():
                raise FileNotFoundError(f"Missing {dataset} {field}: {manifest}")
            frame = pd.read_csv(manifest)
            records.extend(
                _record(
                    dataset=dataset, version=version, manifest=manifest,
                    row=row, sample_role=role,
                )
                for _, row in frame.iterrows()
            )

    catalog = pd.DataFrame.from_records(records, columns=CATALOG_COLUMNS)
    identity = ["dataset", "dataset_version", "sample_role", "sample_id"]
    duplicated = catalog.duplicated(identity, keep=False)
    if duplicated.any():
        examples = catalog.loc[duplicated, identity].head(5).to_dict("records")
        raise ValueError(f"Duplicate catalog identities: {examples}")
    return catalog


def validate_catalog_paths(catalog: pd.DataFrame) -> dict[str, int]:
    """Count missing paths in each catalog path field."""
    result: dict[str, int] = {}
    for column in ("image_path", "mask_path", "source_image_path"):
        values = [str(value) for value in catalog[column] if str(value)]
        result[column] = sum(not Path(value).is_file() for value in values)
    return result
