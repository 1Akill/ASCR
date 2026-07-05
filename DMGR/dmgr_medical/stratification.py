"""Shared helpers for clinical metadata propagation and stratified summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


CLINICAL_METADATA_COLUMNS = (
    "breast_density",
    "laterality",
    "view",
    "abnormality_id",
    "abnormality_type",
    "calc_type",
    "calc_distribution",
    "assessment",
    "pathology",
    "subtlety",
)

DEFAULT_NON_METRIC_COLUMNS = {
    "sample_id",
    "mode",
    "sample_quality_status",
    "manifest_sample_quality_status",
    *CLINICAL_METADATA_COLUMNS,
}


def clinical_metadata_from_row(row: pd.Series | dict[str, Any]) -> dict[str, str]:
    """Return normalized clinical metadata fields from a manifest row."""
    return {
        name: "" if pd.isna(value := row.get(name, "")) else str(value)
        for name in CLINICAL_METADATA_COLUMNS
    }


def manifest_metadata_by_path(
    manifest: Path,
    *,
    kind: str,
    split: str,
) -> dict[str, dict[str, str]]:
    """Map resolved image paths to clinical metadata for a manifest subset."""
    frame = pd.read_csv(manifest)
    required = {"kind", "split", "image_path"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    selected = frame.loc[(frame["kind"] == kind) & (frame["split"] == split)]
    metadata: dict[str, dict[str, str]] = {}
    for _, row in selected.iterrows():
        path = Path(str(row["image_path"]))
        if not path.is_absolute():
            path = manifest.parent / path
        metadata[str(path.resolve())] = clinical_metadata_from_row(row)
    return metadata


def _numeric_metric_names(
    rows: list[dict[str, Any]],
    *,
    exclude: Iterable[str] = DEFAULT_NON_METRIC_COLUMNS,
) -> list[str]:
    excluded = set(exclude)
    names: list[str] = []
    for name in rows[0]:
        if name in excluded:
            continue
        try:
            np.asarray([float(row[name]) for row in rows], dtype=np.float64)
        except (TypeError, ValueError):
            continue
        names.append(name)
    return names


def aggregate_numeric_rows(
    rows: list[dict[str, Any]],
    *,
    exclude: Iterable[str] = DEFAULT_NON_METRIC_COLUMNS,
) -> dict[str, dict[str, float]]:
    """Aggregate numeric metrics while ignoring IDs and clinical labels."""
    if not rows:
        return {}
    result: dict[str, dict[str, float]] = {}
    for name in _numeric_metric_names(rows, exclude=exclude):
        values = np.asarray([float(row[name]) for row in rows], dtype=np.float64)
        result[name] = {
            "mean": float(np.mean(values)),
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values)),
        }
    return result


def stratified_numeric_rows(
    rows: list[dict[str, Any]],
    *,
    group_column: str,
    exclude: Iterable[str] = DEFAULT_NON_METRIC_COLUMNS,
) -> dict[str, dict[str, Any]]:
    """Aggregate numeric metrics inside each group-column stratum."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        value = row.get(group_column, "")
        label = "missing" if pd.isna(value) or str(value).strip() == "" else str(value)
        grouped.setdefault(label, []).append(row)
    return {
        label: {
            "count": len(group_rows),
            "metrics": aggregate_numeric_rows(group_rows, exclude=exclude),
        }
        for label, group_rows in sorted(grouped.items(), key=lambda item: item[0])
    }
