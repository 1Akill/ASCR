#!/usr/bin/env python
"""Audit patient split leakage and validation-only experiment selection."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class SplitAudit:
    summary: pd.DataFrame
    overlaps: pd.DataFrame
    source_split_violations: pd.DataFrame


def _default_data_root() -> Path:
    return Path(os.environ.get("DMGR_DATA_ROOT", "dmgr-data"))


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _split_values(values: pd.Series) -> str:
    return ";".join(sorted({str(value) for value in values.dropna()}))


def audit_manifest_splits(manifest: Path) -> SplitAudit:
    """Return row/patient counts and patient overlaps across split labels."""
    frame = _read_csv(manifest)
    required = {"patient_id", "split"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")

    work = frame.copy()
    work["patient_id"] = work["patient_id"].astype(str)
    work["split"] = work["split"].astype(str)
    if "is_complete" in work.columns:
        complete = _as_bool(work["is_complete"])
    else:
        complete = pd.Series([True] * len(work), index=work.index)
    work["_is_complete"] = complete

    summary = (
        work.groupby("split", sort=True)
        .agg(
            rows=("patient_id", "size"),
            patients=("patient_id", "nunique"),
            complete_rows=("_is_complete", "sum"),
        )
        .reset_index()
    )
    summary["complete_rows"] = summary["complete_rows"].astype(int)

    split_sets = (
        work.groupby("patient_id", sort=True)
        .agg(splits=("split", _split_values))
        .reset_index()
    )
    split_sets["split_count"] = split_sets["splits"].str.split(";").map(len)
    overlaps = split_sets[split_sets["split_count"] > 1].reset_index(drop=True)
    if overlaps.empty:
        overlaps = pd.DataFrame(columns=["patient_id", "splits", "split_count"])

    violations = pd.DataFrame(columns=["patient_id", "source_split", "split", "violation"])
    if "source_split" in work.columns:
        source = work["source_split"].astype(str).str.lower()
        split = work["split"].astype(str).str.lower()
        bad_test = (source == "test") & (split != "test")
        bad_train = (source == "train") & (split == "test")
        violations = work.loc[bad_test | bad_train, ["patient_id", "source_split", "split"]].copy()
        violations["violation"] = [
            "test_source_not_test_split" if src == "test" else "train_source_assigned_to_test"
            for src in violations["source_split"].astype(str).str.lower()
        ]
        violations = violations.drop_duplicates().reset_index(drop=True)

    return SplitAudit(summary=summary, overlaps=overlaps, source_split_violations=violations)


def _canonical_patient_splits(canonical_manifest: Path) -> dict[str, set[str]]:
    frame = _read_csv(canonical_manifest)
    required = {"patient_id", "split"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Canonical manifest missing columns: {sorted(missing)}")
    result: dict[str, set[str]] = {}
    for patient_id, values in frame.groupby(frame["patient_id"].astype(str))["split"]:
        result[str(patient_id)] = {str(value) for value in values.dropna()}
    return result


def audit_positive_manifests(
    canonical_manifest: Path,
    positive_manifests: list[tuple[str, Path, str]],
) -> pd.DataFrame:
    """Check whether positive patch manifests contain only declared split patients."""
    patient_splits = _canonical_patient_splits(canonical_manifest)
    rows: list[dict[str, object]] = []
    for name, path, declared_split in positive_manifests:
        if not path.is_file():
            rows.append(
                {
                    "name": name,
                    "path": str(path),
                    "exists": False,
                    "declared_split": declared_split,
                    "rows": 0,
                    "patients": 0,
                    "manifest_split_values": "",
                    "patients_outside_declared_split": 0,
                    "outside_patient_ids": "",
                }
            )
            continue
        frame = pd.read_csv(path)
        if "patient_id" not in frame.columns:
            raise ValueError(f"Positive manifest missing patient_id: {path}")
        patients = sorted({str(value) for value in frame["patient_id"].dropna()})
        outside = [
            patient
            for patient in patients
            if declared_split not in patient_splits.get(patient, set())
        ]
        split_values = _split_values(frame["split"]) if "split" in frame.columns else ""
        rows.append(
            {
                "name": name,
                "path": str(path),
                "exists": True,
                "declared_split": declared_split,
                "rows": int(len(frame)),
                "patients": int(len(patients)),
                "manifest_split_values": split_values,
                "patients_outside_declared_split": int(len(outside)),
                "outside_patient_ids": ";".join(outside),
            }
        )
    return pd.DataFrame(rows)


def _flatten_json(value: Any) -> str:
    if isinstance(value, dict):
        return " ".join(f"{key} {_flatten_json(item)}" for key, item in value.items())
    if isinstance(value, list):
        return " ".join(_flatten_json(item) for item in value)
    return "" if value is None else str(value)


def _uses_split(payload: dict[str, Any], split: str) -> bool:
    split = split.lower()
    tokens = [
        str(payload.get("normal_split", "")).lower(),
        str(payload.get("main_dataset", "")).lower(),
        _flatten_json(payload.get("positive_manifest", "")).lower(),
        str(payload.get("output_dir", "")).lower(),
    ]
    text = " ".join(tokens)
    if str(payload.get("normal_split", "")).lower() == split:
        return True
    markers = [f"_{split}", f"-{split}", f"/{split}", f"{split}/", f"{split}_"]
    return any(marker in text for marker in markers)


def _is_selection_like(path: Path, payload: dict[str, Any]) -> bool:
    text = " ".join(
        [
            str(path.parent).lower(),
            str(payload.get("output_dir", "")).lower(),
            _flatten_json(payload.get("group", "")).lower(),
        ]
    )
    markers = [
        "screen",
        "param",
        "ratio",
        "candidate",
        "postproc",
        "gamma",
        "calc-specific",
        "anatomy",
        "v2d",
        "v3",
        "mixed-ratio",
    ]
    return any(marker in text for marker in markers)


def scan_config_usage(config_roots: list[Path]) -> pd.DataFrame:
    """Scan config.json files and classify validation/test usage."""
    records: list[dict[str, object]] = []
    for root in config_roots:
        if root.is_file() and root.name == "config.json":
            config_paths = [root]
        elif root.is_dir():
            config_paths = sorted(root.rglob("config.json"))
        else:
            continue
        for config_path in config_paths:
            try:
                payload = json.loads(config_path.read_text())
            except json.JSONDecodeError:
                records.append(
                    {
                        "config_path": str(config_path),
                        "parse_error": True,
                        "uses_val": False,
                        "uses_test": False,
                        "selection_like": False,
                        "main_dataset": "",
                        "normal_split": "",
                        "nms_iou": "",
                        "component_filter": "",
                        "groups": "",
                    }
                )
                continue
            group = payload.get("group", "")
            if isinstance(group, list):
                groups = ";".join(str(item) for item in group)
            else:
                groups = str(group)
            records.append(
                {
                    "config_path": str(config_path),
                    "parse_error": False,
                    "uses_val": bool(_uses_split(payload, "val")),
                    "uses_test": bool(_uses_split(payload, "test")),
                    "selection_like": bool(_is_selection_like(config_path, payload)),
                    "main_dataset": str(payload.get("main_dataset", "")),
                    "normal_split": str(payload.get("normal_split", "")),
                    "nms_iou": str(payload.get("nms_iou", "")),
                    "component_filter": str(payload.get("component_filter", "")),
                    "groups": groups,
                }
            )
    columns = [
        "config_path",
        "parse_error",
        "uses_val",
        "uses_test",
        "selection_like",
        "main_dataset",
        "normal_split",
        "nms_iou",
        "component_filter",
        "groups",
    ]
    return pd.DataFrame.from_records(records, columns=columns)


def _parse_positive_manifest(spec: str) -> tuple[str, Path, str]:
    if "=" not in spec:
        raise ValueError("--positive-manifest must use NAME=PATH or NAME=PATH:SPLIT")
    name, value = spec.split("=", 1)
    path_text, explicit_split = value, ""
    suffix = value.rsplit(":", 1)
    if len(suffix) == 2 and suffix[1] in {"train", "val", "test"}:
        path_text, explicit_split = suffix
    path = Path(path_text)
    declared_split = explicit_split or _infer_split(name, path)
    return name, path, declared_split


def _infer_split(name: str, path: Path) -> str:
    text = f"{name} {path}".lower()
    for split in ("test", "val", "train"):
        if split in text:
            return split
    return ""


def _write_report(
    path: Path,
    *,
    manifest: Path,
    data_root: Path,
    split_audit: SplitAudit,
    positive_audit: pd.DataFrame,
    config_usage: pd.DataFrame,
) -> None:
    val_selection = int(((config_usage["uses_val"]) & (config_usage["selection_like"])).sum()) if not config_usage.empty else 0
    test_configs = int(config_usage["uses_test"].sum()) if not config_usage.empty else 0
    missing_test_positive = ""
    if not positive_audit.empty:
        test_rows = positive_audit[positive_audit["declared_split"] == "test"]
        if test_rows.empty or not bool(test_rows["exists"].all()):
            missing_test_positive = "No existing declared test positive manifest was found in this audit."

    lines = [
        "# Split and Selection Leakage Audit v1",
        "",
        "## Verdict",
        "",
        f"- Canonical manifest: `{manifest}`.",
        f"- Patient overlap rows: {len(split_audit.overlaps)}.",
        f"- Source split violations: {len(split_audit.source_split_violations)}.",
        f"- Configs that look like validation-set selection runs: {val_selection}.",
        f"- Configs that reference test split or test manifests: {test_configs}.",
    ]
    if missing_test_positive:
        lines.append(f"- {missing_test_positive}")
    lines.extend(
        [
            "",
            "## Split Summary",
            "",
            "| Split | Rows | Patients | Complete rows |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for _, row in split_audit.summary.iterrows():
        lines.append(
            f"| {row['split']} | {int(row['rows'])} | {int(row['patients'])} | {int(row['complete_rows'])} |"
        )
    lines.extend(
        [
            "",
            "## Required Frozen Test Protocol",
            "",
            "1. Treat all existing val results as model and hyperparameter selection only.",
            "2. Build the test positive lesion patch manifest once from the canonical manifest.",
            "3. Run held-out FROC only for frozen rows: real-only, A0_256_final, simple_insert_256_final, mixed_256_final.",
            "4. Keep NMS IoU at 0.2 and component_filter at light for the frozen final table.",
            "5. Do not change synthetic budgets, mixed ratio, detector seeds, NMS, component filter, or thresholds after seeing test results.",
            "",
            "Suggested CPU/GPU handoff commands:",
            "",
            "```bash",
            "python scripts/build_real_lesion_level_patches.py \\",
            f"  --manifest {manifest} \\",
            f"  --output-dir {data_root / 'lesion-level' / 'real-256-test-v1'} \\",
            "  --split test \\",
            "  --patch-size 256 \\",
            "  --mask-threshold 127 \\",
            "  --tissue-threshold 5 \\",
            "  --overwrite",
            "```",
            "",
            "Then rerun `scripts/evaluate_froc.py` with `--normal-split test` and",
            f"`--positive-manifest real_lesion_test={data_root / 'lesion-level' / 'real-256-test-v1' / 'manifest.csv'}`.",
            "",
            "## Artifacts",
            "",
            "- `split_summary.csv`: canonical split row and patient counts.",
            "- `patient_overlap.csv`: patients assigned to more than one split.",
            "- `source_split_violations.csv`: rows where CBIS source train/test contradicts final split.",
            "- `positive_manifest_audit.csv`: positive patch manifests checked against canonical patient split.",
            "- `config_usage_audit.csv`: scanned config.json validation/test usage.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--positive-manifest", action="append", default=[], help="NAME=PATH or NAME=PATH:SPLIT")
    parser.add_argument("--config-root", type=Path, action="append", default=[])
    parser.add_argument(
        "--data-root",
        type=Path,
        default=_default_data_root(),
        help="Root directory for derived DMGR artifacts.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    positives = [_parse_positive_manifest(spec) for spec in args.positive_manifest]
    split_audit = audit_manifest_splits(args.manifest)
    positive_audit = audit_positive_manifests(args.manifest, positives) if positives else pd.DataFrame()
    config_usage = scan_config_usage(args.config_root) if args.config_root else pd.DataFrame()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_audit.summary.to_csv(args.output_dir / "split_summary.csv", index=False)
    split_audit.overlaps.to_csv(args.output_dir / "patient_overlap.csv", index=False)
    split_audit.source_split_violations.to_csv(args.output_dir / "source_split_violations.csv", index=False)
    if not positive_audit.empty:
        positive_audit.to_csv(args.output_dir / "positive_manifest_audit.csv", index=False)
    if not config_usage.empty:
        config_usage.to_csv(args.output_dir / "config_usage_audit.csv", index=False)
    _write_report(
        args.output_dir / "report.md",
        manifest=args.manifest,
        data_root=args.data_root,
        split_audit=split_audit,
        positive_audit=positive_audit,
        config_usage=config_usage,
    )
    print(args.output_dir / "report.md")


if __name__ == "__main__":
    main()
