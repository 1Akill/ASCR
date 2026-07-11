#!/usr/bin/env python
"""Aggregate controlled seed interventions and attribute downstream variance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.evaluation.seed_instability import factor_deltas, patient_bootstrap


def build_froc_metric_table(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"run_name", "group", "dataset", "dataset_type", "fp_target"}
    if missing := required - set(frame.columns):
        raise ValueError(f"FROC metrics missing columns: {sorted(missing)}")
    keys = ["run_name", "group"]
    rows: list[dict[str, object]] = []
    if "sensitivity" in frame:
        positive = frame[frame["dataset_type"] == "positive"]
        for key, selected in positive.groupby(keys + ["dataset"], sort=False):
            rows.append({
                "run_name": key[0],
                "group": key[1],
                "metric": f"cpm__{key[2]}",
                "value": float(selected["sensitivity"].mean()),
            })
    normal = frame[frame["dataset_type"] == "normal"]
    if "fp_per_image" in normal:
        for key, selected in normal.groupby(keys + ["dataset"], sort=False):
            rows.append({
                "run_name": key[0],
                "group": key[1],
                "metric": f"fp_per_image__{key[2]}",
                "value": float(selected["fp_per_image"].mean()),
            })
    if "nonlesion_fp_per_image" in frame:
        available = frame[frame["nonlesion_fp_per_image"].notna()]
        for key, selected in available.groupby(keys + ["dataset"], sort=False):
            rows.append({
                "run_name": key[0],
                "group": key[1],
                "metric": f"fp_per_image__{key[2]}",
                "value": float(selected["nonlesion_fp_per_image"].mean()),
            })
    if not rows:
        raise ValueError("FROC metrics contain no supported measurements")
    long = pd.DataFrame(rows)
    if long.duplicated(keys + ["metric"]).any():
        duplicates = long[long.duplicated(keys + ["metric"], keep=False)][keys + ["metric"]]
        raise ValueError(f"duplicate FROC measurements: {duplicates.to_dict('records')}")
    return long.pivot(index=keys, columns="metric", values="value").reset_index().rename_axis(None, axis=1)


def load_validation_metrics(matrix: pd.DataFrame, downstream_root: Path) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for run_name in matrix["run_name"]:
        path = downstream_root / str(run_name) / "summary.csv"
        if not path.is_file():
            raise ValueError(f"missing downstream summary: {path}")
        selected = pd.read_csv(path)
        selected = selected[selected["group"].isin(["ascr", "simple_insert"])].copy()
        selected.insert(0, "run_name", str(run_name))
        rows.append(selected)
    result = pd.concat(rows, ignore_index=True)
    counts = result.groupby("run_name")["group"].agg(set)
    bad = counts[counts != {"ascr", "simple_insert"}]
    if not bad.empty:
        raise ValueError(f"missing validation method pairs: {bad.index.tolist()}")
    return result


def bootstrap_intervals(details: pd.DataFrame, samples: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    keys = ["run_name", "group", "dataset"]
    for key, selected in details.groupby(keys, sort=False):
        base = {column: value for column, value in zip(keys, key, strict=True)}
        valid_patient = (
            "patient_id" in selected
            and selected["patient_id"].notna().all()
            and selected["patient_id"].astype(str).str.strip().ne("").all()
        )
        if not valid_patient:
            rows.append({**base, "metric": "cpm", "bootstrap_status": "missing_patient_id"})
            continue
        estimate, lower, upper = patient_bootstrap(
            selected,
            "detected",
            lambda sample: float(sample["detected"].mean()),
            samples=samples,
        )
        rows.append({
            **base,
            "metric": "cpm",
            "estimate": estimate,
            "lower_95": lower,
            "upper_95": upper,
            "bootstrap_status": "ok",
        })
        if "nonlesion_fp" in selected:
            estimate, lower, upper = patient_bootstrap(
                selected,
                "nonlesion_fp",
                lambda sample: float(sample["nonlesion_fp"].mean()),
                samples=samples,
            )
            rows.append({
                **base,
                "metric": "nonlesion_fp_per_image",
                "estimate": estimate,
                "lower_95": lower,
                "upper_95": upper,
                "bootstrap_status": "ok",
            })
    return pd.DataFrame(rows)


def score_distribution_summary(details: pd.DataFrame) -> pd.DataFrame:
    score_columns = [
        column
        for column in ("max_score", "lesion_max_score", "threshold")
        if column in details.columns
    ]
    if not score_columns:
        return pd.DataFrame(columns=["run_name", "group", "dataset"])
    summary = details.groupby(["run_name", "group", "dataset"], sort=False)[score_columns].agg(
        ["mean", "std", "median"]
    ).reset_index()
    summary.columns = [
        "_".join(part for part in column if part) if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    return summary


def _largest_factor_range(deltas: pd.DataFrame, metric: str) -> tuple[str, float] | None:
    selected = deltas[(deltas["group"] == "ascr") & (deltas["metric"] == metric)]
    if selected.empty:
        return None
    ranges = selected.groupby("factor")["delta_from_reference"].agg(lambda values: float(values.max() - values.min()))
    factor = str(ranges.idxmax())
    return factor, float(ranges.loc[factor])


def write_report(deltas: pd.DataFrame, output_path: Path) -> None:
    external_cpm = next((name for name in deltas["metric"].unique() if name == "cpm__inbreast_positive"), None)
    external_fp = next((name for name in deltas["metric"].unique() if name == "fp_per_image__inbreast_normal"), None)
    cpm_range = _largest_factor_range(deltas, external_cpm) if external_cpm else None
    fp_range = _largest_factor_range(deltas, external_fp) if external_fp else None
    with output_path.open("w") as handle:
        handle.write("# Seed Instability Diagnosis\n\n")
        if cpm_range:
            handle.write(f"- Largest ASCR external-CPM range: `{cpm_range[0]}` ({cpm_range[1]:.4f}).\n")
        else:
            handle.write("- External ASCR CPM range unavailable.\n")
        if fp_range:
            handle.write(f"- Largest ASCR external-FP/image range: `{fp_range[0]}` ({fp_range[1]:.4f}).\n")
        else:
            handle.write("- External ASCR FP/image range unavailable.\n")
        handle.write("- Use `method_specific_delta` to distinguish ASCR-specific movement from shared downstream sensitivity.\n")
        handle.write("- This matrix reuses one ASCR manifest and does not test generator-seed variance.\n")
        handle.write("- INbreast is evaluation-only; thresholds are calibrated on CBIS validation normals.\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--downstream-root", type=Path, required=True)
    parser.add_argument("--froc-metrics", type=Path, required=True)
    parser.add_argument("--froc-details", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    matrix = pd.read_csv(args.matrix)
    validation = load_validation_metrics(matrix, args.downstream_root)
    froc = build_froc_metric_table(pd.read_csv(args.froc_metrics))
    combined = validation.merge(froc, on=["run_name", "group"], validate="one_to_one")
    numeric = combined.select_dtypes(include=np.number).columns.tolist()
    excluded = {"seed", "model_seed", "sampler_seed", "augmentation_seed", "negative_crop_seed"}
    metric_columns = [column for column in numeric if column not in excluded]
    delta_input = combined[["run_name", "group", *metric_columns]]
    deltas = factor_deltas(delta_input, matrix)
    details = pd.read_csv(args.froc_details)
    intervals = bootstrap_intervals(details, args.bootstrap_samples)
    distributions = score_distribution_summary(details)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.output_dir / "combined_validation_metrics.csv", index=False)
    deltas.to_csv(args.output_dir / "factor_deltas.csv", index=False)
    intervals.to_csv(args.output_dir / "bootstrap_intervals.csv", index=False)
    distributions.to_csv(args.output_dir / "score_distribution_summary.csv", index=False)
    write_report(deltas, args.output_dir / "report.md")
    (args.output_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2, sort_keys=True, default=str) + "\n"
    )


if __name__ == "__main__":
    main()
