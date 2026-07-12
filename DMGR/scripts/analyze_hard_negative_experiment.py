#!/usr/bin/env python
"""Analyze paired ASCR fixed-multicrop and hard-negative FROC results."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


CONDITIONS = {
    "ascr_single_crop",
    "ascr_fixed_multicrop",
    "ascr_hard_negative",
}
FP_TARGETS = {0.25, 0.5, 1.0, 2.0, 4.0}


def build_per_seed_metrics(froc: pd.DataFrame, matrix: pd.DataFrame) -> pd.DataFrame:
    required_matrix = {"run_name", "condition", "model_seed"}
    required_froc = {"run_name", "group", "dataset", "dataset_type", "fp_target"}
    if missing := required_matrix - set(matrix.columns):
        raise ValueError(f"experiment matrix missing columns: {sorted(missing)}")
    if missing := required_froc - set(froc.columns):
        raise ValueError(f"FROC metrics missing columns: {sorted(missing)}")
    if matrix["run_name"].duplicated().any():
        raise ValueError("experiment matrix contains duplicate run names")
    condition_sets = matrix.groupby("model_seed")["condition"].agg(set)
    if condition_sets.empty or not bool(condition_sets.eq(CONDITIONS).all()):
        raise ValueError("every model seed requires a complete condition set")
    unknown = set(froc["run_name"]) - set(matrix["run_name"])
    if unknown:
        raise ValueError(f"FROC metrics contain runs absent from matrix: {sorted(unknown)}")
    selected = froc[froc["group"] == "ascr"].copy()
    rows: list[dict[str, object]] = []
    for _, run in matrix.iterrows():
        current = selected[selected["run_name"] == run["run_name"]]
        if set(current["fp_target"].astype(float)) != FP_TARGETS:
            raise ValueError(f"run has incomplete FP targets: {run['run_name']}")

        def mean_value(dataset: str, column: str) -> float:
            values = current[current["dataset"] == dataset][column]
            if len(values) != len(FP_TARGETS) or values.isna().any():
                raise ValueError(f"run has incomplete {dataset}/{column}: {run['run_name']}")
            return float(values.mean())

        rows.append(
            {
                "run_name": run["run_name"],
                "condition": run["condition"],
                "model_seed": int(run["model_seed"]),
                "inbreast_cpm": mean_value("inbreast_positive", "sensitivity"),
                "cbis_cpm": mean_value("real_lesion_val", "sensitivity"),
                "inbreast_fp_per_image": mean_value("inbreast_normal", "nonlesion_fp_per_image"),
            }
        )
    return pd.DataFrame(rows).sort_values(["model_seed", "condition"]).reset_index(drop=True)


def paired_deltas(per_seed: pd.DataFrame) -> pd.DataFrame:
    baseline = per_seed[per_seed["condition"] == "ascr_single_crop"][
        ["model_seed", "inbreast_cpm", "cbis_cpm", "inbreast_fp_per_image"]
    ].rename(
        columns={
            "inbreast_cpm": "baseline_inbreast_cpm",
            "cbis_cpm": "baseline_cbis_cpm",
            "inbreast_fp_per_image": "baseline_inbreast_fp_per_image",
        }
    )
    interventions = per_seed[per_seed["condition"] != "ascr_single_crop"].copy()
    result = interventions.merge(baseline, on="model_seed", validate="many_to_one")
    result["delta_inbreast_cpm"] = result["inbreast_cpm"] - result["baseline_inbreast_cpm"]
    result["delta_cbis_cpm"] = result["cbis_cpm"] - result["baseline_cbis_cpm"]
    result["delta_inbreast_fp_per_image"] = (
        result["inbreast_fp_per_image"] - result["baseline_inbreast_fp_per_image"]
    )
    return result.sort_values(["condition", "model_seed"]).reset_index(drop=True)


def _decision(deltas: pd.DataFrame, condition: str) -> dict[str, object]:
    selected = deltas[deltas["condition"] == condition]
    mean_external = float(selected["delta_inbreast_cpm"].mean())
    wins = int((selected["delta_inbreast_cpm"] > 0).sum())
    mean_fp = float(selected["delta_inbreast_fp_per_image"].mean())
    mean_cbis = float(selected["delta_cbis_cpm"].mean())
    passed = mean_external > 0 and wins >= 3 and mean_fp <= 0 and mean_cbis >= -0.02
    return {
        "condition": condition,
        "mean_delta_inbreast_cpm": mean_external,
        "paired_wins": wins,
        "mean_delta_inbreast_fp_per_image": mean_fp,
        "mean_delta_cbis_cpm": mean_cbis,
        "passed": passed,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--froc-metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    per_seed = build_per_seed_metrics(pd.read_csv(args.froc_metrics), pd.read_csv(args.matrix))
    deltas = paired_deltas(per_seed)
    summary = per_seed.groupby("condition")[["inbreast_cpm", "cbis_cpm", "inbreast_fp_per_image"]].agg(
        ["mean", "std"]
    ).reset_index()
    summary.columns = [
        "_".join(part for part in column if part) if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    decisions = [
        _decision(deltas, "ascr_fixed_multicrop"),
        _decision(deltas, "ascr_hard_negative"),
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(args.output_dir / "per_seed_metrics.csv", index=False)
    deltas.to_csv(args.output_dir / "paired_deltas.csv", index=False)
    summary.to_csv(args.output_dir / "summary_mean_std.csv", index=False)
    with (args.output_dir / "report.md").open("w") as handle:
        handle.write("# Fixed Multi-Crop and Hard-Negative Experiment\n\n")
        for decision in decisions:
            handle.write(
                f"- `{decision['condition']}`: mean INbreast CPM delta "
                f"{decision['mean_delta_inbreast_cpm']:+.4f}, "
                f"wins {decision['paired_wins']}/5, mean INbreast FP/image delta "
                f"{decision['mean_delta_inbreast_fp_per_image']:+.4f}, mean CBIS CPM delta "
                f"{decision['mean_delta_cbis_cpm']:+.4f}; passed={decision['passed']}.\n"
            )
        handle.write("\nHard-negative benefit beyond fixed multi-crop indicates detector-aware selection value.\n")


if __name__ == "__main__":
    main()
