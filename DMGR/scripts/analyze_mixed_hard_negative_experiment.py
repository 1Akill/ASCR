#!/usr/bin/env python
"""Analyze paired ASCR hard-negative ratio experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


CONDITIONS = {"hard_0", "hard_25", "hard_50"}
FP_TARGETS = {0.25, 0.5, 1.0, 2.0, 4.0}


def build_per_seed_metrics(froc: pd.DataFrame, matrix: pd.DataFrame) -> pd.DataFrame:
    required_matrix = {"run_name", "condition", "model_seed"}
    required_froc = {"run_name", "group", "dataset", "fp_target"}
    if missing := required_matrix - set(matrix.columns):
        raise ValueError(f"experiment matrix missing columns: {sorted(missing)}")
    if missing := required_froc - set(froc.columns):
        raise ValueError(f"FROC metrics missing columns: {sorted(missing)}")
    if matrix["run_name"].duplicated().any():
        raise ValueError("experiment matrix contains duplicate run names")
    sets = matrix.groupby("model_seed")["condition"].agg(set)
    if sets.empty or not bool(sets.eq(CONDITIONS).all()):
        raise ValueError("every model seed requires hard_0, hard_25, and hard_50")
    selected = froc[froc["group"] == "ascr"]
    rows = []
    for _, run in matrix.iterrows():
        current = selected[selected["run_name"] == run["run_name"]]
        if set(current["fp_target"].astype(float)) != FP_TARGETS:
            raise ValueError(f"incomplete FP targets: {run['run_name']}")

        def mean(dataset: str, column: str) -> float:
            values = current[current["dataset"] == dataset][column]
            if len(values) != 5 or values.isna().any():
                raise ValueError(f"incomplete {dataset}/{column}: {run['run_name']}")
            return float(values.mean())

        rows.append(
            {
                "run_name": run["run_name"],
                "condition": run["condition"],
                "model_seed": int(run["model_seed"]),
                "inbreast_cpm": mean("inbreast_positive", "sensitivity"),
                "cbis_cpm": mean("real_lesion_val", "sensitivity"),
                "inbreast_fp_per_image": mean("inbreast_normal", "nonlesion_fp_per_image"),
            }
        )
    return pd.DataFrame(rows).sort_values(["model_seed", "condition"]).reset_index(drop=True)


def paired_deltas(per_seed: pd.DataFrame) -> pd.DataFrame:
    metric_columns = ["inbreast_cpm", "cbis_cpm", "inbreast_fp_per_image"]
    baseline = per_seed[per_seed["condition"] == "hard_0"][["model_seed", *metric_columns]].rename(
        columns={column: f"baseline_{column}" for column in metric_columns}
    )
    result = per_seed[per_seed["condition"] != "hard_0"].merge(
        baseline, on="model_seed", validate="many_to_one"
    )
    for column in metric_columns:
        result[f"delta_{column}"] = result[column] - result[f"baseline_{column}"]
    return result.sort_values(["condition", "model_seed"]).reset_index(drop=True)


def _decision(per_seed: pd.DataFrame, deltas: pd.DataFrame, condition: str) -> dict[str, object]:
    selected = deltas[deltas["condition"] == condition]
    values = per_seed[per_seed["condition"] == condition]["inbreast_cpm"]
    mean_delta = float(selected["delta_inbreast_cpm"].mean())
    wins = int((selected["delta_inbreast_cpm"] > 0).sum())
    mean_fp_delta = float(selected["delta_inbreast_fp_per_image"].mean())
    mean_cbis_delta = float(selected["delta_cbis_cpm"].mean())
    standard_deviation = float(values.std())
    passed = (
        mean_delta > 0
        and wins >= 3
        and mean_fp_delta <= 0
        and mean_cbis_delta >= -0.02
        and standard_deviation <= 0.1254
    )
    return {
        "condition": condition,
        "mean_delta_inbreast_cpm": mean_delta,
        "wins": wins,
        "mean_delta_inbreast_fp_per_image": mean_fp_delta,
        "mean_delta_cbis_cpm": mean_cbis_delta,
        "inbreast_cpm_std": standard_deviation,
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
    decisions = [_decision(per_seed, deltas, condition) for condition in ("hard_25", "hard_50")]
    passing = [decision["condition"] for decision in decisions if decision["passed"]]
    preferred = "hard_25" if "hard_25" in passing else passing[0] if passing else "none"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(args.output_dir / "per_seed_metrics.csv", index=False)
    deltas.to_csv(args.output_dir / "paired_deltas.csv", index=False)
    summary.to_csv(args.output_dir / "summary_mean_std.csv", index=False)
    with (args.output_dir / "report.md").open("w") as handle:
        handle.write("# Mixed Hard-Negative Ratio Experiment\n\n")
        for decision in decisions:
            handle.write(
                f"- `{decision['condition']}`: mean INbreast CPM delta "
                f"{decision['mean_delta_inbreast_cpm']:+.4f}, wins {decision['wins']}/5, "
                f"mean FP/image delta {decision['mean_delta_inbreast_fp_per_image']:+.4f}, "
                f"mean CBIS CPM delta {decision['mean_delta_cbis_cpm']:+.4f}, "
                f"INbreast CPM SD {decision['inbreast_cpm_std']:.4f}; passed={decision['passed']}.\n"
            )
        handle.write(f"\nPreferred condition: `{preferred}`.\n")


if __name__ == "__main__":
    main()
