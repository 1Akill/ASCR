#!/usr/bin/env python
"""Analyze ASCR signal calibration and gray robustness as sequential interventions."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


CONDITIONS = {
    "ascr_baseline",
    "ascr_signal_calibrated",
    "ascr_calibrated_gray_robust",
}
TARGETS = {0.25, 0.5, 1.0, 2.0, 4.0}


def build_per_seed_metrics(froc: pd.DataFrame, matrix: pd.DataFrame) -> pd.DataFrame:
    sets = matrix.groupby("model_seed")["condition"].agg(set)
    if sets.empty or not bool(sets.eq(CONDITIONS).all()):
        raise ValueError("each model seed requires all three conditions")
    selected = froc[froc["group"] == "ascr"]
    rows = []
    for _, run in matrix.iterrows():
        current = selected[selected.run_name == run.run_name]
        if set(current.fp_target.astype(float)) != TARGETS:
            raise ValueError(f"incomplete FP targets: {run.run_name}")

        def mean(dataset: str, column: str) -> float:
            values = current[current.dataset == dataset][column]
            if len(values) != 5 or values.isna().any():
                raise ValueError(f"incomplete {dataset}/{column}: {run.run_name}")
            return float(values.mean())

        rows.append(
            {
                "run_name": run.run_name,
                "condition": run.condition,
                "model_seed": int(run.model_seed),
                "inbreast_cpm": mean("inbreast_positive", "sensitivity"),
                "cbis_cpm": mean("real_lesion_val", "sensitivity"),
                "inbreast_fp_per_image": mean("inbreast_normal", "nonlesion_fp_per_image"),
            }
        )
    return pd.DataFrame(rows).sort_values(["model_seed", "condition"]).reset_index(drop=True)


def _comparison(per_seed: pd.DataFrame, baseline: str, intervention: str, name: str) -> pd.DataFrame:
    metrics = ["inbreast_cpm", "cbis_cpm", "inbreast_fp_per_image"]
    left = per_seed[per_seed.condition == baseline][["model_seed", *metrics]].rename(
        columns={metric: f"baseline_{metric}" for metric in metrics}
    )
    right = per_seed[per_seed.condition == intervention].copy()
    result = right.merge(left, on="model_seed", validate="one_to_one")
    result.insert(1, "comparison", name)
    for metric in metrics:
        result[f"delta_{metric}"] = result[metric] - result[f"baseline_{metric}"]
    return result


def paired_deltas(per_seed: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(
        [
            _comparison(per_seed, "ascr_baseline", "ascr_signal_calibrated", "signal_vs_baseline"),
            _comparison(per_seed, "ascr_signal_calibrated", "ascr_calibrated_gray_robust", "gray_vs_signal"),
        ],
        ignore_index=True,
    )


def _decision(deltas: pd.DataFrame, comparison: str) -> dict[str, object]:
    selected = deltas[deltas.comparison == comparison]
    mean_cpm = float(selected.delta_inbreast_cpm.mean())
    wins = int((selected.delta_inbreast_cpm > 0).sum())
    mean_fp = float(selected.delta_inbreast_fp_per_image.mean())
    mean_cbis = float(selected.delta_cbis_cpm.mean())
    return {
        "comparison": comparison,
        "mean_delta_inbreast_cpm": mean_cpm,
        "wins": wins,
        "mean_delta_inbreast_fp_per_image": mean_fp,
        "mean_delta_cbis_cpm": mean_cbis,
        "passed": mean_cpm > 0 and wins >= 3 and mean_fp <= 0 and mean_cbis >= -0.02,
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
    summary = per_seed.groupby("condition")[["inbreast_cpm", "cbis_cpm", "inbreast_fp_per_image"]].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(part for part in column if part) if isinstance(column, tuple) else column for column in summary.columns]
    decisions = [_decision(deltas, name) for name in ("signal_vs_baseline", "gray_vs_signal")]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(args.output_dir / "per_seed_metrics.csv", index=False)
    deltas.to_csv(args.output_dir / "paired_deltas.csv", index=False)
    summary.to_csv(args.output_dir / "summary_mean_std.csv", index=False)
    with (args.output_dir / "report.md").open("w") as handle:
        handle.write("# ASCR Signal Calibration and Gray Robustness\n\n")
        for decision in decisions:
            handle.write(
                f"- `{decision['comparison']}`: mean INbreast CPM delta {decision['mean_delta_inbreast_cpm']:+.4f}, "
                f"wins {decision['wins']}/5, mean FP/image delta {decision['mean_delta_inbreast_fp_per_image']:+.4f}, "
                f"mean CBIS CPM delta {decision['mean_delta_cbis_cpm']:+.4f}; passed={decision['passed']}.\n"
            )


if __name__ == "__main__":
    main()
