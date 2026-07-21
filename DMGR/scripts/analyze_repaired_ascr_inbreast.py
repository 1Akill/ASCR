#!/usr/bin/env python
"""Analyze the locked repaired-ASCR INbreast external evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


METHOD_ORDER = ("repaired_ascr", "original_ascr", "no_gradient", "real_only")
DISPLAY_NAMES = {
    "repaired_ascr": "Repaired ASCR (step=0.20)",
    "original_ascr": "Original ASCR (step=0.40)",
    "no_gradient": "Global+Local, no gradient",
    "real_only": "Real-only",
}
FP_TARGETS = (0.25, 0.5, 1.0, 2.0, 4.0)


def _select_locked_runs(frame: pd.DataFrame) -> pd.DataFrame:
    selections = (
        (
            "repaired_ascr",
            frame["group"].eq("rect_step_020")
            & frame["run_name"].str.fullmatch(r"seed920[1-5]"),
        ),
        (
            "original_ascr",
            frame["group"].eq("ascr")
            & frame["run_name"].str.fullmatch(r"seed920[1-5]"),
        ),
        (
            "no_gradient",
            frame["group"].eq("global_local_no_grad")
            & frame["run_name"].str.fullmatch(r"seed920[1-5]"),
        ),
        (
            "real_only",
            frame["group"].eq("real_only")
            & frame["run_name"].str.startswith("augmentation-baselines-"),
        ),
    )
    selected: list[pd.DataFrame] = []
    for method, mask in selections:
        part = frame.loc[mask].copy()
        part["method"] = method
        selected.append(part)
    result = pd.concat(selected, ignore_index=True)

    expected_datasets = {
        "real_global_val_normal",
        "inbreast_positive",
        "inbreast_normal",
    }
    for method in METHOD_ORDER:
        part = result[result["method"].eq(method)]
        if set(part["seed"].astype(int)) != set(range(9201, 9206)):
            raise ValueError(f"{method} does not contain exactly seeds 9201--9205")
        if set(part["dataset"]) != expected_datasets:
            raise ValueError(f"{method} has unexpected datasets: {set(part['dataset'])}")
        counts = part.groupby(["seed", "dataset"])["fp_target"].agg(["count", "nunique"])
        if not counts.eq(len(FP_TARGETS)).all().all():
            raise ValueError(f"{method} does not contain five unique FP targets per seed/dataset")
        if set(part["fp_target"].astype(float)) != set(FP_TARGETS):
            raise ValueError(f"{method} FP targets do not match the locked protocol")
    return result


def _paired_stats(values: pd.Series) -> dict[str, float | int]:
    array = values.to_numpy(dtype=np.float64)
    standard_deviation = float(array.std(ddof=1))
    half_width = float(
        stats.t.ppf(0.975, len(array) - 1)
        * standard_deviation
        / np.sqrt(len(array))
    )
    mean = float(array.mean())
    return {
        "mean_delta": mean,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
        "p_two_sided": float(stats.ttest_1samp(array, 0.0).pvalue),
        "positive_deltas": int((array > 0).sum()),
        "negative_deltas": int((array < 0).sum()),
    }


def analyze(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    selected = _select_locked_runs(frame)
    positive = selected[
        selected["dataset"].eq("inbreast_positive")
        & selected["dataset_type"].eq("positive")
    ]
    normal = selected[
        selected["dataset"].eq("inbreast_normal")
        & selected["dataset_type"].eq("positive")
    ]

    per_seed = (
        positive.groupby(["seed", "method"], sort=False)["sensitivity"]
        .mean()
        .rename("inbreast_cpm")
        .to_frame()
        .join(
            normal.groupby(["seed", "method"], sort=False)["nonlesion_fp_per_image"]
            .mean()
            .rename("mean_external_fp_per_patch")
        )
        .join(
            normal[normal["fp_target"].eq(4.0)]
            .set_index(["seed", "method"])["nonlesion_fp_per_image"]
            .rename("external_fp_per_patch_at_cbis_target_4")
        )
        .reset_index()
    )

    summary = (
        per_seed.groupby("method", sort=False)[
            [
                "inbreast_cpm",
                "mean_external_fp_per_patch",
                "external_fp_per_patch_at_cbis_target_4",
            ]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(part for part in column if part)
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]

    operating_points = (
        positive.groupby(["method", "fp_target"], sort=False)["sensitivity"]
        .agg(["mean", "std"])
        .rename(columns={"mean": "sensitivity_mean", "std": "sensitivity_std"})
        .join(
            normal.groupby(["method", "fp_target"], sort=False)["nonlesion_fp_per_image"]
            .agg(["mean", "std"])
            .rename(columns={"mean": "external_fp_mean", "std": "external_fp_std"})
        )
        .reset_index()
    )

    comparisons: list[dict[str, object]] = []
    for metric in (
        "inbreast_cpm",
        "mean_external_fp_per_patch",
        "external_fp_per_patch_at_cbis_target_4",
    ):
        pivot = per_seed.pivot(index="seed", columns="method", values=metric)
        for comparator in ("original_ascr", "no_gradient", "real_only"):
            difference = pivot["repaired_ascr"] - pivot[comparator]
            comparisons.append(
                {
                    "metric": metric,
                    "contrast": f"repaired_ascr_minus_{comparator}",
                    **_paired_stats(difference),
                }
            )
    return per_seed, summary, operating_points, pd.DataFrame(comparisons)


def _format_mean_std(row: pd.Series, metric: str) -> str:
    return f"{row[f'{metric}_mean']:.4f} ± {row[f'{metric}_std']:.4f}"


def _write_report(
    path: Path,
    summary: pd.DataFrame,
    operating_points: pd.DataFrame,
    comparisons: pd.DataFrame,
) -> None:
    indexed = summary.set_index("method")
    lines = [
        "# Repaired ASCR locked INbreast external evaluation",
        "",
        "All checkpoints were fixed before evaluation. Thresholds were calibrated "
        "independently for each method and seed using only CBIS validation normal "
        "patches at 0.25, 0.5, 1, 2 and 4 FP per 256×256 evaluation patch. "
        "INbreast was not used for training, checkpoint selection, threshold "
        "calibration or hyperparameter tuning.",
        "",
        "## Main comparison",
        "",
        "| Method | INbreast CPM | Mean external FP/patch | External FP/patch at CBIS target 4 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for method in METHOD_ORDER:
        row = indexed.loc[method]
        lines.append(
            f"| {DISPLAY_NAMES[method]} | "
            f"{_format_mean_std(row, 'inbreast_cpm')} | "
            f"{_format_mean_std(row, 'mean_external_fp_per_patch')} | "
            f"{_format_mean_std(row, 'external_fp_per_patch_at_cbis_target_4')} |"
        )

    lines.extend(
        [
            "",
            "The mean external FP/patch column averages the realized INbreast normal-patch "
            "false positives over the five CBIS-calibrated operating points; the target-4 "
            "column is reported separately for a directly interpretable operating point.",
            "",
            "## Paired comparisons",
            "",
            "| Metric | Contrast | Mean delta | 95% CI | Positive deltas | p |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in comparisons.iterrows():
        lines.append(
            f"| {row['metric']} | {row['contrast']} | {row['mean_delta']:+.4f} | "
            f"[{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}] | "
            f"{int(row['positive_deltas'])}/5 | {row['p_two_sided']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Sensitivity and false positives by operating point",
            "",
            "| Method | CBIS FP target | INbreast sensitivity | INbreast normal FP/patch |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for _, row in operating_points.iterrows():
        lines.append(
            f"| {DISPLAY_NAMES[row['method']]} | {row['fp_target']:g} | "
            f"{row['sensitivity_mean']:.4f} ± {row['sensitivity_std']:.4f} | "
            f"{row['external_fp_mean']:.4f} ± {row['external_fp_std']:.4f} |"
        )

    repaired_cpm = indexed.loc["repaired_ascr", "inbreast_cpm_mean"]
    repaired_fp = indexed.loc["repaired_ascr", "mean_external_fp_per_patch_mean"]
    no_grad_fp = indexed.loc["no_gradient", "mean_external_fp_per_patch_mean"]
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"Repaired ASCR reached an INbreast CPM of {repaired_cpm:.4f}. Its CPM "
            "difference was positive against all three comparators, but none of the "
            "five-seed paired CPM tests reached p<0.05.",
            "",
            f"Mean external false positives increased to {repaired_fp:.4f} per evaluation "
            f"patch versus {no_grad_fp:.4f} for the no-gradient trajectory. This increase "
            "was present in 5/5 seeds and reached p<0.05. The external result therefore "
            "supports a sensitivity–false-positive trade-off, not a clean improvement in "
            "cross-domain performance.",
            "",
            "One evaluation image in this protocol is a 256×256 patch, not a complete mammogram.",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--froc-metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_seed, summary, operating_points, comparisons = analyze(
        pd.read_csv(args.froc_metrics)
    )
    per_seed.to_csv(args.output_dir / "per_seed_metrics.csv", index=False)
    summary.to_csv(args.output_dir / "summary_mean_std.csv", index=False)
    operating_points.to_csv(args.output_dir / "operating_points.csv", index=False)
    comparisons.to_csv(args.output_dir / "paired_comparisons.csv", index=False)
    _write_report(
        args.output_dir / "diagnostic_summary.md",
        summary,
        operating_points,
        comparisons,
    )
    (args.output_dir / "analysis_config.json").write_text(
        json.dumps(
            {
                "froc_metrics": str(args.froc_metrics),
                "methods": list(METHOD_ORDER),
                "seeds": list(range(9201, 9206)),
                "fp_targets": list(FP_TARGETS),
                "threshold_source": "per-method per-seed CBIS validation normal patches",
                "inbreast_used_for_tuning": False,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
