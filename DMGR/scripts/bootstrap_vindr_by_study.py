#!/usr/bin/env python
"""Bootstrap locked VinDr CPM and normal-FP contrasts by intact study."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.evaluation.final_metrics import paired_patient_bootstrap


METHODS = ("repaired_ascr", "original_ascr", "no_gradient", "real_only")
COMPARISONS = ("real_only", "original_ascr", "no_gradient")
FP_TARGETS = (0.25, 0.5, 1.0, 2.0, 4.0)
SEEDS = tuple(range(9201, 9206))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in frame.itertuples(index=False, name=None):
        values = [f"{value:.6f}" if isinstance(value, float) else str(value) for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def select_details(frame: pd.DataFrame) -> pd.DataFrame:
    seed_run = frame["run_name"].str.fullmatch(r"seed920[1-5]")
    masks = [
        ("repaired_ascr", frame["group"].eq("rect_step_020") & seed_run),
        ("original_ascr", frame["group"].eq("ascr") & seed_run),
        ("no_gradient", frame["group"].eq("global_local_no_grad") & seed_run),
        (
            "real_only",
            frame["group"].eq("real_only")
            & frame["run_name"].str.fullmatch(r"augmentation-baselines-seed920[1-5]-patch-classifier"),
        ),
    ]
    parts = []
    for method, mask in masks:
        part = frame.loc[mask].copy()
        part["method"] = method
        parts.append(part)
    selected = pd.concat(parts, ignore_index=True)
    if set(selected["method"]) != set(METHODS):
        raise ValueError("locked VinDr methods are incomplete")
    for method in METHODS:
        part = selected[selected["method"].eq(method)]
        if set(part["seed"].astype(int)) != set(SEEDS):
            raise ValueError(f"{method} does not contain five locked seeds")
        if set(part["fp_target"].astype(float)) != set(FP_TARGETS):
            raise ValueError(f"{method} does not contain five locked FP targets")
    return selected


def clustered_metric_bootstrap(
    frame: pd.DataFrame,
    *,
    value_column: str,
    reference: str,
    comparisons: tuple[str, ...],
    replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resample studies and average a patch metric over seeds and FP targets."""
    required = {"method", "seed", "fp_target", "patient_id", "sample_id", value_column}
    if missing := required - set(frame.columns):
        raise ValueError(f"study bootstrap input missing columns: {sorted(missing)}")
    methods = (reference, *comparisons)
    selected = frame[frame["method"].isin(methods)].copy()
    studies = sorted(selected["patient_id"].astype(str).unique())
    seeds = sorted(selected["seed"].astype(int).unique())
    targets = sorted(selected["fp_target"].astype(float).unique())
    if seeds != list(SEEDS) or targets != list(FP_TARGETS):
        raise ValueError("study bootstrap seed/target grid is incomplete")
    study_index = {value: index for index, value in enumerate(studies)}
    seed_index = {value: index for index, value in enumerate(seeds)}
    target_index = {value: index for index, value in enumerate(targets)}
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, np.ndarray] = {}
    expected_samples: set[str] | None = None
    for method in methods:
        part = selected[selected["method"].eq(method)]
        sample_ids = set(part["sample_id"].astype(str))
        if expected_samples is None:
            expected_samples = sample_ids
        elif sample_ids != expected_samples:
            raise ValueError(f"{method} does not share the frozen samples")
        values = np.zeros((len(seeds), len(targets), len(studies)), dtype=np.float64)
        n = np.zeros_like(values)
        grouped = part.groupby(["seed", "fp_target", "patient_id"], sort=False)[value_column].agg(["sum", "count"])
        for (model_seed, target, study), row in grouped.iterrows():
            index = (seed_index[int(model_seed)], target_index[float(target)], study_index[str(study)])
            values[index] = float(row["sum"])
            n[index] = float(row["count"])
        if np.any(n == 0):
            raise ValueError(f"{method} has missing seed/target/study cells")
        sums[method], counts[method] = values, n

    point = {method: float((sums[method].sum(2) / counts[method].sum(2)).mean()) for method in methods}
    rng = np.random.default_rng(seed)
    boot = {method: np.empty(replicates, dtype=np.float64) for method in methods}
    study_count = len(studies)
    for start in range(0, replicates, 500):
        stop = min(start + 500, replicates)
        draws = rng.integers(0, study_count, size=(stop - start, study_count))
        weights = np.zeros((stop - start, study_count), dtype=np.float64)
        rows = np.arange(stop - start)[:, None]
        np.add.at(weights, (rows, draws), 1.0)
        for method in methods:
            numerators = np.einsum("bp,stp->bst", weights, sums[method])
            denominators = np.einsum("bp,stp->bst", weights, counts[method])
            boot[method][start:stop] = (numerators / denominators).mean(axis=(1, 2))

    method_rows = [{
        "method": method,
        "studies": study_count,
        "point_estimate": point[method],
        "bootstrap_ci95_low": float(np.quantile(boot[method], 0.025)),
        "bootstrap_ci95_high": float(np.quantile(boot[method], 0.975)),
        "bootstrap_replicates": replicates,
    } for method in methods]
    comparison_rows = []
    for comparator in comparisons:
        difference = boot[reference] - boot[comparator]
        comparison_rows.append({
            "contrast": f"{reference}_minus_{comparator}",
            "point_delta": point[reference] - point[comparator],
            "study_bootstrap_ci95_low": float(np.quantile(difference, 0.025)),
            "study_bootstrap_ci95_high": float(np.quantile(difference, 0.975)),
            "bootstrap_probability_delta_gt_0": float(np.mean(difference > 0)),
            "studies": study_count,
            "bootstrap_replicates": replicates,
        })
    return pd.DataFrame(method_rows), pd.DataFrame(comparison_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20_260_721)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"bootstrap output already exists: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    selected = select_details(pd.read_csv(args.details))
    positive = selected[selected["dataset"].eq("vindr_positive")].copy()
    normal = selected[selected["dataset"].eq("vindr_normal")].copy()
    if positive["patient_id"].nunique() != 54 or normal["patient_id"].nunique() != 200:
        raise ValueError("frozen VinDr study counts changed")

    per_seed, cpm_methods, cpm_comparisons = paired_patient_bootstrap(
        positive,
        methods=METHODS,
        reference="repaired_ascr",
        comparisons=COMPARISONS,
        replicates=args.replicates,
        seed=args.seed,
    )
    fp_methods, fp_comparisons = clustered_metric_bootstrap(
        normal,
        value_column="nonlesion_fp",
        reference="repaired_ascr",
        comparisons=("real_only",),
        replicates=args.replicates,
        seed=args.seed + 1,
    )
    per_seed.to_csv(args.output_dir / "per_seed_cpm.csv", index=False)
    cpm_methods.to_csv(args.output_dir / "study_bootstrap_cpm_methods.csv", index=False)
    cpm_comparisons.to_csv(args.output_dir / "study_bootstrap_cpm_comparisons.csv", index=False)
    fp_methods.to_csv(args.output_dir / "study_bootstrap_normal_fp_methods.csv", index=False)
    fp_comparisons.to_csv(args.output_dir / "study_bootstrap_normal_fp_comparison.csv", index=False)
    config = {
        "schema": "dmgr.vindr_study_bootstrap.v1",
        "details": str(args.details.resolve()),
        "details_sha256": sha256_file(args.details),
        "bootstrap_unit": "study",
        "positive_studies": 54,
        "normal_studies": 200,
        "replicates": args.replicates,
        "seed_cpm": args.seed,
        "seed_normal_fp": args.seed + 1,
        "checkpoint_seeds": list(SEEDS),
        "fp_targets": list(FP_TARGETS),
        "conditional_on_fixed_checkpoints": True,
        "vindr_used_for_selection": False,
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    lines = [
        "# VinDr study-level bootstrap", "",
        "Studies were resampled as intact clusters. Intervals are conditional on the five fixed detector checkpoints and do not include retraining uncertainty.", "",
        "## CPM contrasts", "", markdown_table(cpm_comparisons), "",
        "## Normal FP/patch contrast", "", markdown_table(fp_comparisons), "",
    ]
    (args.output_dir / "report.md").write_text("\n".join(lines))
    print(cpm_comparisons.to_string(index=False))
    print(fp_comparisons.to_string(index=False))


if __name__ == "__main__":
    main()
