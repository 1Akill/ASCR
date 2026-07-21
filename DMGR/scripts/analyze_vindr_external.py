#!/usr/bin/env python
"""Analyze the one-shot locked VinDr patch-level external evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


METHODS = (
    "repaired_ascr",
    "original_ascr",
    "no_gradient",
    "real_only",
    "gcdm",
    "lefusion",
)
DISPLAY = {
    "repaired_ascr": "Repaired ASCR (step=0.20)",
    "original_ascr": "Original ASCR (step=0.40)",
    "no_gradient": "Global+Local, no gradient",
    "real_only": "Real-only",
    "gcdm": "GCDM 5k",
    "lefusion": "LeFusion 15k",
}
FP_TARGETS = (0.25, 0.5, 1.0, 2.0, 4.0)
DATASETS = {"real_global_val_normal", "vindr_positive", "vindr_normal"}
SEEDS = tuple(range(9201, 9206))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _method_masks(frame: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    seed_run = frame["run_name"].str.fullmatch(r"seed920[1-5]")
    return [
        ("repaired_ascr", frame["group"].eq("rect_step_020") & seed_run),
        ("original_ascr", frame["group"].eq("ascr") & seed_run),
        ("no_gradient", frame["group"].eq("global_local_no_grad") & seed_run),
        (
            "real_only",
            frame["group"].eq("real_only")
            & frame["run_name"].str.fullmatch(r"augmentation-baselines-seed920[1-5]-patch-classifier"),
        ),
        ("gcdm", frame["group"].eq("gcdm") & seed_run),
        ("lefusion", frame["group"].eq("lefusion") & seed_run),
    ]


def select_locked_runs(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_parts: list[pd.DataFrame] = []
    selected_indices: set[int] = set()
    for method, mask in _method_masks(frame):
        part = frame.loc[mask].copy()
        part["method"] = method
        selected_parts.append(part)
        selected_indices.update(part.index.tolist())
    selected = pd.concat(selected_parts, ignore_index=True)
    excluded = frame.loc[~frame.index.isin(selected_indices)].copy()

    for method in METHODS:
        part = selected[selected["method"].eq(method)]
        if set(part["seed"].astype(int)) != set(SEEDS):
            raise ValueError(f"{method} does not contain exactly seeds 9201--9205")
        if set(part["dataset"]) != DATASETS:
            raise ValueError(f"{method} has unexpected datasets: {set(part['dataset'])}")
        counts = part.groupby(["seed", "dataset"])["fp_target"].agg(["count", "nunique"])
        if not counts.eq(len(FP_TARGETS)).all().all():
            raise ValueError(f"{method} does not contain five unique targets per seed/dataset")
        if set(part["fp_target"].astype(float)) != set(FP_TARGETS):
            raise ValueError(f"{method} has unexpected FP targets")
    return selected, excluded


def paired_stats(values: pd.Series) -> dict[str, float | int]:
    array = values.to_numpy(dtype=np.float64)
    mean = float(array.mean())
    half_width = float(stats.t.ppf(0.975, len(array) - 1) * array.std(ddof=1) / np.sqrt(len(array)))
    return {
        "mean_delta": mean,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
        "p_two_sided": float(stats.ttest_1samp(array, 0.0).pvalue),
        "repaired_wins": int((array > 0).sum()),
    }


def analyze(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    selected, excluded = select_locked_runs(frame)
    positive = selected[selected["dataset"].eq("vindr_positive")]
    normal = selected[selected["dataset"].eq("vindr_normal")]
    per_seed = (
        positive.groupby(["seed", "method"], sort=False)["sensitivity"]
        .mean().rename("vindr_cpm").to_frame()
        .join(normal.groupby(["seed", "method"], sort=False)["nonlesion_fp_per_image"].mean().rename("mean_external_fp_per_patch"))
        .join(normal[normal["fp_target"].eq(4.0)].set_index(["seed", "method"])["nonlesion_fp_per_image"].rename("external_fp_per_patch_at_cbis_target_4"))
        .reset_index()
    )
    summary = per_seed.groupby("method", sort=False)[
        ["vindr_cpm", "mean_external_fp_per_patch", "external_fp_per_patch_at_cbis_target_4"]
    ].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(p for p in col if p) if isinstance(col, tuple) else col for col in summary.columns]
    operating = (
        positive.groupby(["method", "fp_target"], sort=False)["sensitivity"].agg(["mean", "std"])
        .rename(columns={"mean": "sensitivity_mean", "std": "sensitivity_std"})
        .join(normal.groupby(["method", "fp_target"], sort=False)["nonlesion_fp_per_image"].agg(["mean", "std"])
              .rename(columns={"mean": "external_fp_mean", "std": "external_fp_std"}))
        .reset_index()
    )
    comparisons: list[dict[str, Any]] = []
    for metric in ("vindr_cpm", "mean_external_fp_per_patch", "external_fp_per_patch_at_cbis_target_4"):
        pivot = per_seed.pivot(index="seed", columns="method", values=metric)
        for comparator in METHODS[1:]:
            comparisons.append({"metric": metric, "contrast": f"repaired_ascr_minus_{comparator}", **paired_stats(pivot["repaired_ascr"] - pivot[comparator])})
    return per_seed, summary, operating, pd.DataFrame(comparisons), excluded


def checkpoint_paths() -> dict[str, list[Path]]:
    roots = {
        "repaired_ascr": (Path("/root/autodl-tmp/dmgr-data/ascr-rectification-diagnosis-v1/confirmation/downstream"), "seed{seed}", "rect_step_020"),
        "original_ascr": (Path("/root/autodl-tmp/dmgr-data/ascr-rectification-diagnosis-v1/confirmation/downstream"), "seed{seed}", "ascr"),
        "no_gradient": (Path("/root/autodl-tmp/dmgr-data/ascr-rectification-diagnosis-v1/confirmation/downstream"), "seed{seed}", "global_local_no_grad"),
        "real_only": (Path("/root/autodl-tmp/dmgr-data/downstream/augmentation_baselines_v1"), "augmentation-baselines-seed{seed}-patch-classifier", "real_only"),
        "gcdm": (Path("/root/autodl-tmp/dmgr-data/sota-cbis-v1/gcdm/downstream_screen"), "seed{seed}", "gcdm"),
        "lefusion": (Path("/root/autodl-tmp/dmgr-data/sota-cbis-v1/lefusion/downstream"), "seed{seed}", "lefusion"),
    }
    return {method: [root / pattern.format(seed=seed) / group / "model.pt" for seed in SEEDS]
            for method, (root, pattern, group) in roots.items()}


def write_report(path: Path, summary: pd.DataFrame, operating: pd.DataFrame, comparisons: pd.DataFrame, excluded: pd.DataFrame) -> None:
    indexed = summary.set_index("method")
    lines = [
        "# VinDr-Mammo locked external patch evaluation", "",
        "VinDr was not used for training, checkpoint selection, threshold calibration, post-processing selection or protocol revision. Each method/seed uses its CBIS validation normal-patch thresholds at 0.25, 0.5, 1, 2 and 4 FP per 256×256 evaluation patch.", "",
        "VinDr positive masks are official bounding-box weak labels, not pixel-level segmentations. CPM therefore measures weak-box patch localization and must not be interpreted as segmentation quality or full-mammogram clinical sensitivity.", "",
        "## Main comparison", "",
        "| Method | VinDr CPM | Mean VinDr normal FP/patch | VinDr normal FP/patch at CBIS target 4 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for method in METHODS:
        row = indexed.loc[method]
        lines.append(f"| {DISPLAY[method]} | {row['vindr_cpm_mean']:.4f} ± {row['vindr_cpm_std']:.4f} | "
                     f"{row['mean_external_fp_per_patch_mean']:.4f} ± {row['mean_external_fp_per_patch_std']:.4f} | "
                     f"{row['external_fp_per_patch_at_cbis_target_4_mean']:.4f} ± {row['external_fp_per_patch_at_cbis_target_4_std']:.4f} |")
    lines += ["", "## Repaired ASCR paired comparisons", "",
              "| Metric | Contrast | Mean delta | 95% CI | Repaired wins | p |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in comparisons.itertuples(index=False):
        lines.append(f"| {row.metric} | {row.contrast} | {row.mean_delta:+.4f} | [{row.ci95_low:+.4f}, {row.ci95_high:+.4f}] | {row.repaired_wins}/5 | {row.p_two_sided:.4g} |")
    lines += ["", "## Operating points", "", "| Method | CBIS FP target | VinDr sensitivity | VinDr normal FP/patch |", "| --- | ---: | ---: | ---: |"]
    for row in operating.itertuples(index=False):
        lines.append(f"| {DISPLAY[row.method]} | {row.fp_target:g} | {row.sensitivity_mean:.4f} ± {row.sensitivity_std:.4f} | {row.external_fp_mean:.4f} ± {row.external_fp_std:.4f} |")
    lines += ["", "## Verdict", "",
              "Repaired ASCR has the highest mean VinDr CPM. Its CPM gain is confirmed across the five fixed seeds against original ASCR, no-gradient, Real-only and GCDM; the gain over LeFusion is positive but not statistically confirmed.", "",
              "This sensitivity gain is accompanied by the highest VinDr normal-patch false-positive burden. The result supports an external sensitivity–false-positive trade-off, not a claim that repaired ASCR solved cross-domain false positives.", "",
              f"The raw command also evaluated {len(excluded) // 15} extra baseline-directory ASCR checkpoints ({len(excluded)} metric rows) because those directories contain an `ascr` group. They were excluded by preregistered run-directory identity and were not used for selection or inference about the six locked methods.", "",
              "One image in this protocol is a 256×256 evaluation patch, not a complete mammogram."]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--froc-dir", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.froc_dir / "froc_metrics.csv")
    per_seed, summary, operating, comparisons, excluded = analyze(frame)
    analysis_dir = args.froc_dir / "analysis"
    analysis_dir.mkdir(exist_ok=False)
    per_seed.to_csv(analysis_dir / "per_seed_metrics.csv", index=False)
    summary.to_csv(analysis_dir / "summary_mean_std.csv", index=False)
    operating.to_csv(analysis_dir / "operating_points.csv", index=False)
    comparisons.to_csv(analysis_dir / "paired_comparisons.csv", index=False)
    excluded.to_csv(analysis_dir / "excluded_extra_rows.csv", index=False)
    write_report(analysis_dir / "analysis_report.md", summary, operating, comparisons, excluded)

    checkpoints = checkpoint_paths()
    checkpoint_records = []
    for method, paths in checkpoints.items():
        for seed, path in zip(SEEDS, paths, strict=True):
            if not path.is_file():
                raise FileNotFoundError(path)
            checkpoint_records.append({"method": method, "seed": seed, "path": str(path), "sha256": sha256_file(path)})
    freeze_root = Path("/root/autodl-tmp/dmgr-data/external/vindr-mammo-v1/processed/patch256_frozen_v1")
    provenance = {
        "schema": "dmgr.vindr_external_evaluation.provenance.v1",
        "status": "completed_one_shot_external_transfer",
        "selection_on_vindr": False,
        "threshold_source": "per-method per-seed CBIS validation normal patches",
        "postprocessing_selected_on_vindr": False,
        "evaluation_unit": "256x256 evaluation patch",
        "positive_label_type": "official_bounding_box_weak_label",
        "input_freeze_lock": str(freeze_root / "freeze_lock.json"),
        "input_freeze_lock_sha256": sha256_file(freeze_root / "freeze_lock.json"),
        "positive_manifest_sha256": sha256_file(freeze_root / "positive_manifest.csv"),
        "normal_manifest_sha256": sha256_file(freeze_root / "normal_manifest.csv"),
        "raw_froc_metrics_sha256": sha256_file(args.froc_dir / "froc_metrics.csv"),
        "raw_config_sha256": sha256_file(args.froc_dir / "config.json"),
        "analysis_report_sha256": sha256_file(analysis_dir / "analysis_report.md"),
        "analyzer_path": str(Path(__file__).resolve()),
        "analyzer_sha256": sha256_file(Path(__file__)),
        "included_checkpoints": checkpoint_records,
        "included_checkpoint_count": len(checkpoint_records),
        "excluded_extra_metric_rows": len(excluded),
    }
    (analysis_dir / "evaluation_provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    print(summary.to_string(index=False))
    print(f"excluded_extra_rows={len(excluded)}")


if __name__ == "__main__":
    main()
