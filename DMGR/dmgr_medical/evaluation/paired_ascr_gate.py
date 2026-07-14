"""Validation-only gate for Paired-ASCR against the canonical ASCR baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from dmgr_medical.evaluation.froc import (
    _collect_normal_candidates,
    _collect_positive_candidates,
    _load_model,
    _normal_metrics,
    _positive_metrics,
    _seed_from_run_dir,
)
from dmgr_medical.evaluation.fp_stratification import load_locked_thresholds


DEFAULT_PAIRED_GROUPS = ("paired_lambda0", "paired_ascr")
FP_TARGETS = (0.25, 0.5, 1.0, 2.0, 4.0)


def _require_validation_manifest(path: Path, *, positive: bool) -> None:
    frame = pd.read_csv(path)
    required = {"image_path", "mask_path"} if positive else {"kind", "split", "image_path"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest {path} is missing columns: {sorted(missing)}")
    if positive and "split" in frame.columns:
        splits = set(frame["split"].dropna().astype(str))
        if splits != {"val"}:
            raise ValueError(f"Positive manifest must be validation-only; found splits={sorted(splits)}")


def _paired_run_map(
    run_dirs: list[Path], seeds: list[int], *, groups: tuple[str, str] = DEFAULT_PAIRED_GROUPS,
) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for run_dir in run_dirs:
        seed = _seed_from_run_dir(run_dir)
        if seed in result:
            raise ValueError(f"Duplicate paired run for seed {seed}")
        for group in groups:
            if not (run_dir / group / "model.pt").is_file():
                raise FileNotFoundError(run_dir / group / "model.pt")
        result[seed] = run_dir
    if set(result) != set(seeds):
        raise ValueError(f"Paired seeds {sorted(result)} do not match reference seeds {seeds}")
    return result


def _reference_fixed_rows(
    frame: pd.DataFrame,
    *,
    seeds: list[int],
    fp_target: float,
    positive_dataset: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for seed in seeds:
        common = (
            frame["seed"].astype(int).eq(seed)
            & frame["group"].eq("ascr")
            & np.isclose(frame["fp_target"].astype(float), fp_target)
        )
        normal = frame[common & frame["dataset_type"].eq("normal")]
        positive = frame[
            common
            & frame["dataset_type"].eq("positive")
            & frame["dataset"].eq(positive_dataset)
        ]
        if len(normal) != 1 or len(positive) != 1:
            raise ValueError(
                f"Expected one canonical ASCR normal and positive row for seed={seed}, "
                f"found normal={len(normal)}, positive={len(positive)}"
            )
        n, p = normal.iloc[0], positive.iloc[0]
        rows.append(
            {
                "seed": seed,
                "group": "ascr",
                "threshold_source": f"canonical ASCR validation at {fp_target:g} FP/patch",
                "fixed_threshold": float(n["threshold"]),
                "normal_images": int(n["normal_images"]),
                "positive_images": int(p["positive_images"]),
                "sensitivity": float(p["sensitivity"]),
                "normal_fp_per_patch": float(n["fp_per_image"]),
                "normal_image_fp_rate": float(n["image_fp_rate"]),
                "positive_nonlesion_fp_per_patch": float(p["nonlesion_fp_per_image"]),
            }
        )
    return rows


def _extract_cpm(
    frame: pd.DataFrame,
    *,
    group: str,
    dataset: str,
) -> pd.Series:
    selected = frame[
        frame["group"].eq(group)
        & frame["dataset_type"].eq("positive")
        & frame["dataset"].eq(dataset)
        & frame["fp_target"].astype(float).isin(FP_TARGETS)
    ].copy()
    counts = selected.groupby("seed")["fp_target"].nunique()
    bad = counts[counts != len(FP_TARGETS)]
    if not bad.empty:
        raise ValueError(f"Incomplete CPM points for {group}: {bad.to_dict()}")
    return selected.groupby("seed", sort=True)["sensitivity"].mean().rename(group)


def build_cpm_table(
    reference_froc: pd.DataFrame,
    paired_froc: pd.DataFrame,
    *,
    reference_dataset: str,
    paired_dataset: str,
    lambda0_group: str = "paired_lambda0",
    paired_group: str = "paired_ascr",
) -> pd.DataFrame:
    columns = [
        _extract_cpm(reference_froc, group="ascr", dataset=reference_dataset),
        _extract_cpm(paired_froc, group=lambda0_group, dataset=paired_dataset).rename("paired_lambda0"),
        _extract_cpm(paired_froc, group=paired_group, dataset=paired_dataset).rename("paired_ascr"),
    ]
    result = pd.concat(columns, axis=1, join="inner").reset_index()
    if len(result) < 2:
        raise ValueError("At least two matched seeds are required")
    result["paired_ascr_minus_ascr"] = result["paired_ascr"] - result["ascr"]
    result["paired_ascr_minus_lambda0"] = result["paired_ascr"] - result["paired_lambda0"]
    result["paired_lambda0_minus_ascr"] = result["paired_lambda0"] - result["ascr"]
    return result


def paired_summary(values: pd.Series, *, margin: float) -> dict[str, object]:
    array = values.to_numpy(dtype=np.float64)
    n = len(array)
    mean = float(array.mean())
    std = float(array.std(ddof=1))
    sem = std / np.sqrt(n)
    critical = float(stats.t.ppf(0.975, n - 1))
    lower, upper = mean - critical * sem, mean + critical * sem
    test = stats.ttest_1samp(array, popmean=0.0)
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
        "p_two_sided": float(test.pvalue),
        "wins": int((array > 0).sum()),
        "ties": int((array == 0).sum()),
        "losses": int((array < 0).sum()),
        "noninferiority_margin": float(margin),
        "passes_noninferiority": bool(lower > margin),
    }


def fixed_threshold_summary(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "sensitivity",
        "normal_fp_per_patch",
        "normal_image_fp_rate",
        "positive_nonlesion_fp_per_patch",
    ]
    summary = frame.groupby("group", sort=False)[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(parts) for parts in summary.columns]
    return summary.reset_index()


def write_gate_report(
    output: Path,
    *,
    cpm: pd.DataFrame,
    fixed: pd.DataFrame,
    comparison: dict[str, object],
) -> None:
    means = cpm[["ascr", "paired_lambda0", "paired_ascr"]].agg(["mean", "std"])
    fixed_summary = fixed_threshold_summary(fixed).set_index("group")
    fp_delta = (
        fixed_summary.loc["paired_ascr", "normal_fp_per_patch_mean"]
        - fixed_summary.loc["ascr", "normal_fp_per_patch_mean"]
    )
    lines = [
        "# Paired-ASCR validation gate",
        "",
        "This report uses CBIS validation only. Frozen test and INbreast were not used.",
        "",
        "## CPM",
        "",
        "| Group | Mean | SD |",
        "| --- | ---: | ---: |",
    ]
    for group in ("ascr", "paired_lambda0", "paired_ascr"):
        lines.append(f"| {group} | {means.loc['mean', group]:.6f} | {means.loc['std', group]:.6f} |")
    lines += [
        "",
        "## Primary comparison",
        "",
        f"- Paired-ASCR minus canonical ASCR: {comparison['mean']:+.6f}.",
        f"- Seed-level 95% CI: [{comparison['ci95_lower']:+.6f}, {comparison['ci95_upper']:+.6f}].",
        f"- Two-sided paired p-value: {comparison['p_two_sided']:.6g}.",
        f"- Wins/ties/losses: {comparison['wins']}/{comparison['ties']}/{comparison['losses']}.",
        f"- Noninferiority at {comparison['noninferiority_margin']:+.3f}: {comparison['passes_noninferiority']}.",
        "",
        "## Fixed canonical-ASCR threshold (1 FP/patch on validation)",
        "",
        "| Group | Sensitivity | Normal FP/patch | Normal image FP rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for group in ("ascr", "paired_lambda0", "paired_ascr"):
        row = fixed_summary.loc[group]
        lines.append(
            f"| {group} | {row['sensitivity_mean']:.6f} | "
            f"{row['normal_fp_per_patch_mean']:.6f} | {row['normal_image_fp_rate_mean']:.6f} |"
        )
    lines += [
        "",
        f"Paired-ASCR fixed-threshold normal FP/patch delta versus canonical ASCR: {fp_delta:+.6f}.",
        "",
    ]
    output.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--positive-manifest", type=Path, required=True)
    parser.add_argument("--reference-froc", type=Path, required=True)
    parser.add_argument("--paired-froc", type=Path, required=True)
    parser.add_argument("--paired-run-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-dataset", default="real_lesion_val")
    parser.add_argument("--paired-dataset", default="cbis_val")
    parser.add_argument("--lambda0-group", default="paired_lambda0")
    parser.add_argument("--paired-group", default="paired_ascr")
    parser.add_argument("--normal-split", choices=("val",), default="val")
    parser.add_argument("--fp-target", type=float, choices=(1.0,), default=1.0)
    parser.add_argument("--noninferiority-margin", type=float, default=-0.02)
    parser.add_argument("--crop-size", type=int, default=80)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--nms-iou", type=float, default=0.3)
    parser.add_argument("--component-filter", choices=("light",), default="light")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _require_validation_manifest(args.global_manifest, positive=False)
    _require_validation_manifest(args.positive_manifest, positive=True)
    reference = pd.read_csv(args.reference_froc)
    paired = pd.read_csv(args.paired_froc)
    seeds = sorted(reference[reference["group"].eq("ascr")]["seed"].astype(int).unique())
    if not seeds:
        raise ValueError("No canonical ASCR seeds found")
    thresholds = load_locked_thresholds(reference, seeds=seeds, fp_target=args.fp_target)
    source_groups = (args.lambda0_group, args.paired_group)
    if args.lambda0_group == args.paired_group:
        raise ValueError("lambda-zero and paired group names must differ")
    run_map = _paired_run_map(args.paired_run_dir, seeds, groups=source_groups)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    normal_frame = pd.read_csv(args.global_manifest)
    normal_paths = [
        Path(str(value))
        for value in normal_frame[
            normal_frame["kind"].eq("global") & normal_frame["split"].eq(args.normal_split)
        ]["image_path"]
    ]
    if not normal_paths:
        raise ValueError("No validation normal patches found")

    rows = _reference_fixed_rows(
        reference,
        seeds=seeds,
        fp_target=args.fp_target,
        positive_dataset=args.reference_dataset,
    )
    component_cache: dict[tuple[str, str, int, int], np.ndarray] = {}
    for seed in seeds:
        threshold = thresholds[seed]
        for source_group, report_group in zip(source_groups, DEFAULT_PAIRED_GROUPS):
            model = _load_model(run_map[seed] / source_group / "model.pt", device)
            normal_candidates = _collect_normal_candidates(
                model,
                normal_paths,
                crop_size=args.crop_size,
                stride=args.stride,
                batch_size=args.batch_size,
                nms_iou=args.nms_iou,
                component_filter=args.component_filter,
                component_cache=component_cache,
                device=device,
            )
            positive_candidates = _collect_positive_candidates(
                model,
                args.positive_manifest,
                crop_size=args.crop_size,
                stride=args.stride,
                batch_size=args.batch_size,
                nms_iou=args.nms_iou,
                component_filter=args.component_filter,
                component_cache=component_cache,
                device=device,
            )
            normal_metrics = _normal_metrics(normal_candidates, threshold)
            positive_metrics = _positive_metrics(positive_candidates, threshold)
            rows.append(
                {
                    "seed": seed,
                    "group": report_group,
                    "threshold_source": f"canonical ASCR validation at {args.fp_target:g} FP/patch",
                    "fixed_threshold": threshold,
                    "normal_images": int(normal_metrics["normal_images"]),
                    "positive_images": int(positive_metrics["positive_images"]),
                    "sensitivity": positive_metrics["sensitivity"],
                    "normal_fp_per_patch": normal_metrics["fp_per_image"],
                    "normal_image_fp_rate": normal_metrics["image_fp_rate"],
                    "positive_nonlesion_fp_per_patch": positive_metrics["nonlesion_fp_per_image"],
                }
            )
            print(
                f"evaluated seed={seed} group={source_group} threshold={threshold:.8f}",
                flush=True,
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fixed = pd.DataFrame(rows).sort_values(["seed", "group"])
    fixed.to_csv(args.output_dir / "fixed_threshold_per_seed.csv", index=False)
    fixed_threshold_summary(fixed).to_csv(args.output_dir / "fixed_threshold_summary.csv", index=False)
    cpm = build_cpm_table(
        reference,
        paired,
        reference_dataset=args.reference_dataset,
        paired_dataset=args.paired_dataset,
        lambda0_group=args.lambda0_group,
        paired_group=args.paired_group,
    )
    cpm.to_csv(args.output_dir / "cpm_per_seed.csv", index=False)
    comparison = paired_summary(cpm["paired_ascr_minus_ascr"], margin=args.noninferiority_margin)
    (args.output_dir / "gate_summary.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
    write_gate_report(args.output_dir / "diagnostic_summary.md", cpm=cpm, fixed=fixed, comparison=comparison)
    (args.output_dir / "config.json").write_text(
        json.dumps({**vars(args), "paired_run_dir": [str(path) for path in args.paired_run_dir], "seeds": seeds,
                    "device_resolved": str(device), "frozen_test_used": False}, indent=2, sort_keys=True, default=str) + "\n"
    )
    print(f"Saved Paired-ASCR validation gate: {args.output_dir}")


if __name__ == "__main__":
    main()
