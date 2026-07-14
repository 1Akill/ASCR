#!/usr/bin/env python
"""Evaluate the SHA-locked Paired-ASCR candidate once on frozen CBIS test data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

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
    _threshold_for_fp,
)
from dmgr_medical.evaluation.fp_stratification import load_locked_thresholds


FP_TARGETS = (0.25, 0.5, 1.0, 2.0, 4.0)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_selection_lock(path: Path) -> dict[str, object]:
    lock = json.loads(path.read_text())
    if not lock.get("selection_complete") or lock.get("frozen_test_used"):
        raise ValueError("Selection lock is not a completed validation-only lock")
    models = lock.get("models", [])
    if len(models) != 5 or len({int(item["seed"]) for item in models}) != 5:
        raise ValueError("Selection lock must contain five unique seed checkpoints")
    selected = lock.get("selected", {})
    if set(selected) != {"epsilon_over_255", "pair_delta", "pair_lambda"}:
        raise ValueError("Selection lock has no unique selected configuration")
    for item in models:
        model_path = Path(str(item["run_dir"])) / "paired_ascr" / "model.pt"
        if sha256_file(model_path) != item["model_sha256"]:
            raise ValueError(f"Locked checkpoint hash mismatch: {model_path}")
    inputs = lock.get("inputs", {})
    for key in ("grid_registry", "global_manifest", "positive_manifest", "reference_froc"):
        if sha256_file(Path(str(inputs[key]))) != inputs[f"{key}_sha256"]:
            raise ValueError(f"Locked selection input hash mismatch: {key}")
    return lock


def paired_stats(values: pd.Series) -> dict[str, object]:
    array = values.to_numpy(dtype=np.float64)
    mean = float(array.mean())
    std = float(array.std(ddof=1))
    half = float(stats.t.ppf(0.975, len(array) - 1) * std / np.sqrt(len(array)))
    return {
        "mean": mean,
        "std": std,
        "ci95_lower": mean - half,
        "ci95_upper": mean + half,
        "p_two_sided": float(stats.ttest_1samp(array, 0.0).pvalue),
        "wins": int((array > 0).sum()),
        "ties": int((array == 0).sum()),
        "losses": int((array < 0).sum()),
    }


def _canonical_cpm(frame: pd.DataFrame) -> pd.Series:
    selected = frame[
        frame["group"].eq("ascr")
        & frame["dataset"].eq("cbis_test")
        & frame["dataset_type"].eq("positive")
        & frame["fp_target"].astype(float).isin(FP_TARGETS)
    ]
    counts = selected.groupby("seed")["fp_target"].nunique()
    if len(counts) != 5 or not counts.eq(5).all():
        raise ValueError("Canonical frozen ASCR metrics are incomplete")
    return selected.groupby("seed", sort=True)["sensitivity"].mean()


def _write_report(
    path: Path,
    *,
    selected: dict[str, object],
    per_seed: pd.DataFrame,
    cpm_stats: dict[str, object],
    fp_stats: dict[str, object],
    sensitivity_stats: dict[str, object],
    noninferiority_margin: float,
) -> None:
    passes_noninferiority = cpm_stats["ci95_lower"] > noninferiority_margin
    lines = [
        "# Paired-ASCR v1 frozen CBIS test",
        "",
        "The candidate was SHA-locked before this evaluation. INbreast was not used.",
        "",
        "## Locked configuration",
        "",
        f"- epsilon: {selected['epsilon_over_255']}/255",
        f"- delta: {selected['pair_delta']}",
        f"- lambda: {selected['pair_lambda']}",
        "",
        "## Frozen FROC",
        "",
        f"- Paired-ASCR CPM: {per_seed['cpm'].mean():.6f} +/- {per_seed['cpm'].std(ddof=1):.6f}",
        f"- Canonical ASCR CPM: {per_seed['canonical_ascr_cpm'].mean():.6f} +/- {per_seed['canonical_ascr_cpm'].std(ddof=1):.6f}",
        f"- Paired delta: {cpm_stats['mean']:+.6f}",
        f"- 95% CI: [{cpm_stats['ci95_lower']:+.6f}, {cpm_stats['ci95_upper']:+.6f}]",
        f"- p-value: {cpm_stats['p_two_sided']:.6g}",
        f"- wins/ties/losses: {cpm_stats['wins']}/{cpm_stats['ties']}/{cpm_stats['losses']}",
        f"- noninferiority at {noninferiority_margin:+.3f}: {passes_noninferiority}",
        "",
        "## Fixed canonical-ASCR validation threshold",
        "",
        f"- Paired-ASCR normal FP/patch: {per_seed['fixed_normal_fp_per_patch'].mean():.6f}",
        f"- Canonical ASCR normal FP/patch: {per_seed['canonical_fixed_normal_fp_per_patch'].mean():.6f}",
        f"- FP/patch delta: {fp_stats['mean']:+.6f}",
        f"- FP delta 95% CI: [{fp_stats['ci95_lower']:+.6f}, {fp_stats['ci95_upper']:+.6f}]",
        f"- FP delta p-value: {fp_stats['p_two_sided']:.6g}",
        f"- Paired-ASCR sensitivity: {per_seed['fixed_sensitivity'].mean():.6f}",
        f"- Canonical ASCR sensitivity: {per_seed['canonical_fixed_sensitivity'].mean():.6f}",
        f"- Sensitivity delta: {sensitivity_stats['mean']:+.6f}",
        f"- Sensitivity delta 95% CI: [{sensitivity_stats['ci95_lower']:+.6f}, {sensitivity_stats['ci95_upper']:+.6f}]",
        "",
        "## Per seed",
        "",
        "| Seed | ASCR CPM | Paired CPM | Delta | ASCR fixed FP | Paired fixed FP |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in per_seed.sort_values("seed").iterrows():
        lines.append(
            f"| {int(row['seed'])} | {row['canonical_ascr_cpm']:.4f} | {row['cpm']:.4f} | "
            f"{row['cpm_delta_vs_ascr']:+.4f} | {row['canonical_fixed_normal_fp_per_patch']:.4f} | "
            f"{row['fixed_normal_fp_per_patch']:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-lock", type=Path, required=True)
    parser.add_argument("--test-global-manifest", type=Path, required=True)
    parser.add_argument("--test-positive-manifest", type=Path, required=True)
    parser.add_argument("--reference-validation-froc", type=Path, required=True)
    parser.add_argument("--canonical-frozen-froc", type=Path, required=True)
    parser.add_argument("--canonical-fixed-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--crop-size", type=int, default=80)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--nms-iou", type=float, default=0.3)
    parser.add_argument("--component-filter", choices=("light",), default="light")
    parser.add_argument("--noninferiority-margin", type=float, default=-0.02)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lock = verify_selection_lock(args.selection_lock)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Frozen output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    normal_frame = pd.read_csv(args.test_global_manifest)
    normal_selected = normal_frame[
        normal_frame["kind"].eq("global") & normal_frame["split"].eq("test")
    ]
    if len(normal_selected) != 1136:
        raise ValueError(f"Expected 1136 frozen normal patches, found {len(normal_selected)}")
    positive_frame = pd.read_csv(args.test_positive_manifest)
    if len(positive_frame) != 326 or set(positive_frame["split"].astype(str)) != {"test"}:
        raise ValueError("Expected 326 frozen positive test patches")
    normal_paths = [Path(str(value)) for value in normal_selected["image_path"]]
    reference_validation = pd.read_csv(args.reference_validation_froc)
    seeds = sorted(int(item["seed"]) for item in lock["models"])
    locked_thresholds = load_locked_thresholds(reference_validation, seeds=seeds, fp_target=1.0)
    canonical_frozen = _canonical_cpm(pd.read_csv(args.canonical_frozen_froc))
    canonical_fixed = pd.read_csv(args.canonical_fixed_results)
    canonical_fixed = canonical_fixed[canonical_fixed["group"].eq("ascr")].set_index("seed")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    component_cache: dict[tuple[str, str, int, int], np.ndarray] = {}
    rows: list[dict[str, object]] = []
    froc_rows: list[dict[str, object]] = []
    for item in sorted(lock["models"], key=lambda value: int(value["seed"])):
        seed = int(item["seed"])
        model_path = Path(str(item["run_dir"])) / "paired_ascr" / "model.pt"
        model = _load_model(model_path, device)
        normal = _collect_normal_candidates(
            model, normal_paths, crop_size=args.crop_size, stride=args.stride,
            batch_size=args.batch_size, nms_iou=args.nms_iou,
            component_filter=args.component_filter, component_cache=component_cache, device=device,
        )
        positive = _collect_positive_candidates(
            model, args.test_positive_manifest, crop_size=args.crop_size, stride=args.stride,
            batch_size=args.batch_size, nms_iou=args.nms_iou,
            component_filter=args.component_filter, component_cache=component_cache, device=device,
        )
        sensitivities: list[float] = []
        row: dict[str, object] = {"seed": seed, "model_sha256": item["model_sha256"]}
        for target in FP_TARGETS:
            threshold = _threshold_for_fp(normal, target)
            normal_metrics = _normal_metrics(normal, threshold)
            positive_metrics = _positive_metrics(positive, threshold)
            sensitivities.append(positive_metrics["sensitivity"])
            row[f"sensitivity_fp_{str(target).replace('.', '_')}"] = positive_metrics["sensitivity"]
            froc_rows.extend([
                {"seed": seed, "group": "paired_ascr", "fp_target": target,
                 "dataset": "cbis_test_normal", "dataset_type": "normal", **normal_metrics},
                {"seed": seed, "group": "paired_ascr", "fp_target": target,
                 "dataset": "cbis_test", "dataset_type": "positive", "threshold": threshold, **positive_metrics},
            ])
        fixed_threshold = locked_thresholds[seed]
        fixed_normal = _normal_metrics(normal, fixed_threshold)
        fixed_positive = _positive_metrics(positive, fixed_threshold)
        row.update({
            "cpm": float(np.mean(sensitivities)),
            "canonical_ascr_cpm": float(canonical_frozen.loc[seed]),
            "fixed_threshold": fixed_threshold,
            "fixed_normal_fp_per_patch": fixed_normal["fp_per_image"],
            "fixed_normal_image_fp_rate": fixed_normal["image_fp_rate"],
            "fixed_sensitivity": fixed_positive["sensitivity"],
            "fixed_positive_nonlesion_fp_per_patch": fixed_positive["nonlesion_fp_per_image"],
            "canonical_fixed_normal_fp_per_patch": float(canonical_fixed.loc[seed, "normal_fp_per_image"]),
            "canonical_fixed_sensitivity": float(canonical_fixed.loc[seed, "cbis_test_sensitivity"]),
        })
        rows.append(row)
        print(f"evaluated frozen seed={seed}", flush=True)
    per_seed = pd.DataFrame(rows)
    per_seed["cpm_delta_vs_ascr"] = per_seed["cpm"] - per_seed["canonical_ascr_cpm"]
    per_seed["fixed_fp_delta_vs_ascr"] = (
        per_seed["fixed_normal_fp_per_patch"] - per_seed["canonical_fixed_normal_fp_per_patch"]
    )
    per_seed["fixed_sensitivity_delta_vs_ascr"] = (
        per_seed["fixed_sensitivity"] - per_seed["canonical_fixed_sensitivity"]
    )
    per_seed.to_csv(args.output_dir / "per_seed_metrics.csv", index=False)
    pd.DataFrame(froc_rows).to_csv(args.output_dir / "froc_metrics.csv", index=False)
    cpm_stats = paired_stats(per_seed["cpm_delta_vs_ascr"])
    fp_stats = paired_stats(per_seed["fixed_fp_delta_vs_ascr"])
    sensitivity_stats = paired_stats(per_seed["fixed_sensitivity_delta_vs_ascr"])
    summary = {"cpm_delta": {**cpm_stats, "noninferiority_margin": args.noninferiority_margin,
                              "passes_noninferiority": cpm_stats["ci95_lower"] > args.noninferiority_margin},
               "fixed_fp_delta": fp_stats,
               "fixed_sensitivity_delta": sensitivity_stats, "frozen_test_used": True}
    (args.output_dir / "statistical_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_report(args.output_dir / "report.md", selected=lock["selected"], per_seed=per_seed,
                  cpm_stats=cpm_stats, fp_stats=fp_stats, sensitivity_stats=sensitivity_stats,
                  noninferiority_margin=args.noninferiority_margin)
    provenance = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "selection_lock_sha256": sha256_file(args.selection_lock),
        "test_global_manifest_sha256": sha256_file(args.test_global_manifest),
        "test_positive_manifest_sha256": sha256_file(args.test_positive_manifest),
        "device_resolved": str(device),
        "normal_images": len(normal_selected),
        "positive_images": len(positive_frame),
        "frozen_test_used": True,
        "inbreast_used": False,
    }
    (args.output_dir / "config.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    print(f"Saved frozen Paired-ASCR evaluation: {args.output_dir}")


if __name__ == "__main__":
    main()
