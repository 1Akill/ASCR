#!/usr/bin/env python
"""Evaluate and select the locked Paired-ASCR grid on CBIS validation only."""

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


def canonical_cpm(frame: pd.DataFrame, *, dataset: str) -> pd.Series:
    selected = frame[
        frame["group"].eq("ascr")
        & frame["dataset_type"].eq("positive")
        & frame["dataset"].eq(dataset)
        & frame["fp_target"].astype(float).isin(FP_TARGETS)
    ]
    counts = selected.groupby("seed")["fp_target"].nunique()
    if len(counts) != 5 or not counts.eq(len(FP_TARGETS)).all():
        raise ValueError(f"Canonical ASCR CPM is incomplete: {counts.to_dict()}")
    return selected.groupby("seed", sort=True)["sensitivity"].mean()


def paired_ci(values: pd.Series, *, margin: float) -> dict[str, float | int | bool]:
    array = values.to_numpy(dtype=np.float64)
    if len(array) < 2:
        raise ValueError("At least two seeds are required")
    mean = float(array.mean())
    std = float(array.std(ddof=1))
    half_width = float(stats.t.ppf(0.975, len(array) - 1) * std / np.sqrt(len(array)))
    return {
        "cpm_delta_mean": mean,
        "cpm_delta_std": std,
        "cpm_delta_ci95_lower": mean - half_width,
        "cpm_delta_ci95_upper": mean + half_width,
        "cpm_delta_p_two_sided": float(stats.ttest_1samp(array, 0.0).pvalue),
        "wins": int((array > 0).sum()),
        "ties": int((array == 0).sum()),
        "losses": int((array < 0).sum()),
        "passes_noninferiority": bool(mean - half_width > margin),
    }


def summarize_configs(per_seed: pd.DataFrame, *, margin: float) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    keys = ["epsilon_over_255", "pair_delta", "pair_lambda"]
    for values, group in per_seed.groupby(keys, sort=True):
        epsilon, delta, pair_lambda = values
        if len(group) != 5 or group["seed"].nunique() != 5:
            raise ValueError(f"Configuration {values} does not have five unique seeds")
        comparison = paired_ci(group["cpm_delta_vs_ascr"], margin=margin)
        rows.append(
            {
                "epsilon_over_255": int(epsilon),
                "pair_delta": float(delta),
                "pair_lambda": float(pair_lambda),
                "cpm_mean": float(group["cpm"].mean()),
                "cpm_std": float(group["cpm"].std(ddof=1)),
                **comparison,
                "fixed_sensitivity_mean": float(group["fixed_sensitivity"].mean()),
                "fixed_sensitivity_std": float(group["fixed_sensitivity"].std(ddof=1)),
                "fixed_normal_fp_per_patch_mean": float(group["fixed_normal_fp_per_patch"].mean()),
                "fixed_normal_fp_per_patch_std": float(group["fixed_normal_fp_per_patch"].std(ddof=1)),
                "fixed_normal_fp_delta_vs_ascr": float(group["fixed_normal_fp_per_patch"].mean() - 1.0),
                "abs_pair_margin_final_mean": float(group["pair_margin_final"].abs().mean()),
                "pair_margin_final_mean": float(group["pair_margin_final"].mean()),
            }
        )
    return pd.DataFrame(rows)


def select_config(summary: pd.DataFrame, *, tolerance: float = 1e-12) -> tuple[pd.Series | None, str]:
    eligible = summary[summary["passes_noninferiority"].astype(bool)].copy()
    if eligible.empty:
        return None, "No configuration passes the preregistered noninferiority gate."
    best_fp = float(eligible["fixed_normal_fp_per_patch_mean"].min())
    candidates = eligible[np.isclose(eligible["fixed_normal_fp_per_patch_mean"], best_fp, atol=tolerance, rtol=0)]
    if len(candidates) > 1:
        best_margin = float(candidates["abs_pair_margin_final_mean"].max())
        candidates = candidates[np.isclose(candidates["abs_pair_margin_final_mean"], best_margin, atol=tolerance, rtol=0)]
    if len(candidates) > 1:
        candidates = candidates[candidates["pair_lambda"].eq(candidates["pair_lambda"].min())]
    if len(candidates) > 1:
        candidates = candidates[candidates["epsilon_over_255"].eq(candidates["epsilon_over_255"].min())]
    if len(candidates) != 1:
        return None, f"Preregistered tie-breakers leave {len(candidates)} configurations tied."
    return candidates.iloc[0], "Selected by noninferiority, fixed-threshold FP, |A|, lambda, then epsilon."


def _read_final_margin(run_dir: Path) -> float:
    history = pd.read_csv(run_dir / "paired_ascr" / "train_history.csv")
    active = history[history["paired_batch_count"].astype(float) > 0]
    if active.empty:
        raise ValueError(f"No active paired samples in training history: {run_dir}")
    return float(active.iloc[-1]["pair_margin_mean"])


def _validate_grid(frame: pd.DataFrame) -> None:
    required = {"epsilon_over_255", "pair_delta", "pair_lambda", "seed", "status", "output_dir"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Grid registry missing columns: {sorted(missing)}")
    if len(frame) != 180 or frame[keys := ["epsilon_over_255", "pair_delta", "pair_lambda"]].drop_duplicates().shape[0] != 36:
        raise ValueError("Grid registry must contain 36 configurations and 180 seed runs")
    if not frame["status"].eq("complete").all():
        raise ValueError("Grid registry contains incomplete runs")


def _cached_result(path: Path, *, model_sha256: str) -> dict[str, object] | None:
    if not path.is_file():
        return None
    result = json.loads(path.read_text())
    if result.get("model_sha256") != model_sha256:
        raise ValueError(f"Cached evaluation checkpoint mismatch: {path}")
    return result


def _report(summary: pd.DataFrame, selected: pd.Series | None, reason: str, path: Path) -> None:
    eligible = summary[summary["passes_noninferiority"].astype(bool)]
    lines = [
        "# Paired-ASCR v1 locked-grid validation selection",
        "",
        "CBIS validation only; frozen test and INbreast were not used.",
        "",
        f"- Configurations evaluated: {len(summary)}.",
        f"- Configurations passing CPM noninferiority: {len(eligible)}.",
        f"- Selection status: {reason}",
    ]
    if selected is not None:
        lines += [
            "",
            "## Selected configuration",
            "",
            f"- epsilon: {int(selected['epsilon_over_255'])}/255",
            f"- delta: {selected['pair_delta']:g}",
            f"- lambda: {selected['pair_lambda']:g}",
            f"- CPM: {selected['cpm_mean']:.6f} +/- {selected['cpm_std']:.6f}",
            f"- CPM delta versus canonical ASCR: {selected['cpm_delta_mean']:+.6f}",
            f"- Seed-level 95% CI: [{selected['cpm_delta_ci95_lower']:+.6f}, {selected['cpm_delta_ci95_upper']:+.6f}]",
            f"- Fixed canonical-ASCR-threshold FP/patch: {selected['fixed_normal_fp_per_patch_mean']:.6f}",
            f"- Fixed-threshold FP/patch delta versus ASCR: {selected['fixed_normal_fp_delta_vs_ascr']:+.6f}",
            f"- Fixed-threshold sensitivity: {selected['fixed_sensitivity_mean']:.6f}",
            f"- Mean final pair margin A: {selected['pair_margin_final_mean']:+.6f}",
        ]
    top = summary.sort_values(
        ["passes_noninferiority", "fixed_normal_fp_per_patch_mean"],
        ascending=[False, True],
    ).head(10)
    lines += [
        "",
        "## Top validation configurations",
        "",
        "| eps | delta | lambda | CPM | CPM delta | CI lower | fixed FP/patch | NI |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for _, row in top.iterrows():
        lines.append(
            f"| {int(row['epsilon_over_255'])} | {row['pair_delta']:g} | {row['pair_lambda']:g} | "
            f"{row['cpm_mean']:.4f} | {row['cpm_delta_mean']:+.4f} | "
            f"{row['cpm_delta_ci95_lower']:+.4f} | {row['fixed_normal_fp_per_patch_mean']:.4f} | "
            f"{bool(row['passes_noninferiority'])} |"
        )
    path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-registry", type=Path, required=True)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--positive-manifest", type=Path, required=True)
    parser.add_argument("--reference-froc", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-dataset", default="real_lesion_val")
    parser.add_argument("--normal-split", choices=("val",), default="val")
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
    grid = pd.read_csv(args.grid_registry)
    _validate_grid(grid)
    reference = pd.read_csv(args.reference_froc)
    baseline_cpm = canonical_cpm(reference, dataset=args.reference_dataset)
    seeds = sorted(grid["seed"].astype(int).unique())
    thresholds = load_locked_thresholds(reference, seeds=seeds, fp_target=1.0)
    normal_frame = pd.read_csv(args.global_manifest)
    normal_paths = [Path(str(value)) for value in normal_frame[
        normal_frame["kind"].eq("global") & normal_frame["split"].eq(args.normal_split)
    ]["image_path"]]
    positive_frame = pd.read_csv(args.positive_manifest)
    if "split" in positive_frame and set(positive_frame["split"].dropna().astype(str)) != {"val"}:
        raise ValueError("Positive manifest is not validation-only")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output_dir / "per_model"
    cache_dir.mkdir(exist_ok=True)
    component_cache: dict[tuple[str, str, int, int], np.ndarray] = {}
    results: list[dict[str, object]] = []
    for index, row in grid.sort_values(["epsilon_over_255", "pair_delta", "pair_lambda", "seed"]).iterrows():
        del index
        run_dir = Path(str(row["output_dir"]))
        model_path = run_dir / "paired_ascr" / "model.pt"
        model_hash = sha256_file(model_path)
        cache_path = cache_dir / f"{run_dir.name}.json"
        result = _cached_result(cache_path, model_sha256=model_hash)
        if result is None:
            model = _load_model(model_path, device)
            normal = _collect_normal_candidates(
                model, normal_paths, crop_size=args.crop_size, stride=args.stride,
                batch_size=args.batch_size, nms_iou=args.nms_iou,
                component_filter=args.component_filter, component_cache=component_cache, device=device,
            )
            positive = _collect_positive_candidates(
                model, args.positive_manifest, crop_size=args.crop_size, stride=args.stride,
                batch_size=args.batch_size, nms_iou=args.nms_iou,
                component_filter=args.component_filter, component_cache=component_cache, device=device,
            )
            sensitivities: dict[str, float] = {}
            for target in FP_TARGETS:
                threshold = _threshold_for_fp(normal, target)
                metrics = _positive_metrics(positive, threshold)
                sensitivities[f"sensitivity_fp_{str(target).replace('.', '_')}"] = metrics["sensitivity"]
            fixed_threshold = thresholds[int(row["seed"])]
            fixed_normal = _normal_metrics(normal, fixed_threshold)
            fixed_positive = _positive_metrics(positive, fixed_threshold)
            result = {
                "epsilon_over_255": int(row["epsilon_over_255"]),
                "pair_delta": float(row["pair_delta"]),
                "pair_lambda": float(row["pair_lambda"]),
                "seed": int(row["seed"]),
                "run_dir": str(run_dir),
                "model_sha256": model_hash,
                **sensitivities,
                "cpm": float(np.mean(list(sensitivities.values()))),
                "fixed_threshold": fixed_threshold,
                "fixed_sensitivity": fixed_positive["sensitivity"],
                "fixed_normal_fp_per_patch": fixed_normal["fp_per_image"],
                "fixed_normal_image_fp_rate": fixed_normal["image_fp_rate"],
                "fixed_positive_nonlesion_fp_per_patch": fixed_positive["nonlesion_fp_per_image"],
                "pair_margin_final": _read_final_margin(run_dir),
                "frozen_test_used": False,
            }
            cache_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            print(f"[{len(results)+1}/180] evaluated {run_dir.name}", flush=True)
        else:
            print(f"[{len(results)+1}/180] reused {run_dir.name}", flush=True)
        results.append(result)
    per_seed = pd.DataFrame(results)
    per_seed["canonical_ascr_cpm"] = per_seed["seed"].map(baseline_cpm)
    if per_seed["canonical_ascr_cpm"].isna().any():
        raise ValueError("Missing canonical ASCR CPM for one or more seeds")
    per_seed["cpm_delta_vs_ascr"] = per_seed["cpm"] - per_seed["canonical_ascr_cpm"]
    per_seed.to_csv(args.output_dir / "per_seed_metrics.csv", index=False)
    summary = summarize_configs(per_seed, margin=args.noninferiority_margin)
    summary.to_csv(args.output_dir / "config_summary.csv", index=False)
    selected, reason = select_config(summary)
    selection = {"selection_complete": selected is not None, "reason": reason, "frozen_test_used": False}
    if selected is not None:
        selection["selected"] = {
            "epsilon_over_255": int(selected["epsilon_over_255"]),
            "pair_delta": float(selected["pair_delta"]),
            "pair_lambda": float(selected["pair_lambda"]),
        }
        chosen = per_seed[
            per_seed["epsilon_over_255"].eq(int(selected["epsilon_over_255"]))
            & np.isclose(per_seed["pair_delta"], float(selected["pair_delta"]))
            & np.isclose(per_seed["pair_lambda"], float(selected["pair_lambda"]))
        ].sort_values("seed")
        lock = {
            **selection,
            "selection_rule": [
                "CPM delta 95% CI lower bound > -0.02",
                "lowest fixed canonical-ASCR-threshold FP per 256x256 validation patch",
                "largest mean absolute final pair margin A",
                "smaller pair lambda",
                "smaller epsilon",
            ],
            "models": chosen[["seed", "run_dir", "model_sha256"]].to_dict(orient="records"),
            "inputs": {
                "grid_registry": str(args.grid_registry),
                "grid_registry_sha256": sha256_file(args.grid_registry),
                "global_manifest": str(args.global_manifest),
                "global_manifest_sha256": sha256_file(args.global_manifest),
                "positive_manifest": str(args.positive_manifest),
                "positive_manifest_sha256": sha256_file(args.positive_manifest),
                "reference_froc": str(args.reference_froc),
                "reference_froc_sha256": sha256_file(args.reference_froc),
                "selection_script_sha256": sha256_file(Path(__file__)),
            },
        }
        (args.output_dir / "selection_lock.json").write_text(
            json.dumps(lock, indent=2, sort_keys=True) + "\n"
        )
    (args.output_dir / "selected_config.json").write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n")
    _report(summary, selected, reason, args.output_dir / "selection_report.md")
    (args.output_dir / "config.json").write_text(json.dumps(
        {**vars(args), "device_resolved": str(device), "fp_targets": FP_TARGETS,
         "seeds": seeds, "frozen_test_used": False}, indent=2, sort_keys=True, default=str,
    ) + "\n")
    print(f"Saved locked-grid selection: {args.output_dir}")


if __name__ == "__main__":
    main()
