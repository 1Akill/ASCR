#!/usr/bin/env python
"""Run audit, validation lock, frozen CBIS test, or INbreast full-mammogram evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.evaluation.froc import _load_model
from dmgr_medical.evaluation.full_mammogram import (
    audit_cbis_manifest, build_validation_lock, checkpoint_paths, evaluate_locked,
    load_cbis_mammograms, load_inbreast_mammograms, load_protocol, score_mammograms,
    sha256, summarize_metrics, verify_lock,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("audit", "validation", "test", "inbreast"), required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--cbis-test-result", type=Path)
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _models(checkpoints: dict[tuple[str, int], Path], device: torch.device):
    return {key: _load_model(path, device) for key, path in checkpoints.items()}


def _write_summary(output_dir: Path, metrics: pd.DataFrame, protocol: dict[str, object], *,
                   dataset: str, lock_path: Path) -> dict[str, object]:
    summary = summarize_metrics(metrics)
    cpm = metrics.groupby(["group", "seed"], as_index=False)["sensitivity"].mean().rename(
        columns={"sensitivity": "cpm"}
    )
    pivot = cpm.pivot(index="seed", columns="group", values="cpm")
    result: dict[str, object] = {
        "dataset": dataset, "evaluation_unit": "full_mammogram",
        "lock": str(lock_path.resolve()), "lock_sha256": sha256(lock_path),
        "groups": {row["group"]: {"cpm_mean": float(row["mean"]), "cpm_std": float(row["std"])}
                   for _, row in summary.iterrows()},
    }
    if {"ascr", "real_only"} <= set(pivot.columns):
        difference = pivot["ascr"] - pivot["real_only"]
        test = stats.ttest_rel(pivot["ascr"], pivot["real_only"])
        comparison = {
            "mean_cpm_delta": float(difference.mean()), "seed_wins": int((difference > 0).sum()),
            "paired_t_p": float(test.pvalue) if np.isfinite(float(test.pvalue)) else None,
        }
        if dataset == "cbis_test":
            gate_cfg = protocol["claim_gate"]
            failures = []
            if bool(gate_cfg["require_positive_mean_cpm_delta"]) and float(difference.mean()) <= 0:
                failures.append("ascr_mean_cpm_not_above_real_only")
            if int((difference > 0).sum()) < int(gate_cfg["minimum_seed_wins"]):
                failures.append("ascr_seed_wins_below_minimum")
            if not np.isfinite(float(test.pvalue)) or float(test.pvalue) > float(gate_cfg["paired_p_maximum"]):
                failures.append("paired_p_above_maximum")
            comparison.update({"claim_gate_applied": True,
                               "full_mammogram_claim_supported": not failures,
                               "failures": failures})
        else:
            comparison["claim_gate_applied"] = False
        result["ascr_vs_real_only"] = comparison
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    summary.to_csv(output_dir / "cpm_summary_mean_std.csv", index=False)
    cpm.to_csv(output_dir / "cpm_per_seed.csv", index=False)
    (output_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    lines = [f"# {dataset} full-mammogram evaluation", "", "Thresholds were locked on CBIS validation nonlesion candidates.", ""]
    for group, values in result["groups"].items():
        lines.append(f"- {group}: CPM {values['cpm_mean']:.4f} ± {values['cpm_std']:.4f}")
    if "ascr_vs_real_only" in result:
        comparison = result["ascr_vs_real_only"]
        p_value = comparison["paired_t_p"]
        p_text = "undefined" if p_value is None else f"{p_value:.6g}"
        lines += ["", f"ASCR minus Real-only: {comparison['mean_cpm_delta']:+.4f}; "
                  f"wins {comparison['seed_wins']}/5; paired p={p_text}."]
        if comparison.get("claim_gate_applied"):
            lines.append(f"Claim gate: {'PASS' if comparison['full_mammogram_claim_supported'] else 'STOP'}.")
        else:
            lines.append("The CBIS full-mammogram claim gate is not applied to external data.")
    (output_dir / "report.md").write_text("\n".join(lines) + "\n")
    return result


def main() -> None:
    args = parse_args()
    if args.max_images is not None and not args.smoke:
        raise ValueError("--max-images is allowed only with --smoke")
    protocol = load_protocol(args.protocol)
    checkpoints = checkpoint_paths(protocol)
    cbis_manifest = Path(protocol["datasets"]["cbis_manifest"])
    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.stage == "audit":
        audit = audit_cbis_manifest(cbis_manifest)
        audit["checkpoints"] = {f"{group}:seed{seed}": {"path": str(path), "sha256": sha256(path)}
                                for (group, seed), path in checkpoints.items()}
        audit["checkpoint_count"] = len(checkpoints)
        audit["audit_passed"] = bool(audit["audit_passed"] and len(checkpoints) == 15)
        (args.output_root / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
        print(json.dumps(audit, indent=2, sort_keys=True))
        return

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    models = _models(checkpoints, device)
    inference = protocol["inference"]
    targets = [float(value) for value in protocol["evaluation"]["fp_targets"]]

    if args.stage == "validation":
        output_dir = args.output_root / ("validation_smoke" if args.smoke else "validation")
        output_dir.mkdir(parents=True, exist_ok=True)
        mammograms = load_cbis_mammograms(
            cbis_manifest, split="val", mask_threshold=int(inference["mask_threshold"]),
            max_images=args.max_images,
        )
        candidates = score_mammograms(mammograms, models, inference=inference, device=device)
        candidates_path = output_dir / "candidates.csv"
        candidates.to_csv(candidates_path, index=False)
        lock = build_validation_lock(
            candidates, mammograms, protocol, protocol_path=args.protocol,
            checkpoint_map=checkpoints, candidates_path=candidates_path,
        )
        lock["smoke"] = bool(args.smoke)
        lock["validation_mammograms"] = len(mammograms)
        lock["validation_lesions"] = sum(len(item.lesion_ids) for item in mammograms)
        lock_path = output_dir / "validation_lock.json"
        lock_path.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
        validation_metrics = evaluate_locked(candidates, mammograms, lock, targets)
        validation_metrics.to_csv(output_dir / "validation_metrics.csv", index=False)
        print(f"saved validation lock: {lock_path}")
        return

    if args.lock is None:
        raise ValueError("--lock is required for test and inbreast stages")
    lock = json.loads(args.lock.read_text())
    verify_lock(lock, args.protocol, checkpoints)
    if lock.get("smoke") and not args.smoke:
        raise ValueError("a smoke validation lock cannot authorize a formal evaluation")

    if args.stage == "test":
        output_dir = args.output_root / ("test_smoke" if args.smoke else "test")
        output_dir.mkdir(parents=True, exist_ok=True)
        mammograms = load_cbis_mammograms(
            cbis_manifest, split="test", mask_threshold=int(inference["mask_threshold"]),
            max_images=args.max_images,
        )
        candidates = score_mammograms(mammograms, models, inference=inference, device=device)
        candidates.to_csv(output_dir / "candidates.csv", index=False)
        metrics = evaluate_locked(candidates, mammograms, lock, targets)
        result = _write_summary(output_dir, metrics, protocol, dataset="cbis_test", lock_path=args.lock)
        result["cbis_test_mammograms"] = len(mammograms)
        result["cbis_test_lesions"] = sum(len(item.lesion_ids) for item in mammograms)
        result["smoke"] = bool(args.smoke)
        (output_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2, sort_keys=True))
        return


    if args.cbis_test_result is None:
        raise ValueError("--cbis-test-result is required before INbreast evaluation")
    test_result = json.loads(args.cbis_test_result.read_text())
    if test_result.get("lock_sha256") != sha256(args.lock):
        raise ValueError("CBIS test result does not use the supplied validation lock")
    if test_result.get("smoke") and not args.smoke:
        raise ValueError("a smoke CBIS result cannot authorize formal INbreast evaluation")
    output_dir = args.output_root / ("inbreast_smoke" if args.smoke else "inbreast")
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation = protocol["evaluation"]
    mammograms = load_inbreast_mammograms(
        Path(protocol["datasets"]["inbreast_release"]),
        cluster_distance=float(evaluation["inbreast_cluster_distance"]),
        min_cluster_rois=int(evaluation["inbreast_min_cluster_rois"]),
        lower_percentile=float(evaluation["inbreast_lower_percentile"]),
        upper_percentile=float(evaluation["inbreast_upper_percentile"]),
        max_images=args.max_images,
    )
    candidates = score_mammograms(mammograms, models, inference=inference, device=device)
    candidates.to_csv(output_dir / "candidates.csv", index=False)
    metrics = evaluate_locked(candidates, mammograms, lock, targets)
    result = _write_summary(output_dir, metrics, protocol, dataset="inbreast", lock_path=args.lock)
    result["inbreast_mammograms"] = len(mammograms)
    result["inbreast_lesions"] = sum(len(item.lesion_ids) for item in mammograms)
    result["smoke"] = bool(args.smoke)
    (output_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
