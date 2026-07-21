"""One-seed CBIS-validation gate for the NTIS diagnostic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dmgr_medical.evaluation.froc import (
    _collect_normal_candidates, _collect_positive_candidates, _load_model,
    _normal_metrics, _positive_metrics,
)


GROUPS = (
    "ascr_all", "ntis_pareto_safe", "random_count_matched",
    "clean_bce_count_matched", "shuffled_normal_tail",
)
FP_TARGETS = (0.25, 0.5, 1.0, 2.0, 4.0)


def cpm_by_group(frame: pd.DataFrame, *, dataset: str) -> dict[str, float]:
    selected = frame[
        frame["dataset"].eq(dataset)
        & frame["dataset_type"].eq("positive")
        & frame["fp_target"].astype(float).isin(FP_TARGETS)
    ]
    result = {}
    for group in GROUPS:
        rows = selected[selected["group"].eq(group)]
        if rows["fp_target"].nunique() != len(FP_TARGETS):
            raise ValueError(f"incomplete CPM rows for {group}")
        result[group] = float(rows["sensitivity"].mean())
    return result


def build_gate(cpm: dict[str, float], fixed: pd.DataFrame) -> dict[str, object]:
    normal_fp = fixed.set_index("group")["normal_fp_per_patch"].to_dict()
    failures = []
    if cpm["ntis_pareto_safe"] <= cpm["random_count_matched"]:
        failures.append("ntis_not_better_than_count_matched_random_cpm")
    if normal_fp["ntis_pareto_safe"] > normal_fp["random_count_matched"]:
        failures.append("normal_tail_surrogate_direction_disagrees_with_validation_fp")
    if normal_fp["ntis_pareto_safe"] >= normal_fp["shuffled_normal_tail"]:
        failures.append("normal_tail_shuffle_does_not_remove_fp_benefit")
    return {
        "diagnostic_gate_passed": not failures,
        "failures": failures,
        "cpm": cpm,
        "ntis_minus_random_cpm": cpm["ntis_pareto_safe"] - cpm["random_count_matched"],
        "fixed_threshold_normal_fp_per_patch": normal_fp,
        "ntis_minus_random_fixed_fp_per_patch": (
            normal_fp["ntis_pareto_safe"] - normal_fp["random_count_matched"]
        ),
        "ntis_minus_shuffle_fixed_fp_per_patch": (
            normal_fp["ntis_pareto_safe"] - normal_fp["shuffled_normal_tail"]
        ),
        "frozen_cbis_test_used": False,
        "inbreast_used": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--positive-manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--froc-metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--positive-dataset", default="cbis_val")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--crop-size", type=int, default=80)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--nms-iou", type=float, default=0.3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    positive_frame = pd.read_csv(args.positive_manifest)
    if "split" in positive_frame and set(positive_frame["split"].dropna().astype(str)) != {"val"}:
        raise ValueError("NTIS diagnostic gate accepts CBIS validation positives only")
    global_frame = pd.read_csv(args.global_manifest)
    normal_paths = [Path(str(path)) for path in global_frame[
        global_frame["kind"].eq("global") & global_frame["split"].eq("val")
    ]["image_path"]]
    if not normal_paths:
        raise ValueError("no CBIS validation normal patches")
    froc = pd.read_csv(args.froc_metrics)
    cpm = cpm_by_group(froc, dataset=args.positive_dataset)
    reference = froc[
        froc["group"].eq("ascr_all") & froc["dataset_type"].eq("normal")
        & np.isclose(froc["fp_target"].astype(float), 1.0)
    ]
    if len(reference) != 1:
        raise ValueError("expected one ASCR-all validation threshold at 1 FP/patch")
    threshold = float(reference.iloc[0]["threshold"])
    device = torch.device(args.device)
    rows = []
    component_cache: dict[tuple[str, str, int, int], np.ndarray] = {}
    for group in GROUPS:
        model = _load_model(args.run_dir / group / "model.pt", device)
        normal = _collect_normal_candidates(
            model, normal_paths, crop_size=args.crop_size, stride=args.stride,
            batch_size=args.batch_size, nms_iou=args.nms_iou, component_filter="off",
            component_cache=component_cache, device=device,
        )
        positive = _collect_positive_candidates(
            model, args.positive_manifest, crop_size=args.crop_size, stride=args.stride,
            batch_size=args.batch_size, nms_iou=args.nms_iou, component_filter="off",
            component_cache=component_cache, device=device,
        )
        normal_metrics = _normal_metrics(normal, threshold)
        positive_metrics = _positive_metrics(positive, threshold)
        rows.append({
            "group": group, "fixed_threshold": threshold,
            "threshold_source": "ascr_all CBIS validation at 1 FP/patch",
            "normal_fp_per_patch": float(normal_metrics["fp_per_image"]),
            "normal_image_fp_rate": float(normal_metrics["image_fp_rate"]),
            "sensitivity": float(positive_metrics["sensitivity"]),
            "positive_nonlesion_fp_per_patch": float(positive_metrics["nonlesion_fp_per_image"]),
        })
        print(f"fixed-threshold group={group} threshold={threshold:.8f}", flush=True)
    fixed = pd.DataFrame(rows)
    gate = build_gate(cpm, fixed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fixed.to_csv(args.output_dir / "fixed_threshold_summary.csv", index=False)
    (args.output_dir / "gate_summary.json").write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n")
    lines = [
        "# NTIS one-seed validation diagnostic", "",
        "CBIS validation was used only after train-only sample selection. Frozen CBIS test and INbreast were not used.",
        "", f"Selection outcome: {'PASS' if gate['diagnostic_gate_passed'] else 'STOP'}.", "",
        f"NTIS minus count-matched random CPM: {gate['ntis_minus_random_cpm']:+.6f}.",
        f"NTIS minus random fixed-threshold FP/patch: {gate['ntis_minus_random_fixed_fp_per_patch']:+.6f}.",
        f"NTIS minus shuffled-tail fixed-threshold FP/patch: {gate['ntis_minus_shuffle_fixed_fp_per_patch']:+.6f}.",
        "", "Failures: " + (", ".join(gate["failures"]) if gate["failures"] else "none"), "",
    ]
    (args.output_dir / "diagnostic_summary.md").write_text("\n".join(lines))
    (args.output_dir / "config.json").write_text(json.dumps(
        {**vars(args), "device_resolved": str(device), "frozen_cbis_test_used": False,
         "inbreast_used": False}, indent=2, sort_keys=True, default=str
    ) + "\n")
    print(json.dumps(gate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
