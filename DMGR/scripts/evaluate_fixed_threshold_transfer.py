#!/usr/bin/env python
"""Transfer a validation-calibrated detector threshold to fixed evaluation cohorts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.evaluation.froc import (
    _collect_normal_candidates,
    _collect_positive_candidates,
    _load_model,
    _normal_metrics,
    _normal_paths,
    _positive_metrics,
    _run_identity,
    _threshold_for_fp,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--evaluation-global-manifest", type=Path)
    parser.add_argument("--calibration-normal-split", default="val")
    parser.add_argument("--evaluation-normal-split", default="test")
    parser.add_argument("--positive-manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--calibration-fp-target", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--crop-size", type=int, default=80)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--nms-iou", type=float, default=0.3)
    parser.add_argument("--component-filter", choices=("off", "light"), default="light")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "fixed_threshold",
        "evaluation_normal_fp_per_patch",
        "evaluation_normal_image_fp_rate",
        "positive_sensitivity",
        "positive_nonlesion_fp_per_patch",
        "pooled_fp_per_patch",
    ]
    return (
        frame.groupby("group", sort=False)[metrics]
        .agg(["mean", "std"])
        .reset_index()
        .set_axis(
            ["group"] + [f"{metric}_{stat}" for metric in metrics for stat in ("mean", "std")],
            axis=1,
        )
    )


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    calibration_paths = _normal_paths(args.global_manifest, args.calibration_normal_split)
    evaluation_manifest = args.evaluation_global_manifest or args.global_manifest
    evaluation_paths = _normal_paths(evaluation_manifest, args.evaluation_normal_split)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    component_cache: dict[tuple[str, str, int, int], np.ndarray] = {}
    rows: list[dict[str, object]] = []

    common = dict(
        crop_size=args.crop_size,
        stride=args.stride,
        batch_size=args.batch_size,
        nms_iou=args.nms_iou,
        component_filter=args.component_filter,
        component_cache=component_cache,
        device=device,
    )
    for run_dir in args.run_dir:
        model_path = run_dir / args.group / "model.pt"
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        identity = _run_identity(run_dir)
        model = _load_model(model_path, device)
        calibration_candidates = _collect_normal_candidates(model, calibration_paths, **common)
        threshold = _threshold_for_fp(calibration_candidates, args.calibration_fp_target)
        calibration_metrics = _normal_metrics(calibration_candidates, threshold)
        evaluation_candidates = _collect_normal_candidates(model, evaluation_paths, **common)
        evaluation_metrics = _normal_metrics(evaluation_candidates, threshold)
        positive_candidates = _collect_positive_candidates(
            model, args.positive_manifest, **common
        )
        positive_metrics = _positive_metrics(positive_candidates, threshold)
        evaluation_fp_total = float(evaluation_metrics["fp_per_image"]) * len(evaluation_candidates)
        positive_fp_total = float(positive_metrics["nonlesion_fp_per_image"]) * len(positive_candidates)
        pooled_count = len(evaluation_candidates) + len(positive_candidates)
        rows.append(
            {
                **identity,
                "group": args.group,
                "threshold_source": (
                    f"{args.group} {args.calibration_normal_split} normal at "
                    f"{args.calibration_fp_target:g} FP per 256x256 evaluation patch"
                ),
                "calibration_fp_target": args.calibration_fp_target,
                "fixed_threshold": threshold,
                "calibration_normal_images": len(calibration_candidates),
                "calibration_realized_fp_per_patch": calibration_metrics["fp_per_image"],
                "evaluation_normal_images": len(evaluation_candidates),
                "evaluation_positive_images": len(positive_candidates),
                "evaluation_normal_fp_per_patch": evaluation_metrics["fp_per_image"],
                "evaluation_normal_image_fp_rate": evaluation_metrics["image_fp_rate"],
                "positive_sensitivity": positive_metrics["sensitivity"],
                "positive_nonlesion_fp_per_patch": positive_metrics["nonlesion_fp_per_image"],
                "pooled_fp_per_patch": (evaluation_fp_total + positive_fp_total) / pooled_count,
            }
        )

    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "fixed_threshold_per_seed.csv", index=False)
    summary = summarize(frame)
    summary.to_csv(args.output_dir / "fixed_threshold_summary.csv", index=False)
    (args.output_dir / "config.json").write_text(
        json.dumps(
            {
                **vars(args),
                "run_dir": [str(path) for path in args.run_dir],
                "device_resolved": str(device),
                "calibration_normal_images": len(calibration_paths),
                "evaluation_normal_images": len(evaluation_paths),
            },
            indent=2,
            sort_keys=True,
            default=str,
        )
        + "\n"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
