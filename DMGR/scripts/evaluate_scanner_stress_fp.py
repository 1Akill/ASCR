#!/usr/bin/env python
"""Evaluate train-independent scanner perturbations at a locked CBIS threshold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.evaluation.froc import (
    _collect_positive_candidates,
    _collect_normal_candidates,
    _load_model,
    _mask_hit,
    _normal_paths,
    _positive_metrics,
    _predict_candidates,
    _read_gray,
    _seed_from_run_dir,
    _threshold_for_fp,
)


def _transform(image: np.ndarray, name: str, *, seed: int) -> np.ndarray:
    unit = np.asarray(image, dtype=np.float32) / 255.0
    if name == "gamma_085":
        unit = np.power(np.clip(unit, 0.0, 1.0), 0.85)
    elif name == "gamma_115":
        unit = np.power(np.clip(unit, 0.0, 1.0), 1.15)
    elif name == "blur_080":
        unit = cv2.GaussianBlur(unit, (0, 0), sigmaX=0.8, sigmaY=0.8)
    elif name == "noise_004":
        generator = np.random.default_rng(int(seed))
        unit = unit + generator.normal(0.0, 4.0 / 255.0, size=unit.shape)
    else:
        raise ValueError(f"unknown scanner stress transform: {name}")
    return np.rint(np.clip(unit, 0.0, 1.0) * 255.0).astype(np.float32)


def evaluate(
    *,
    global_manifest: Path,
    run_dirs: list[Path],
    groups: list[str],
    output_dir: Path,
    device: torch.device,
    fp_target: float,
    crop_size: int,
    stride: int,
    batch_size: int,
    nms_iou: float,
    component_filter: str,
    positive_manifest: Path | None = None,
    positive_fp_targets: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0),
) -> pd.DataFrame:
    normal_paths = _normal_paths(global_manifest, "val")
    transforms = ("gamma_085", "gamma_115", "blur_080", "noise_004")
    rows: list[dict[str, object]] = []
    positive_rows: list[dict[str, object]] = []
    clean_cpm_by_model: dict[tuple[int, str], float] = {}
    positive_frame = pd.read_csv(positive_manifest) if positive_manifest is not None else None
    if positive_frame is not None:
        missing = {"image_path", "mask_path"} - set(positive_frame.columns)
        if missing:
            raise ValueError(f"Positive manifest missing columns: {sorted(missing)}")
    for run_dir in run_dirs:
        for group in groups:
            model_path = run_dir / group / "model.pt"
            if not model_path.is_file():
                continue
            model = _load_model(model_path, device)
            baseline = _collect_normal_candidates(
                model,
                normal_paths,
                crop_size=crop_size,
                stride=stride,
                batch_size=batch_size,
                nms_iou=nms_iou,
                component_filter=component_filter,
                component_cache={},
                device=device,
            )
            threshold = float(_threshold_for_fp(baseline, float(fp_target)))
            positive_thresholds = {
                target: float(_threshold_for_fp(baseline, target))
                for target in positive_fp_targets
            }
            clean_cpm = float("nan")
            if positive_manifest is not None:
                clean_positive = _collect_positive_candidates(
                    model,
                    positive_manifest,
                    crop_size=crop_size,
                    stride=stride,
                    batch_size=batch_size,
                    nms_iou=nms_iou,
                    component_filter=component_filter,
                    component_cache={},
                    device=device,
                )
                clean_cpm = float(
                    np.mean(
                        [
                            _positive_metrics(clean_positive, positive_thresholds[target])["sensitivity"]
                            for target in positive_fp_targets
                        ]
                    )
                )
                clean_cpm_by_model[(_seed_from_run_dir(run_dir), group)] = clean_cpm
            for transform_index, transform_name in enumerate(transforms):
                candidate_scores: list[np.ndarray] = []
                for image_index, path in enumerate(normal_paths):
                    transformed = _transform(
                        _read_gray(path),
                        transform_name,
                        seed=20260719 + transform_index * 100003 + image_index,
                    )
                    _, scores = _predict_candidates(
                        model,
                        transformed,
                        image_key=f"{path}:{transform_name}",
                        crop_size=crop_size,
                        stride=stride,
                        batch_size=batch_size,
                        nms_iou=nms_iou,
                        component_filter=component_filter,
                        component_cache=None,
                        device=device,
                    )
                    candidate_scores.append(scores)
                fp_count = int(
                    sum(np.count_nonzero(scores >= threshold) for scores in candidate_scores)
                )
                all_scores = np.concatenate(candidate_scores)
                rows.append(
                    {
                        "run_name": run_dir.name,
                        "seed": _seed_from_run_dir(run_dir),
                        "group": group,
                        "transform": transform_name,
                        "fp_target": float(fp_target),
                        "locked_threshold": threshold,
                        "normal_images": len(normal_paths),
                        "false_positives": fp_count,
                        "fp_per_evaluation_patch": fp_count / len(normal_paths),
                        "candidate_score_p99": float(np.percentile(all_scores, 99)),
                    }
                )
                if positive_manifest is not None:
                    assert positive_frame is not None
                    stressed_positive: list[dict[str, object]] = []
                    for image_index, positive_row in positive_frame.iterrows():
                        image_path = Path(str(positive_row["image_path"]))
                        mask_path = Path(str(positive_row["mask_path"]))
                        transformed = _transform(
                            _read_gray(image_path),
                            transform_name,
                            seed=20260719 + transform_index * 100003 + image_index,
                        )
                        mask = _read_gray(mask_path) > 0
                        boxes, scores = _predict_candidates(
                            model,
                            transformed,
                            image_key=f"{image_path}:{transform_name}",
                            crop_size=crop_size,
                            stride=stride,
                            batch_size=batch_size,
                            nms_iou=nms_iou,
                            component_filter=component_filter,
                            component_cache=None,
                            device=device,
                        )
                        stressed_positive.append(
                            {
                                "scores": scores.astype(np.float64),
                                "hits": np.asarray(
                                    [_mask_hit(box, mask) for box in boxes], dtype=bool
                                ),
                            }
                        )
                    sensitivities = []
                    for target in positive_fp_targets:
                        sensitivity = float(
                            _positive_metrics(
                                stressed_positive, positive_thresholds[target]
                            )["sensitivity"]
                        )
                        sensitivities.append(sensitivity)
                        positive_rows.append(
                            {
                                "run_name": run_dir.name,
                                "seed": _seed_from_run_dir(run_dir),
                                "group": group,
                                "transform": transform_name,
                                "fp_target": target,
                                "locked_threshold": positive_thresholds[target],
                                "sensitivity": sensitivity,
                            }
                        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("no matching checkpoints found for scanner stress evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "scanner_stress_rows.csv", index=False)
    summary = (
        frame.groupby(["seed", "group"], as_index=False)
        .agg(
            mean_stress_fp=("fp_per_evaluation_patch", "mean"),
            worst_stress_fp=("fp_per_evaluation_patch", "max"),
        )
    )
    if positive_rows:
        positive_frame = pd.DataFrame(positive_rows)
        positive_frame.to_csv(output_dir / "scanner_stress_positive_rows.csv", index=False)
        transform_cpm = (
            positive_frame.groupby(["seed", "group", "transform"], as_index=False)["sensitivity"]
            .mean()
            .rename(columns={"sensitivity": "stress_cpm"})
        )
        positive_summary = (
            transform_cpm.groupby(["seed", "group"], as_index=False)
            .agg(
                mean_stress_cpm=("stress_cpm", "mean"),
                worst_stress_cpm=("stress_cpm", "min"),
            )
        )
        clean_rows = [
            {
                "seed": _seed_from_run_dir(run_dir),
                "group": group,
                "clean_cpm": clean_cpm_by_model[(_seed_from_run_dir(run_dir), group)],
            }
            for run_dir in run_dirs
            for group in groups
            if (run_dir / group / "model.pt").is_file()
        ]
        positive_summary = positive_summary.merge(
            pd.DataFrame(clean_rows), on=["seed", "group"], how="left"
        )
        positive_summary["worst_stress_cpm_drop_from_clean"] = (
            positive_summary["worst_stress_cpm"] - positive_summary["clean_cpm"]
        )
        summary = summary.merge(positive_summary, on=["seed", "group"], how="left")
    summary.to_csv(output_dir / "scanner_stress_summary.csv", index=False)
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "global_manifest": str(global_manifest),
                "run_dirs": [str(path) for path in run_dirs],
                "groups": groups,
                "fp_target": fp_target,
                "selection_scope": (
                    "CBIS validation normals and positives"
                    if positive_manifest is not None
                    else "CBIS validation normals only"
                ),
                "positive_manifest": str(positive_manifest) if positive_manifest else None,
                "positive_fp_targets": list(positive_fp_targets),
                "transforms": list(transforms),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--group", action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fp-target", type=float, default=1.0)
    parser.add_argument("--positive-manifest", type=Path)
    parser.add_argument("--positive-fp-target", type=float, action="append")
    parser.add_argument("--crop-size", type=int, default=80)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--nms-iou", type=float, default=0.3)
    parser.add_argument("--component-filter", choices=("off", "light"), default="light")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = evaluate(
        global_manifest=args.global_manifest,
        run_dirs=args.run_dir,
        groups=args.group,
        output_dir=args.output_dir,
        device=torch.device(args.device),
        fp_target=args.fp_target,
        crop_size=args.crop_size,
        stride=args.stride,
        batch_size=args.batch_size,
        nms_iou=args.nms_iou,
        component_filter=args.component_filter,
        positive_manifest=args.positive_manifest,
        positive_fp_targets=tuple(
            sorted(set(args.positive_fp_target or (0.25, 0.5, 1.0, 2.0, 4.0)))
        ),
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
