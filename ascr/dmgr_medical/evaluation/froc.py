#!/usr/bin/env python
"""Evaluate weak detectors with NMS-based FROC and fixed-FP sensitivity."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

from dmgr_medical.patch_models import SmallPatchCNN, build_patch_model


def _read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32)


def _high_frequency_rms(image: np.ndarray, *, sigma: float) -> float:
    """Return Gaussian-residual RMS in normalized intensity units."""
    if sigma <= 0:
        raise ValueError("spectral normalization sigma must be positive")
    source = image.astype(np.float32, copy=False)
    lowpass = cv2.GaussianBlur(source, (0, 0), sigmaX=sigma, sigmaY=sigma)
    residual = (source - lowpass) / 255.0
    return float(np.sqrt(np.mean(np.square(residual), dtype=np.float64)))


def _cap_high_frequency(
    image: np.ndarray,
    *,
    target_rms: float | None,
    sigma: float,
) -> np.ndarray:
    """Shrink only excess Gaussian residual energy while preserving low pass."""
    if target_rms is None:
        return image
    if target_rms <= 0:
        raise ValueError("spectral normalization target RMS must be positive")
    source = image.astype(np.float32, copy=False)
    lowpass = cv2.GaussianBlur(source, (0, 0), sigmaX=sigma, sigmaY=sigma)
    residual = source - lowpass
    current_rms = float(
        np.sqrt(np.mean(np.square(residual / 255.0), dtype=np.float64))
    )
    if current_rms <= target_rms or current_rms <= 1e-12:
        return source
    scale = float(target_rms / current_rms)
    return np.clip(lowpass + scale * residual, 0.0, 255.0).astype(np.float32)


def _positions(size: int, crop_size: int, stride: int) -> list[int]:
    positions = list(range(0, size - crop_size + 1, stride))
    last = size - crop_size
    if positions[-1] != last:
        positions.append(last)
    return positions


def _window_batch(image: np.ndarray, *, crop_size: int, stride: int) -> tuple[torch.Tensor, np.ndarray]:
    ys = _positions(image.shape[0], crop_size, stride)
    xs = _positions(image.shape[1], crop_size, stride)
    crops: list[np.ndarray] = []
    boxes: list[tuple[float, float, float, float]] = []
    for top in ys:
        for left in xs:
            crops.append(image[top : top + crop_size, left : left + crop_size])
            boxes.append((left, top, left + crop_size, top + crop_size))
    array = np.stack(crops).astype(np.float32)
    tensor = torch.from_numpy(array).unsqueeze(1).div_(127.5).sub_(1.0)
    return tensor, np.asarray(boxes, dtype=np.float32)


def _passes_component_filter(crop: np.ndarray, mode: str) -> bool:
    if mode == "off":
        return True
    if mode != "light":
        raise ValueError(f"Unsupported component filter: {mode}")
    normalized = crop.astype(np.float32) / 255.0
    median = float(np.median(normalized))
    mad = float(np.median(np.abs(normalized - median)))
    max_value = float(np.max(normalized))
    if max_value <= median + 0.04:
        return False
    robust_threshold = median + 3.5 * 1.4826 * mad
    flattened = normalized.ravel()
    percentile_index = int(0.99 * (flattened.size - 1))
    percentile_threshold = float(np.partition(flattened, percentile_index)[percentile_index])
    threshold = max(robust_threshold, percentile_threshold)
    if threshold >= max_value:
        threshold = max_value - 1e-6
    mask = (normalized > threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if not (1 <= area <= 128):
            continue
        component_values = normalized[labels == label]
        if float(np.max(component_values)) - median >= 0.04:
            return True
    return False


def _component_filter_mask(
    image: np.ndarray,
    boxes: np.ndarray,
    *,
    mode: str,
) -> np.ndarray:
    if mode == "off":
        return np.ones(len(boxes), dtype=bool)
    keep: list[bool] = []
    for box in boxes:
        left, top, right, bottom = box.astype(int)
        crop = image[top:bottom, left:right]
        keep.append(_passes_component_filter(crop, mode))
    return np.asarray(keep, dtype=bool)


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-6)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    order = np.argsort(-scores)
    keep: list[int] = []
    while len(order):
        current = int(order[0])
        keep.append(current)
        if len(order) == 1:
            break
        rest = order[1:]
        overlaps = _iou(boxes[current], boxes[rest])
        order = rest[overlaps <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


@torch.no_grad()
def _score_candidate_grid(
    model: nn.Module,
    image: np.ndarray,
    *,
    crop_size: int,
    stride: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Score every sliding-window candidate before image-dependent filtering."""
    tensors, boxes = _window_batch(image, crop_size=crop_size, stride=stride)
    scores: list[np.ndarray] = []
    model.eval()
    for start in range(0, len(tensors), batch_size):
        batch = tensors[start : start + batch_size].to(device)
        scores.append(model(batch).detach().cpu().numpy())
    logits = np.concatenate(scores)
    return boxes, logits


@torch.no_grad()
def _predict_candidates(
    model: nn.Module,
    image: np.ndarray,
    *,
    image_key: str,
    crop_size: int,
    stride: int,
    batch_size: int,
    nms_iou: float,
    component_filter: str,
    component_cache: dict[tuple[str, str, int, int], np.ndarray] | None,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    boxes, logits = _score_candidate_grid(
        model,
        image,
        crop_size=crop_size,
        stride=stride,
        batch_size=batch_size,
        device=device,
    )
    score_array = 1.0 / (1.0 + np.exp(-logits))
    cache_key = (component_filter, image_key, int(crop_size), int(stride))
    if component_cache is not None and cache_key in component_cache:
        component_keep = component_cache[cache_key]
    else:
        component_keep = _component_filter_mask(image, boxes, mode=component_filter)
        if component_cache is not None:
            component_cache[cache_key] = component_keep
    boxes = boxes[component_keep]
    score_array = score_array[component_keep]
    keep = _nms(boxes, score_array, nms_iou)
    return boxes[keep], score_array[keep]


def _normal_paths(manifest: Path, split: str) -> list[Path]:
    frame = pd.read_csv(manifest)
    selected = frame[(frame["kind"] == "global") & (frame["split"] == split)]["image_path"]
    paths = [Path(str(value)) for value in selected]
    if not paths:
        raise ValueError(f"No normal global paths found for split={split!r}")
    return paths


def _positive_manifest(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError("--positive-manifest must use NAME=PATH")
    name, value = spec.split("=", 1)
    return name, Path(value)


def _named_value(spec: str, option: str) -> tuple[str, str]:
    if "=" not in spec:
        raise ValueError(f"{option} must use NAME=VALUE")
    name, value = spec.split("=", 1)
    if not name or not value:
        raise ValueError(f"{option} must use non-empty NAME=VALUE")
    return name, value


def _manifest_image_paths(manifest: Path) -> list[Path]:
    frame = pd.read_csv(manifest)
    if "image_path" not in frame.columns:
        raise ValueError(f"Normal manifest lacks image_path: {manifest}")
    paths = [Path(str(value)) for value in frame["image_path"]]
    if not paths:
        raise ValueError(f"Normal manifest is empty: {manifest}")
    return paths


def _load_model(model_path: Path, device: torch.device) -> nn.Module:
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    checkpoint_args = checkpoint.get("args", {})
    architecture = checkpoint_args.get("model_arch", "small_cnn")
    model = build_patch_model(
        architecture,
        mixstyle_probability=float(checkpoint_args.get("mixstyle_probability", 0.0)),
        mixstyle_alpha=float(checkpoint_args.get("mixstyle_alpha", 0.1)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _seed_from_run_dir(run_dir: Path) -> int:
    matches = re.findall(r"seed(\d+)", run_dir.name)
    return int(matches[-1]) if matches else -1


def _run_identity(run_dir: Path) -> dict[str, object]:
    return {"run_name": run_dir.name, "seed": _seed_from_run_dir(run_dir)}


def _mask_hit(box: np.ndarray, mask: np.ndarray) -> bool:
    left, top, right, bottom = box.astype(int)
    region = mask[top:bottom, left:right]
    return bool(region.any())


def _collect_normal_candidates(
    model: nn.Module,
    normal_paths: list[Path],
    *,
    crop_size: int,
    stride: int,
    batch_size: int,
    nms_iou: float,
    component_filter: str,
    component_cache: dict[tuple[str, str, int, int], np.ndarray] | None,
    device: torch.device,
    spectral_target_rms: float | None = None,
    spectral_sigma: float = 1.0,
) -> list[np.ndarray]:
    per_image: list[np.ndarray] = []
    for path in normal_paths:
        image = _cap_high_frequency(
            _read_gray(path),
            target_rms=spectral_target_rms,
            sigma=spectral_sigma,
        )
        _, scores = _predict_candidates(
            model,
            image,
            image_key=str(path),
            crop_size=crop_size,
            stride=stride,
            batch_size=batch_size,
            nms_iou=nms_iou,
            component_filter=component_filter,
            component_cache=component_cache,
            device=device,
        )
        per_image.append(scores.astype(np.float64))
    return per_image


def _collect_positive_candidates(
    model: nn.Module,
    manifest: Path,
    *,
    crop_size: int,
    stride: int,
    batch_size: int,
    nms_iou: float,
    component_filter: str,
    component_cache: dict[tuple[str, str, int, int], np.ndarray] | None,
    device: torch.device,
    spectral_target_rms: float | None = None,
    spectral_sigma: float = 1.0,
) -> list[dict[str, object]]:
    frame = pd.read_csv(manifest)
    required = {"image_path", "mask_path"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Positive manifest missing columns: {sorted(missing)}")
    per_image: list[dict[str, object]] = []
    for _, row in frame.iterrows():
        image = _cap_high_frequency(
            _read_gray(Path(str(row["image_path"]))),
            target_rms=spectral_target_rms,
            sigma=spectral_sigma,
        )
        mask = _read_gray(Path(str(row["mask_path"]))) > 0
        boxes, scores = _predict_candidates(
            model,
            image,
            image_key=str(row["image_path"]),
            crop_size=crop_size,
            stride=stride,
            batch_size=batch_size,
            nms_iou=nms_iou,
            component_filter=component_filter,
            component_cache=component_cache,
            device=device,
        )
        hits = np.asarray([_mask_hit(box, mask) for box in boxes], dtype=bool)
        per_image.append(
            {
                "scores": scores.astype(np.float64),
                "hits": hits,
                "sample_id": str(row.get("sample_id", "")),
                "patient_id": str(row.get("patient_id", "")),
                "case_id": str(row.get("case_id", "")),
                "pathology": str(row.get("pathology", "")),
                "assessment": str(row.get("assessment", "")),
            }
        )
    return per_image


def _threshold_for_fp(normal_candidates: list[np.ndarray], target_fp: float) -> float:
    scores = np.concatenate(normal_candidates) if normal_candidates else np.asarray([], dtype=np.float64)
    if not len(scores):
        return float("inf")
    n_images = max(1, len(normal_candidates))
    values, counts = np.unique(scores, return_counts=True)
    values = values[::-1]
    counts = counts[::-1]
    cumulative = np.cumsum(counts)
    allowed = float(target_fp) * n_images
    valid = np.flatnonzero(cumulative <= allowed + 1e-9)
    if not len(valid):
        return float(np.nextafter(values[0], np.inf))
    return float(values[int(valid[-1])])


def _normal_metrics(normal_candidates: list[np.ndarray], threshold: float) -> dict[str, float]:
    counts = np.asarray([int((scores >= threshold).sum()) for scores in normal_candidates], dtype=np.float64)
    return {
        "normal_images": float(len(normal_candidates)),
        "threshold": float(threshold),
        "fp_per_image": float(counts.mean()),
        "fp_per_image_std": float(counts.std(ddof=1)),
        "image_fp_rate": float((counts > 0).mean()),
    }


def _positive_metrics(positive_candidates: list[dict[str, object]], threshold: float) -> dict[str, float]:
    detected: list[int] = []
    any_positive: list[int] = []
    nonlesion_fp: list[int] = []
    for item in positive_candidates:
        scores = item["scores"]
        hits = item["hits"]
        assert isinstance(scores, np.ndarray)
        assert isinstance(hits, np.ndarray)
        active = scores >= threshold
        detected.append(int(bool((active & hits).any())))
        any_positive.append(int(bool(active.any())))
        nonlesion_fp.append(int((active & ~hits).sum()))
    detected_array = np.asarray(detected, dtype=np.float64)
    any_array = np.asarray(any_positive, dtype=np.float64)
    nonlesion_array = np.asarray(nonlesion_fp, dtype=np.float64)
    return {
        "positive_images": float(len(positive_candidates)),
        "sensitivity": float(detected_array.mean()),
        "any_positive_rate": float(any_array.mean()),
        "nonlesion_fp_per_image": float(nonlesion_array.mean()),
        "nonlesion_fp_per_image_std": float(nonlesion_array.std(ddof=1)),
    }


def _positive_detail_rows(
    positive_candidates: list[dict[str, object]],
    *,
    threshold: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for item in positive_candidates:
        scores = item["scores"]
        hits = item["hits"]
        assert isinstance(scores, np.ndarray)
        assert isinstance(hits, np.ndarray)
        active = scores >= threshold
        rows.append(
            {
                "sample_id": item["sample_id"],
                "patient_id": item["patient_id"],
                "case_id": item["case_id"],
                "pathology": item["pathology"],
                "assessment": item["assessment"],
                "detected": int(bool((active & hits).any())),
                "any_positive": int(bool(active.any())),
                "nonlesion_fp": int((active & ~hits).sum()),
                "max_score": float(scores.max()) if len(scores) else float("nan"),
                "lesion_max_score": float(scores[hits].max()) if bool(hits.any()) else float("nan"),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--normal-split", default="val")
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--positive-manifest", action="append", default=[])
    parser.add_argument(
        "--evaluation-normal-manifest",
        action="append",
        default=[],
        help="Evaluate a fixed source threshold on normal images as NAME=PATH.",
    )
    parser.add_argument(
        "--evaluation-global-normal-split",
        action="append",
        default=[],
        help=(
            "Evaluate a fixed source threshold on another split of "
            "--global-manifest as NAME=SPLIT."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--crop-size", type=int, default=80)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--nms-iou", type=float, default=0.3)
    parser.add_argument("--component-filter", choices=("off", "light"), default="off")
    parser.add_argument("--fp-target", type=float, action="append", default=[0.5, 1.0, 2.0])
    parser.add_argument("--group", action="append", default=None)
    parser.add_argument("--main-dataset", help="Positive dataset name to show in the Markdown report")
    parser.add_argument(
        "--spectral-hf-cap-quantile",
        type=float,
        help="Cap per-image Gaussian-residual RMS at this CBIS-normal quantile.",
    )
    parser.add_argument("--spectral-hf-sigma", type=float, default=1.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.fp_target = sorted({float(value) for value in args.fp_target})
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    groups = args.group or ["real_only", "copy_paste", "simple_insert", "ascr"]
    positive_manifests = [_positive_manifest(spec) for spec in args.positive_manifest]
    evaluation_normal_paths = {
        name: _manifest_image_paths(Path(value))
        for name, value in (
            _named_value(spec, "--evaluation-normal-manifest")
            for spec in args.evaluation_normal_manifest
        )
    }
    for name, split in (
        _named_value(spec, "--evaluation-global-normal-split")
        for spec in args.evaluation_global_normal_split
    ):
        if name in evaluation_normal_paths:
            raise ValueError(f"Duplicate evaluation normal cohort: {name}")
        evaluation_normal_paths[name] = _normal_paths(args.global_manifest, split)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    normal_paths = _normal_paths(args.global_manifest, args.normal_split)
    spectral_target_rms: float | None = None
    if args.spectral_hf_cap_quantile is not None:
        quantile = float(args.spectral_hf_cap_quantile)
        if not 0.0 < quantile <= 1.0:
            raise ValueError("--spectral-hf-cap-quantile must be in (0, 1]")
        reference_hf = np.asarray(
            [
                _high_frequency_rms(
                    _read_gray(path),
                    sigma=float(args.spectral_hf_sigma),
                )
                for path in normal_paths
            ],
            dtype=np.float64,
        )
        spectral_target_rms = float(np.quantile(reference_hf, quantile))

    rows: list[dict[str, object]] = []
    detail_rows: list[dict[str, object]] = []
    component_cache: dict[tuple[str, str, int, int], np.ndarray] = {}
    for run_dir in args.run_dir:
        identity = _run_identity(run_dir)
        for group in groups:
            model_path = run_dir / group / "model.pt"
            if not model_path.is_file():
                continue
            model = _load_model(model_path, device)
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
                spectral_target_rms=spectral_target_rms,
                spectral_sigma=float(args.spectral_hf_sigma),
            )
            positive_cache = {
                name: _collect_positive_candidates(
                    model,
                    manifest,
                    crop_size=args.crop_size,
                    stride=args.stride,
                    batch_size=args.batch_size,
                    nms_iou=args.nms_iou,
                    component_filter=args.component_filter,
                    component_cache=component_cache,
                    device=device,
                    spectral_target_rms=spectral_target_rms,
                    spectral_sigma=float(args.spectral_hf_sigma),
                )
                for name, manifest in positive_manifests
            }
            evaluation_normal_cache = {
                name: _collect_normal_candidates(
                    model,
                    paths,
                    crop_size=args.crop_size,
                    stride=args.stride,
                    batch_size=args.batch_size,
                    nms_iou=args.nms_iou,
                    component_filter=args.component_filter,
                    component_cache=component_cache,
                    device=device,
                    spectral_target_rms=spectral_target_rms,
                    spectral_sigma=float(args.spectral_hf_sigma),
                )
                for name, paths in evaluation_normal_paths.items()
            }
            for target in args.fp_target:
                threshold = _threshold_for_fp(normal_candidates, float(target))
                normal = _normal_metrics(normal_candidates, threshold)
                rows.append(
                    {
                        **identity,
                        "group": group,
                        "fp_target": float(target),
                        "dataset": "real_global_val_normal",
                        "dataset_type": "normal",
                        **normal,
                    }
                )
                for dataset_name, cohort_candidates in evaluation_normal_cache.items():
                    cohort_normal = _normal_metrics(cohort_candidates, threshold)
                    rows.append(
                        {
                            **identity,
                            "group": group,
                            "fp_target": float(target),
                            "dataset": dataset_name,
                            "dataset_type": "normal",
                            "threshold": threshold,
                            **cohort_normal,
                        }
                    )
                for dataset_name, positive_candidates in positive_cache.items():
                    positive = _positive_metrics(positive_candidates, threshold)
                    rows.append(
                        {
                            **identity,
                            "group": group,
                            "fp_target": float(target),
                            "dataset": dataset_name,
                            "dataset_type": "positive",
                            "threshold": threshold,
                            **positive,
                        }
                    )
                    for detail in _positive_detail_rows(
                        positive_candidates,
                        threshold=threshold,
                    ):
                        detail_rows.append(
                            {
                                **identity,
                                "group": group,
                                "fp_target": float(target),
                                "dataset": dataset_name,
                                "threshold": threshold,
                                **detail,
                            }
                        )

    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "froc_metrics.csv", index=False)
    detail_frame = pd.DataFrame(detail_rows)
    if not detail_frame.empty:
        detail_frame.to_csv(args.output_dir / "froc_positive_details.csv", index=False)
        for column, filename in (
            ("pathology", "froc_stratified_by_pathology.csv"),
            ("assessment", "froc_stratified_by_assessment.csv"),
        ):
            stratified_source = detail_frame.copy()
            stratified_source[column] = stratified_source[column].replace("", "missing")
            stratified_source[column] = stratified_source[column].fillna("missing")
            stratified = (
                stratified_source.groupby(
                    ["run_name", "group", "fp_target", "dataset", column],
                    sort=False,
                )[["detected", "any_positive", "nonlesion_fp"]]
                .agg(["mean", "std", "count"])
                .reset_index()
            )
            stratified.columns = [
                "_".join([part for part in col if part]) if isinstance(col, tuple) else col
                for col in stratified.columns
            ]
            stratified.to_csv(args.output_dir / filename, index=False)
    metric_columns = [
        col
        for col in frame.columns
        if col not in {"run_name", "seed", "group", "fp_target", "dataset", "dataset_type"}
    ]
    summary = (
        frame.groupby(["run_name", "group", "fp_target", "dataset", "dataset_type"], sort=False)[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join([part for part in col if part]) if isinstance(col, tuple) else col
        for col in summary.columns
    ]
    summary.to_csv(args.output_dir / "froc_summary_mean_std.csv", index=False)
    (args.output_dir / "config.json").write_text(
        json.dumps(
            {
                **vars(args),
                "run_dir": [str(path) for path in args.run_dir],
                "positive_manifest": args.positive_manifest,
                "evaluation_normal_images": {
                    name: len(paths)
                    for name, paths in evaluation_normal_paths.items()
                },
                "device_resolved": str(device),
                "normal_images": len(normal_paths),
                "spectral_target_rms": spectral_target_rms,
            },
            indent=2,
            sort_keys=True,
            default=str,
        )
        + "\n"
    )

    main_dataset = args.main_dataset or (positive_manifests[0][0] if positive_manifests else "")
    selected = summary[
        (summary["dataset"] == main_dataset) & (summary["dataset_type"] == "positive")
    ].copy()
    normal = summary[
        (summary["dataset_type"] == "normal")
    ][["run_name", "group", "fp_target", "fp_per_image_mean", "fp_per_image_std", "image_fp_rate_mean"]]
    selected = selected.merge(normal, on=["run_name", "group", "fp_target"], suffixes=("", "_normal"))
    with (args.output_dir / "report.md").open("w") as handle:
        handle.write("# FROC Fixed-FP v1\n\n")
        handle.write(
            f"Sliding windows are converted to candidates with NMS IoU={args.nms_iou} "
            f"and component_filter={args.component_filter}. "
            "Thresholds are chosen from real normal validation patches to meet the FP/image target.\n\n"
        )
        handle.write(f"## {main_dataset} Positives\n\n")
        handle.write("| Group | FP target | Realized FP/image | Image FP rate | Sensitivity |\n")
        handle.write("| --- | ---: | ---: | ---: | ---: |\n")
        for _, row in selected.iterrows():
            handle.write(
                f"| {row['group']} | {row['fp_target']:g} | "
                f"{row['fp_per_image_mean_normal']:.4f} +/- {row['fp_per_image_std_normal']:.4f} | "
                f"{row['image_fp_rate_mean_normal']:.4f} | "
                f"{row['sensitivity_mean']:.4f} +/- {row['sensitivity_std']:.4f} |\n"
            )
        if not detail_frame.empty and main_dataset:
            assessment_source = detail_frame.copy()
            assessment_source["assessment"] = assessment_source["assessment"].replace("", "missing")
            assessment_source["assessment"] = assessment_source["assessment"].fillna("missing")
            assessment4 = (
                assessment_source[
                    (assessment_source["dataset"] == main_dataset)
                    & (assessment_source["assessment"].astype(str) == "4")
                ]
                .groupby(["run_name", "group", "fp_target"], sort=False)[
                    ["detected", "any_positive", "nonlesion_fp"]
                ]
                .agg(["mean", "std", "count"])
                .reset_index()
            )
            assessment4.columns = [
                "_".join([part for part in col if part]) if isinstance(col, tuple) else col
                for col in assessment4.columns
            ]
            if not assessment4.empty:
                normal4 = normal.rename(
                    columns={
                        "fp_per_image_mean": "fp_per_image_mean_normal",
                        "fp_per_image_std": "fp_per_image_std_normal",
                        "image_fp_rate_mean": "image_fp_rate_mean_normal",
                    }
                )
                assessment4 = assessment4.merge(normal4, on=["run_name", "group", "fp_target"])
                handle.write("\n## Assessment 4 Positives\n\n")
                handle.write("| Group | FP target | Count | Realized FP/image | Sensitivity | Non-lesion FP/image |\n")
                handle.write("| --- | ---: | ---: | ---: | ---: | ---: |\n")
                for _, row in assessment4.iterrows():
                    handle.write(
                        f"| {row['group']} | {row['fp_target']:.1f} | "
                        f"{int(row['detected_count'])} | "
                        f"{row['fp_per_image_mean_normal']:.4f} +/- {row['fp_per_image_std_normal']:.4f} | "
                        f"{row['detected_mean']:.4f} +/- {row['detected_std']:.4f} | "
                        f"{row['nonlesion_fp_mean']:.4f} +/- {row['nonlesion_fp_std']:.4f} |\n"
                    )
        handle.write("\n## Notes\n\n")
        handle.write("- Sensitivity means at least one NMS candidate overlaps the lesion mask.\n")
        handle.write("- Thresholds are calibrated only on real normal validation patches.\n")


if __name__ == "__main__":
    main()
