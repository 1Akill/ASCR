#!/usr/bin/env python
"""Evaluate 80x80 patch classifiers as weak detectors on 256x256 patches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn


class SmallPatchCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(128, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(image).flatten(1)).squeeze(1)


def _read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32)


def _positions(size: int, crop_size: int, stride: int) -> list[int]:
    if size < crop_size:
        raise ValueError(f"Image size {size} is smaller than crop {crop_size}")
    positions = list(range(0, size - crop_size + 1, stride))
    last = size - crop_size
    if positions[-1] != last:
        positions.append(last)
    return positions


def _window_tensors(image: np.ndarray, *, crop_size: int, stride: int) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    ys = _positions(image.shape[0], crop_size, stride)
    xs = _positions(image.shape[1], crop_size, stride)
    crops: list[np.ndarray] = []
    positions: list[tuple[int, int]] = []
    for top in ys:
        for left in xs:
            crop = image[top : top + crop_size, left : left + crop_size]
            crops.append(crop)
            positions.append((top, left))
    array = np.stack(crops).astype(np.float32)
    tensor = torch.from_numpy(array).unsqueeze(1).div_(127.5).sub_(1.0)
    return tensor, positions


@torch.no_grad()
def _predict_windows(
    model: nn.Module,
    image: np.ndarray,
    *,
    crop_size: int,
    stride: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    tensors, positions = _window_tensors(image, crop_size=crop_size, stride=stride)
    scores: list[np.ndarray] = []
    model.eval()
    for start in range(0, len(tensors), batch_size):
        batch = tensors[start : start + batch_size].to(device)
        scores.append(torch.sigmoid(model(batch)).detach().cpu().numpy())
    return np.concatenate(scores), positions


def _normal_paths(manifest: Path, split: str) -> list[Path]:
    frame = pd.read_csv(manifest)
    selected = frame[(frame["kind"] == "global") & (frame["split"] == split)]["image_path"]
    paths = [Path(str(value)) for value in selected]
    if not paths:
        raise ValueError(f"No global {split} paths in {manifest}")
    return paths


def _positive_manifest(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError("--positive-manifest must be NAME=PATH")
    name, path = spec.split("=", 1)
    return name, Path(path)


def _threshold_at_patch_fpr(group_dir: Path, target_fpr: float) -> float:
    frame = pd.read_csv(group_dir / "val_predictions.csv")
    labels = frame["label"].to_numpy(dtype=np.int64)
    scores = frame["probability"].to_numpy(dtype=np.float64)
    thresholds = np.r_[np.inf, np.sort(np.unique(scores))[::-1], -np.inf]
    positives = max(1, int(labels.sum()))
    negatives = max(1, int((labels == 0).sum()))
    best_threshold = 0.5
    best_recall = -1.0
    best_fpr = 1.0
    for threshold in thresholds:
        pred = scores >= threshold
        fpr = float(((pred == 1) & (labels == 0)).sum() / negatives)
        if fpr > target_fpr:
            continue
        recall = float(((pred == 1) & (labels == 1)).sum() / positives)
        if recall > best_recall or (recall == best_recall and fpr > best_fpr):
            best_threshold = float(threshold)
            best_recall = recall
            best_fpr = fpr
    return best_threshold


def _load_model(model_path: Path, device: torch.device) -> nn.Module:
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = SmallPatchCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _evaluate_normal(
    model: nn.Module,
    paths: list[Path],
    *,
    threshold: float,
    crop_size: int,
    stride: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    positive_windows: list[int] = []
    max_probs: list[float] = []
    window_count = 0
    for path in paths:
        image = _read_gray(path)
        scores, _ = _predict_windows(
            model,
            image,
            crop_size=crop_size,
            stride=stride,
            batch_size=batch_size,
            device=device,
        )
        positives = int((scores >= threshold).sum())
        positive_windows.append(positives)
        max_probs.append(float(scores.max()))
        window_count += int(len(scores))
    positives_array = np.asarray(positive_windows, dtype=np.float64)
    max_array = np.asarray(max_probs, dtype=np.float64)
    return {
        "n_images": float(len(paths)),
        "total_windows": float(window_count),
        "threshold": float(threshold),
        "fp_windows_total": float(positives_array.sum()),
        "fp_per_image": float(positives_array.mean()),
        "fp_per_image_std": float(positives_array.std(ddof=1)),
        "image_fp_rate": float((positives_array > 0).mean()),
        "max_probability_mean": float(max_array.mean()),
        "max_probability_p95": float(np.percentile(max_array, 95)),
    }


def _evaluate_positive(
    model: nn.Module,
    manifest: Path,
    *,
    threshold: float,
    crop_size: int,
    stride: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    frame = pd.read_csv(manifest)
    required = {"image_path", "mask_path"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Positive manifest missing columns: {sorted(missing)}")
    lesion_hits: list[int] = []
    any_hits: list[int] = []
    nonlesion_positive_windows: list[int] = []
    lesion_max_probs: list[float] = []
    image_max_probs: list[float] = []
    for _, row in frame.iterrows():
        image = _read_gray(Path(str(row["image_path"])))
        mask = _read_gray(Path(str(row["mask_path"]))) > 0
        scores, positions = _predict_windows(
            model,
            image,
            crop_size=crop_size,
            stride=stride,
            batch_size=batch_size,
            device=device,
        )
        overlaps = np.asarray(
            [
                bool(mask[top : top + crop_size, left : left + crop_size].any())
                for top, left in positions
            ],
            dtype=bool,
        )
        positives = scores >= threshold
        lesion_scores = scores[overlaps]
        lesion_max = float(lesion_scores.max()) if len(lesion_scores) else float(scores.max())
        lesion_max_probs.append(lesion_max)
        image_max_probs.append(float(scores.max()))
        lesion_hits.append(int(bool((positives & overlaps).any())))
        any_hits.append(int(bool(positives.any())))
        nonlesion_positive_windows.append(int((positives & ~overlaps).sum()))
    lesion_hits_array = np.asarray(lesion_hits, dtype=np.float64)
    any_hits_array = np.asarray(any_hits, dtype=np.float64)
    nonlesion_array = np.asarray(nonlesion_positive_windows, dtype=np.float64)
    lesion_max_array = np.asarray(lesion_max_probs, dtype=np.float64)
    image_max_array = np.asarray(image_max_probs, dtype=np.float64)
    return {
        "n_images": float(len(frame)),
        "threshold": float(threshold),
        "lesion_detected_rate": float(lesion_hits_array.mean()),
        "any_positive_rate": float(any_hits_array.mean()),
        "nonlesion_fp_per_image": float(nonlesion_array.mean()),
        "nonlesion_fp_per_image_std": float(nonlesion_array.std(ddof=1)),
        "lesion_max_probability_mean": float(lesion_max_array.mean()),
        "lesion_max_probability_p05": float(np.percentile(lesion_max_array, 5)),
        "image_max_probability_mean": float(image_max_array.mean()),
    }


def _seed_from_run_dir(run_dir: Path) -> int:
    text = run_dir.name
    marker = "seed"
    if marker not in text:
        return -1
    try:
        return int(text.split(marker, 1)[1].split("-", 1)[0])
    except ValueError:
        return -1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--normal-split", default="val")
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--positive-manifest", action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--crop-size", type=int, default=80)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--patch-fpr-threshold", type=float, default=0.05)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    normal_paths = _normal_paths(args.global_manifest, args.normal_split)
    positive_manifests = [_positive_manifest(spec) for spec in args.positive_manifest]
    groups = ["real_only", "copy_paste", "simple_insert", "rectification_v1"]
    rows: list[dict[str, object]] = []

    for run_dir in args.run_dir:
        seed = _seed_from_run_dir(run_dir)
        for group in groups:
            group_dir = run_dir / group
            model_path = group_dir / "model.pt"
            if not model_path.is_file():
                continue
            model = _load_model(model_path, device)
            thresholds = {
                "fixed_0_5": 0.5,
                f"patch_fpr_{int(args.patch_fpr_threshold * 100)}pct": _threshold_at_patch_fpr(
                    group_dir, args.patch_fpr_threshold
                ),
            }
            for threshold_name, threshold in thresholds.items():
                normal_metrics = _evaluate_normal(
                    model,
                    normal_paths,
                    threshold=threshold,
                    crop_size=args.crop_size,
                    stride=args.stride,
                    batch_size=args.batch_size,
                    device=device,
                )
                rows.append(
                    {
                        "seed": seed,
                        "group": group,
                        "threshold_name": threshold_name,
                        "dataset": "real_global_val_normal",
                        "dataset_type": "normal",
                        **normal_metrics,
                    }
                )
                for dataset_name, manifest in positive_manifests:
                    positive_metrics = _evaluate_positive(
                        model,
                        manifest,
                        threshold=threshold,
                        crop_size=args.crop_size,
                        stride=args.stride,
                        batch_size=args.batch_size,
                        device=device,
                    )
                    rows.append(
                        {
                            "seed": seed,
                            "group": group,
                            "threshold_name": threshold_name,
                            "dataset": dataset_name,
                            "dataset_type": "positive",
                            **positive_metrics,
                        }
                    )

    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "weak_detection_metrics.csv", index=False)
    metric_columns = [
        column
        for column in frame.columns
        if column
        not in {
            "seed",
            "group",
            "threshold_name",
            "dataset",
            "dataset_type",
        }
    ]
    summary = (
        frame.groupby(["group", "threshold_name", "dataset", "dataset_type"], sort=False)[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join([part for part in column if part]) if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    summary.to_csv(args.output_dir / "weak_detection_summary_mean_std.csv", index=False)

    config = {
        **vars(args),
        "run_dir": [str(path) for path in args.run_dir],
        "positive_manifest": args.positive_manifest,
        "device_resolved": str(device),
        "normal_count": len(normal_paths),
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True, default=str) + "\n"
    )

    normal_summary = summary[
        (summary["dataset_type"] == "normal") & (summary["threshold_name"] == "fixed_0_5")
    ]
    with (args.output_dir / "report.md").open("w") as handle:
        handle.write("# Weak Detection v1\n\n")
        handle.write(
            f"Sliding window setting: crop={args.crop_size}, stride={args.stride}. "
            "Normal FP/image is measured on real Global validation normal patches.\n\n"
        )
        handle.write("## Normal FP/Image at Threshold 0.5\n\n")
        handle.write("| Group | FP/image | Image FP rate | Max prob mean | Max prob p95 |\n")
        handle.write("| --- | ---: | ---: | ---: | ---: |\n")
        for _, row in normal_summary.iterrows():
            handle.write(
                f"| {row['group']} | "
                f"{row['fp_per_image_mean']:.4f} ± {row['fp_per_image_std']:.4f} | "
                f"{row['image_fp_rate_mean']:.4f} ± {row['image_fp_rate_std']:.4f} | "
                f"{row['max_probability_mean_mean']:.4f} ± {row['max_probability_mean_std']:.4f} | "
                f"{row['max_probability_p95_mean']:.4f} ± {row['max_probability_p95_std']:.4f} |\n"
            )
        handle.write("\n## Notes\n\n")
        handle.write(
            "- Threshold 0.5 is the direct classifier threshold. "
            "The CSV files also include a threshold calibrated to patch-level FPR <= 5%.\n"
        )
        handle.write(
            "- Positive synthetic held-out metrics are diagnostic only; normal FP/image is the main weak-detection safety check.\n"
        )


if __name__ == "__main__":
    main()
