#!/usr/bin/env python
"""Run a fixed downstream patch-classification sanity experiment.

The task is intentionally small: classify 80x80 lesion patches against 80x80
normal background crops. Validation is always real Local validation positives
plus real Global validation negatives. Augmentation groups only differ by the
synthetic positive crops added to the same real training set.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401

from dmgr_medical.patch_models import MODEL_ARCHITECTURES, build_patch_model
from dmgr_medical.downstream.records import (
    Record,
    global_negative_records as _global_negative_records,
    local_records as _local_records,
    manifest_sha256 as _manifest_sha256,
    named_manifest as _named_manifest,
    negative_records_from_manifest as _negative_records_from_manifest,
    oversampled_positive_records as _oversampled_positive_records,
    synthetic_positive_records as _synthetic_positive_records,
)
from dmgr_medical.downstream.datasets import PatchClassificationDataset
from dmgr_medical.downstream.samplers import FixedRatioBatchSampler


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    pos_rank_sum = float(ranks[labels == 1].sum())
    return (pos_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores)
    sorted_labels = labels[order]
    tp = np.cumsum(sorted_labels == 1)
    precision = tp / (np.arange(len(labels)) + 1)
    return float((precision * (sorted_labels == 1)).sum() / positives)


def _sensitivity_at_fpr(labels: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    thresholds = np.r_[np.inf, np.sort(np.unique(scores))[::-1], -np.inf]
    positives = max(1, int(labels.sum()))
    negatives = max(1, int(len(labels) - labels.sum()))
    best = 0.0
    for threshold in thresholds:
        pred = scores >= threshold
        tp = int(((pred == 1) & (labels == 1)).sum())
        fp = int(((pred == 1) & (labels == 0)).sum())
        fpr = fp / negatives
        if fpr <= max_fpr:
            best = max(best, tp / positives)
    return float(best)


def _metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    pred = scores >= 0.5
    positives = max(1, int(labels.sum()))
    negatives = max(1, int(len(labels) - labels.sum()))
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    recall = tp / positives
    fpr = fp / negatives
    specificity = tn / negatives
    precision = tp / max(1, tp + fp)
    accuracy = (tp + tn) / len(labels)
    return {
        "val_auc": float(_auc(labels, scores)),
        "val_average_precision": float(_average_precision(labels, scores)),
        "val_accuracy_at_0_5": float(accuracy),
        "val_balanced_accuracy_at_0_5": float((recall + specificity) / 2.0),
        "val_recall_at_0_5": float(recall),
        "val_specificity_at_0_5": float(specificity),
        "val_precision_at_0_5": float(precision),
        "val_fpr_at_0_5": float(fpr),
        "val_normal_patch_fp_rate_at_0_5": float(fpr),
        "val_sensitivity_at_fpr_1pct": _sensitivity_at_fpr(labels, scores, 0.01),
        "val_sensitivity_at_fpr_5pct": _sensitivity_at_fpr(labels, scores, 0.05),
        "val_sensitivity_at_fpr_10pct": _sensitivity_at_fpr(labels, scores, 0.10),
        "val_positive_mean_prob": float(scores[labels == 1].mean()),
        "val_negative_mean_prob": float(scores[labels == 0].mean()),
        "val_tp_at_0_5": float(tp),
        "val_fp_at_0_5": float(fp),
        "val_tn_at_0_5": float(tn),
        "val_fn_at_0_5": float(fn),
    }


@torch.no_grad()
def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[dict[str, float], list[dict[str, object]]]:
    model.eval()
    labels: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    rows: list[dict[str, object]] = []
    for batch in loader:
        image = batch["image"].to(device)
        label = batch["label"].cpu().numpy().astype(np.int64)
        score = torch.sigmoid(model(image)).detach().cpu().numpy()
        labels.append(label)
        scores.append(score)
        for sample_id, source, y, p in zip(batch["sample_id"], batch["source"], label, score, strict=True):
            rows.append(
                {
                    "sample_id": str(sample_id),
                    "source": str(source),
                    "label": int(y),
                    "probability": float(p),
                }
            )
    label_array = np.concatenate(labels)
    score_array = np.concatenate(scores)
    return _metrics(label_array, score_array), rows


def _class_weights(records: list[Record]) -> torch.Tensor:
    labels = np.asarray([record.label for record in records], dtype=np.int64)
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    weights = np.asarray([1.0 / max(1.0, counts[label]) for label in labels], dtype=np.float64)
    weights /= weights.mean()
    return torch.as_tensor(weights, dtype=torch.double)


def _write_records(path: Path, records: Iterable[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    records = list(records)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(records[0]).keys()))
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def _train_group(
    *,
    group_name: str,
    train_records: list[Record],
    val_records: list[Record],
    args: argparse.Namespace,
    output_dir: Path,
    device: torch.device,
) -> dict[str, object]:
    _seed_everything(args.model_seed)
    group_dir = output_dir / group_name
    group_dir.mkdir(parents=True, exist_ok=True)
    _write_records(group_dir / "train_records.csv", train_records)
    _write_records(group_dir / "val_records.csv", val_records)

    train_dataset = PatchClassificationDataset(
        train_records,
        image_size=args.image_size,
        train=True,
        seed=args.augmentation_seed,
        random_horizontal_flip=not args.no_train_augmentation,
        random_translate_px=0 if args.no_train_augmentation else args.random_translate_px,
        random_intensity_shift=0.0 if args.no_train_augmentation else args.random_intensity_shift,
        random_contrast=0.0 if args.no_train_augmentation else args.random_contrast,
        random_noise_std=0.0 if args.no_train_augmentation else args.random_noise_std,
        random_gamma_min=1.0 if args.no_train_augmentation else args.random_gamma_min,
        random_gamma_max=1.0 if args.no_train_augmentation else args.random_gamma_max,
        photometric_probability=0.0 if args.no_train_augmentation else args.photometric_probability,
        negative_photometric_scale=args.negative_photometric_scale,
    )
    val_dataset = PatchClassificationDataset(
        val_records,
        image_size=args.image_size,
        train=False,
        seed=args.augmentation_seed,
        random_horizontal_flip=False,
        random_translate_px=0,
        random_intensity_shift=0.0,
        random_contrast=0.0,
        random_noise_std=0.0,
        random_gamma_min=1.0,
        random_gamma_max=1.0,
        photometric_probability=0.0,
        negative_photometric_scale=1.0,
    )
    if args.hard_negative_fraction is None:
        sampler = WeightedRandomSampler(
            _class_weights(train_records),
            num_samples=args.steps * args.batch_size,
            replacement=True,
            generator=torch.Generator().manual_seed(args.sampler_seed),
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            drop_last=True,
        )
    else:
        positive_indices = [index for index, record in enumerate(train_records) if record.label == 1]
        hard_indices = [
            index
            for index, record in enumerate(train_records)
            if record.source == "real_global_train_hard_negative"
        ]
        ordinary_indices = [
            index
            for index, record in enumerate(train_records)
            if record.label == 0 and record.source != "real_global_train_hard_negative"
        ]
        batch_sampler = FixedRatioBatchSampler(
            positive_indices,
            ordinary_indices,
            hard_indices,
            batch_size=args.batch_size,
            hard_fraction=args.hard_negative_fraction,
            steps=args.steps,
            seed=args.sampler_seed,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = build_patch_model(args.model_arch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    history: list[dict[str, float]] = []
    iterator = iter(train_loader)
    model.train()
    for step in range(1, args.steps + 1):
        batch = next(iterator)
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(image)
        loss = criterion(logits, label)
        loss.backward()
        optimizer.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            with torch.no_grad():
                prob = torch.sigmoid(logits)
                pred = prob >= 0.5
                acc = (pred.float() == label).float().mean()
            history.append(
                {
                    "step": float(step),
                    "train_loss": float(loss.detach().cpu().item()),
                    "train_batch_accuracy": float(acc.detach().cpu().item()),
                }
            )

    metrics, prediction_rows = _evaluate(model, val_loader, device)
    train_counts = {
        "train_count": len(train_records),
        "train_positive": int(sum(record.label for record in train_records)),
        "train_negative": int(len(train_records) - sum(record.label for record in train_records)),
        "train_synthetic_positive": int(
            sum(record.label == 1 and record.source.startswith("synthetic_") for record in train_records)
        ),
        "train_hard_negative": int(
            sum(record.source == "real_global_train_hard_negative" for record in train_records)
        ),
        "val_count": len(val_records),
        "val_positive": int(sum(record.label for record in val_records)),
        "val_negative": int(len(val_records) - sum(record.label for record in val_records)),
    }
    result = {
        "group": group_name,
        **train_counts,
        **metrics,
    }
    with (group_dir / "metrics.json").open("w") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
    pd.DataFrame(history).to_csv(group_dir / "train_history.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(group_dir / "val_predictions.csv", index=False)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "metrics": result,
        },
        group_dir / "model.pt",
    )
    return result


def _report(results: list[dict[str, object]], output_dir: Path, args: argparse.Namespace) -> None:
    frame = pd.DataFrame(results)
    frame.to_csv(output_dir / "summary.csv", index=False)
    columns = [
        "group",
        "train_positive",
        "train_negative",
        "train_synthetic_positive",
        "val_auc",
        "val_average_precision",
        "val_recall_at_0_5",
        "val_normal_patch_fp_rate_at_0_5",
        "val_sensitivity_at_fpr_5pct",
        "val_balanced_accuracy_at_0_5",
    ]
    with (output_dir / "report.md").open("w") as handle:
        handle.write("# Downstream Patch Classification v1\n\n")
        handle.write("## Fixed Training Setting\n\n")
        handle.write(f"- Task: 80x80 lesion patch classification.\n")
        handle.write(f"- Seed: {args.seed}\n")
        handle.write(f"- Steps: {args.steps}\n")
        handle.write(f"- Batch size: {args.batch_size}\n")
        handle.write(f"- Optimizer: AdamW, lr={args.lr}, weight_decay={args.weight_decay}\n")
        handle.write("- Validation: real Local validation positives + real Global validation normal crops.\n")
        handle.write("- All groups use the same model, validation set, seed, optimizer, steps, and evaluation script.\n\n")
        handle.write("## Results\n\n")
        handle.write("| Group | Train + | Train - | Synthetic + | AUC | AP | Recall@0.5 | Normal FP@0.5 | Sens@FPR<=5% | BalAcc@0.5 |\n")
        handle.write("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for _, row in frame[columns].iterrows():
            handle.write(
                "| {group} | {train_positive:.0f} | {train_negative:.0f} | "
                "{train_synthetic_positive:.0f} | {val_auc:.4f} | {val_average_precision:.4f} | "
                "{val_recall_at_0_5:.4f} | {val_normal_patch_fp_rate_at_0_5:.4f} | "
                "{val_sensitivity_at_fpr_5pct:.4f} | {val_balanced_accuracy_at_0_5:.4f} |\n".format(
                    **row.to_dict()
                )
            )
        handle.write("\n## Interpretation Notes\n\n")
        handle.write("- This is a small downstream sanity experiment, not the final detector.\n")
        handle.write("- Real-only has no synthetic positives; augmented groups add exactly the same number of synthetic positives.\n")
        handle.write("- The most important early signal is whether recall/sensitivity improves without raising normal patch FP.\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--local-manifest", type=Path, required=True)
    parser.add_argument("--copy-paste-manifest", type=Path, required=True)
    parser.add_argument("--simple-insert-manifest", type=Path, required=True)
    parser.add_argument("--ascr-manifest", type=Path, required=True)
    parser.add_argument(
        "--extra-synthetic-manifest",
        action="append",
        default=[],
        help="Additional synthetic positive group as NAME=PATH.",
    )
    parser.add_argument(
        "--include-group",
        action="append",
        help="Train only selected group(s). Can be repeated.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=80)
    parser.add_argument("--model-arch", choices=sorted(MODEL_ARCHITECTURES), default="small_cnn")
    parser.add_argument("--synthetic-limit", type=int, default=256)
    parser.add_argument("--seed", type=int, default=9101)
    parser.add_argument("--model-seed", type=int)
    parser.add_argument("--sampler-seed", type=int)
    parser.add_argument("--augmentation-seed", type=int)
    parser.add_argument("--negative-crop-seed", type=int)
    parser.add_argument("--negative-crop-manifest", type=Path)
    parser.add_argument("--hard-negative-manifest", type=Path)
    parser.add_argument("--hard-negative-fraction", type=float)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--no-train-augmentation", action="store_true")
    parser.add_argument("--random-translate-px", type=int, default=4)
    parser.add_argument("--random-intensity-shift", type=float, default=0.04)
    parser.add_argument("--random-contrast", type=float, default=0.08)
    parser.add_argument("--random-noise-std", type=float, default=0.015)
    parser.add_argument("--random-gamma-min", type=float, default=1.0)
    parser.add_argument("--random-gamma-max", type=float, default=1.0)
    parser.add_argument("--photometric-probability", type=float, default=1.0)
    parser.add_argument("--negative-photometric-scale", type=float, default=1.0)
    return parser.parse_args()


def resolve_component_seeds(args: argparse.Namespace) -> argparse.Namespace:
    for name in ("model_seed", "sampler_seed", "augmentation_seed", "negative_crop_seed"):
        if getattr(args, name) is None:
            setattr(args, name, int(args.seed))
    return args


def validate_hard_negative_args(args: argparse.Namespace) -> None:
    fraction = args.hard_negative_fraction
    if fraction is None:
        if args.hard_negative_manifest is not None:
            raise ValueError("hard-negative manifest requires --hard-negative-fraction")
        return
    if fraction not in {0.0, 0.25, 0.5}:
        raise ValueError("hard-negative fraction must be one of 0, 0.25, or 0.5")
    if fraction > 0 and args.hard_negative_manifest is None:
        raise ValueError("positive hard-negative fraction requires a hard-negative manifest")


def main() -> None:
    args = resolve_component_seeds(parse_args())
    validate_hard_negative_args(args)
    args.negative_crop_manifest_sha256 = (
        _manifest_sha256(args.negative_crop_manifest)
        if args.negative_crop_manifest is not None
        else None
    )
    args.hard_negative_manifest_sha256 = (
        _manifest_sha256(args.hard_negative_manifest)
        if args.hard_negative_manifest is not None
        else None
    )
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    _seed_everything(args.model_seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "config.json").open("w") as handle:
        json.dump({**vars(args), "device_resolved": str(device)}, handle, indent=2, default=str, sort_keys=True)

    real_train_pos = _local_records(args.local_manifest, "train", source="real_local_train")
    real_val_pos = _local_records(args.local_manifest, "val", source="real_local_val")
    global_frame = pd.read_csv(args.global_manifest)
    validation_global = global_frame[
        global_frame["kind"].eq("global") & global_frame["split"].eq("val")
    ]
    validation_patch_ids = set(validation_global["patch_id"].astype(str))
    validation_patient_ids = {
        value
        for value in validation_global.get("patient_id", pd.Series(dtype=str)).dropna().astype(str)
        if value and value != "nan"
    }
    if args.negative_crop_manifest is None:
        real_train_neg = _global_negative_records(
            args.global_manifest,
            "train",
            image_size=args.image_size,
            seed=args.negative_crop_seed,
            source="real_global_train_normal_crop",
        )
    else:
        real_train_neg = _negative_records_from_manifest(
            args.negative_crop_manifest,
            image_size=args.image_size,
            validation_patch_ids=validation_patch_ids,
            validation_patient_ids=validation_patient_ids,
        )
    hard_train_neg: list[Record] = []
    if args.hard_negative_manifest is not None:
        hard_train_neg = _negative_records_from_manifest(
            args.hard_negative_manifest,
            image_size=args.image_size,
            validation_patch_ids=validation_patch_ids,
            validation_patient_ids=validation_patient_ids,
            source="real_global_train_hard_negative",
        )
        overlap = {record.sample_id for record in real_train_neg} & {
            record.sample_id for record in hard_train_neg
        }
        if overlap:
            raise ValueError(f"ordinary and hard-negative sample IDs overlap: {sorted(overlap)[:5]}")
    real_val_neg = _global_negative_records(
        args.global_manifest,
        "val",
        image_size=args.image_size,
        seed=args.seed,
        source="real_global_val_normal_crop",
    )
    val_records = real_val_pos + real_val_neg
    synthetic_groups = {
        "real_only": [],
        "real_only_oversampled": _oversampled_positive_records(
            real_train_pos, limit=args.synthetic_limit, seed=args.seed
        ),
        "copy_paste": _synthetic_positive_records(
            args.copy_paste_manifest,
            source="synthetic_copy_paste",
            limit=args.synthetic_limit,
        ),
        "simple_insert": _synthetic_positive_records(
            args.simple_insert_manifest,
            source="synthetic_simple_insert",
            limit=args.synthetic_limit,
        ),
        "ascr": _synthetic_positive_records(
            args.ascr_manifest,
            source="synthetic_ascr",
            limit=args.synthetic_limit,
        ),
    }
    for name, manifest in (_named_manifest(spec) for spec in args.extra_synthetic_manifest):
        if name in synthetic_groups:
            raise ValueError(f"Duplicate group name: {name}")
        synthetic_groups[name] = _synthetic_positive_records(
            manifest,
            source=f"synthetic_{name}",
            limit=args.synthetic_limit,
        )
    if args.include_group:
        include = set(args.include_group)
        missing = include - set(synthetic_groups)
        if missing:
            raise ValueError(f"Requested unknown groups: {sorted(missing)}")
        synthetic_groups = {
            name: records for name, records in synthetic_groups.items() if name in include
        }

    results: list[dict[str, object]] = []
    for group_name, synthetic_pos in synthetic_groups.items():
        train_records = real_train_pos + synthetic_pos + real_train_neg + hard_train_neg
        result = _train_group(
            group_name=group_name,
            train_records=train_records,
            val_records=val_records,
            args=args,
            output_dir=args.output_dir,
            device=device,
        )
        results.append(result)
        print(json.dumps(result, sort_keys=True))
    _report(results, args.output_dir, args)


if __name__ == "__main__":
    main()
