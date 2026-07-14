#!/usr/bin/env python
"""Train Paired-ASCR and its lambda-zero controlled baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.downstream.datasets import PatchClassificationDataset
from dmgr_medical.downstream.metrics import evaluate
from dmgr_medical.downstream.paired import PairedPatchDataset, PairedTrainingRecord, training_record_from_pair
from dmgr_medical.downstream.records import (
    Record, global_negative_records, local_records, manifest_sha256,
)
from dmgr_medical.downstream.trainer import class_weights, seed_everything, write_records
from dmgr_medical.paired_ascr import (
    capture_features, freeze_batchnorm_stats, pair_attraction_loss, read_pair_manifest,
)
from dmgr_medical.patch_models import build_patch_model


def build_records(args: argparse.Namespace) -> tuple[list[PairedTrainingRecord], list[Record]]:
    real_train_pos = local_records(args.local_manifest, "train", source="real_local_train")
    real_train_neg = global_negative_records(
        args.global_manifest, "train", image_size=args.image_size,
        seed=args.negative_crop_seed, source="real_global_train_normal_crop",
    )
    paired = read_pair_manifest(args.pair_manifest, limit=args.synthetic_limit)
    paired_train = [training_record_from_pair(item, image_size=args.image_size) for item in paired]
    train = [PairedTrainingRecord(record) for record in real_train_pos + real_train_neg] + paired_train
    real_val_pos = local_records(args.local_manifest, "val", source="real_local_val")
    real_val_neg = global_negative_records(
        args.global_manifest, "val", image_size=args.image_size,
        seed=args.seed, source="real_global_val_normal_crop",
    )
    return train, real_val_pos + real_val_neg


def train_condition(
    name: str,
    *,
    pair_lambda: float,
    train_records: list[PairedTrainingRecord],
    val_records: list[Record],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, object]:
    seed_everything(args.model_seed)
    group_dir = args.output_dir / name
    group_dir.mkdir(parents=True, exist_ok=True)
    write_records(group_dir / "train_records.csv", [item.base for item in train_records])
    write_records(group_dir / "val_records.csv", val_records)
    train_dataset = PairedPatchDataset(
        train_records, image_size=args.image_size, train=True, seed=args.augmentation_seed,
        random_translate_px=0 if args.no_train_augmentation else args.random_translate_px,
        random_intensity_shift=0.0 if args.no_train_augmentation else args.random_intensity_shift,
        random_contrast=0.0 if args.no_train_augmentation else args.random_contrast,
        random_noise_std=0.0 if args.no_train_augmentation else args.random_noise_std,
        random_gamma_min=1.0 if args.no_train_augmentation else args.random_gamma_min,
        random_gamma_max=1.0 if args.no_train_augmentation else args.random_gamma_max,
    )
    val_dataset = PatchClassificationDataset(
        val_records, image_size=args.image_size, train=False, seed=args.augmentation_seed,
        random_horizontal_flip=False, random_translate_px=0, random_intensity_shift=0.0,
        random_contrast=0.0, random_noise_std=0.0, random_gamma_min=1.0,
        random_gamma_max=1.0, photometric_probability=0.0, negative_photometric_scale=1.0,
    )
    base_records = [item.base for item in train_records]
    sampler = WeightedRandomSampler(
        class_weights(base_records), num_samples=args.steps * args.batch_size,
        replacement=True, generator=torch.Generator().manual_seed(args.sampler_seed),
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, sampler=sampler, drop_last=True,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.eval_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    model = build_patch_model("small_cnn").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    history: list[dict[str, float]] = []
    iterator = iter(train_loader)
    model.train()
    with capture_features(model) as captured:
        for step in range(1, args.steps + 1):
            batch = next(iterator)
            base = batch["image"].to(device, non_blocking=True)
            low = batch["low_image"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True)
            lesion = batch["lesion_mask"].to(device, non_blocking=True)
            ring = batch["ring_mask"].to(device, non_blocking=True)
            active = batch["is_paired"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            captured.clear()
            base_logits = model(base)
            if len(captured) != 1:
                raise RuntimeError(f"base forward captured {len(captured)} feature tensors")
            base_features = captured[-1]
            captured.clear()
            if args.low_branch_bn_mode == "bn_locked":
                with freeze_batchnorm_stats(model):
                    model(low)
            else:
                model(low)
            if len(captured) != 1:
                raise RuntimeError(f"low forward captured {len(captured)} feature tensors")
            low_features = captured[-1]
            detection_loss = criterion(base_logits, label)
            pair_loss, margins = pair_attraction_loss(
                base_features, low_features, lesion, ring, active, delta=args.pair_delta,
            )
            loss = detection_loss + float(pair_lambda) * pair_loss
            loss.backward()
            optimizer.step()
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                with torch.no_grad():
                    accuracy = ((torch.sigmoid(base_logits) >= 0.5).float() == label).float().mean()
                history.append({
                    "step": float(step), "train_loss": float(loss.detach().cpu()),
                    "detection_loss": float(detection_loss.detach().cpu()),
                    "pair_loss": float(pair_loss.detach().cpu()),
                    "pair_margin_mean": float(margins.detach().mean().cpu()) if margins.numel() else float("nan"),
                    "paired_batch_count": float(active.sum().detach().cpu()),
                    "train_batch_accuracy": float(accuracy.detach().cpu()),
                })
    metrics, predictions = evaluate(model, val_loader, device)
    result: dict[str, object] = {
        "group": name, "pair_lambda": float(pair_lambda), "pair_delta": float(args.pair_delta),
        "low_branch_bn_mode": args.low_branch_bn_mode,
        "train_count": len(train_records),
        "train_positive": sum(item.base.label for item in train_records),
        "train_negative": sum(item.base.label == 0 for item in train_records),
        "train_synthetic_positive": sum(item.is_paired for item in train_records),
        "val_count": len(val_records), **metrics,
    }
    (group_dir / "metrics.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    pd.DataFrame(history).to_csv(group_dir / "train_history.csv", index=False)
    pd.DataFrame(predictions).to_csv(group_dir / "val_predictions.csv", index=False)
    torch.save({"model_state_dict": model.state_dict(), "args": vars(args), "metrics": result},
               group_dir / "model.pt")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-manifest", type=Path, required=True)
    parser.add_argument("--local-manifest", type=Path, required=True)
    parser.add_argument("--pair-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--condition", action="append",
        choices=("paired_lambda0", "paired_ascr", "paired_lambda0_bnlocked", "paired_ascr_bnlocked"),
    )
    parser.add_argument("--low-branch-bn-mode", choices=("shared", "bn_locked"), default="shared")
    parser.add_argument("--pair-lambda", type=float, required=True)
    parser.add_argument("--pair-delta", type=float, required=True)
    parser.add_argument("--synthetic-limit", type=int, default=66)
    parser.add_argument("--image-size", type=int, default=80)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=9101)
    parser.add_argument("--model-seed", type=int, default=9201)
    parser.add_argument("--sampler-seed", type=int, default=9101)
    parser.add_argument("--augmentation-seed", type=int, default=9101)
    parser.add_argument("--negative-crop-seed", type=int, default=9101)
    parser.add_argument("--random-translate-px", type=int, default=4)
    parser.add_argument("--random-intensity-shift", type=float, default=0.10)
    parser.add_argument("--random-contrast", type=float, default=0.20)
    parser.add_argument("--random-noise-std", type=float, default=0.03)
    parser.add_argument("--random-gamma-min", type=float, default=0.70)
    parser.add_argument("--random-gamma-max", type=float, default=1.40)
    parser.add_argument("--no-train-augmentation", action="store_true")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.pair_lambda <= 0 or args.pair_delta <= 0:
        raise ValueError("pair lambda and delta must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    train_records, val_records = build_records(args)
    conditions = args.condition or ["paired_lambda0", "paired_ascr"]
    if any(name.endswith("_bnlocked") for name in conditions) and args.low_branch_bn_mode != "bn_locked":
        raise ValueError("bnlocked conditions require --low-branch-bn-mode bn_locked")
    config = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "device_resolved": str(device), "pair_manifest_sha256": manifest_sha256(args.pair_manifest),
        "frozen_test_used": False, "conditions": conditions,
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    results = []
    for condition in conditions:
        result = train_condition(
            condition,
            pair_lambda=0.0 if condition in ("paired_lambda0", "paired_lambda0_bnlocked") else args.pair_lambda,
            train_records=train_records, val_records=val_records, args=args, device=device,
        )
        results.append(result)
        print(json.dumps(result, sort_keys=True))
    pd.DataFrame(results).to_csv(args.output_dir / "summary.csv", index=False)


if __name__ == "__main__":
    main()
