"""Training orchestration for one downstream patch-classification group."""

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

from dmgr_medical.patch_models import build_patch_model
from .datasets import PatchClassificationDataset
from .metrics import evaluate
from .records import Record
from .samplers import DrawIndexedSampler, FixedRatioBatchSampler, SourceBalancedBatchSampler


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def class_weights(records: list[Record]) -> torch.Tensor:
    labels = np.asarray([record.label for record in records], dtype=np.int64)
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    weights = np.asarray([1.0 / max(1.0, counts[label]) for label in labels], dtype=np.float64)
    return torch.as_tensor(weights / weights.mean(), dtype=torch.double)


def write_records(path: Path, records: Iterable[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    records = list(records)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(records[0]).keys()))
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def scanner_consistency_penalty(
    clean_logits: torch.Tensor,
    perturbed_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    margin: float,
) -> torch.Tensor:
    """Preserve positive evidence and suppress perturbation-induced negative evidence."""
    anchor = clean_logits.detach()
    positive_drop = torch.relu(anchor - perturbed_logits - float(margin)).square()
    negative_rise = torch.relu(perturbed_logits - anchor - float(margin)).square()
    return torch.where(labels >= 0.5, positive_drop, negative_rise)


def train_group(*, group_name: str, train_records: list[Record], val_records: list[Record],
    args: argparse.Namespace, output_dir: Path, device: torch.device) -> dict[str, object]:
    seed_everything(args.model_seed)
    consistency_weight = float(getattr(args, "scanner_consistency_weight", 0.0))
    consistency_margin = float(getattr(args, "scanner_consistency_margin", 0.1))
    positive_consistency_multiplier = float(
        getattr(args, "scanner_positive_consistency_multiplier", 1.0)
    )
    if consistency_weight < 0.0:
        raise ValueError("scanner_consistency_weight must be non-negative")
    if consistency_margin < 0.0:
        raise ValueError("scanner_consistency_margin must be non-negative")
    if positive_consistency_multiplier <= 0.0:
        raise ValueError("scanner_positive_consistency_multiplier must be positive")
    group_dir = output_dir / group_name
    group_dir.mkdir(parents=True, exist_ok=True)
    write_records(group_dir / "train_records.csv", train_records)
    write_records(group_dir / "val_records.csv", val_records)
    train_dataset = PatchClassificationDataset(
        train_records, image_size=args.image_size, train=True, seed=args.augmentation_seed,
        random_horizontal_flip=not args.no_train_augmentation,
        random_translate_px=0 if args.no_train_augmentation else args.random_translate_px,
        random_intensity_shift=0.0 if args.no_train_augmentation else args.random_intensity_shift,
        random_contrast=0.0 if args.no_train_augmentation else args.random_contrast,
        random_noise_std=0.0 if args.no_train_augmentation else args.random_noise_std,
        random_gamma_min=1.0 if args.no_train_augmentation else args.random_gamma_min,
        random_gamma_max=1.0 if args.no_train_augmentation else args.random_gamma_max,
        photometric_probability=0.0 if args.no_train_augmentation else args.photometric_probability,
        negative_photometric_scale=args.negative_photometric_scale,
        fresh_augmentation_per_draw=bool(
            getattr(args, "fresh_augmentation_per_draw", False)
        ),
        fresh_negative_augmentation_per_draw=bool(
            getattr(args, "fresh_negative_augmentation_per_draw", False)
        ),
        return_clean_image=consistency_weight > 0.0,
        random_blur_sigma_min=(
            0.0 if args.no_train_augmentation
            else float(getattr(args, "random_blur_sigma_min", 0.0))
        ),
        random_blur_sigma_max=(
            0.0 if args.no_train_augmentation
            else float(getattr(args, "random_blur_sigma_max", 0.0))
        ),
        random_blur_probability=(
            0.0 if args.no_train_augmentation
            else float(getattr(args, "random_blur_probability", 0.0))
        ),
    )
    val_dataset = PatchClassificationDataset(
        val_records, image_size=args.image_size, train=False, seed=args.augmentation_seed,
        random_horizontal_flip=False, random_translate_px=0, random_intensity_shift=0.0,
        random_contrast=0.0, random_noise_std=0.0, random_gamma_min=1.0,
        random_gamma_max=1.0, photometric_probability=0.0, negative_photometric_scale=1.0,
    )
    if bool(getattr(args, "source_balanced_batches", False)):
        if args.hard_negative_fraction is not None:
            raise ValueError(
                "source-balanced batches cannot be combined with hard negatives"
            )
        real_positive = [
            i
            for i, record in enumerate(train_records)
            if record.label == 1 and not record.source.startswith("synthetic_")
        ]
        synthetic_positive = [
            i
            for i, record in enumerate(train_records)
            if record.label == 1 and record.source.startswith("synthetic_")
        ]
        negative = [
            i for i, record in enumerate(train_records) if record.label == 0
        ]
        requested_synthetic = int(
            getattr(args, "synthetic_positive_per_batch", 4)
        )
        synthetic_count = requested_synthetic if synthetic_positive else 0
        batch_sampler = SourceBalancedBatchSampler(
            real_positive,
            synthetic_positive,
            negative,
            batch_size=args.batch_size,
            synthetic_positive_count=synthetic_count,
            steps=args.steps,
            seed=args.sampler_seed,
            include_draw_index=bool(
                getattr(args, "fresh_augmentation_per_draw", False)
                or getattr(args, "fresh_negative_augmentation_per_draw", False)
            ),
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
    elif args.hard_negative_fraction is None:
        sampler = WeightedRandomSampler(class_weights(train_records),
            num_samples=args.steps * args.batch_size, replacement=True,
            generator=torch.Generator().manual_seed(args.sampler_seed))
        if bool(
            getattr(args, "fresh_augmentation_per_draw", False)
            or getattr(args, "fresh_negative_augmentation_per_draw", False)
        ):
            sampler = DrawIndexedSampler(sampler)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler,
            num_workers=args.num_workers, pin_memory=device.type == "cuda", drop_last=True)
    else:
        positive = [i for i, record in enumerate(train_records) if record.label == 1]
        hard = [i for i, record in enumerate(train_records) if record.source == "real_global_train_hard_negative"]
        ordinary = [i for i, record in enumerate(train_records)
            if record.label == 0 and record.source != "real_global_train_hard_negative"]
        batch_sampler = FixedRatioBatchSampler(positive, ordinary, hard,
            batch_size=args.batch_size, hard_fraction=args.hard_negative_fraction,
            steps=args.steps, seed=args.sampler_seed)
        train_loader = DataLoader(train_dataset, batch_sampler=batch_sampler,
            num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_dataset, batch_size=args.eval_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda")
    model = build_patch_model(args.model_arch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    synthetic_loss_weight = float(getattr(args, "synthetic_loss_weight", 1.0))
    if not 0.0 < synthetic_loss_weight <= 1.0:
        raise ValueError("synthetic_loss_weight must be in (0, 1]")
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    history: list[dict[str, float]] = []
    iterator = iter(train_loader)
    model.train()
    for step in range(1, args.steps + 1):
        batch = next(iterator)
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(image)
        perturbed_classification = criterion(logits, label)
        consistency_per_sample = torch.zeros_like(perturbed_classification)
        if consistency_weight > 0.0:
            clean_image = batch["clean_image"].to(device, non_blocking=True)
            clean_logits = model(clean_image)
            clean_classification = criterion(clean_logits, label)
            per_sample_loss = 0.5 * (
                perturbed_classification + clean_classification
            )
            consistency_per_sample = scanner_consistency_penalty(
                clean_logits,
                logits,
                label,
                margin=consistency_margin,
            )
        else:
            per_sample_loss = perturbed_classification
        source = list(batch["source"])
        loss_weights = torch.ones_like(per_sample_loss)
        synthetic_mask = torch.as_tensor(
            [value.startswith("synthetic_") for value in source],
            device=device,
            dtype=torch.bool,
        )
        loss_weights[synthetic_mask] = synthetic_loss_weight
        classification_loss = (per_sample_loss * loss_weights).mean()
        consistency_class_weights = torch.where(
            label >= 0.5,
            torch.full_like(label, positive_consistency_multiplier),
            torch.ones_like(label),
        )
        consistency_loss = (
            consistency_per_sample * loss_weights * consistency_class_weights
        ).mean()
        loss = classification_loss + consistency_weight * consistency_loss
        loss.backward()
        optimizer.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            with torch.no_grad():
                accuracy = ((torch.sigmoid(logits) >= 0.5).float() == label).float().mean()
            history.append({
                "step": float(step),
                "train_loss": float(loss.detach().cpu()),
                "classification_loss": float(classification_loss.detach().cpu()),
                "scanner_consistency_loss": float(consistency_loss.detach().cpu()),
                "train_batch_accuracy": float(accuracy.detach().cpu()),
            })
    metrics, predictions = evaluate(model, val_loader, device)
    positive_count = int(sum(record.label for record in train_records))
    result = {
        "group": group_name, "train_count": len(train_records),
        "train_positive": positive_count, "train_negative": len(train_records) - positive_count,
        "train_synthetic_positive": int(sum(record.label == 1 and record.source.startswith("synthetic_") for record in train_records)),
        "train_hard_negative": int(sum(record.source == "real_global_train_hard_negative" for record in train_records)),
        "source_balanced_batches": bool(
            getattr(args, "source_balanced_batches", False)
        ),
        "synthetic_positive_per_batch": int(
            getattr(args, "synthetic_positive_per_batch", 4)
        ),
        "fresh_augmentation_per_draw": bool(
            getattr(args, "fresh_augmentation_per_draw", False)
        ),
        "fresh_negative_augmentation_per_draw": bool(
            getattr(args, "fresh_negative_augmentation_per_draw", False)
        ),
        "scanner_consistency_weight": consistency_weight,
        "scanner_consistency_margin": consistency_margin,
        "scanner_positive_consistency_multiplier": positive_consistency_multiplier,
        "random_blur_sigma_min": float(
            getattr(args, "random_blur_sigma_min", 0.0)
        ),
        "random_blur_sigma_max": float(
            getattr(args, "random_blur_sigma_max", 0.0)
        ),
        "random_blur_probability": float(
            getattr(args, "random_blur_probability", 0.0)
        ),
        "synthetic_loss_weight": synthetic_loss_weight,
        "val_count": len(val_records), "val_positive": int(sum(record.label for record in val_records)),
        "val_negative": int(len(val_records) - sum(record.label for record in val_records)), **metrics,
    }
    (group_dir / "metrics.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    pd.DataFrame(history).to_csv(group_dir / "train_history.csv", index=False)
    pd.DataFrame(predictions).to_csv(group_dir / "val_predictions.csv", index=False)
    torch.save({"model_state_dict": model.state_dict(), "args": vars(args), "metrics": result},
        group_dir / "model.pt")
    return result
