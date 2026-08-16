"""Training loop for one frozen downstream detector."""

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
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader

from dmgr_medical.patch_models import build_patch_model
from .datasets import PatchClassificationDataset
from .metrics import evaluate
from .records import Record
from .samplers import SourceBalancedBatchSampler


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def write_records(path: Path, records: Iterable[Record]) -> None:
    records = list(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(records[0]).keys()))
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


@torch.no_grad()
def refresh_batch_norm(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> None:
    layers = [
        module
        for module in model.modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm)
    ]
    if not layers:
        return
    momenta = {module: module.momentum for module in layers}
    for module in layers:
        module.reset_running_stats()
        module.momentum = None
    model.train()
    for batch in loader:
        model(batch["image"].to(device, non_blocking=True))
    for module, momentum in momenta.items():
        module.momentum = momentum


def train_group(
    *,
    group_name: str,
    train_records: list[Record],
    val_records: list[Record],
    args: argparse.Namespace,
    output_dir: Path,
    device: torch.device,
) -> dict[str, object]:
    seed_everything(args.model_seed)
    group_dir = output_dir / group_name
    group_dir.mkdir(parents=True, exist_ok=True)
    write_records(group_dir / "train_records.csv", train_records)
    write_records(group_dir / "val_records.csv", val_records)

    train_dataset = PatchClassificationDataset(
        train_records,
        image_size=args.image_size,
        train=True,
        seed=args.augmentation_seed,
        random_translate_px=args.random_translate_px,
        random_intensity_shift=args.random_intensity_shift,
        random_contrast=args.random_contrast,
        random_noise_std=args.random_noise_std,
        photometric_probability=args.photometric_probability,
    )
    val_dataset = PatchClassificationDataset(
        val_records,
        image_size=args.image_size,
        train=False,
        seed=args.augmentation_seed,
        random_translate_px=0,
        random_intensity_shift=0.0,
        random_contrast=0.0,
        random_noise_std=0.0,
        photometric_probability=0.0,
    )
    real_positive = [
        index
        for index, record in enumerate(train_records)
        if record.label == 1 and not record.source.startswith("synthetic_")
    ]
    synthetic_positive = [
        index
        for index, record in enumerate(train_records)
        if record.label == 1 and record.source.startswith("synthetic_")
    ]
    negative = [
        index for index, record in enumerate(train_records) if record.label == 0
    ]
    batch_sampler = SourceBalancedBatchSampler(
        real_positive,
        synthetic_positive,
        negative,
        batch_size=args.batch_size,
        synthetic_positive_count=args.synthetic_positive_per_batch,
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
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    criterion = nn.BCEWithLogitsLoss()
    swa_model = AveragedModel(model)
    history: list[dict[str, float]] = []
    model.train()
    for step, batch in enumerate(train_loader, start=1):
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(image)
        loss = criterion(logits, label)
        loss.backward()
        optimizer.step()
        if step >= args.swa_start_step:
            swa_model.update_parameters(model)
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            with torch.no_grad():
                accuracy = (
                    (torch.sigmoid(logits) >= 0.5).float() == label
                ).float().mean()
            history.append(
                {
                    "step": float(step),
                    "train_loss": float(loss.detach().cpu()),
                    "train_batch_accuracy": float(accuracy.detach().cpu()),
                }
            )

    refresh_batch_norm(swa_model, train_loader, device)
    metrics, predictions = evaluate(swa_model, val_loader, device)
    positive_count = sum(record.label for record in train_records)
    result = {
        "group": group_name,
        "model_arch": args.model_arch,
        "model_seed": args.model_seed,
        "train_count": len(train_records),
        "train_positive": int(positive_count),
        "train_negative": int(len(train_records) - positive_count),
        "train_synthetic_positive": sum(
            record.source.startswith("synthetic_") for record in train_records
        ),
        "swa_start_step": args.swa_start_step,
        "val_count": len(val_records),
        "val_positive": int(sum(record.label for record in val_records)),
        "val_negative": int(len(val_records) - sum(record.label for record in val_records)),
        **metrics,
    }
    (group_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    pd.DataFrame(history).to_csv(group_dir / "train_history.csv", index=False)
    pd.DataFrame(predictions).to_csv(group_dir / "val_predictions.csv", index=False)
    torch.save(
        {
            "model_state_dict": swa_model.module.state_dict(),
            "args": vars(args),
            "metrics": result,
        },
        group_dir / "model.pt",
    )
    return result
