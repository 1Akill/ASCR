#!/usr/bin/env python
"""Run a fixed downstream patch-classification sanity experiment.

The task is intentionally small: classify 80x80 lesion patches against 80x80
normal background crops. Validation is always real Local validation positives
plus real Global validation negatives. Augmentation groups only differ by the
synthetic positive crops added to the same real training set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401

from dmgr_medical.patch_models import MODEL_ARCHITECTURES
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
from dmgr_medical.downstream.metrics import (
    auc as _auc,
    average_precision as _average_precision,
    classification_metrics as _metrics,
    evaluate as _evaluate,
    sensitivity_at_fpr as _sensitivity_at_fpr,
)
from dmgr_medical.downstream.trainer import (
    class_weights as _class_weights,
    seed_everything as _seed_everything,
    train_group as _train_group,
    write_records as _write_records,
)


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
