"""Build records for the frozen ASCR downstream detector."""

from __future__ import annotations

import argparse

from .records import Record, global_negative_records, local_records, synthetic_positive_records


def build_experiment_records(
    args: argparse.Namespace,
) -> tuple[list[Record], dict[str, list[Record]]]:
    real_train_pos = local_records(
        args.local_manifest, "train", source="real_local_train"
    )
    real_val_pos = local_records(
        args.local_manifest, "val", source="real_local_val"
    )
    real_train_neg = global_negative_records(
        args.global_manifest,
        "train",
        image_size=args.image_size,
        seed=args.negative_crop_seed,
        source="real_global_train_normal_crop",
    )
    real_val_neg = global_negative_records(
        args.global_manifest,
        "val",
        image_size=args.image_size,
        seed=args.negative_crop_seed,
        source="real_global_val_normal_crop",
    )
    synthetic = synthetic_positive_records(
        args.synthetic_manifest,
        source="synthetic_real_reference_distribution",
        limit=args.synthetic_limit,
    )
    train_records = real_train_pos + synthetic + real_train_neg
    return real_val_pos + real_val_neg, {args.group_name: train_records}
