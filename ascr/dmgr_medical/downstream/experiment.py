"""Build comparable record groups for downstream augmentation experiments."""

from __future__ import annotations

import argparse

import pandas as pd

from .records import (
    Record, counterfactual_negative_records, global_negative_records,
    local_records, named_manifest,
    negative_records_from_manifest, oversampled_positive_records,
    synthetic_positive_records,
)


def build_experiment_records(args: argparse.Namespace) -> tuple[list[Record], dict[str, list[Record]]]:
    real_train_pos = local_records(args.local_manifest, "train", source="real_local_train")
    real_val_pos = local_records(args.local_manifest, "val", source="real_local_val")
    global_frame = pd.read_csv(args.global_manifest)
    validation_global = global_frame[global_frame["kind"].eq("global") & global_frame["split"].eq("val")]
    validation_patch_ids = set(validation_global["patch_id"].astype(str))
    validation_patient_ids = {
        value for value in validation_global.get("patient_id", pd.Series(dtype=str)).dropna().astype(str)
        if value and value != "nan"
    }
    if args.negative_crop_manifest is None:
        real_train_neg = global_negative_records(args.global_manifest, "train",
            image_size=args.image_size, seed=args.negative_crop_seed,
            source="real_global_train_normal_crop")
    else:
        real_train_neg = negative_records_from_manifest(args.negative_crop_manifest,
            image_size=args.image_size, validation_patch_ids=validation_patch_ids,
            validation_patient_ids=validation_patient_ids)
    hard_train_neg: list[Record] = []
    if args.hard_negative_manifest is not None:
        hard_train_neg = negative_records_from_manifest(args.hard_negative_manifest,
            image_size=args.image_size, validation_patch_ids=validation_patch_ids,
            validation_patient_ids=validation_patient_ids,
            source="real_global_train_hard_negative")
        overlap = {record.sample_id for record in real_train_neg} & {
            record.sample_id for record in hard_train_neg
        }
        if overlap:
            raise ValueError(f"ordinary and hard-negative sample IDs overlap: {sorted(overlap)[:5]}")
    real_val_neg = global_negative_records(args.global_manifest, "val",
        image_size=args.image_size, seed=args.seed, source="real_global_val_normal_crop")
    synthetic_groups: dict[str, list[Record]] = {
        "real_only": [],
        "real_only_oversampled": oversampled_positive_records(
            real_train_pos, limit=args.synthetic_limit, seed=args.seed),
        "copy_paste": synthetic_positive_records(args.copy_paste_manifest,
            source="synthetic_copy_paste", limit=args.synthetic_limit),
        "simple_insert": synthetic_positive_records(args.simple_insert_manifest,
            source="synthetic_simple_insert", limit=args.synthetic_limit),
        "ascr": synthetic_positive_records(args.ascr_manifest,
            source="synthetic_ascr", limit=args.synthetic_limit),
    }
    for name, manifest in (named_manifest(spec) for spec in args.extra_synthetic_manifest):
        if name in synthetic_groups:
            raise ValueError(f"Duplicate group name: {name}")
        synthetic_groups[name] = synthetic_positive_records(
            manifest, source=f"synthetic_{name}", limit=args.synthetic_limit)
    counterfactual_groups: dict[str, list[Record]] = {}
    for name, manifest in (
        named_manifest(spec)
        for spec in getattr(args, "counterfactual_twin_manifest", [])
    ):
        if name in counterfactual_groups:
            raise ValueError(f"Duplicate counterfactual group name: {name}")
        if name not in synthetic_groups:
            raise ValueError(
                f"Counterfactual group has no matching positive group: {name}"
            )
        expected_positive_ids = {
            record.sample_id for record in synthetic_groups[name]
        }
        counterfactual_groups[name] = counterfactual_negative_records(
            manifest,
            source=f"counterfactual_{name}_lesion_null",
            limit=args.synthetic_limit,
            expected_positive_ids=expected_positive_ids,
        )
    if args.include_group:
        include = set(args.include_group)
        if missing := include - set(synthetic_groups):
            raise ValueError(f"Requested unknown groups: {sorted(missing)}")
        synthetic_groups = {name: records for name, records in synthetic_groups.items() if name in include}
    common_train = real_train_pos + real_train_neg + hard_train_neg
    train_groups: dict[str, list[Record]] = {}
    for name, synthetic in synthetic_groups.items():
        carrier_twins = counterfactual_groups.get(name, [])
        if len(carrier_twins) > len(real_train_neg):
            raise ValueError(
                f"Group {name} has more carrier twins than replaceable negatives"
            )
        balanced_negatives = carrier_twins + real_train_neg[len(carrier_twins):]
        train_groups[name] = (
            real_train_pos + synthetic + balanced_negatives + hard_train_neg
        )
    assert all(len(records) >= len(common_train) for records in train_groups.values())
    return real_val_pos + real_val_neg, train_groups
