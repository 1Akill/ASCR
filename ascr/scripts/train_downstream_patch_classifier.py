#!/usr/bin/env python
"""Run a fixed downstream patch-classification sanity experiment.

The task is intentionally small: classify 80x80 lesion patches against 80x80
normal background crops. Validation is always real Local validation positives
plus real Global validation negatives. Augmentation groups only differ by the
synthetic positive crops added to the same real training set.
"""

from __future__ import annotations

import json
import torch

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401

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
from dmgr_medical.downstream.samplers import (
    DrawIndexedSampler,
    FixedRatioBatchSampler,
    MorphRebalanceBatchSampler,
    SourceBalancedBatchSampler,
    StrengthPhaseBatchSampler,
)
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
from dmgr_medical.downstream.config import (
    parse_args as _parse_args,
    resolve_component_seeds,
    validate_hard_negative_args,
)
from dmgr_medical.downstream.experiment import build_experiment_records
from dmgr_medical.downstream.reporting import write_report as _report


def parse_args():
    return _parse_args(description=__doc__)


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

    val_records, train_groups = build_experiment_records(args)

    results: list[dict[str, object]] = []
    for group_name, train_records in train_groups.items():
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
