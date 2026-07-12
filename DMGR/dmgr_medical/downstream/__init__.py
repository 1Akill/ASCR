"""Downstream detector training data and orchestration utilities."""

from .records import (
    Record,
    global_negative_records,
    local_records,
    manifest_sha256,
    named_manifest,
    negative_records_from_manifest,
    oversampled_positive_records,
    synthetic_positive_records,
)
from .datasets import PatchClassificationDataset
from .samplers import FixedRatioBatchSampler
from .metrics import classification_metrics, evaluate
from .trainer import train_group

__all__ = [
    "Record",
    "PatchClassificationDataset",
    "FixedRatioBatchSampler",
    "classification_metrics",
    "evaluate",
    "train_group",
    "global_negative_records",
    "local_records",
    "manifest_sha256",
    "named_manifest",
    "negative_records_from_manifest",
    "oversampled_positive_records",
    "synthetic_positive_records",
]
