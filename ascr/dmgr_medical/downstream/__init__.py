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
from .samplers import DrawIndexedSampler, FixedRatioBatchSampler, SourceBalancedBatchSampler
from .metrics import classification_metrics, evaluate
from .trainer import train_group
from .config import build_parser, parse_args, resolve_component_seeds, validate_hard_negative_args
from .experiment import build_experiment_records
from .reporting import write_report

__all__ = [
    "Record",
    "PatchClassificationDataset",
    "DrawIndexedSampler",
    "FixedRatioBatchSampler",
    "SourceBalancedBatchSampler",
    "classification_metrics",
    "evaluate",
    "train_group",
    "build_parser",
    "parse_args",
    "resolve_component_seeds",
    "validate_hard_negative_args",
    "build_experiment_records",
    "write_report",
    "global_negative_records",
    "local_records",
    "manifest_sha256",
    "named_manifest",
    "negative_records_from_manifest",
    "oversampled_positive_records",
    "synthetic_positive_records",
]
