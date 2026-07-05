"""CBIS-DDSM manifest and patch preparation utilities."""

from .cbis_ddsm import assign_patient_splits, build_manifest, resolve_annotation
from .dataset import PatchManifestDataset
from .patches import PatchConfig, generate_training_patches

__all__ = [
    "PatchConfig",
    "PatchManifestDataset",
    "assign_patient_splits",
    "build_manifest",
    "generate_training_patches",
    "resolve_annotation",
]
