from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from scripts.train_downstream_patch_classifier import (
    PatchClassificationDataset,
    Record,
    _global_negative_records,
    resolve_component_seeds,
)


def test_component_seeds_inherit_legacy_seed() -> None:
    args = Namespace(
        seed=9101,
        model_seed=None,
        sampler_seed=None,
        augmentation_seed=None,
        negative_crop_seed=None,
    )

    resolved = resolve_component_seeds(args)

    assert (
        resolved.model_seed,
        resolved.sampler_seed,
        resolved.augmentation_seed,
        resolved.negative_crop_seed,
    ) == (9101, 9101, 9101, 9101)


def test_component_seed_override_changes_only_requested_value() -> None:
    args = Namespace(
        seed=9101,
        model_seed=None,
        sampler_seed=9103,
        augmentation_seed=None,
        negative_crop_seed=None,
    )

    resolved = resolve_component_seeds(args)

    assert vars(resolved) == {
        "seed": 9101,
        "model_seed": 9101,
        "sampler_seed": 9103,
        "augmentation_seed": 9101,
        "negative_crop_seed": 9101,
    }


def test_augmentation_seed_changes_tensor_without_changing_record(tmp_path: Path) -> None:
    image_path = tmp_path / "image.png"
    pixels = np.arange(80 * 80, dtype=np.uint8).reshape(80, 80)
    Image.fromarray(pixels).save(image_path)
    record = Record(str(image_path), 1, "real", 0, 0, 80, "sample-1")
    kwargs = dict(
        records=[record],
        image_size=80,
        train=True,
        random_horizontal_flip=True,
        random_translate_px=4,
        random_intensity_shift=0.04,
        random_contrast=0.08,
        random_noise_std=0.015,
    )

    first = PatchClassificationDataset(seed=9101, **kwargs)[0]
    second = PatchClassificationDataset(seed=9102, **kwargs)[0]

    assert first["sample_id"] == second["sample_id"] == "sample-1"
    assert not torch.equal(first["image"], second["image"])


def test_negative_crop_seed_changes_train_crops_but_not_sample_ids(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {"patch_id": "a", "kind": "global", "split": "train", "height": 256, "width": 256, "image_path": "a.png"},
            {"patch_id": "b", "kind": "global", "split": "train", "height": 256, "width": 256, "image_path": "b.png"},
        ]
    ).to_csv(manifest, index=False)

    first = _global_negative_records(manifest, "train", image_size=80, seed=9101, source="normal")
    second = _global_negative_records(manifest, "train", image_size=80, seed=9102, source="normal")

    assert [item.sample_id for item in first] == [item.sample_id for item in second] == ["a", "b"]
    assert [(item.crop_top, item.crop_left) for item in first] != [
        (item.crop_top, item.crop_left) for item in second
    ]


def test_validation_negative_crop_is_seed_invariant(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(
        [{"patch_id": "a", "kind": "global", "split": "val", "height": 256, "width": 256, "image_path": "a.png"}]
    ).to_csv(manifest, index=False)

    first = _global_negative_records(manifest, "val", image_size=80, seed=9101, source="normal")
    second = _global_negative_records(manifest, "val", image_size=80, seed=9103, source="normal")

    assert (first[0].crop_top, first[0].crop_left) == (88, 88)
    assert (second[0].crop_top, second[0].crop_left) == (88, 88)
