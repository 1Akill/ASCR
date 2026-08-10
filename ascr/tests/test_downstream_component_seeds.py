from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from scripts.train_downstream_patch_classifier import (
    PatchClassificationDataset,
    Record,
    _global_negative_records,
    _negative_records_from_manifest,
    _oversampled_positive_records,
    resolve_component_seeds,
    validate_hard_negative_args,
)
from dmgr_medical.downstream.records import synthetic_positive_records


def test_oversampled_positive_records_repeat_real_images_with_unique_ids(tmp_path: Path) -> None:
    records = [
        Record(str(tmp_path / "a.png"), 1, "real", 0, 0, 80, "a"),
        Record(str(tmp_path / "b.png"), 1, "real", 0, 0, 80, "b"),
    ]
    repeated = _oversampled_positive_records(records, limit=5, seed=9101)
    assert len(repeated) == 5
    assert {record.image_path for record in repeated} <= {record.image_path for record in records}
    assert len({record.sample_id for record in repeated}) == 5
    assert all(record.source == "real_positive_oversample" for record in repeated)


def test_stochastic_synthetic_endpoints_are_deterministic_by_draw(
    tmp_path: Path,
) -> None:
    weak_path = tmp_path / "weak.png"
    strong_path = tmp_path / "strong.png"
    Image.fromarray(np.full((80, 80), 80, dtype=np.uint8)).save(weak_path)
    Image.fromarray(np.full((80, 80), 200, dtype=np.uint8)).save(strong_path)
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {
                "sample_id": "sample",
                "image_path": str(weak_path),
                "alternate_image_path": str(strong_path),
                "alternate_probability": 0.5,
                "top": 0,
                "left": 0,
                "patch_size": 80,
            }
        ]
    ).to_csv(manifest, index=False)
    records = synthetic_positive_records(
        manifest, source="synthetic_stochastic", limit=None
    )
    dataset = PatchClassificationDataset(
        records,
        image_size=80,
        train=True,
        seed=9101,
        random_horizontal_flip=False,
        random_translate_px=0,
        random_intensity_shift=0.0,
        random_contrast=0.0,
        random_noise_std=0.0,
        photometric_probability=0.0,
    )
    first = [dataset[(0, draw)]["alternate_view"] for draw in range(20)]
    repeated = [dataset[(0, draw)]["alternate_view"] for draw in range(20)]
    assert first == repeated
    assert set(first) == {0, 1}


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


def test_fresh_augmentation_uses_draw_index_reproducibly(tmp_path: Path) -> None:
    image_path = tmp_path / "image.png"
    pixels = np.arange(80 * 80, dtype=np.uint8).reshape(80, 80)
    Image.fromarray(pixels).save(image_path)
    record = Record(str(image_path), 1, "real", 0, 0, 80, "sample-1")
    dataset = PatchClassificationDataset(
        [record],
        image_size=80,
        train=True,
        seed=9101,
        random_horizontal_flip=True,
        random_translate_px=4,
        random_intensity_shift=0.04,
        random_contrast=0.08,
        random_noise_std=0.015,
        fresh_augmentation_per_draw=True,
    )

    first = dataset[(0, 10)]
    repeated = dataset[(0, 10)]
    changed = dataset[(0, 11)]

    assert torch.equal(first["image"], repeated["image"])
    assert not torch.equal(first["image"], changed["image"])
    assert first["draw_index"] == repeated["draw_index"] == 10


def test_negative_only_fresh_augmentation_preserves_positive_draw(tmp_path: Path) -> None:
    image_path = tmp_path / "image.png"
    Image.fromarray(np.arange(80 * 80, dtype=np.uint8).reshape(80, 80)).save(image_path)
    records = [
        Record(str(image_path), 1, "real", 0, 0, 80, "positive"),
        Record(str(image_path), 0, "real", 0, 0, 80, "negative"),
    ]
    dataset = PatchClassificationDataset(
        records,
        image_size=80,
        train=True,
        seed=9101,
        random_horizontal_flip=True,
        random_translate_px=4,
        random_intensity_shift=0.04,
        random_contrast=0.08,
        random_noise_std=0.015,
        fresh_negative_augmentation_per_draw=True,
    )

    positive_first = dataset[(0, 10)]["image"]
    positive_changed_draw = dataset[(0, 11)]["image"]
    negative_first = dataset[(1, 10)]["image"]
    negative_changed_draw = dataset[(1, 11)]["image"]

    assert torch.equal(positive_first, positive_changed_draw)
    assert not torch.equal(negative_first, negative_changed_draw)


def test_scanner_consistency_dataset_returns_clean_and_blurred_views(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "impulse.png"
    pixels = np.zeros((80, 80), dtype=np.uint8)
    pixels[40, 40] = 255
    Image.fromarray(pixels).save(image_path)
    dataset = PatchClassificationDataset(
        [Record(str(image_path), 1, "real", 0, 0, 80, "positive")],
        image_size=80,
        train=True,
        seed=9101,
        random_horizontal_flip=False,
        random_translate_px=0,
        random_intensity_shift=0.0,
        random_contrast=0.0,
        random_noise_std=0.0,
        random_blur_sigma_min=0.6,
        random_blur_sigma_max=0.6,
        random_blur_probability=1.0,
        return_clean_image=True,
    )

    item = dataset[0]

    assert "clean_image" in item
    assert not torch.equal(item["image"], item["clean_image"])
    assert item["image"].max() < item["clean_image"].max()


def test_gamma_one_preserves_legacy_tensor(tmp_path: Path) -> None:
    image_path = tmp_path / "gradient.png"
    Image.fromarray(np.arange(80 * 80, dtype=np.uint8).reshape(80, 80)).save(image_path)
    record = Record(str(image_path), 1, "real", 0, 0, 80, "sample")
    common = dict(
        records=[record], image_size=80, train=True, seed=9101,
        random_horizontal_flip=False, random_translate_px=0,
        random_intensity_shift=0.0, random_contrast=0.0, random_noise_std=0.0,
    )

    legacy = PatchClassificationDataset(**common)[0]["image"]
    gamma_one = PatchClassificationDataset(
        **common, random_gamma_min=1.0, random_gamma_max=1.0
    )[0]["image"]

    assert torch.equal(legacy, gamma_one)


def test_nontrivial_gamma_is_deterministic_and_changes_tensor(tmp_path: Path) -> None:
    image_path = tmp_path / "gradient.png"
    Image.fromarray(np.arange(80 * 80, dtype=np.uint8).reshape(80, 80)).save(image_path)
    record = Record(str(image_path), 1, "real", 0, 0, 80, "sample")
    common = dict(
        records=[record], image_size=80, train=True, seed=9101,
        random_horizontal_flip=False, random_translate_px=0,
        random_intensity_shift=0.0, random_contrast=0.0, random_noise_std=0.0,
    )

    baseline = PatchClassificationDataset(**common)[0]["image"]
    first = PatchClassificationDataset(
        **common, random_gamma_min=0.7, random_gamma_max=1.4
    )[0]["image"]
    repeated = PatchClassificationDataset(
        **common, random_gamma_min=0.7, random_gamma_max=1.4
    )[0]["image"]

    assert torch.equal(first, repeated)
    assert not torch.equal(first, baseline)


def test_zero_photometric_probability_disables_gray_transforms(tmp_path: Path) -> None:
    image_path = tmp_path / "gradient.png"
    Image.fromarray(np.arange(80 * 80, dtype=np.uint8).reshape(80, 80)).save(image_path)
    record = Record(str(image_path), 1, "real", 0, 0, 80, "sample")
    common = dict(
        records=[record], image_size=80, train=True, seed=9101,
        random_horizontal_flip=False, random_translate_px=0,
    )
    baseline = PatchClassificationDataset(
        **common, random_intensity_shift=0.0, random_contrast=0.0,
        random_noise_std=0.0,
    )[0]["image"]
    disabled = PatchClassificationDataset(
        **common, random_intensity_shift=0.1, random_contrast=0.2,
        random_noise_std=0.03, random_gamma_min=0.7, random_gamma_max=1.4,
        photometric_probability=0.0,
    )[0]["image"]
    assert torch.equal(disabled, baseline)


def test_photometric_probability_must_be_a_probability(tmp_path: Path) -> None:
    image_path = tmp_path / "image.png"
    Image.fromarray(np.zeros((80, 80), dtype=np.uint8)).save(image_path)
    record = Record(str(image_path), 1, "real", 0, 0, 80, "sample")
    with pytest.raises(ValueError, match="photometric_probability"):
        PatchClassificationDataset(
            [record], image_size=80, train=True, seed=1,
            photometric_probability=1.1,
        )


def test_negative_photometric_scale_only_weakens_negative_records(tmp_path: Path) -> None:
    image_path = tmp_path / "gradient.png"
    Image.fromarray(np.arange(80 * 80, dtype=np.uint8).reshape(80, 80)).save(image_path)
    positive = Record(str(image_path), 1, "positive", 0, 0, 80, "positive")
    negative = Record(str(image_path), 0, "negative", 0, 0, 80, "negative")
    common = dict(
        image_size=80, train=True, seed=9101, random_horizontal_flip=False,
        random_translate_px=0, random_intensity_shift=0.1, random_contrast=0.2,
        random_noise_std=0.03, random_gamma_min=0.7, random_gamma_max=1.4,
    )
    full = PatchClassificationDataset([positive, negative], **common)
    asymmetric = PatchClassificationDataset(
        [positive, negative], negative_photometric_scale=0.5, **common
    )
    assert torch.equal(full[0]["image"], asymmetric[0]["image"])
    assert not torch.equal(full[1]["image"], asymmetric[1]["image"])


def test_negative_photometric_scale_must_be_bounded(tmp_path: Path) -> None:
    image_path = tmp_path / "image.png"
    Image.fromarray(np.zeros((80, 80), dtype=np.uint8)).save(image_path)
    record = Record(str(image_path), 0, "negative", 0, 0, 80, "negative")
    with pytest.raises(ValueError, match="negative_photometric_scale"):
        PatchClassificationDataset(
            [record], image_size=80, train=True, seed=1,
            negative_photometric_scale=-0.1,
        )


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


def _negative_manifest(path: Path) -> pd.DataFrame:
    frame = pd.DataFrame(
        [
            {
                "sample_id": "neg-a-0",
                "source_patch_id": "train-a",
                "patient_id": "patient-a",
                "image_path": "a.png",
                "split": "train",
                "crop_top": 12,
                "crop_left": 18,
                "crop_size": 80,
                "height": 256,
                "width": 256,
            }
        ]
    )
    frame.to_csv(path, index=False)
    return frame


def test_negative_manifest_loads_exact_crop_coordinates(tmp_path: Path) -> None:
    manifest = tmp_path / "negative.csv"
    _negative_manifest(manifest)

    records = _negative_records_from_manifest(
        manifest,
        image_size=80,
        validation_patch_ids={"val-a"},
        validation_patient_ids={"patient-v"},
    )

    assert len(records) == 1
    assert records[0].sample_id == "neg-a-0"
    assert (records[0].crop_top, records[0].crop_left, records[0].crop_size) == (12, 18, 80)
    assert records[0].source == "real_global_train_normal_crop_manifest"


def test_negative_manifest_accepts_explicit_hard_source(tmp_path: Path) -> None:
    manifest = tmp_path / "negative.csv"
    _negative_manifest(manifest)

    records = _negative_records_from_manifest(
        manifest,
        image_size=80,
        validation_patch_ids=set(),
        validation_patient_ids=set(),
        source="real_global_train_hard_negative",
    )

    assert records[0].source == "real_global_train_hard_negative"


def test_positive_hard_fraction_requires_manifest() -> None:
    args = Namespace(hard_negative_fraction=0.25, hard_negative_manifest=None)

    with pytest.raises(ValueError, match="requires"):
        validate_hard_negative_args(args)


def test_hard_fraction_zero_is_valid_without_manifest() -> None:
    args = Namespace(hard_negative_fraction=0.0, hard_negative_manifest=None)

    validate_hard_negative_args(args)


def test_low_positive_hard_fraction_is_valid_with_manifest(tmp_path: Path) -> None:
    args = Namespace(
        hard_negative_fraction=0.03125,
        hard_negative_manifest=tmp_path / "hard.csv",
    )

    validate_hard_negative_args(args)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda frame: pd.concat([frame, frame], ignore_index=True), "unique"),
        (lambda frame: frame.drop(columns=["crop_top"]), "missing"),
        (lambda frame: frame.assign(crop_left=200), "bounds"),
        (lambda frame: frame.assign(crop_size=64), "crop size"),
        (lambda frame: frame.assign(split="val"), "split=train"),
        (lambda frame: frame.assign(source_patch_id="val-a"), "validation"),
        (lambda frame: frame.assign(patient_id="patient-v"), "validation"),
    ],
)
def test_negative_manifest_rejects_invalid_or_leaking_rows(
    tmp_path: Path,
    mutation,
    message: str,
) -> None:
    manifest = tmp_path / "negative.csv"
    frame = _negative_manifest(manifest)
    mutation(frame).to_csv(manifest, index=False)

    with pytest.raises(ValueError, match=message):
        _negative_records_from_manifest(
            manifest,
            image_size=80,
            validation_patch_ids={"val-a"},
            validation_patient_ids={"patient-v"},
        )
