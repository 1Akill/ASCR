from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import dmgr_medical.data.patches as patch_module
from dmgr_medical.data.patches import PatchConfig, generate_training_patches


def _write_manifest(tmp_path: Path, image: np.ndarray, mask: np.ndarray) -> Path:
    full_path = tmp_path / "full.png"
    mask_path = tmp_path / "mask.png"
    Image.fromarray(image.astype(np.uint8), mode="L").save(full_path)
    Image.fromarray(mask.astype(np.uint8), mode="L").save(mask_path)
    manifest = pd.DataFrame(
        [
            {
                "case_id": "P1_LEFT_CC_1",
                "patient_id": "P1",
                "laterality": "LEFT",
                "view": "CC",
                "split": "train",
                "is_complete": True,
                "breast_density": "2",
                "full_image_path": str(full_path),
                "cropped_image_path": "",
                "roi_mask_path": str(mask_path),
                "abnormality_type": "calcification",
                "calc_type": "PLEOMORPHIC",
                "calc_distribution": "CLUSTERED",
                "assessment": "4",
                "pathology": "MALIGNANT",
                "subtlety": "3",
            }
        ]
    )
    manifest_path = tmp_path / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    return manifest_path


def test_generate_global_and_local_patches(tmp_path: Path) -> None:
    full_path = tmp_path / "full.png"
    mask_path = tmp_path / "mask.png"
    Image.fromarray(np.full((64, 64), 120, dtype=np.uint8), mode="L").save(full_path)
    # JPEG-converted masks can contain low non-zero background artifacts.
    mask = np.ones((64, 64), dtype=np.uint8)
    mask[28:36, 28:36] = 255
    Image.fromarray(mask, mode="L").save(mask_path)

    manifest = pd.DataFrame(
        [
            {
                "case_id": "P1_LEFT_CC_1",
                "patient_id": "P1",
                "laterality": "LEFT",
                "view": "CC",
                "split": "train",
                "is_complete": True,
                "breast_density": "2",
                "full_image_path": str(full_path),
                "cropped_image_path": "",
                "roi_mask_path": str(mask_path),
                "abnormality_type": "calcification",
                "calc_type": "PLEOMORPHIC",
                "calc_distribution": "CLUSTERED",
                "assessment": "4",
                "pathology": "MALIGNANT",
                "subtlety": "3",
            }
        ]
    )
    manifest_path = tmp_path / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    output_dir = tmp_path / "patches"
    config = PatchConfig(
        global_size=16,
        local_size=16,
        global_per_image=2,
        local_per_lesion=2,
        lesion_margin=2,
        mask_threshold=127,
        min_tissue_fraction=0.8,
        max_sampling_attempts=200,
        seed=11,
    )

    patch_manifest = generate_training_patches(
        manifest_path=manifest_path,
        output_dir=output_dir,
        splits={"train"},
        config=config,
    )

    global_rows = patch_manifest[patch_manifest.kind == "global"]
    local_rows = patch_manifest[patch_manifest.kind == "local"]
    assert len(global_rows) == 2
    assert len(local_rows) == 2
    assert (global_rows.foreground_pixels == 0).all()
    assert (local_rows.foreground_pixels > 0).all()
    assert set(local_rows.assessment.astype(str)) == {"4"}
    assert set(local_rows.pathology.astype(str)) == {"MALIGNANT"}
    assert set(global_rows.breast_density.astype(str)) == {"2"}
    assert set(global_rows.assessment.astype(str)) == {""}
    for path in patch_manifest.image_path:
        with Image.open(path) as image:
            assert image.mode == "L"
            assert image.size == (16, 16)
    for path in local_rows.mask_path:
        with Image.open(path) as image:
            assert image.size == (16, 16)


def test_filtered_local_patches_skip_low_contrast_roi(tmp_path: Path) -> None:
    image = np.full((80, 80), 120, dtype=np.uint8)
    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[24:56, 24:56] = 255
    manifest_path = _write_manifest(tmp_path, image, mask)

    patch_manifest = generate_training_patches(
        manifest_path=manifest_path,
        output_dir=tmp_path / "patches",
        splits={"train"},
        config=PatchConfig(
            global_per_image=0,
            local_size=32,
            local_per_lesion=2,
            local_min_bright_components=1,
            local_min_peak_contrast=24,
            local_max_component_area=12,
            local_max_center_offset=4,
            seed=3,
        ),
    )

    assert patch_manifest.empty


def test_global_per_image_zero_skips_global_sampling(tmp_path: Path, monkeypatch) -> None:
    image = np.full((64, 64), 120, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[28:36, 28:36] = 255
    manifest_path = _write_manifest(tmp_path, image, mask)

    def fail_global_sampling(*args, **kwargs):
        raise AssertionError("global sampling should be skipped")

    monkeypatch.setattr(patch_module, "_sample_global_locations", fail_global_sampling)

    patch_manifest = generate_training_patches(
        manifest_path=manifest_path,
        output_dir=tmp_path / "patches",
        splits={"train"},
        config=PatchConfig(
            global_per_image=0,
            local_per_lesion=0,
        ),
    )

    assert patch_manifest.empty


def test_global_sampling_does_not_materialize_all_tissue_coordinates(monkeypatch) -> None:
    image = np.full((96, 96), 120, dtype=np.uint8)
    lesion_mask = np.zeros((96, 96), dtype=bool)
    lesion_mask[40:48, 40:48] = True

    def fail_argwhere(*args, **kwargs):
        raise AssertionError("global sampling must not materialize every tissue coordinate")

    monkeypatch.setattr(patch_module.np, "argwhere", fail_argwhere)

    locations = patch_module._sample_global_locations(
        image,
        lesion_mask,
        PatchConfig(
            global_size=16,
            global_per_image=3,
            lesion_margin=2,
            tissue_threshold=5,
            min_tissue_fraction=0.8,
            max_sampling_attempts=200,
            seed=17,
        ),
        np.random.default_rng(17),
    )

    assert len(locations) == 3
    assert all(tissue_fraction >= 0.8 for _, _, tissue_fraction in locations)


def test_filtered_local_patches_center_small_bright_component(tmp_path: Path) -> None:
    image = np.full((128, 128), 90, dtype=np.uint8)
    image[70:72, 43:45] = 245
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[48:96, 24:72] = 255
    manifest_path = _write_manifest(tmp_path, image, mask)

    patch_manifest = generate_training_patches(
        manifest_path=manifest_path,
        output_dir=tmp_path / "patches",
        splits={"train"},
        config=PatchConfig(
            global_per_image=0,
            local_size=64,
            local_per_lesion=1,
            local_min_bright_components=1,
            local_min_peak_contrast=40,
            local_max_component_area=12,
            local_max_center_offset=3,
            seed=5,
        ),
    )

    local_rows = patch_manifest[patch_manifest.kind == "local"]
    assert len(local_rows) == 1
    row = local_rows.iloc[0]
    assert row.height == 64
    assert row.width == 64
    with Image.open(row.image_path) as patch_image:
        patch = np.asarray(patch_image)
    assert patch.shape == (64, 64)
    peak_y, peak_x = np.argwhere(patch == patch.max()).mean(axis=0)
    center = np.array([(patch.shape[0] - 1) / 2.0, (patch.shape[1] - 1) / 2.0])
    assert np.linalg.norm(np.array([peak_y, peak_x]) - center) <= 3
