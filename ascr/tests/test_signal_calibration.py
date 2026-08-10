from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from dmgr_medical.signal_calibration import (
    conditional_reference_distribution_strengths,
    calibrate_signal,
    carrier_residual_morphology,
    carrier_residual_features,
    conditional_reference_target,
    empirical_targets,
    positive_high_frequency_score,
    project_blob_isotropic_residual,
    project_carrier_residual,
    real_morphology_gate,
    real_morphology_soft_score,
    solve_real_reference_strength,
)
from scripts.calibrate_ascr_signal import calibrate_manifest


def test_conditional_reference_distribution_preserves_low_anchors() -> None:
    reference = np.linspace(0.55, 1.0, 10)
    strengths, component = conditional_reference_distribution_strengths(reference)
    np.testing.assert_allclose(
        strengths,
        [0.05, 0.10, 0.25, 0.50, reference[4], 0.05, 0.10, 0.25, 0.50, reference[9]],
    )
    np.testing.assert_array_equal(component, [0, 1, 2, 3, 4, 0, 1, 2, 3, 4])


def test_conditional_reference_distribution_uses_locked_offset() -> None:
    reference = np.linspace(0.55, 1.0, 11)
    baseline, _ = conditional_reference_distribution_strengths(reference, offset=0)
    shifted, _ = conditional_reference_distribution_strengths(reference, offset=2)
    np.testing.assert_allclose(shifted[:2], [0.25, 0.50])
    assert sorted(np.round(baseline[:4], 8)) == [0.05, 0.1, 0.25, 0.5]


def test_conditional_reference_distribution_phase_continues_global_cycle() -> None:
    reference = np.linspace(0.55, 1.0, 62)
    strengths, component = conditional_reference_distribution_strengths(
        reference, phase=1
    )
    np.testing.assert_array_equal(component[:5], [1, 2, 3, 4, 0])
    assert dict(zip(*np.unique(component, return_counts=True))) == {
        0: 12, 1: 13, 2: 13, 3: 12, 4: 12
    }
    np.testing.assert_allclose(strengths[:3], [0.10, 0.25, 0.50])


def test_carrier_residual_morphology_separates_dots_from_line() -> None:
    carrier = np.full((80, 80), 64, dtype=np.uint8)
    support = np.zeros_like(carrier)
    support[10:70, 10:70] = 255
    dots = carrier.copy()
    dot_mask = np.zeros_like(carrier)
    for center in ((30, 30), (36, 35), (42, 29)):
        cv2.circle(dots, center, 2, 220, -1)
        cv2.circle(dot_mask, center, 2, 255, -1)
    line = carrier.copy()
    line_mask = np.zeros_like(carrier)
    cv2.line(line, (20, 40), (60, 40), 220, 2)
    cv2.line(line_mask, (20, 40), (60, 40), 255, 2)

    dot_features = carrier_residual_morphology(dots, carrier, dot_mask, support)
    line_features = carrier_residual_morphology(line, carrier, line_mask, support)

    assert dot_features["blob_line_ratio"] > line_features["blob_line_ratio"]
    assert dot_features["max_component_eccentricity"] < line_features[
        "max_component_eccentricity"
    ]
    assert dot_features["skeleton_density"] < line_features["skeleton_density"]


def test_real_morphology_gate_rejects_line_like_outlier() -> None:
    reference = {
        "lesion_pixels": np.full(100, 20.0),
        "component_count": np.full(100, 3.0),
        "max_component_eccentricity": np.linspace(0.1, 0.7, 100),
        "skeleton_density": np.linspace(0.1, 0.3, 100),
        "line_response_p95": np.linspace(0.01, 0.2, 100),
        "blob_line_ratio": np.linspace(0.6, 1.2, 100),
    }
    accepted, _ = real_morphology_gate(
        {
            "lesion_pixels": 20.0,
            "component_count": 3.0,
            "max_component_eccentricity": 0.4,
            "skeleton_density": 0.2,
            "line_response_p95": 0.1,
            "blob_line_ratio": 0.9,
        },
        reference,
    )
    rejected, audit = real_morphology_gate(
        {
            "lesion_pixels": 20.0,
            "component_count": 3.0,
            "max_component_eccentricity": 0.99,
            "skeleton_density": 0.8,
            "line_response_p95": 0.9,
            "blob_line_ratio": 0.1,
        },
        reference,
    )
    assert accepted
    assert not rejected
    assert audit["blob_line_ratio_above_floor"] == 0


def test_real_morphology_soft_score_downweights_line_like_outlier() -> None:
    reference = {
        "lesion_pixels": np.full(100, 20.0),
        "component_count": np.full(100, 3.0),
        "max_component_eccentricity": np.linspace(0.1, 0.7, 100),
        "skeleton_density": np.linspace(0.1, 0.3, 100),
        "line_response_p95": np.linspace(0.01, 0.2, 100),
        "blob_line_ratio": np.linspace(0.6, 1.2, 100),
    }
    real_like, _ = real_morphology_soft_score(
        {
            "lesion_pixels": 20.0,
            "component_count": 3.0,
            "max_component_eccentricity": 0.4,
            "skeleton_density": 0.2,
            "line_response_p95": 0.1,
            "blob_line_ratio": 0.9,
        },
        reference,
    )
    line_like, audit = real_morphology_soft_score(
        {
            "lesion_pixels": 20.0,
            "component_count": 3.0,
            "max_component_eccentricity": 0.99,
            "skeleton_density": 0.8,
            "line_response_p95": 0.9,
            "blob_line_ratio": 0.1,
        },
        reference,
    )
    assert 0.0 <= line_like < real_like <= 1.0
    assert audit["blob_line_ratio_compatibility"] == 0.0


def _spot_fixture() -> tuple[np.ndarray, np.ndarray]:
    image = np.full((32, 32), 80, dtype=np.uint8)
    image[15:17, 15:17] = 220
    mask = np.zeros_like(image)
    mask[15:17, 15:17] = 255
    return image, mask


def test_positive_high_frequency_score_increases_with_spot_strength() -> None:
    image, mask = _spot_fixture()
    weaker = image.copy()
    weaker[mask > 0] = 140

    assert positive_high_frequency_score(image, mask) > positive_high_frequency_score(weaker, mask)


def test_empirical_targets_preserve_rank_and_match_reference_quantiles() -> None:
    source = np.asarray([0.4, 0.1, 0.3, 0.2])
    reference = np.asarray([0.01, 0.02, 0.03, 0.04, 0.05])

    targets = empirical_targets(source, reference)

    assert np.array_equal(np.argsort(source), np.argsort(targets))
    assert targets.min() >= reference.min()
    assert targets.max() <= reference.max()


def test_calibrate_signal_moves_score_toward_target_and_preserves_exterior() -> None:
    image, mask = _spot_fixture()
    alpha = np.zeros_like(image)
    alpha[10:22, 10:22] = 255
    original_score = positive_high_frequency_score(image, mask)
    target = original_score * 0.4

    calibrated, gain = calibrate_signal(image, alpha, original_score, target)

    assert abs(positive_high_frequency_score(calibrated, mask) - target) < abs(original_score - target)
    np.testing.assert_array_equal(calibrated[alpha == 0], image[alpha == 0])
    assert 0.1 <= gain <= 2.0


def test_calibrate_manifest_writes_images_and_audit_columns(tmp_path: Path) -> None:
    real_image, real_mask = _spot_fixture()
    real_dir = tmp_path / "real"
    ascr_dir = tmp_path / "ascr"
    real_dir.mkdir()
    ascr_dir.mkdir()
    Image.fromarray(real_image).save(real_dir / "image.png")
    Image.fromarray(real_mask).save(real_dir / "mask.png")
    full = np.full((64, 64), 80, dtype=np.uint8)
    full[16:48, 16:48] = real_image
    full_mask = np.zeros_like(full)
    full_mask[31:33, 31:33] = 255
    alpha = np.zeros_like(full)
    alpha[26:38, 26:38] = 255
    Image.fromarray(full).save(ascr_dir / "image.png")
    Image.fromarray(full_mask).save(ascr_dir / "mask.png")
    Image.fromarray(alpha).save(ascr_dir / "alpha.png")
    real_manifest = tmp_path / "real.csv"
    pd.DataFrame(
        [{"patch_id": "r", "kind": "local", "split": "train", "image_path": real_dir / "image.png", "mask_path": real_dir / "mask.png"}]
    ).to_csv(real_manifest, index=False)
    ascr_manifest = tmp_path / "ascr.csv"
    pd.DataFrame(
        [{"sample_id": "a", "image_path": ascr_dir / "image.png", "mask_path": ascr_dir / "mask.png", "alpha_mask_path": ascr_dir / "alpha.png", "top": 16, "left": 16, "patch_size": 32}]
    ).to_csv(ascr_manifest, index=False)

    result = calibrate_manifest(real_manifest, ascr_manifest, tmp_path / "output")

    assert (tmp_path / "output/images/a.png").is_file()
    assert (tmp_path / "output/calibrated_manifest.csv").is_file()
    assert {"original_signal_score", "target_signal_score", "calibrated_signal_score", "signal_stratum", "signal_gain"}.issubset(result.columns)


def test_project_carrier_residual_contracts_only_inside_support() -> None:
    carrier = np.full((8, 8), 80, dtype=np.uint8)
    image = carrier.copy()
    image[2:6, 2:6] = 180
    image[0, 0] = 100
    support = np.zeros_like(image)
    support[2:6, 2:6] = 255

    projected = project_carrier_residual(image, carrier, support, 0.25)

    assert np.all(projected[2:6, 2:6] == 105)
    assert projected[0, 0] == image[0, 0]


def test_project_carrier_residual_rejects_invalid_strength() -> None:
    image = np.zeros((4, 4), dtype=np.uint8)
    support = np.ones_like(image)
    for strength in (-0.1, 1.1):
        try:
            project_carrier_residual(image, image, support, strength)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("invalid residual strength was accepted")


def test_blob_isotropic_projection_preserves_exterior_and_core_signal() -> None:
    carrier = np.full((64, 64), 80, dtype=np.uint8)
    image = carrier.copy()
    cv2.line(image, (18, 32), (46, 32), 200, 3)
    image[0, 0] = 99
    lesion = np.zeros_like(image)
    cv2.line(lesion, (18, 32), (46, 32), 255, 3)
    support = np.zeros_like(image)
    support[12:52, 12:52] = 255

    projected, audit = project_blob_isotropic_residual(
        image, carrier, lesion, support, anisotropy_weight=0.5
    )

    assert projected[0, 0] == image[0, 0]
    assert np.array_equal(projected[support == 0], image[support == 0])
    assert np.count_nonzero(projected != image) > 0
    assert abs(audit["core_signal_after"] - audit["core_signal_before"]) < 0.01
    assert audit["core_restore_gain"] >= 1.0


def test_carrier_residual_features_measure_core_and_support() -> None:
    carrier = np.full((8, 8), 80, dtype=np.uint8)
    image = carrier.copy()
    image[2:6, 2:6] = 105
    lesion = np.zeros_like(image)
    lesion[3:5, 3:5] = 255
    support = np.zeros_like(image)
    support[2:6, 2:6] = 255

    core, mae = carrier_residual_features(image, carrier, lesion, support)

    assert np.isclose(core, 25 / 255)
    assert np.isclose(mae, 25 / 255)


def test_conditional_reference_target_uses_nearest_real_neighbors() -> None:
    core = np.asarray([0.1, 0.2, 0.8, 0.9])
    mae = np.asarray([0.01, 0.03, 0.20, 0.30])

    target = conditional_reference_target(
        0.15, core, mae, neighbors=2, quantile=0.5
    )

    assert np.isclose(target, 0.02)


def test_solve_real_reference_strength_matches_target_and_preserves_exterior() -> None:
    carrier = np.full((8, 8), 80, dtype=np.uint8)
    image = carrier.copy()
    image[2:6, 2:6] = 180
    image[0, 0] = 90
    lesion = np.zeros_like(image)
    lesion[3:5, 3:5] = 255
    support = np.zeros_like(image)
    support[2:6, 2:6] = 255
    reference_core = np.linspace(0.0, 1.0, 8)
    reference_mae = np.full(8, 0.10)

    projected, audit = solve_real_reference_strength(
        image,
        carrier,
        lesion,
        support,
        reference_core,
        reference_mae,
        neighbors=8,
        quantile=0.25,
        min_strength=0.05,
        max_strength=1.0,
        grid_step=0.01,
    )

    assert 0.24 <= audit["strength"] <= 0.27
    assert abs(audit["projected_support_mae"] - 0.10) < 0.01
    assert projected[0, 0] == image[0, 0]
