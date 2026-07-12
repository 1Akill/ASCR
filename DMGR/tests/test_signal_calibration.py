from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from dmgr_medical.signal_calibration import (
    calibrate_signal,
    empirical_targets,
    positive_high_frequency_score,
)
from scripts.calibrate_ascr_signal import calibrate_manifest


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
