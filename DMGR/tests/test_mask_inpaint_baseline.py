import numpy as np
import pytest

from dmgr_medical.composition import _compose


def test_mask_inpaint_baseline_preserves_outside_support_and_adds_core_signal() -> None:
    background = np.full((128, 128), 90, dtype=np.uint8)
    local = np.full((32, 32), 92, dtype=np.uint8)
    local[14, 14] = 235
    local[16, 18] = 220
    local[18, 15] = 210
    rng = np.random.default_rng(123)

    result = _compose(
        background,
        local,
        mode="mask_inpaint_baseline",
        rng=rng,
        tissue_threshold=5,
        min_tissue_fraction=0.70,
        max_location_attempts=20,
        alpha_dilate=3,
        alpha_blur_sigma=1.0,
    )

    image = result["image"]
    lesion = result["lesion_mask"] > 0
    support = result["support_mask"] > 0

    assert np.all(image[~support] == background[~support])
    assert float(image[lesion].max()) > float(background.mean()) + 40.0
    assert result["bbox"][2] > 0
    assert result["bbox"][3] > 0


def test_compose_rejects_removed_rectification_modes() -> None:
    background = np.full((128, 128), 90, dtype=np.uint8)
    local = np.full((32, 32), 92, dtype=np.uint8)
    local[14, 14] = 235

    with pytest.raises(ValueError, match="mode must be one of"):
        _compose(
            background,
            local,
            mode="removed_rectification_mode",
            rng=np.random.default_rng(123),
            tissue_threshold=5,
            min_tissue_fraction=0.70,
            max_location_attempts=20,
            alpha_dilate=3,
            alpha_blur_sigma=1.0,
        )
