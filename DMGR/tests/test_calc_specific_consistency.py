import numpy as np

from dmgr_medical.calc_metrics import calc_spot_metrics, topk_bright_mask
from scripts.sample_global_local_rectified import _calc_specific_cleanup_patch


def _toy_patch() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    background = np.full((16, 16), 80, dtype=np.uint8)
    reference = background.copy()
    lesion = np.zeros((16, 16), dtype=bool)
    lesion[5:11, 5:11] = True
    support = np.zeros((16, 16), dtype=bool)
    support[4:12, 4:12] = True
    reference[6, 6] = 230
    reference[6, 9] = 220
    reference[9, 7] = 210
    reference[8:10, 8:10] = 135
    return reference, background, lesion, support


def test_topk_bright_mask_selects_only_lesion_spots() -> None:
    reference, _, lesion, _ = _toy_patch()

    mask = topk_bright_mask(reference, lesion, topk_fraction=0.10, min_pixels=2, max_pixels=3)

    assert mask.dtype == bool
    assert np.all(mask <= lesion)
    assert mask[6, 6]
    assert mask[6, 9]
    assert int(mask.sum()) == 3


def test_calc_spot_metrics_tracks_topk_response_and_component_count() -> None:
    reference, background, lesion, support = _toy_patch()
    blurred = reference.copy()
    blurred[6, 6] = 150
    blurred[6, 9] = 145
    blurred[9, 7] = 140

    reference_metrics = calc_spot_metrics(reference, background, lesion, support)
    blurred_metrics = calc_spot_metrics(blurred, background, lesion, support)

    assert reference_metrics["topk_response_sum"] > blurred_metrics["topk_response_sum"]
    assert reference_metrics["topk_mean_intensity"] > blurred_metrics["topk_mean_intensity"]
    assert reference_metrics["bright_component_count"] >= blurred_metrics["bright_component_count"]


def test_freq_weight_restores_hf_without_changing_lesion_mean() -> None:
    reference, background, lesion, support = _toy_patch()
    candidate = reference.copy()
    candidate[6, 6] = 150
    candidate[6, 9] = 145
    candidate[9, 7] = 140
    before_mean = float(candidate[lesion].mean())
    before_metrics = calc_spot_metrics(candidate, background, lesion, support)

    restored, restore_metrics = _calc_specific_cleanup_patch(
        candidate,
        reference,
        background,
        lesion,
        support,
        mode="freq_weight",
    )
    after_metrics = calc_spot_metrics(restored, background, lesion, support)

    assert after_metrics["lesion_hf"] >= before_metrics["lesion_hf"]
    assert abs(float(restored[lesion].mean()) - before_mean) <= 1.0
    assert restore_metrics["calc_hf_restored"] == 1.0


def test_topk_hf_contrast_restores_core_and_cleans_ring_only() -> None:
    reference, background, lesion, support = _toy_patch()
    candidate = reference.copy()
    candidate[6, 6] = 150
    candidate[6, 9] = 145
    candidate[9, 7] = 140
    candidate[4, 5:11] = 180
    candidate[11, 5:11] = 180
    before = calc_spot_metrics(candidate, background, lesion, support)

    restored, restore_metrics = _calc_specific_cleanup_patch(
        candidate,
        reference,
        background,
        lesion,
        support,
        mode="topk_hf_contrast",
        ring_cleanup_weight=0.75,
    )
    after = calc_spot_metrics(restored, background, lesion, support)

    assert after["topk_response_sum"] >= before["topk_response_sum"]
    assert after["lesion_hf"] >= before["lesion_hf"]
    assert after["lesion_background_contrast"] >= before["lesion_background_contrast"]
    assert np.any(restored[lesion] != candidate[lesion])
    assert np.any(restored[support & ~lesion] != candidate[support & ~lesion])
    assert np.all(restored[~support] == background[~support])
    assert restore_metrics["calc_topk_restored"] == 1.0
