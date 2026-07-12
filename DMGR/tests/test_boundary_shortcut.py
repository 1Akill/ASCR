from __future__ import annotations

import numpy as np

from dmgr_medical.evaluation.boundary_shortcut import (
    boundary_shortcut_metrics,
    core_removed,
    ring_perturbed,
)


def _fixture() -> tuple[np.ndarray, np.ndarray]:
    image = np.full((32, 32), 80, dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[12:20, 12:20] = 255
    image[mask > 0] = 220
    return image, mask


def test_core_removed_changes_only_lesion_core() -> None:
    image, mask = _fixture()

    changed = core_removed(image, mask, radius=3)

    np.testing.assert_array_equal(changed[mask == 0], image[mask == 0])
    assert float(changed[mask > 0].mean()) < float(image[mask > 0].mean())


def test_ring_perturbed_preserves_lesion_core_and_far_background() -> None:
    image, mask = _fixture()
    image[9:12, 12:20] = 150

    changed, ring = ring_perturbed(image, mask, ring_width=4, blur_sigma=2.0)

    np.testing.assert_array_equal(changed[mask > 0], image[mask > 0])
    np.testing.assert_array_equal(changed[(ring == 0) & (mask == 0)], image[(ring == 0) & (mask == 0)])
    assert np.any(changed[ring > 0] != image[ring > 0])


def test_boundary_shortcut_metrics_compute_residual_and_drop() -> None:
    metrics = boundary_shortcut_metrics(
        original_probability=0.8,
        core_removed_probability=0.4,
        ring_perturbed_probability=0.6,
    )

    assert metrics["core_residual"] == 0.5
    assert np.isclose(metrics["ring_drop"], 0.2)
