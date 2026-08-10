import numpy as np
import pytest

from dmgr_medical.evaluation.candidate_hit_rules import (
    any_overlap_hit,
    candidate_rule_labels,
    center_in_mask_hit,
    central_region_hit,
    high_confidence_calcification_core,
    tri_state_training_labels,
)


def test_coarse_and_center_rules_distinguish_edge_overlap() -> None:
    mask = np.zeros((80, 80), dtype=bool)
    mask[39:42, 39:42] = True
    edge_box = np.asarray([40, 40, 80, 80])

    assert any_overlap_hit(edge_box, mask)
    assert not center_in_mask_hit(edge_box, mask)
    assert not central_region_hit(edge_box, mask, central_size=16)


def test_high_confidence_core_rejects_weak_response() -> None:
    roi = np.ones((32, 32), dtype=bool)
    weak = np.full((32, 32), 100, dtype=np.uint8)
    strong = weak.copy()
    strong[15, 15] = 255

    weak_core, _ = high_confidence_calcification_core(
        weak, roi, min_response=0.02
    )
    strong_core, response = high_confidence_calcification_core(
        strong, roi, min_response=0.02
    )

    assert not weak_core.any()
    assert strong_core[15, 15]
    assert response[15, 15] >= 0.02


def test_candidate_rule_labels_and_tri_state_ignore_coarse_roi_interior() -> None:
    roi = np.zeros((96, 96), dtype=bool)
    roi[16:80, 16:80] = True
    core = np.zeros_like(roi)
    core[47:49, 47:49] = True
    boxes = np.asarray(
        [
            [16, 16, 80, 80],
            [0, 0, 32, 32],
            [64, 64, 96, 96],
        ]
    )

    labels = candidate_rule_labels(boxes, roi, core, central_size=32)
    states = tri_state_training_labels(
        positive=labels["core_in_center"],
        any_overlap=labels["any_overlap"],
    )

    assert labels["core_in_center"].tolist() == [True, False, False]
    assert labels["any_overlap"].tolist() == [True, True, True]
    assert states.tolist() == [1, -1, -1]


def test_tri_state_rejects_positive_outside_roi() -> None:
    with pytest.raises(ValueError, match="contained"):
        tri_state_training_labels(
            positive=np.asarray([True]),
            any_overlap=np.asarray([False]),
        )
