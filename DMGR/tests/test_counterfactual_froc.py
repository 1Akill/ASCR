import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from dmgr_medical.counterfactual_froc import (
    candidate_partition,
    candidate_regions,
    counterfactual_utility,
    load_intervention_pairs,
    select_by_stratum,
)
from dmgr_medical.evaluation.froc import _score_candidate_grid


class MeanLogit(nn.Module):
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return image.mean(dim=(1, 2, 3))


def test_score_candidate_grid_keeps_identical_boxes_for_paired_images() -> None:
    model = MeanLogit()
    plus = np.zeros((12, 12), dtype=np.float32)
    minus = np.ones((12, 12), dtype=np.float32)

    plus_boxes, plus_logits = _score_candidate_grid(
        model, plus, crop_size=4, stride=3, batch_size=2, device=torch.device("cpu")
    )
    minus_boxes, minus_logits = _score_candidate_grid(
        model, minus, crop_size=4, stride=3, batch_size=2, device=torch.device("cpu")
    )

    np.testing.assert_array_equal(plus_boxes, minus_boxes)
    assert plus_logits.shape == minus_logits.shape == (16,)
    assert np.allclose(plus_logits, -1.0)
    assert np.all(plus_logits < minus_logits)


def test_candidate_regions_separates_lesion_ring_and_far_background() -> None:
    boxes = np.asarray(
        [
            [0, 0, 4, 4],
            [4, 0, 8, 4],
            [0, 4, 4, 8],
            [4, 4, 8, 8],
        ]
    )
    lesion_mask = np.zeros((8, 8), dtype=bool)
    lesion_mask[:2, :2] = True
    support_mask = np.zeros((8, 8), dtype=bool)
    support_mask[:4, :8] = True

    lesion, ring, far = candidate_regions(boxes, lesion_mask, support_mask)

    np.testing.assert_array_equal(lesion, [True, False, False, False])
    np.testing.assert_array_equal(ring, [False, True, False, False])
    np.testing.assert_array_equal(far, [False, False, True, True])


def test_counterfactual_utility_penalizes_ring_drift_but_not_far_background() -> None:
    result = counterfactual_utility(
        plus_logits=np.asarray([[4.0, 1.0, 3.0, 10.0], [6.0, 3.0, 5.0, 12.0]]),
        minus_logits=np.asarray([[0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0]]),
        lesion_flags=np.asarray([True, False, False, False]),
        ring_flags=np.asarray([False, True, True, False]),
        far_background_flags=np.asarray([False, False, False, True]),
        eta=2.0,
        lesion_quantile=0.75,
        background_quantile=0.75,
    )

    assert result["lesion_margin"] == 4.0
    assert result["ring_drift"] == 2.5
    assert result["background_drift"] == 2.5
    assert result["far_background_drift"] == 10.0
    assert result["utility"] == -1.0


def test_select_by_stratum_keeps_half_per_clinical_stratum_with_stable_ties() -> None:
    frame = pd.DataFrame(
        [
            {"sample_id": "b", "assessment": "4", "pathology": "MALIGNANT", "utility": 1.0},
            {"sample_id": "a", "assessment": "4", "pathology": "MALIGNANT", "utility": 1.0},
            {"sample_id": "c", "assessment": "2", "pathology": "BENIGN", "utility": 0.1},
            {"sample_id": "d", "assessment": "2", "pathology": "BENIGN", "utility": 0.2},
        ]
    )

    selected = select_by_stratum(frame, select_fraction=0.5)

    assert selected.set_index("sample_id")["selected"].to_dict() == {
        "a": True,
        "b": False,
        "c": False,
        "d": True,
    }


def test_load_intervention_pairs_rejects_patient_in_multiple_folds(tmp_path) -> None:
    frame = pd.DataFrame(
        [
            {
                "sample_id": "one",
                "fold": "fold0",
                "patient_id": "patient-1",
                "image_path": "plus.png",
                "background_path": "minus.png",
                "mask_path": "mask.png",
                "support_mask_path": "support.png",
            },
            {
                "sample_id": "two",
                "fold": "fold1",
                "patient_id": "patient-1",
                "image_path": "plus.png",
                "background_path": "minus.png",
                "mask_path": "mask.png",
                "support_mask_path": "support.png",
            },
        ]
    )
    manifest = tmp_path / "manifest.csv"
    frame.to_csv(manifest, index=False)

    with pytest.raises(ValueError, match="multiple folds"):
        load_intervention_pairs(manifest, fold_column="fold")
