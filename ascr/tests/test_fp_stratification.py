import numpy as np
import pandas as pd
import pytest

from dmgr_medical.evaluation.fp_stratification import (
    aggregate_consensus,
    appearance_descriptors,
    check_fp_reproduction,
    load_locked_thresholds,
    normalized_threshold_margin,
    rank_consensus,
    render_context,
    source_coordinates,
)


def test_load_locked_thresholds_requires_one_ascr_normal_row_per_seed() -> None:
    frame = pd.DataFrame(
        [
            {
                "seed": 9201,
                "group": "ascr",
                "fp_target": 1.0,
                "dataset_type": "normal",
                "threshold": 0.1,
            },
            {
                "seed": 9202,
                "group": "ascr",
                "fp_target": 1.0,
                "dataset_type": "normal",
                "threshold": 0.2,
            },
            {
                "seed": 9201,
                "group": "real_only",
                "fp_target": 1.0,
                "dataset_type": "normal",
                "threshold": 0.9,
            },
        ]
    )

    assert load_locked_thresholds(frame, seeds=[9201, 9202], fp_target=1.0) == {
        9201: 0.1,
        9202: 0.2,
    }
    with pytest.raises(ValueError, match="exactly one"):
        load_locked_thresholds(
            pd.concat([frame, frame.iloc[[0]]]),
            seeds=[9201, 9202],
            fp_target=1.0,
        )


def test_source_coordinates_add_patch_and_candidate_origins() -> None:
    row = pd.Series({"top": 100, "left": 200})
    assert source_coordinates(row, np.asarray([32, 64, 112, 144])) == (
        232,
        164,
        312,
        244,
    )


def test_check_fp_reproduction_rejects_drift() -> None:
    candidates = pd.DataFrame({"seed": [9201, 9201, 9202]})
    reference = pd.DataFrame(
        {
            "seed": [9201, 9202],
            "group": ["ascr", "ascr"],
            "normal_fp_per_image": [1.0, 0.5],
        }
    )

    checked = check_fp_reproduction(
        candidates,
        reference,
        normal_images=2,
        tolerance=1e-6,
    )
    assert checked.set_index("seed")["reproduced_fp_per_image"].to_dict() == {
        9201: 1.0,
        9202: 0.5,
    }

    bad = reference.copy()
    bad.loc[bad.seed == 9202, "normal_fp_per_image"] = 0.6
    with pytest.raises(ValueError, match="FP/image reproduction failed"):
        check_fp_reproduction(
            candidates,
            bad,
            normal_images=2,
            tolerance=1e-6,
        )


def test_appearance_descriptors_are_finite_and_count_bright_components() -> None:
    crop = np.zeros((80, 80), dtype=np.uint8)
    crop[20:22, 30:32] = 255

    result = appearance_descriptors(crop)

    assert result["mean_intensity"] > 0
    assert result["bright_component_count"] == 1
    assert result["largest_bright_component_area"] == 4
    assert all(np.isfinite(float(value)) for value in result.values())


def test_consensus_aggregation_and_ranking_are_deterministic() -> None:
    frame = pd.DataFrame(
        [
            {
                "seed": 9201,
                "image_path": "a.png",
                "left": 0,
                "top": 0,
                "right": 80,
                "bottom": 80,
                "score": 0.8,
                "threshold": 0.2,
                "patch_id": "a",
            },
            {
                "seed": 9202,
                "image_path": "a.png",
                "left": 0,
                "top": 0,
                "right": 80,
                "bottom": 80,
                "score": 0.7,
                "threshold": 0.3,
                "patch_id": "a",
            },
            {
                "seed": 9201,
                "image_path": "b.png",
                "left": 0,
                "top": 0,
                "right": 80,
                "bottom": 80,
                "score": 0.9,
                "threshold": 0.2,
                "patch_id": "b",
            },
        ]
    )

    consensus = aggregate_consensus(frame)

    assert consensus.set_index("patch_id")["seed_consensus"].to_dict() == {
        "a": 2,
        "b": 1,
    }
    assert rank_consensus(consensus).iloc[0]["patch_id"] == "a"
    assert normalized_threshold_margin(0.8, 0.2) == pytest.approx(0.75)


def test_render_context_draws_candidate_box_without_resizing() -> None:
    image = np.zeros((256, 256), dtype=np.uint8)

    rendered = render_context(image, np.asarray([32, 64, 112, 144]))

    assert rendered.size == (256, 256)
    assert np.asarray(rendered)[64, 32].tolist() == [255, 0, 0]
