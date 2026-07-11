from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from dmgr_medical.evaluation.hard_negatives import (
    build_candidate_frame,
    grid_coordinates,
    select_fixed_multicrop,
    select_hard_negatives,
)


def test_grid_coordinates_cover_four_by_four_grid() -> None:
    coordinates = grid_coordinates(256, 256)

    assert len(coordinates) == len(set(coordinates)) == 16
    assert coordinates[0] == (0, 0)
    assert coordinates[-1] == (176, 176)
    assert coordinates == sorted(coordinates)


def test_grid_coordinates_reject_image_smaller_than_crop() -> None:
    with pytest.raises(ValueError, match="smaller"):
        grid_coordinates(79, 256)


def _write_global_manifest(path: Path) -> None:
    pd.DataFrame(
        [
            {
                "patch_id": "normal-a",
                "kind": "global",
                "split": "train",
                "patient_id": "patient-a",
                "image_path": "images/a.png",
                "height": 256,
                "width": 256,
                "foreground_pixels": 0,
            },
            {
                "patch_id": "normal-b",
                "kind": "global",
                "split": "train",
                "patient_id": "patient-b",
                "image_path": "images/b.png",
                "height": 200,
                "width": 180,
                "foreground_pixels": 0,
            },
        ]
    ).to_csv(path, index=False)


def test_build_candidate_frame_has_sixteen_stable_candidates_per_source(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    _write_global_manifest(manifest)

    first = build_candidate_frame(manifest)
    second = build_candidate_frame(manifest)

    assert first.equals(second)
    assert first.groupby("source_patch_id").size().to_dict() == {"normal-a": 16, "normal-b": 16}
    assert first["sample_id"].is_unique
    assert set(first["split"]) == {"train"}
    assert all(Path(path).is_absolute() for path in first["image_path"])


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "local"},
        {"split": "val"},
        {"foreground_pixels": 1},
    ],
)
def test_build_candidate_frame_rejects_non_training_normal_rows(
    tmp_path: Path,
    change: dict[str, object],
) -> None:
    manifest = tmp_path / "manifest.csv"
    _write_global_manifest(manifest)
    frame = pd.read_csv(manifest)
    for key, value in change.items():
        frame.loc[0, key] = value
    frame.to_csv(manifest, index=False)

    with pytest.raises(ValueError, match="training-normal global"):
        build_candidate_frame(manifest)


def test_fixed_multicrop_selects_predeclared_indices() -> None:
    candidates = pd.DataFrame(
        [
            {"source_patch_id": source, "candidate_index": index, "sample_id": f"{source}-{index}"}
            for source in ("a", "b")
            for index in range(16)
        ]
    )

    selected = select_fixed_multicrop(candidates)

    assert selected.groupby("source_patch_id")["candidate_index"].apply(list).to_dict() == {
        "a": [0, 5, 10, 15],
        "b": [0, 5, 10, 15],
    }


def test_hard_negative_selection_uses_score_then_candidate_index() -> None:
    scored = pd.DataFrame(
        [
            {
                "source_patch_id": "a",
                "candidate_index": index,
                "sample_id": f"a-{index}",
                "ensemble_probability": 0.9 if index in (2, 3, 4, 5, 6) else float(index) / 100,
            }
            for index in range(16)
        ]
    )

    selected = select_hard_negatives(scored)

    assert selected["candidate_index"].tolist() == [2, 3, 4, 5]
    assert selected["selection_rank"].tolist() == [1, 2, 3, 4]
