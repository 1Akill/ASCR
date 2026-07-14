import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from dmgr_medical.evaluation.export_false_positives import (
    annotation_template,
    export_false_positives,
    prepare_output_dir,
    select_normal_manifest,
    validate_normal_manifest,
)


def test_validate_normal_manifest_locks_kind_split_count_and_size_columns() -> None:
    frame = pd.DataFrame(
        {
            "kind": ["global"] * 2,
            "split": ["test"] * 2,
            "height": [256, 256],
            "width": [256, 256],
            "image_path": ["a.png", "b.png"],
        }
    )

    validate_normal_manifest(frame, expected_images=2)
    with pytest.raises(ValueError, match="expected 3"):
        validate_normal_manifest(frame, expected_images=3)


def test_validate_normal_manifest_accepts_explicit_training_split() -> None:
    frame = pd.DataFrame(
        {
            "kind": ["global"],
            "split": ["train"],
            "height": [256],
            "width": [256],
            "image_path": ["train.png"],
        }
    )

    validate_normal_manifest(frame, expected_images=1, expected_split="train")
    with pytest.raises(ValueError, match="split=test"):
        validate_normal_manifest(frame, expected_images=1, expected_split="test")


def test_select_normal_manifest_filters_mixed_clinical_manifest() -> None:
    frame = pd.DataFrame(
        {
            "kind": ["global", "global", "local"],
            "split": ["train", "val", "train"],
            "patch_id": ["keep", "wrong-split", "wrong-kind"],
        }
    )

    selected = select_normal_manifest(frame, split="train")

    assert selected["patch_id"].tolist() == ["keep"]


def test_prepare_output_dir_rejects_existing_files_without_overwrite(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    output.mkdir()
    (output / "old.csv").write_text("old")

    with pytest.raises(FileExistsError, match="not empty"):
        prepare_output_dir(output, overwrite=False)
    prepare_output_dir(output, overwrite=True)

    assert list(output.iterdir()) == []


def test_annotation_template_has_blank_manual_review_columns() -> None:
    consensus = pd.DataFrame(
        {"consensus_rank": [1], "patch_id": ["a"], "seed_consensus": [5]}
    )

    result = annotation_template(consensus, review_limit=1)

    assert result.loc[0, "visual_category"] == ""
    assert result.loc[0, "review_confidence"] == ""
    assert result.loc[0, "review_notes"] == ""


def test_export_false_positives_writes_locked_artifacts(tmp_path: Path) -> None:
    image_paths = []
    for name in ("a", "b"):
        path = tmp_path / f"{name}.png"
        Image.fromarray(np.zeros((256, 256), dtype=np.uint8)).save(path)
        image_paths.append(str(path))
    manifest = pd.DataFrame(
        {
            "patch_id": ["a", "b"],
            "kind": ["global", "global"],
            "split": ["test", "test"],
            "height": [256, 256],
            "width": [256, 256],
            "image_path": image_paths,
            "top": [100, 200],
            "left": [300, 400],
            "patient_id": ["p1", "p2"],
            "source_image_path": ["s1.png", "s2.png"],
            "breast_density": [2, 3],
            "laterality": ["LEFT", "RIGHT"],
            "view": ["CC", "MLO"],
        }
    )

    def scorer(seed: int, image_path: Path) -> tuple[np.ndarray, np.ndarray]:
        boxes = np.asarray(
            [[0, 0, 80, 80], [32, 32, 112, 112]],
            dtype=np.float32,
        )
        scores = np.asarray(
            [0.8, 0.1 if seed == 9201 else 0.7],
            dtype=np.float64,
        )
        return boxes, scores

    result = export_false_positives(
        manifest=manifest,
        thresholds={9201: 0.5, 9202: 0.5},
        scorer=scorer,
        output_dir=tmp_path / "out",
        crop_size=80,
        stride=32,
        nms_iou=0.3,
        component_filter="light",
        review_limit=10,
    )

    assert len(result) == 6
    assert all(Path(path).is_file() for path in result["crop_path"])
    assert set(result["source_left"]) == {300, 332, 400, 432}
    consensus = pd.read_csv(tmp_path / "out" / "consensus_false_positives.csv")
    assert consensus["seed_consensus"].max() == 2
    config = json.loads((tmp_path / "out" / "config.json").read_text())
    assert (
        config["crop_size"],
        config["stride"],
        config["nms_iou"],
        config["component_filter"],
    ) == (80, 32, 0.3, "light")
