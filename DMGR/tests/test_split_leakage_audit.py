import json
from pathlib import Path

import pandas as pd

from scripts.audit_split_leakage import (
    audit_manifest_splits,
    audit_positive_manifests,
    scan_config_usage,
)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def test_manifest_audit_detects_patient_overlap(tmp_path: Path) -> None:
    manifest = tmp_path / "calcification_manifest.csv"
    _write_csv(
        manifest,
        [
            {"patient_id": "P1", "split": "train", "source_split": "train", "is_complete": True},
            {"patient_id": "P1", "split": "val", "source_split": "train", "is_complete": True},
            {"patient_id": "P2", "split": "test", "source_split": "test", "is_complete": True},
            {"patient_id": "P3", "split": "train", "source_split": "train", "is_complete": False},
        ],
    )

    audit = audit_manifest_splits(manifest)

    assert audit.summary.set_index("split").loc["train", "rows"] == 2
    assert audit.summary.set_index("split").loc["test", "patients"] == 1
    assert audit.overlaps.to_dict("records") == [
        {"patient_id": "P1", "splits": "train;val", "split_count": 2}
    ]


def test_positive_manifest_audit_checks_declared_split_membership(tmp_path: Path) -> None:
    canonical = tmp_path / "calcification_manifest.csv"
    val_positive = tmp_path / "real-256-val-v1" / "manifest.csv"
    val_positive.parent.mkdir()
    _write_csv(
        canonical,
        [
            {"patient_id": "P1", "split": "val", "source_split": "train", "is_complete": True},
            {"patient_id": "P2", "split": "train", "source_split": "train", "is_complete": True},
            {"patient_id": "P3", "split": "test", "source_split": "test", "is_complete": True},
        ],
    )
    _write_csv(
        val_positive,
        [
            {"sample_id": "ok", "patient_id": "P1", "split": "val"},
            {"sample_id": "wrong", "patient_id": "P2", "split": "val"},
        ],
    )

    result = audit_positive_manifests(
        canonical,
        [("real_lesion_val", val_positive, "val")],
    )

    row = result.iloc[0].to_dict()
    assert row["name"] == "real_lesion_val"
    assert row["declared_split"] == "val"
    assert row["rows"] == 2
    assert row["patients"] == 2
    assert row["patients_outside_declared_split"] == 1
    assert row["outside_patient_ids"] == "P2"


def test_config_scan_classifies_val_screening_and_test_usage(tmp_path: Path) -> None:
    screen_config = tmp_path / "froc-real-lesion256-v3-mixed-ratio-screen-seed9101" / "config.json"
    test_config = tmp_path / "frozen-test-eval" / "config.json"
    screen_config.parent.mkdir()
    test_config.parent.mkdir()
    screen_config.write_text(
        json.dumps(
            {
                "main_dataset": "real_lesion256_val",
                "normal_split": "val",
                "positive_manifest": ["real_lesion_val=/data/real-256-val-v1/manifest.csv"],
                "nms_iou": 0.3,
                "component_filter": "off",
            }
        )
        + "\n"
    )
    test_config.write_text(
        json.dumps(
            {
                "main_dataset": "real_lesion256_test",
                "normal_split": "test",
                "positive_manifest": ["real_lesion_test=/data/real-256-test-v1/manifest.csv"],
                "nms_iou": 0.2,
                "component_filter": "light",
            }
        )
        + "\n"
    )

    usage = scan_config_usage([tmp_path])
    by_dir = {Path(row["config_path"]).parent.name: row for row in usage.to_dict("records")}

    assert by_dir["froc-real-lesion256-v3-mixed-ratio-screen-seed9101"]["uses_val"] is True
    assert by_dir["froc-real-lesion256-v3-mixed-ratio-screen-seed9101"]["selection_like"] is True
    assert by_dir["frozen-test-eval"]["uses_test"] is True
    assert by_dir["frozen-test-eval"]["selection_like"] is False
