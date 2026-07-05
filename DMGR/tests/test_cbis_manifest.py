from pathlib import Path

import pandas as pd

from dmgr_medical.data.cbis_ddsm import assign_patient_splits, resolve_annotation


def test_resolve_annotation_uses_series_uid_and_area_fallback(tmp_path: Path) -> None:
    data_root = tmp_path / "archive"
    full_series = "1.3.6.1.4.1.9590.100.1.2.1002"
    roi_series = "1.3.6.1.4.1.9590.100.1.2.2002"
    for series, name in [(full_series, "full.jpg"), (roi_series, "crop.jpg"), (roi_series, "mask.jpg")]:
        path = data_root / "jpeg" / series / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    dicom_info = pd.DataFrame(
        [
            {
                "SeriesInstanceUID": full_series,
                "SeriesDescription": None,
                "Rows": "64",
                "Columns": "64",
                "image_path": f"CBIS-DDSM/jpeg/{full_series}/full.jpg",
            },
            {
                "SeriesInstanceUID": roi_series,
                "SeriesDescription": "cropped images",
                "Rows": "12",
                "Columns": "10",
                "image_path": f"CBIS-DDSM/jpeg/{roi_series}/crop.jpg",
            },
            {
                "SeriesInstanceUID": roi_series,
                "SeriesDescription": None,
                "Rows": "66",
                "Columns": "65",
                "image_path": f"CBIS-DDSM/jpeg/{roi_series}/mask.jpg",
            },
        ]
    )
    annotation = pd.Series(
        {
            "patient_id": "P_00001",
            "breast density": "2",
            "left or right breast": "LEFT",
            "image view": "CC",
            "abnormality id": "1",
            "abnormality type": "calcification",
            "calc type": "PLEOMORPHIC",
            "calc distribution": "CLUSTERED",
            "assessment": "4",
            "pathology": "MALIGNANT",
            "subtlety": "3",
            "image file path": f"case/1.3.6.1.4.1.9590.100.1.2.1001/{full_series}/000000.dcm",
            "cropped image file path": f"case/1.3.6.1.4.1.9590.100.1.2.2001/{roi_series}/000001.dcm",
            "ROI mask file path": f"case/1.3.6.1.4.1.9590.100.1.2.2001/{roi_series}/000000.dcm",
        }
    )

    result = resolve_annotation(annotation, "test", dicom_info, data_root)

    assert result["is_complete"] is True
    assert result["full_image_path"].endswith("full.jpg")
    assert result["cropped_image_path"].endswith("crop.jpg")
    assert result["roi_mask_path"].endswith("mask.jpg")
    assert result["mask_requires_resize"] is True
    assert "mask_by_area" in result["mapping_notes"]


def test_assign_patient_splits_never_leaks_patients() -> None:
    manifest = pd.DataFrame(
        {
            "patient_id": ["P1", "P1", "P2", "P3", "P4", "T1"],
            "source_split": ["train", "train", "train", "train", "train", "test"],
        }
    )

    result = assign_patient_splits(manifest, val_fraction=0.25, seed=7)

    assert set(result.loc[result.patient_id == "P1", "split"]) <= {"train", "val"}
    assert result.groupby("patient_id").split.nunique().max() == 1
    assert set(result.loc[result.source_split == "test", "split"]) == {"test"}
    assert "val" in set(result.split)
