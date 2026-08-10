from pathlib import Path

import pandas as pd

from dmgr_medical.data.catalog import build_dataset_catalog, validate_catalog_paths


def _touch(path: Path) -> str:
    path.write_bytes(b"test")
    return str(path)


def test_build_dataset_catalog_normalizes_three_datasets(tmp_path: Path) -> None:
    image = _touch(tmp_path / "image.png")
    mask = _touch(tmp_path / "mask.png")
    source = _touch(tmp_path / "source.dicom")
    cbis = tmp_path / "cbis.csv"
    pd.DataFrame([{
        "case_id": "cbis_case", "split": "train", "patient_id": "cbis_patient",
        "abnormality_id": 1, "full_image_path": image, "roi_mask_path": mask,
        "full_height": 100, "full_width": 80,
    }]).to_csv(cbis, index=False)
    inbreast_positive = tmp_path / "inbreast_positive.csv"
    pd.DataFrame([{
        "sample_id": "inbreast_positive", "patient_id": "inbreast_patient",
        "case_id": "inbreast_case", "cluster_index": 2, "image_path": image,
        "mask_path": mask, "source_dicom_path": source, "top": 10, "left": 20,
        "image_sha256": "image-hash", "mask_sha256": "mask-hash",
    }]).to_csv(inbreast_positive, index=False)
    vindr_normal = tmp_path / "vindr_normal.csv"
    pd.DataFrame([{
        "sample_id": "vindr_normal", "split": "vindr_external_frozen",
        "patient_id": "vindr_patient", "study_id": "vindr_study",
        "image_id": "vindr_image", "image_path": image, "mask_path": mask,
        "mask_type": "empty", "source_dicom_path": source, "height": 256,
        "width": 256, "top": 30, "left": 40, "image_sha256": "image-hash",
        "mask_sha256": "mask-hash",
    }]).to_csv(vindr_normal, index=False)
    registry = tmp_path / "registry.csv"
    pd.DataFrame([
        {"dataset": "cbis-ddsm", "version": "v1", "canonical_manifest": cbis},
        {"dataset": "inbreast", "version": "v2", "positive_manifest": inbreast_positive},
        {"dataset": "vindr-mammo", "version": "v1", "normal_manifest": vindr_normal},
    ]).to_csv(registry, index=False)

    catalog = build_dataset_catalog(registry)

    assert len(catalog) == 3
    assert set(catalog.sample_role) == {"lesion_source", "positive", "normal"}
    assert catalog.loc[catalog.dataset.eq("inbreast"), "patch_height"].item() == 256
    assert catalog.loc[catalog.dataset.eq("vindr-mammo"), "study_id"].item() == "vindr_study"
    assert validate_catalog_paths(catalog) == {
        "image_path": 0, "mask_path": 0, "source_image_path": 0,
    }
