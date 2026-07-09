from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from scripts.build_real_lesion_level_patches import build_real_lesion_patches


def _save_gray(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8), mode="L").save(path)


def test_build_real_lesion_patches_accepts_patch_manifest_sources(tmp_path: Path) -> None:
    image = np.full((320, 320), 128, dtype=np.uint8)
    mask = np.zeros((320, 320), dtype=np.uint8)
    mask[150:158, 160:168] = 255
    image_path = tmp_path / "source_image.png"
    mask_path = tmp_path / "source_mask.png"
    _save_gray(image_path, image)
    _save_gray(mask_path, mask)

    manifest = tmp_path / "patch_manifest_clinical.csv"
    pd.DataFrame(
        [
            {
                "patch_id": "P1_l000",
                "kind": "local",
                "split": "val",
                "patient_id": "P1",
                "case_id": "case1",
                "abnormality_id": 1,
                "source_image_path": str(image_path),
                "source_mask_path": str(mask_path),
                "breast_density": 2,
                "laterality": "LEFT",
                "view": "CC",
                "assessment": 4,
                "pathology": "MALIGNANT",
            }
        ]
    ).to_csv(manifest, index=False)

    metadata = build_real_lesion_patches(
        manifest=manifest,
        output_dir=tmp_path / "out",
        split="val",
        patch_size=256,
        mask_threshold=127,
        tissue_threshold=5,
        overwrite=True,
    )

    out_manifest = tmp_path / "out" / "manifest.csv"
    frame = pd.read_csv(out_manifest)

    assert metadata["count"] == 1
    assert out_manifest.is_file()
    assert Path(frame.loc[0, "image_path"]).is_file()
    assert Path(frame.loc[0, "mask_path"]).is_file()
    assert int(frame.loc[0, "foreground_pixels"]) == 64
    assert frame.loc[0, "source_full_image_path"] == str(image_path.resolve())
    assert frame.loc[0, "source_roi_mask_path"] == str(mask_path.resolve())
