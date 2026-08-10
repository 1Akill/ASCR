from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from scripts.build_poisson_blending import build_poisson_dataset


def test_build_poisson_dataset_writes_training_compatible_manifest(tmp_path: Path) -> None:
    background = np.full((256, 256), 80, dtype=np.uint8)
    source = np.full((80, 80), 80, dtype=np.uint8)
    source[30:50, 30:50] = 220
    alpha = np.zeros((256, 256), dtype=np.uint8)
    alpha[90:110, 100:120] = 255
    Image.fromarray(background).save(tmp_path / "background.png")
    Image.fromarray(source).save(tmp_path / "source.png")
    Image.fromarray(alpha).save(tmp_path / "alpha.png")
    manifest = tmp_path / "input.csv"
    pd.DataFrame([{
        "sample_id": "sample_00000", "image_path": "unused.png",
        "background_path": str(tmp_path / "background.png"),
        "local_path": str(tmp_path / "source.png"),
        "alpha_mask_path": str(tmp_path / "alpha.png"),
        "top": 60, "left": 70, "patch_size": 80,
    }]).to_csv(manifest, index=False)

    output_manifest = build_poisson_dataset(manifest, tmp_path / "output")
    result = pd.read_csv(output_manifest)
    assert result.loc[0, "mode"] == "poisson_blending"
    assert Path(result.loc[0, "image_path"]).is_file()
    assert Image.open(result.loc[0, "image_path"]).size == (256, 256)
