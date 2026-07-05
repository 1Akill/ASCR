from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from dmgr_medical.data.dataset import PatchManifestDataset


def test_patch_dataset_returns_normalized_single_channel_tensor(tmp_path: Path) -> None:
    image_path = tmp_path / "patch.png"
    Image.fromarray(np.array([[0, 255], [64, 128]], dtype=np.uint8), mode="L").save(image_path)
    manifest_path = tmp_path / "patch_manifest.csv"
    pd.DataFrame(
        [
            {
                "patch_id": "p1",
                "kind": "global",
                "split": "train",
                "image_path": str(image_path),
                "mask_path": "",
            }
        ]
    ).to_csv(manifest_path, index=False)

    dataset = PatchManifestDataset(
        manifest_path=manifest_path,
        kind="global",
        split="train",
        image_size=2,
        random_horizontal_flip=False,
    )
    sample = dataset[0]

    assert sample["image"].shape == (1, 2, 2)
    assert sample["image"].dtype.is_floating_point
    assert float(sample["image"].min()) == -1.0
    assert float(sample["image"].max()) == 1.0
    assert sample["patch_id"] == "p1"


def test_patch_dataset_supports_light_augmentation_and_patient_weights(tmp_path: Path) -> None:
    records = []
    for patient_id, count in (("p1", 2), ("p2", 1)):
        for index in range(count):
            image_path = tmp_path / f"{patient_id}_{index}.png"
            Image.fromarray(np.full((8, 8), 128, dtype=np.uint8), mode="L").save(image_path)
            records.append(
                {
                    "patch_id": image_path.stem,
                    "kind": "local",
                    "split": "train",
                    "patient_id": patient_id,
                    "image_path": str(image_path),
                    "mask_path": "",
                }
            )
    manifest_path = tmp_path / "patch_manifest.csv"
    pd.DataFrame(records).to_csv(manifest_path, index=False)

    dataset = PatchManifestDataset(
        manifest_path=manifest_path,
        kind="local",
        split="train",
        image_size=8,
        random_horizontal_flip=True,
        random_intensity_shift=0.05,
        random_contrast=0.1,
        random_noise_std=0.01,
        random_translate_px=1,
    )
    sample = dataset[0]
    weights = dataset.sample_weights("patient_id")

    assert sample["image"].shape == (1, 8, 8)
    assert float(sample["image"].min()) >= -1.0
    assert float(sample["image"].max()) <= 1.0
    assert weights.shape == (3,)
    assert weights[0] < weights[-1]
