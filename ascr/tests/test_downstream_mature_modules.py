from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dmgr_medical.downstream.datasets import PatchClassificationDataset
from dmgr_medical.downstream.records import Record
from dmgr_medical.patch_models import MixStyle, SmallPatchCNN


def test_dataset_returns_stable_record_index(tmp_path: Path) -> None:
    image_path = tmp_path / "patch.png"
    Image.fromarray(np.full((80, 80), 128, dtype=np.uint8)).save(image_path)
    dataset = PatchClassificationDataset(
        [Record(str(image_path), 1, "real", 0, 0, 80, "sample")],
        image_size=80,
        train=False,
        seed=1,
    )
    assert dataset[0]["record_index"] == 0


def test_mixstyle_is_identity_during_evaluation() -> None:
    module = MixStyle(probability=1.0, alpha=0.1).eval()
    value = torch.randn(4, 8, 10, 10)
    assert torch.equal(module(value), value)


def test_small_cnn_mixstyle_keeps_checkpoint_keys_compatible() -> None:
    baseline = SmallPatchCNN()
    mixed = SmallPatchCNN(mixstyle_probability=0.5, mixstyle_alpha=0.1)
    assert baseline.state_dict().keys() == mixed.state_dict().keys()
    mixed.load_state_dict(baseline.state_dict())
    output = mixed(torch.randn(4, 1, 80, 80))
    assert output.shape == (4,)
