import numpy as np

from pathlib import Path

from PIL import Image

from dmgr_medical.downstream.datasets import PatchClassificationDataset
from dmgr_medical.downstream.records import Record
from dmgr_medical.evaluation.froc import _cap_high_frequency, _high_frequency_rms


def test_high_frequency_cap_reaches_reference_without_changing_mean() -> None:
    grid = np.indices((64, 64)).sum(axis=0) % 2
    image = (80.0 + 120.0 * grid).astype(np.float32)
    before = _high_frequency_rms(image, sigma=1.0)
    target = before * 0.4
    normalized = _cap_high_frequency(image, target_rms=target, sigma=1.0)

    after = _high_frequency_rms(normalized, sigma=1.0)
    assert np.isclose(after, target, rtol=0.02)
    assert np.isclose(normalized.mean(), image.mean(), atol=0.1)


def test_high_frequency_cap_leaves_softer_image_unchanged() -> None:
    image = np.linspace(0.0, 255.0, 64, dtype=np.float32)[None, :].repeat(64, axis=0)
    current = _high_frequency_rms(image, sigma=1.0)
    normalized = _cap_high_frequency(
        image,
        target_rms=current * 2.0,
        sigma=1.0,
    )
    assert np.array_equal(normalized, image)


def test_dataset_applies_same_high_frequency_cap(tmp_path: Path) -> None:
    grid = np.indices((80, 80)).sum(axis=0) % 2
    image = (80 + 120 * grid).astype(np.uint8)
    path = tmp_path / "checker.png"
    Image.fromarray(image).save(path)
    record = Record(str(path), 0, "real_negative", 0, 0, 80, "checker")
    target = 0.02
    dataset = PatchClassificationDataset(
        [record],
        image_size=80,
        train=False,
        seed=1,
        spectral_hf_target_rms=target,
        spectral_hf_sigma=1.0,
    )
    normalized = dataset[0]["image"].numpy()[0]
    unit = (normalized + 1.0) * 127.5
    assert np.isclose(_high_frequency_rms(unit, sigma=1.0), target, rtol=0.05)
