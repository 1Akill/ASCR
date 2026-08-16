"""Patch dataset and augmentations for frozen detector training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .records import Record


class PatchClassificationDataset(Dataset):
    def __init__(
        self,
        records: list[Record],
        *,
        image_size: int,
        train: bool,
        seed: int,
        random_translate_px: int = 4,
        random_intensity_shift: float = 0.04,
        random_contrast: float = 0.08,
        random_noise_std: float = 0.015,
        photometric_probability: float = 1.0,
    ) -> None:
        if not records:
            raise ValueError("records must not be empty")
        self.records = records
        self.image_size = int(image_size)
        self.train = bool(train)
        self.seed = int(seed)
        self.random_translate_px = int(random_translate_px)
        self.random_intensity_shift = float(random_intensity_shift)
        self.random_contrast = float(random_contrast)
        self.random_noise_std = float(random_noise_std)
        self.photometric_probability = float(photometric_probability)

    def __len__(self) -> int:
        return len(self.records)

    def _load_crop(self, record: Record) -> torch.Tensor:
        with Image.open(Path(record.image_path)) as image:
            image = image.convert("L")
            crop = image.crop(
                (
                    record.crop_left,
                    record.crop_top,
                    record.crop_left + record.crop_size,
                    record.crop_top + record.crop_size,
                )
            )
            if crop.size != (self.image_size, self.image_size):
                crop = crop.resize((self.image_size, self.image_size), Image.BILINEAR)
            array = np.asarray(crop, dtype=np.float32).copy()
        return torch.from_numpy(array).unsqueeze(0).div_(127.5).sub_(1.0)

    def _augment(self, tensor: torch.Tensor, index: int) -> torch.Tensor:
        if not self.train:
            return tensor
        generator = torch.Generator().manual_seed(self.seed + int(index) * 1009)
        if torch.rand((), generator=generator).item() < 0.5:
            tensor = tensor.flip(-1)
        if self.random_translate_px > 0:
            pad = self.random_translate_px
            height, width = tensor.shape[-2:]
            dy = int(torch.randint(-pad, pad + 1, (), generator=generator))
            dx = int(torch.randint(-pad, pad + 1, (), generator=generator))
            tensor = torch.nn.functional.pad(
                tensor, (pad, pad, pad, pad), mode="reflect"
            )
            tensor = tensor[
                :, pad + dy : pad + dy + height, pad + dx : pad + dx + width
            ]
        apply_photometric = (
            torch.rand((), generator=generator).item() < self.photometric_probability
        )
        if apply_photometric and self.random_contrast > 0:
            factor = 1.0 + (
                torch.rand((), generator=generator).item() * 2.0 - 1.0
            ) * self.random_contrast
            tensor = tensor * factor
        if apply_photometric and self.random_intensity_shift > 0:
            shift = (
                torch.rand((), generator=generator).item() * 2.0 - 1.0
            ) * self.random_intensity_shift
            tensor = tensor + shift
        if apply_photometric and self.random_noise_std > 0:
            tensor = tensor + torch.randn(
                tensor.shape, generator=generator
            ) * self.random_noise_std
        return tensor.clamp_(-1.0, 1.0)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.records[int(index)]
        image = self._augment(self._load_crop(record), int(index))
        return {
            "image": image,
            "label": torch.tensor(float(record.label), dtype=torch.float32),
            "source": record.source,
            "sample_id": record.sample_id,
        }
