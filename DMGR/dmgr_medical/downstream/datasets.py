"""Datasets and deterministic augmentation for downstream patch classifiers."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .records import Record


class PatchClassificationDataset(Dataset):
    def __init__(
        self, records: list[Record], *, image_size: int, train: bool, seed: int,
        random_horizontal_flip: bool = True, random_translate_px: int = 4,
        random_intensity_shift: float = 0.04, random_contrast: float = 0.08,
        random_noise_std: float = 0.015, random_gamma_min: float = 1.0,
        random_gamma_max: float = 1.0, photometric_probability: float = 1.0,
        negative_photometric_scale: float = 1.0,
    ) -> None:
        if not records:
            raise ValueError("records must not be empty")
        self.records, self.image_size = records, int(image_size)
        self.train, self.seed = bool(train), int(seed)
        self.random_horizontal_flip = bool(random_horizontal_flip)
        self.random_translate_px = int(random_translate_px)
        self.random_intensity_shift = float(random_intensity_shift)
        self.random_contrast = float(random_contrast)
        self.random_noise_std = float(random_noise_std)
        self.random_gamma_min, self.random_gamma_max = float(random_gamma_min), float(random_gamma_max)
        self.photometric_probability = float(photometric_probability)
        self.negative_photometric_scale = float(negative_photometric_scale)
        if self.random_gamma_min <= 0 or self.random_gamma_max < self.random_gamma_min:
            raise ValueError("gamma bounds must be positive and ordered")
        if not 0.0 <= self.photometric_probability <= 1.0:
            raise ValueError("photometric_probability must be between 0 and 1")
        if not 0.0 <= self.negative_photometric_scale <= 1.0:
            raise ValueError("negative_photometric_scale must be between 0 and 1")

    def __len__(self) -> int:
        return len(self.records)

    def _load_crop(self, record: Record) -> torch.Tensor:
        with Image.open(Path(record.image_path)) as image:
            image = image.convert("L")
            if record.crop_size != self.image_size:
                crop = image.crop((record.crop_left, record.crop_top,
                    record.crop_left + record.crop_size, record.crop_top + record.crop_size,
                )).resize((self.image_size, self.image_size), Image.BILINEAR)
            elif image.size == (self.image_size, self.image_size):
                crop = image
            else:
                crop = image.crop((record.crop_left, record.crop_top,
                    record.crop_left + self.image_size, record.crop_top + self.image_size))
            array = np.asarray(crop, dtype=np.float32).copy()
        return torch.from_numpy(array).unsqueeze(0).div_(127.5).sub_(1.0)

    def _augment(self, tensor: torch.Tensor, index: int, label: int) -> torch.Tensor:
        if not self.train:
            return tensor
        generator = torch.Generator().manual_seed(self.seed + index * 1009)
        if self.random_horizontal_flip and torch.rand((), generator=generator).item() < 0.5:
            tensor = tensor.flip(-1)
        if self.random_translate_px > 0:
            pad = self.random_translate_px
            height, width = tensor.shape[-2:]
            dy = int(torch.randint(-pad, pad + 1, (), generator=generator).item())
            dx = int(torch.randint(-pad, pad + 1, (), generator=generator).item())
            tensor = torch.nn.functional.pad(tensor, (pad, pad, pad, pad), mode="reflect")
            tensor = tensor[:, pad + dy:pad + dy + height, pad + dx:pad + dx + width]
        apply_photometric = self.photometric_probability > 0.0
        if 0.0 < self.photometric_probability < 1.0:
            apply_photometric = torch.rand((), generator=generator).item() < self.photometric_probability
        scale = self.negative_photometric_scale if label == 0 else 1.0
        gamma_min = math.exp(math.log(self.random_gamma_min) * scale)
        gamma_max = math.exp(math.log(self.random_gamma_max) * scale)
        contrast = self.random_contrast * scale
        intensity_shift = self.random_intensity_shift * scale
        noise_std = self.random_noise_std * scale
        if apply_photometric and (gamma_min != 1.0 or gamma_max != 1.0):
            unit = torch.rand((), generator=generator).item()
            gamma = math.exp(math.log(gamma_min) + unit * (math.log(gamma_max) - math.log(gamma_min)))
            tensor = ((tensor + 1.0) * 0.5).clamp_(0.0, 1.0).pow_(gamma).mul_(2.0).sub_(1.0)
        if apply_photometric and contrast > 0:
            factor = 1.0 + (torch.rand((), generator=generator).item() * 2.0 - 1.0) * contrast
            tensor = tensor * factor
        if apply_photometric and intensity_shift > 0:
            shift = (torch.rand((), generator=generator).item() * 2.0 - 1.0) * intensity_shift
            tensor = tensor + shift
        if apply_photometric and noise_std > 0:
            tensor = tensor + torch.randn(tensor.shape, generator=generator) * noise_std
        return tensor.clamp_(-1.0, 1.0)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.records[index]
        return {
            "image": self._augment(self._load_crop(record), index, record.label),
            "label": torch.tensor(float(record.label), dtype=torch.float32),
            "source": record.source,
            "sample_id": record.sample_id,
        }
