"""Paired-ASCR downstream dataset with synchronized pair augmentation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from dmgr_medical.paired_ascr import PairedSample
from .records import Record


@dataclass(frozen=True)
class PairedTrainingRecord:
    base: Record
    low_path: str | None = None
    lesion_mask_path: str | None = None
    ring_mask_path: str | None = None

    @property
    def is_paired(self) -> bool:
        values = (self.low_path, self.lesion_mask_path, self.ring_mask_path)
        if any(value is not None for value in values) and not all(value is not None for value in values):
            raise ValueError("paired paths must be all present or all absent")
        return all(value is not None for value in values)


def training_record_from_pair(sample: PairedSample, *, image_size: int) -> PairedTrainingRecord:
    return PairedTrainingRecord(
        base=Record(
            image_path=sample.base_path, label=1, source="synthetic_paired_ascr",
            crop_top=0, crop_left=0, crop_size=image_size, sample_id=sample.sample_id,
        ),
        low_path=sample.low_path,
        lesion_mask_path=sample.lesion_mask_path,
        ring_mask_path=sample.ring_mask_path,
    )


class PairedPatchDataset(Dataset):
    def __init__(
        self,
        records: list[PairedTrainingRecord],
        *,
        image_size: int,
        train: bool,
        seed: int,
        random_translate_px: int = 4,
        random_intensity_shift: float = 0.04,
        random_contrast: float = 0.08,
        random_noise_std: float = 0.015,
        random_gamma_min: float = 1.0,
        random_gamma_max: float = 1.0,
    ) -> None:
        if not records:
            raise ValueError("records must not be empty")
        self.records, self.image_size = records, int(image_size)
        self.train, self.seed = bool(train), int(seed)
        self.random_translate_px = int(random_translate_px)
        self.random_intensity_shift = float(random_intensity_shift)
        self.random_contrast = float(random_contrast)
        self.random_noise_std = float(random_noise_std)
        self.random_gamma_min = float(random_gamma_min)
        self.random_gamma_max = float(random_gamma_max)

    def __len__(self) -> int:
        return len(self.records)

    def _load_record(self, record: Record) -> torch.Tensor:
        with Image.open(record.image_path) as image:
            image = image.convert("L")
            if image.size == (self.image_size, self.image_size) and record.crop_size == self.image_size:
                crop = image
            else:
                crop = image.crop((record.crop_left, record.crop_top,
                    record.crop_left + record.crop_size, record.crop_top + record.crop_size))
                if crop.size != (self.image_size, self.image_size):
                    crop = crop.resize((self.image_size, self.image_size), Image.BILINEAR)
            array = np.asarray(crop, dtype=np.float32).copy() / 127.5 - 1.0
        return torch.from_numpy(array).unsqueeze(0)

    def _load_path(self, path: str, *, mask: bool) -> torch.Tensor:
        with Image.open(Path(path)) as image:
            image = image.convert("L")
            if image.size != (self.image_size, self.image_size):
                image = image.resize(
                    (self.image_size, self.image_size),
                    Image.NEAREST if mask else Image.BILINEAR,
                )
            array = np.asarray(image, dtype=np.float32).copy()
        if mask:
            return torch.from_numpy((array > 0).astype(np.float32)).unsqueeze(0)
        return torch.from_numpy(array).unsqueeze(0).div_(127.5).sub_(1.0)

    @staticmethod
    def _translate(tensor: torch.Tensor, dy: int, dx: int, pad: int, *, mask: bool) -> torch.Tensor:
        height, width = tensor.shape[-2:]
        mode = "constant" if mask else "reflect"
        padded = F.pad(tensor, (pad, pad, pad, pad), mode=mode)
        return padded[:, pad + dy:pad + dy + height, pad + dx:pad + dx + width]

    def _augment(
        self,
        base: torch.Tensor,
        low: torch.Tensor,
        lesion: torch.Tensor,
        ring: torch.Tensor,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.train:
            return base, low, lesion, ring
        generator = torch.Generator().manual_seed(self.seed + index * 1009)
        if torch.rand((), generator=generator).item() < 0.5:
            base, low, lesion, ring = (value.flip(-1) for value in (base, low, lesion, ring))
        if self.random_translate_px > 0:
            pad = self.random_translate_px
            dy = int(torch.randint(-pad, pad + 1, (), generator=generator).item())
            dx = int(torch.randint(-pad, pad + 1, (), generator=generator).item())
            base = self._translate(base, dy, dx, pad, mask=False)
            low = self._translate(low, dy, dx, pad, mask=False)
            lesion = self._translate(lesion, dy, dx, pad, mask=True)
            ring = self._translate(ring, dy, dx, pad, mask=True)
        gamma_unit = torch.rand((), generator=generator).item()
        gamma = math.exp(math.log(self.random_gamma_min) + gamma_unit * (
            math.log(self.random_gamma_max) - math.log(self.random_gamma_min)))
        contrast = 1.0 + (torch.rand((), generator=generator).item() * 2.0 - 1.0) * self.random_contrast
        shift = (torch.rand((), generator=generator).item() * 2.0 - 1.0) * self.random_intensity_shift
        noise = torch.randn(base.shape, generator=generator) * self.random_noise_std
        transformed: list[torch.Tensor] = []
        for image in (base, low):
            unit = ((image + 1.0) * 0.5).clamp(0.0, 1.0).pow(gamma)
            transformed.append((unit.mul(2.0).sub(1.0) * contrast + shift + noise).clamp(-1.0, 1.0))
        return transformed[0], transformed[1], lesion, ring

    def __getitem__(self, index: int) -> dict[str, object]:
        item = self.records[index]
        base = self._load_record(item.base)
        if item.is_paired:
            low = self._load_path(str(item.low_path), mask=False)
            lesion = self._load_path(str(item.lesion_mask_path), mask=True)
            ring = self._load_path(str(item.ring_mask_path), mask=True)
        else:
            low = base.clone()
            lesion = torch.zeros_like(base)
            ring = torch.zeros_like(base)
        base, low, lesion, ring = self._augment(base, low, lesion, ring, index)
        return {
            "image": base, "low_image": low, "lesion_mask": lesion, "ring_mask": ring,
            "is_paired": torch.tensor(item.is_paired),
            "label": torch.tensor(float(item.base.label), dtype=torch.float32),
            "source": item.base.source, "sample_id": item.base.sample_id,
        }
