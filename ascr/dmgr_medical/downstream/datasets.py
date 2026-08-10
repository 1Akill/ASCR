"""Datasets and deterministic augmentation for downstream patch classifiers."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torch.nn import functional as F

from .records import Record


class PatchClassificationDataset(Dataset):
    def __init__(
        self, records: list[Record], *, image_size: int, train: bool, seed: int,
        random_horizontal_flip: bool = True, random_translate_px: int = 4,
        real_positive_translate_px: int = 0,
        random_intensity_shift: float = 0.04, random_contrast: float = 0.08,
        random_noise_std: float = 0.015, random_gamma_min: float = 1.0,
        random_gamma_max: float = 1.0, photometric_probability: float = 1.0,
        negative_photometric_scale: float = 1.0,
        fresh_augmentation_per_draw: bool = False,
        fresh_negative_augmentation_per_draw: bool = False,
        return_clean_image: bool = False,
        random_blur_sigma_min: float = 0.0,
        random_blur_sigma_max: float = 0.0,
        random_blur_probability: float = 0.0,
        spectral_hf_target_rms: float | None = None,
        spectral_hf_sigma: float = 1.0,
    ) -> None:
        if not records:
            raise ValueError("records must not be empty")
        self.records, self.image_size = records, int(image_size)
        self.train, self.seed = bool(train), int(seed)
        self.random_horizontal_flip = bool(random_horizontal_flip)
        self.random_translate_px = int(random_translate_px)
        self.real_positive_translate_px = int(real_positive_translate_px)
        self.random_intensity_shift = float(random_intensity_shift)
        self.random_contrast = float(random_contrast)
        self.random_noise_std = float(random_noise_std)
        self.random_gamma_min, self.random_gamma_max = float(random_gamma_min), float(random_gamma_max)
        self.photometric_probability = float(photometric_probability)
        self.negative_photometric_scale = float(negative_photometric_scale)
        self.fresh_augmentation_per_draw = bool(fresh_augmentation_per_draw)
        self.fresh_negative_augmentation_per_draw = bool(
            fresh_negative_augmentation_per_draw
        )
        self.return_clean_image = bool(return_clean_image)
        self.random_blur_sigma_min = float(random_blur_sigma_min)
        self.random_blur_sigma_max = float(random_blur_sigma_max)
        self.random_blur_probability = float(random_blur_probability)
        self.spectral_hf_target_rms = (
            None
            if spectral_hf_target_rms is None
            else float(spectral_hf_target_rms)
        )
        self.spectral_hf_sigma = float(spectral_hf_sigma)
        if self.random_gamma_min <= 0 or self.random_gamma_max < self.random_gamma_min:
            raise ValueError("gamma bounds must be positive and ordered")
        if not 0.0 <= self.photometric_probability <= 1.0:
            raise ValueError("photometric_probability must be between 0 and 1")
        if not 0.0 <= self.negative_photometric_scale <= 1.0:
            raise ValueError("negative_photometric_scale must be between 0 and 1")
        if not 0.0 <= self.random_blur_probability <= 1.0:
            raise ValueError("random_blur_probability must be between 0 and 1")
        if (
            self.random_blur_sigma_min < 0.0
            or self.random_blur_sigma_max < self.random_blur_sigma_min
        ):
            raise ValueError("random blur sigma bounds must be non-negative and ordered")
        if self.spectral_hf_target_rms is not None and self.spectral_hf_target_rms <= 0:
            raise ValueError("spectral HF target RMS must be positive")
        if self.spectral_hf_sigma <= 0:
            raise ValueError("spectral HF sigma must be positive")

    @staticmethod
    def _gaussian_blur(tensor: torch.Tensor, sigma: float) -> torch.Tensor:
        if sigma <= 0.0:
            return tensor
        coordinates = torch.arange(-2, 3, dtype=tensor.dtype, device=tensor.device)
        kernel_1d = torch.exp(-(coordinates.square()) / (2.0 * sigma * sigma))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel = torch.outer(kernel_1d, kernel_1d).view(1, 1, 5, 5)
        padded = F.pad(tensor.unsqueeze(0), (2, 2, 2, 2), mode="reflect")
        return F.conv2d(padded, kernel).squeeze(0)

    def __len__(self) -> int:
        return len(self.records)

    def _load_crop(
        self, record: Record, *, image_path: str | None = None
    ) -> torch.Tensor:
        with Image.open(Path(image_path or record.image_path)) as image:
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
        tensor = torch.from_numpy(array).unsqueeze(0).div_(127.5).sub_(1.0)
        if self.spectral_hf_target_rms is not None:
            lowpass = self._gaussian_blur(tensor, self.spectral_hf_sigma)
            residual = tensor - lowpass
            current_rms = float(
                torch.sqrt(torch.mean(torch.square(residual * 0.5))).item()
            )
            if current_rms > self.spectral_hf_target_rms:
                tensor = lowpass + residual * (
                    self.spectral_hf_target_rms / current_rms
                )
        return tensor.clamp_(-1.0, 1.0)

    def _select_image_path(
        self,
        record: Record,
        record_index: int,
        draw_index: int | None,
    ) -> tuple[str, int]:
        if (
            not self.train
            or record.alternate_image_path is None
            or record.alternate_probability <= 0.0
        ):
            return record.image_path, 0
        draw = 0 if draw_index is None else int(draw_index)
        generator = torch.Generator().manual_seed(
            self.seed + int(record_index) * 7919 + draw * 104729
        )
        use_alternate = (
            torch.rand((), generator=generator).item()
            < record.alternate_probability
        )
        return (
            record.alternate_image_path if use_alternate else record.image_path,
            int(use_alternate),
        )

    def _augment(
        self,
        tensor: torch.Tensor,
        index: int,
        label: int,
        draw_index: int | None = None,
    ) -> torch.Tensor:
        if not self.train:
            return tensor
        use_draw_index = self.fresh_augmentation_per_draw or (
            self.fresh_negative_augmentation_per_draw and label == 0
        )
        draw_term = (
            int(draw_index) * 9176
            if use_draw_index and draw_index is not None
            else 0
        )
        generator = torch.Generator().manual_seed(
            self.seed + int(index) * 1009 + draw_term
        )
        if self.random_horizontal_flip and torch.rand((), generator=generator).item() < 0.5:
            tensor = tensor.flip(-1)
        translate_px = self.random_translate_px
        if (
            self.real_positive_translate_px > 0
            and label == 1
            and not self.records[index].source.startswith("synthetic_")
        ):
            translate_px = self.real_positive_translate_px
        if translate_px > 0:
            pad = translate_px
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
        apply_blur = self.random_blur_probability > 0.0
        if 0.0 < self.random_blur_probability < 1.0:
            apply_blur = (
                torch.rand((), generator=generator).item()
                < self.random_blur_probability
            )
        if apply_blur and self.random_blur_sigma_max > 0.0:
            unit = torch.rand((), generator=generator).item()
            sigma = self.random_blur_sigma_min + unit * (
                self.random_blur_sigma_max - self.random_blur_sigma_min
            )
            tensor = self._gaussian_blur(tensor, sigma)
        return tensor.clamp_(-1.0, 1.0)

    def __getitem__(self, index: int | tuple[int, int]) -> dict[str, object]:
        if isinstance(index, tuple):
            record_index, draw_index = int(index[0]), int(index[1])
        else:
            record_index, draw_index = int(index), None
        record = self.records[record_index]
        image_path, alternate_view = self._select_image_path(
            record, record_index, draw_index
        )
        clean_image = self._load_crop(record, image_path=image_path)
        item = {
            "image": self._augment(
                clean_image.clone(), record_index, record.label, draw_index
            ),
            "label": torch.tensor(float(record.label), dtype=torch.float32),
            "source": record.source,
            "sample_id": record.sample_id,
            "record_index": record_index,
            "draw_index": -1 if draw_index is None else draw_index,
            "alternate_view": alternate_view,
        }
        if self.return_clean_image:
            item["clean_image"] = clean_image
        return item
