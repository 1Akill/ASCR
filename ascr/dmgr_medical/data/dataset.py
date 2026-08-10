"""PyTorch datasets backed by the generated patch manifest."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


class PatchManifestDataset(Dataset):
    """Load one kind/split of raw grayscale CBIS-DDSM patches.

    Images are required to match ``image_size`` exactly and are normalized from
    uint8 ``[0, 255]`` to float32 ``[-1, 1]``. Resizing is intentionally not
    performed here because it would alter microcalcification scale.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        kind: str,
        split: str,
        image_size: int,
        random_horizontal_flip: bool = False,
        random_intensity_shift: float = 0.0,
        random_contrast: float = 0.0,
        random_noise_std: float = 0.0,
        random_translate_px: int = 0,
        class_conditioning: bool = False,
        class_map_json: str | Path | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        frame = pd.read_csv(self.manifest_path)
        self.frame = frame[(frame["kind"] == kind) & (frame["split"] == split)].reset_index(drop=True)
        if self.frame.empty:
            raise ValueError(f"No patches found for kind={kind!r}, split={split!r}")
        self.kind = kind
        self.split = split
        self.image_size = int(image_size)
        self.random_horizontal_flip = random_horizontal_flip
        self.random_intensity_shift = float(random_intensity_shift)
        self.random_contrast = float(random_contrast)
        self.random_noise_std = float(random_noise_std)
        self.random_translate_px = int(random_translate_px)
        self.class_conditioning = bool(class_conditioning)
        self.class_map: dict = {}
        if self.class_conditioning:
            if class_map_json is None:
                raise ValueError("class_conditioning requires class_map_json")
            with open(Path(class_map_json), encoding="utf-8") as fh:
                self.class_map = json.load(fh)
            self.frame = self.frame.copy()
            def _primary(ct):
                value = str(ct).split("-")[0] if ct and str(ct).strip() else "UNKNOWN"
                return value if value in self.class_map else "OTHER"
            self.frame["_class_idx"] = self.frame["calc_type"].map(_primary).map(self.class_map)
        if self.random_intensity_shift < 0:
            raise ValueError("random_intensity_shift must be non-negative")
        if self.random_contrast < 0:
            raise ValueError("random_contrast must be non-negative")
        if self.random_noise_std < 0:
            raise ValueError("random_noise_std must be non-negative")
        if self.random_translate_px < 0:
            raise ValueError("random_translate_px must be non-negative")

    def __len__(self) -> int:
        return len(self.frame)

    def sample_weights(self, column: str = "patient_id", power: float = 1.0) -> torch.Tensor:
        """Return inverse-frequency sampling weights for a manifest column."""
        if column not in self.frame.columns:
            raise ValueError(f"Manifest has no column {column!r}")
        if power < 0:
            raise ValueError("power must be non-negative")
        values = self.frame[column].astype(str)
        counts = values.map(values.value_counts()).astype(np.float64)
        weights = np.power(counts.to_numpy(), -float(power))
        weights /= float(weights.mean())
        return torch.as_tensor(weights, dtype=torch.double)

    def _augment_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.random_translate_px > 0:
            pad = self.random_translate_px
            height, width = tensor.shape[-2:]
            dy = int(torch.randint(-pad, pad + 1, ()).item())
            dx = int(torch.randint(-pad, pad + 1, ()).item())
            padded = F.pad(tensor, (pad, pad, pad, pad), mode="reflect")
            top = pad + dy
            left = pad + dx
            tensor = padded[:, top : top + height, left : left + width]
        if self.random_contrast > 0:
            factor = 1.0 + float((torch.rand(()) * 2.0 - 1.0) * self.random_contrast)
            tensor = tensor * factor
        if self.random_intensity_shift > 0:
            shift = float((torch.rand(()) * 2.0 - 1.0) * self.random_intensity_shift)
            tensor = tensor + shift
        if self.random_noise_std > 0:
            tensor = tensor + torch.randn_like(tensor) * self.random_noise_std
        return tensor.clamp_(-1.0, 1.0)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.frame.iloc[index]
        path = Path(row["image_path"])
        with Image.open(path) as image:
            image = image.convert("L")
            if image.size != (self.image_size, self.image_size):
                raise ValueError(
                    f"Patch {path} has size {image.size}; expected "
                    f"{(self.image_size, self.image_size)}"
                )
            array = np.asarray(image, dtype=np.float32).copy()
        tensor = torch.from_numpy(array).unsqueeze(0).div_(127.5).sub_(1.0)
        if self.random_horizontal_flip and bool(torch.rand(()) < 0.5):
            tensor = tensor.flip(-1)
        if (
            self.random_translate_px > 0
            or self.random_contrast > 0
            or self.random_intensity_shift > 0
            or self.random_noise_std > 0
        ):
            tensor = self._augment_tensor(tensor)
        result = {
            "image": tensor,
            "patch_id": str(row["patch_id"]),
            "image_path": str(path),
        }
        if self.class_conditioning:
            result["y"] = int(self.frame.at[index, "_class_idx"])
        return result
