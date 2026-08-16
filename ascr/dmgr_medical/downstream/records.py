"""Manifest readers for frozen downstream detector training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch


@dataclass(frozen=True)
class Record:
    image_path: str
    label: int
    source: str
    crop_top: int
    crop_left: int
    crop_size: int
    sample_id: str


def _resolve(path: str | Path, base: Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else base / value


def local_records(manifest: Path, split: str, *, source: str) -> list[Record]:
    frame = pd.read_csv(manifest)
    selected = frame[(frame["kind"] == "local") & (frame["split"] == split)]
    if selected.empty:
        raise ValueError(f"No local records for split={split!r}: {manifest}")
    return [
        Record(
            image_path=str(_resolve(row["image_path"], manifest.parent)),
            label=1,
            source=source,
            crop_top=0,
            crop_left=0,
            crop_size=int(row.get("height", 80)),
            sample_id=str(row["patch_id"]),
        )
        for _, row in selected.iterrows()
    ]


def global_negative_records(
    manifest: Path,
    split: str,
    *,
    image_size: int,
    seed: int,
    source: str,
) -> list[Record]:
    frame = pd.read_csv(manifest)
    selected = frame[(frame["kind"] == "global") & (frame["split"] == split)]
    if selected.empty:
        raise ValueError(f"No global records for split={split!r}: {manifest}")
    generator = torch.Generator().manual_seed(int(seed))
    records: list[Record] = []
    for _, row in selected.iterrows():
        height = int(row.get("height", 256))
        width = int(row.get("width", 256))
        if height < image_size or width < image_size:
            raise ValueError(f"Global patch smaller than crop: {row['image_path']}")
        if split == "val":
            top = (height - image_size) // 2
            left = (width - image_size) // 2
        else:
            top = int(torch.randint(height - image_size + 1, (), generator=generator))
            left = int(torch.randint(width - image_size + 1, (), generator=generator))
        records.append(
            Record(
                image_path=str(_resolve(row["image_path"], manifest.parent)),
                label=0,
                source=source,
                crop_top=top,
                crop_left=left,
                crop_size=image_size,
                sample_id=str(row["patch_id"]),
            )
        )
    return records


def synthetic_positive_records(
    manifest: Path, *, source: str, limit: int | None
) -> list[Record]:
    frame = pd.read_csv(manifest)
    if limit is not None:
        frame = frame.head(limit)
    required = {"image_path", "top", "left", "patch_size", "sample_id"}
    if missing := required - set(frame.columns):
        raise ValueError(f"Synthetic manifest missing columns: {sorted(missing)}")
    return [
        Record(
            image_path=str(_resolve(row["image_path"], manifest.parent)),
            label=1,
            source=source,
            crop_top=int(row["top"]),
            crop_left=int(row["left"]),
            crop_size=int(row["patch_size"]),
            sample_id=str(row["sample_id"]),
        )
        for _, row in frame.iterrows()
    ]
