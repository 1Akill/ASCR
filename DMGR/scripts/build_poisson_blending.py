#!/usr/bin/env python
"""Build a Poisson-blended baseline from an existing composition manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image


def _gray(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def build_poisson_dataset(input_manifest: Path, output_dir: Path) -> Path:
    frame = pd.read_csv(input_manifest)
    required = {"sample_id", "background_path", "local_path", "alpha_mask_path", "top", "left", "patch_size"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"manifest missing columns: {sorted(missing)}")
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, row in frame.iterrows():
        background = _gray(row.background_path)
        source = _gray(row.local_path)
        alpha = _gray(row.alpha_mask_path)
        top, left, size = int(row.top), int(row.left), int(row.patch_size)
        if source.shape != (size, size):
            source = cv2.resize(source, (size, size), interpolation=cv2.INTER_LINEAR)
        mask = alpha[top : top + size, left : left + size]
        mask = np.where(mask > 0, 255, 0).astype(np.uint8)
        if not np.any(mask):
            raise ValueError(f"empty alpha support: {row.sample_id}")
        center = (left + size // 2, top + size // 2)
        blended = cv2.seamlessClone(
            cv2.cvtColor(source, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(background, cv2.COLOR_GRAY2BGR),
            mask,
            center,
            cv2.NORMAL_CLONE,
        )
        output_path = (image_dir / f"{row.sample_id}.png").resolve()
        Image.fromarray(cv2.cvtColor(blended, cv2.COLOR_BGR2GRAY)).save(output_path)
        updated = row.to_dict()
        updated["mode"] = "poisson_blending"
        updated["image_path"] = str(output_path)
        rows.append(updated)
    output_manifest = output_dir / "manifest.csv"
    pd.DataFrame(rows).to_csv(output_manifest, index=False)
    return output_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(build_poisson_dataset(args.input_manifest, args.output_dir))


if __name__ == "__main__":
    main()
