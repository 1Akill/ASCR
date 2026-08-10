#!/usr/bin/env python
"""Package locked GCDM or LeFusion samples into a DMGR synthetic manifest."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import SimpleITK as sitk
from PIL import Image


def _read_gray(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _lefusion_image(source: Path) -> np.ndarray:
    volume = np.asarray(sitk.GetArrayFromImage(sitk.ReadImage(str(source))))
    volume = np.squeeze(volume)
    if volume.ndim != 3:
        raise ValueError(f"expected a 3D LeFusion result; got {volume.shape} from {source}")
    # Corrected CBIS NIfTI files are stored as SimpleITK (z, y, x) =
    # (height, width, depth), which TorchIO exposes to LeFusion as
    # (channel, depth, height, width). Restore depth-first order here.
    if volume.shape == (64, 64, 32):
        volume = np.transpose(volume, (2, 0, 1))
    elif volume.shape != (32, 64, 64):
        raise ValueError(f"unexpected LeFusion volume layout {volume.shape} from {source}")
    image = volume[volume.shape[0] // 2].astype(np.float32)
    # Official LeFusion writes the model-domain [-1, 1] tensor.
    return np.clip(np.rint((image + 1.0) * 127.5), 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("gcdm", "lefusion"), required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--raw-output", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=66)
    args = parser.parse_args()

    mapping = pd.read_csv(args.mapping)
    if len(mapping) != args.count or mapping["sample_id"].astype(str).duplicated().any():
        raise ValueError(f"locked mapping must contain exactly {args.count} unique samples")
    image_dir = args.output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for row in mapping.to_dict("records"):
        sample_id = str(row["sample_id"])
        if args.method == "gcdm":
            generated = _read_gray(args.raw_output / str(row["gcdm_input_name"]))
            background = _read_gray(row["background_path"])
            if generated.shape != background.shape:
                generated = cv2.resize(
                    generated, (background.shape[1], background.shape[0]), interpolation=cv2.INTER_AREA
                )
            final = generated
        else:
            type_index = int(row["lefusion_type"])
            source = (
                args.raw_output
                / f"Image_{type_index + 1}"
                / str(row["lefusion_input_name"])
            )
            generated_crop = _lefusion_image(source)
            background = _read_gray(row["background_path"])
            intended = _read_gray(row["mask_path"]) > 0
            top, left, size = int(row["top"]), int(row["left"]), int(row["patch_size"])
            resized = cv2.resize(generated_crop, (size, size), interpolation=cv2.INTER_CUBIC)
            mask_crop = intended[top : top + size, left : left + size]
            final = background.copy()
            target = final[top : top + size, left : left + size]
            target[mask_crop] = resized[mask_crop]

        destination = image_dir / f"{sample_id}.png"
        Image.fromarray(final).save(destination)
        packaged = dict(row)
        packaged.update(
            {
                "mode": args.method,
                "image_path": str(destination.resolve()),
                "image_sha256": _sha256(destination),
                "sota_raw_output": str(args.raw_output.resolve()),
            }
        )
        rows.append(packaged)

    manifest = args.output_dir / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    print(f"packaged {len(rows)} {args.method} samples: {manifest}")


if __name__ == "__main__":
    main()
