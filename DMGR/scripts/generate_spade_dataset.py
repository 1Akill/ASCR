#!/usr/bin/env python
"""Generate fixed lesion composites with a trained SPADE baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.spade_baseline import SpadeLesionGenerator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--condition-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    base_channels = int(checkpoint["args"].get("base_channels", 32))
    model = SpadeLesionGenerator(base_channels).to(device)
    model.load_state_dict(checkpoint["generator_state_dict"]); model.eval()
    frame = pd.read_csv(args.condition_manifest)
    image_dir = args.output_dir / "images"; image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.no_grad():
        for _, row in frame.iterrows():
            background = np.asarray(Image.open(row.background_path).convert("L"), dtype=np.uint8)
            hard_mask = np.asarray(Image.open(row.mask_path).convert("L"), dtype=np.uint8)
            top, left, size = int(row.top), int(row.left), int(row.patch_size)
            crop = background[top:top + size, left:left + size]
            mask = (hard_mask[top:top + size, left:left + size] > 0).astype(np.uint8)
            mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
            background_tensor = torch.from_numpy(crop.astype(np.float32)).view(1, 1, size, size).div(127.5).sub(1).to(device)
            mask_tensor = torch.from_numpy(mask.astype(np.float32)).view(1, 1, size, size).to(device)
            generated = model(background_tensor, mask_tensor)
            generated = generated.add(1).mul(127.5).clamp(0, 255).byte().cpu().numpy()[0, 0]
            output = background.copy()
            region = output[top:top + size, left:left + size]
            region[mask > 0] = generated[mask > 0]
            output_path = (image_dir / f"{row.sample_id}.png").resolve()
            Image.fromarray(output).save(output_path)
            updated = row.to_dict(); updated["mode"] = "spade"; updated["image_path"] = str(output_path)
            rows.append(updated)
    pd.DataFrame(rows).to_csv(args.output_dir / "manifest.csv", index=False)
    print(args.output_dir / "manifest.csv")


if __name__ == "__main__":
    main()
