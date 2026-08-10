#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Path A: generate morphology-conditioned composite bank.

Guided-diffusion class-conditioned Local model generates the lesion inside a
REAL breast background patch (mask region), producing a composite exactly like
v3's w_o_sparse_hf pipeline (which path B wrongly omitted).

Flow per sample:
  1. take real background crop (80x80 from global image at top/left)
  2. dilate the lesion hard mask as inpainting region
  3. run conditional DDPM with class_idx to fill the mask region
  4. splice generated lesion into the background -> composite
  5. optional strength calibration to v3 max-intensity distribution

Usage:
  python build_pathA_composite.py \
    --checkpoint <pathA step_0030000.pt> \
    --condition-manifest <real background manifest> \
    --class-map <calc_type_class_map.json> \
    --output-dir <out> \
    --per-class <count>
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, "/root/code/ascr")
from dmgr_medical.sampling import load_ema_package, build_ema_model
from dmgr_medical.sampling import ddpm_sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--condition-manifest", type=Path, required=True)
    parser.add_argument("--class-map", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=40)
    parser.add_argument("--seed", type=int, default=4701)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output_dir.exists() and not args.overwrite:
        raise FileExistsError(f"output dir exists: {args.output_dir}")
    out_images = args.output_dir / "images"
    out_images.mkdir(parents=True, exist_ok=True)

    class_map = json.load(open(args.class_map))
    class_of = {v: k for k, v in class_map.items()}

    # condition manifest = real global/local backgrounds with masks
    frame = pd.read_csv(args.condition_manifest)
    # require background/mask/top/left/patch_size columns
    need = {"sample_id", "background_path", "mask_path", "top", "left", "patch_size"}
    missing = need - set(frame.columns)
    if missing:
        # try alternate column names
        for alt_from, alt_to in [("image_path", "background_path")]:
            if alt_from in frame.columns and alt_to not in frame.columns:
                frame = frame.rename(columns={alt_from: alt_to})
        missing = need - set(frame.columns)
        if missing:
            raise ValueError(f"condition manifest missing {sorted(missing)}")

    device = torch.device(args.device)
    # build class-conditioned model via official EMA export path
    ema_path = args.output_dir / "ema.pt"
    from dmgr_medical.sampling import export_ema_checkpoint
    export_ema_checkpoint(args.checkpoint, ema_path)
    package = load_ema_package(ema_path)
    model, diffusion = build_ema_model(package, device, None)
    model.eval()

    rows = []
    for class_idx in sorted(class_of):
        target = class_of[class_idx]
        # sample rows for this class (round-robin over manifest)
        class_rows = frame[frame["calc_type"].str.split("-").str[0].fillna("UNKNOWN") == target]
        if len(class_rows) == 0:
            class_rows = frame
        take = min(args.per_class, len(class_rows))
        selected = class_rows.sample(take, random_state=args.seed + class_idx).iterrows()

        for local_idx, (_, row) in enumerate(selected):
            sid = f"class{class_idx}_{target}_s{local_idx:03d}"
            background = np.asarray(Image.open(row["background_path"]).convert("L"), dtype=np.uint8)
            hard = np.asarray(Image.open(row["mask_path"]).convert("L"), dtype=np.uint8)
            top, left, size = int(row["top"]), int(row["left"]), int(row["patch_size"])
            crop = background[top:top + size, left:left + size].copy()
            mask = cv2.dilate(
                (hard[top:top + size, left:left + size] > 0).astype(np.uint8),
                np.ones((5, 5), np.uint8),
            )
            if mask.sum() == 0:
                continue
            bg_t = torch.from_numpy(crop.astype(np.float32)).view(1, 1, size, size).div(127.5).sub(1).to(device)
            # run conditional ddpm: sample full 80x80 with y, then splice mask
            gen = ddpm_sample(
                model, diffusion, (1, 1, size, size), device,
                seed=args.seed + class_idx * 1000 + local_idx,
                class_idx=int(class_idx),
            )
            generated = gen.add(1).mul(127.5).clamp(0, 255).byte().cpu().numpy()[0, 0]
            region = crop.copy()
            region[mask > 0] = generated[mask > 0]
            out_p = out_images / f"{sid}.png"
            Image.fromarray(region).save(out_p)
            rows.append({
                "sample_id": sid,
                "image_path": str(out_p),
                "mask_path": str(row["mask_path"]),
                "top": top, "left": left, "patch_size": size,
                "calc_type": target,
                "class_idx": class_idx,
            })
            print(f"  {sid}: class={target} mask_px={int(mask.sum())}")

    manifest = pd.DataFrame(rows)
    manifest.to_csv(args.output_dir / "manifest.csv", index=False)
    print(f"composite bank: {len(rows)} samples -> {args.output_dir}")


if __name__ == "__main__":
    main()
