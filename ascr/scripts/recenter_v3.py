#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A1 final v4: crop 80x80 centered at the MASK centroid (lesion location)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, "/root/code/ascr")
from dmgr_medical.diagnostics import extract_bright_components

SIZE = 80


def mask_centroid(mask_img: np.ndarray):
    ys, xs = np.where(mask_img > 0)
    if len(ys) == 0:
        return None
    return xs.mean(), ys.mean()


def crop_centered(full: np.ndarray, cx: float, cy: float) -> np.ndarray:
    h, w = full.shape
    left = int(round(cx - (SIZE - 1) / 2.0))
    top = int(round(cy - (SIZE - 1) / 2.0))
    if left < 0 or top < 0 or left + SIZE > w or top + SIZE > h:
        pad = SIZE
        padded = np.pad(full, ((pad, pad), (pad, pad)), mode="reflect")
        return padded[pad + top:pad + top + SIZE, pad + left:pad + left + SIZE]
    return full[top:top + SIZE, left:left + SIZE]


def offset_of(img: np.ndarray) -> float:
    comps = extract_bright_components(img)
    if not comps:
        return float("nan")
    total = 0.0
    cy, cx = 0.0, 0.0
    for c in comps:
        l, t, bw, bh = c["bbox"]
        a = c["area"]
        cy += (t + (bh - 1) / 2.0) * a
        cx += (l + (bw - 1) / 2.0) * a
        total += a
    if total <= 0:
        return float("nan")
    cy /= total
    cx /= total
    h, w = img.shape
    return float(np.hypot((cx - (w - 1) / 2) / (w / 2), (cy - (h - 1) / 2) / (h / 2)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output_dir.exists() and not args.overwrite:
        raise FileExistsError(f"output dir exists: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(args.manifest)
    rows = []
    offsets = []
    for _, row in frame.iterrows():
        full = np.asarray(Image.open(row["image_path"]).convert("L"))
        mask_img = np.asarray(Image.open(row["mask_path"]).convert("L"))
        # mask may be smaller than full; if same size use directly
        if mask_img.shape != full.shape:
            # mask is 80x80 patch -> place at top/left
            m = np.zeros_like(full)
            top, left = int(row["top"]), int(row["left"])
            m[top:top + mask_img.shape[0], left:left + mask_img.shape[1]] = mask_img
            mask_img = m
        c = mask_centroid(mask_img)
        if c is None:
            print("  [skip] empty mask:", row["sample_id"])
            continue
        cx, cy = c
        out = crop_centered(full, cx, cy)
        dst = args.output_dir / f"{row['sample_id']}.png"
        Image.fromarray(out).save(dst)
        new_row = row.to_dict()
        new_row["image_path"] = str(dst)
        new_row["top"] = 0
        new_row["left"] = 0
        new_row["patch_size"] = SIZE
        rows.append(new_row)
        offsets.append(offset_of(out))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.output_manifest, index=False)
    off = np.array([o for o in offsets if not np.isnan(o)])
    print("recentered %d samples (crop around mask centroid)" % len(out_df))
    print("resulting offset: med=%.3f  q75=%.3f  (should be ~0)" % (
        np.median(off), np.percentile(off, 75)))
    print("manifest:", args.output_manifest)


if __name__ == "__main__":
    main()
