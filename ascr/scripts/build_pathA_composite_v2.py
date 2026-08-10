#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Path A v2: generate morphology-conditioned composite bank.

v1 缺陷：背景池用 w_o_sparse_hf（仅 66 样本），按 calc_type 过滤后
每类样本太少（VASCULAR 只有 8 个），实际只产出 87 个。

v2 修复：背景从 CBIS 全局 train 正常 patch（3908 个）随机采样；
mask 形状/位置从 w_o_sparse_hf 取（保留 calc_type 标注 + 形态结构）。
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
from dmgr_medical.sampling import export_ema_checkpoint, load_ema_package, build_ema_model, ddpm_sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--class-manifest", type=Path, required=True)   # w_o_sparse_hf (calc_type + mask)
    parser.add_argument("--bg-manifest", type=Path, required=True)      # 全局 train 正常 patch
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

    # 形态标注 + mask 来源
    cm = pd.read_csv(args.class_manifest)
    # 背景池：全局 train 正常 patch（256x256）
    bg = pd.read_csv(args.bg_manifest)
    bg = bg[(bg["kind"] == "global") & (bg["split"] == "train")].reset_index(drop=True)
    if len(bg) < 100:
        raise ValueError(f"background pool too small: {len(bg)}")
    print("background pool:", len(bg))

    device = torch.device(args.device)
    ema_path = args.output_dir / "ema.pt"
    export_ema_checkpoint(args.checkpoint, ema_path)
    package = load_ema_package(ema_path)
    model, diffusion = build_ema_model(package, device, None)
    model.eval()

    rows = []
    rng = np.random.default_rng(args.seed)
    # OTHER 类 = 真实 manifest 中不属于主类的所有 calc_type
    primary_types = {v for k, v in class_map.items() if v != "OTHER"}
    cm_morph = cm["calc_type"].astype(str).str.split("-").str[0]
    for class_idx in sorted(class_of):
        target = class_of[class_idx]
        # 该类在 class-manifest 中的样本（提供 mask 位置与 calc_type）
        if target == "OTHER":
            mask_rows = cm[~cm_morph.isin(primary_types)]
        else:
            mask_rows = cm[cm_morph == target]
        if len(mask_rows) == 0:
            print(f"  [skip] class {target}: no mask rows")
            continue
        # 每类生成 per_class 个；mask 行可循环复用（背景每次不同）
        take = int(args.per_class)
        # 每类从背景池随机选 take 个不同背景
        chosen_bg = rng.choice(len(bg), size=take, replace=False)
        for local_idx in range(take):
            mask_row = mask_rows.iloc[local_idx % len(mask_rows)]
            bg_row = bg.iloc[int(chosen_bg[local_idx])]
            sid = f"class{class_idx}_{target}_s{local_idx:03d}"

            hard = np.asarray(Image.open(mask_row["mask_path"]).convert("L"), dtype=np.uint8)
            mtop, mleft, msize = int(mask_row["top"]), int(mask_row["left"]), int(mask_row["patch_size"])
            # 背景 patch：全局 256x256，取其 80x80 子块（保证不含病变）
            bg_img = np.asarray(Image.open(bg_row["image_path"]).convert("L"), dtype=np.uint8)
            btop = int(rng.integers(0, 256 - 80))
            bleft = int(rng.integers(0, 256 - 80))
            crop = bg_img[btop:btop + 80, bleft:bleft + 80].copy()

            mask = cv2.dilate(
                (hard[mtop:mtop + msize, mleft:mleft + msize] > 0).astype(np.uint8),
                np.ones((5, 5), np.uint8),
            )
            if mask.sum() == 0:
                print(f"  [skip] {sid}: empty mask")
                continue
            # 若 mask 超出 80x80 则缩放裁剪
            if mask.shape != (80, 80):
                mask = cv2.resize(mask, (80, 80), interpolation=cv2.INTER_NEAREST)

            bg_t = torch.from_numpy(crop.astype(np.float32)).view(1, 1, 80, 80).div(127.5).sub(1).to(device)
            gen = ddpm_sample(
                model, diffusion, (1, 1, 80, 80), device,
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
                "mask_path": str(mask_row["mask_path"]),
                "top": mtop, "left": mleft, "patch_size": 80,
                "calc_type": target,
                "class_idx": class_idx,
            })
            print(f"  {sid}: class={target} mask_px={int(mask.sum())}", flush=True)

    manifest = pd.DataFrame(rows)
    manifest.to_csv(args.output_dir / "manifest.csv", index=False)
    print(f"composite bank: {len(rows)} samples -> {args.output_dir}")


if __name__ == "__main__":
    main()
