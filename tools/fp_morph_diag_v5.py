#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FP 形态归属诊断 v5 —— 三角对照：真实钙化 vs 合成 bank vs 外部 FP
关键问题：真实 CBIS 钙化 patch 的锐度/结构复杂度是否也是高值？
- 若真实钙化=高锐度，而合成=低锐度 → 确认合成生成质量缺陷（过度平滑），MorphoRef 必须含锐度对齐
- 若真实钙化=低锐度 → 合成是对的，FP 高另有原因
"""
import sys
import pandas as pd
import numpy as np
from PIL import Image

sys.path.insert(0, "/root/code/ascr")
from dmgr_medical.evaluation.fp_stratification import appearance_descriptors
from skimage.filters import frangi

BANK_CSV = "/root/autodl-tmp/experiments/ascr/ascr-real-reference-distribution-v3/manifest/manifest.csv"
REAL_MANIFEST = "/root/autodl-tmp/datasets/cbis-ddsm/processed/lesion-level/real-256-train-v1/manifest.csv"


def line_descriptors(crop):
    unit = crop.astype(np.float32) / 255.0
    resp = frangi(unit, sigmas=(1, 2, 3), black_ridges=False)
    return {
        "frangi_mean": float(np.mean(resp)),
        "frangi_p95": float(np.quantile(resp, 0.95)),
        "frangi_max": float(np.max(resp)),
    }


def extract_crop(img, mask=None, patch=80):
    if mask is not None:
        ys, xs = np.where(mask > 0)
        if len(ys) == 0:
            cy, cx = img.shape[0] // 2, img.shape[1] // 2
        else:
            cy, cx = int((ys.min() + ys.max()) / 2), int((xs.min() + xs.max()) / 2)
    else:
        cy, cx = img.shape[0] // 2, img.shape[1] // 2
    half = patch // 2
    top = min(max(cy - half, 0), img.shape[0] - patch)
    left = min(max(cx - half, 0), img.shape[1] - patch)
    return img[top:top + patch, left:left + patch]


def compute_features(img_path, mask_path=None):
    img = np.array(Image.open(img_path).convert('L'))
    mask = np.array(Image.open(mask_path).convert('L')) if mask_path else None
    crop = extract_crop(img, mask)
    return {**line_descriptors(crop), **appearance_descriptors(crop)}


def main():
    # ---- 合成 bank ----
    bank = pd.read_csv(BANK_CSV)
    bf = []
    for _, r in bank.iterrows():
        try:
            bf.append({**compute_features(r['image_path'], r['support_mask_path']),
                       'calc_type': r['calc_type'], 'group': 'synthetic'})
        except Exception as e:
            print(f"  bank skip: {e}")
    bf = pd.DataFrame(bf)
    print(f"合成 bank: {len(bf)}")

    # ---- 真实钙化（CBIS train 阳性）----
    rm = pd.read_csv(REAL_MANIFEST)
    print(f"\n真实 manifest 列: {list(rm.columns)[:15]}")
    print(f"真实样本数: {len(rm)}")
    # 找图像路径和 mask 路径列
    img_cols = [c for c in rm.columns if 'image' in c.lower() or 'path' in c.lower()]
    print(f"路径列: {img_cols}")
    rf = []
    count = 0
    for _, r in rm.iterrows():
        if count >= 100:
            break
        try:
            img_p = r.get('image_path') or r.get('crop_image_path') or r.get('image')
            mask_p = r.get('mask_path') or r.get('roi_mask_path')
            if not img_p or not str(img_p) or str(img_p) == 'nan':
                continue
            rf.append({**compute_features(str(img_p), str(mask_p) if mask_p and str(mask_p) != 'nan' else None),
                       'calc_type': r.get('calc_type', ''), 'group': 'real'})
            count += 1
        except Exception as e:
            pass
    rf = pd.DataFrame(rf) if rf else pd.DataFrame()
    print(f"真实钙化特征提取: {len(rf)}")

    # ---- 外部 FP 特征（已有）----
    import csv
    fp_ib = []
    with open("/root/autodl-tmp/experiments/ascr/ascr-real-reference-distribution-v3/casewise_analysis/fixed_threshold_active_external_fp.csv") as f:
        for row in csv.DictReader(f):
            if row['method'] == 'v3' and row['dataset'] == 'inbreast_normal' and row['fp_target'] == '1.0':
                fp_ib.append({k: float(v) for k, v in row.items() if k in
                              ['frangi_p95', 'laplacian_var', 'high_frequency_energy',
                               'bright_component_count', 'largest_bright_component_area',
                               'std_intensity', 'mean_intensity']})
    fp_ib = pd.DataFrame(fp_ib)
    print(f"外部 FP (INbreast): {len(fp_ib)}")

    # ---- 三角对比 ----
    feats = ['frangi_p95', 'laplacian_var', 'high_frequency_energy',
             'bright_component_count', 'largest_bright_component_area',
             'std_intensity', 'mean_intensity']

    print("\n===== 三角对照：真实钙化 vs 合成 bank vs 外部 FP（中位数）=====")
    print(f"{'feature':30s} {'REAL钙化':>10s} {'合成bank':>10s} {'外部FP':>10s}  {'REAL/bank':>9s}")
    for f in feats:
        r_med = rf[f].median() if len(rf) else np.nan
        b_med = bf[f].median()
        f_med = fp_ib[f].median()
        ratio = r_med / b_med if b_med else np.nan
        print(f"{f:30s} {r_med:10.4f} {b_med:10.4f} {f_med:10.4f}  {ratio:9.2f}")

    print("\n===== 关键特征直方图：REAL vs Bank =====")
    for f in ['laplacian_var', 'high_frequency_energy', 'bright_component_count']:
        print(f"\n--- {f} ---")
        bins = np.percentile(np.concatenate([rf[f], bf[f], fp_ib[f]]), [0, 25, 50, 75, 90, 100]) if len(rf) else [0, 1]
        bins = np.unique(bins)
        if len(bins) < 3:
            continue
        for name, s in [('REAL', rf[f] if len(rf) else pd.Series()), ('Bank', bf[f]), ('FP', fp_ib[f])]:
            if len(s) == 0:
                continue
            h, _ = np.histogram(s, bins=bins)
            print(f"  {name:5s}: " + " ".join(f"[{bins[i]:.4f}-{bins[i+1]:.4f}):{h[i]:5d}" for i in range(len(h))))

    # 保存
    allf = pd.concat([bf, rf], ignore_index=True) if len(rf) else bf
    out = "/root/code/docs/research_ideas/ascr_deep_think_2026-08-05/triangle_real_bank_fp.csv"
    allf.to_csv(out, index=False)
    print(f"\n三角特征已保存: {out}")


if __name__ == '__main__':
    main()
