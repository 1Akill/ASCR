#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Probe Local DDPM morphology diversity on the 256-sample candidate bank."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import pandas as pd

sys.path.insert(0, "/root/code/ascr")
from dmgr_medical.diagnostics import extract_bright_components

SAMPLES = Path("/root/autodl-tmp/dmgr-data/samples/local-80-filtered-ddpm1000-reject-morph-n256-seed-4701-step-0030000/samples")

# 真实钙化形态参考（CBIS local train patch manifest）
MANIFEST = "/root/autodl-tmp/datasets/cbis-ddsm/processed/patches-local-80-filtered-v1/patch_manifest_clinical.csv"

rows = []
for p in sorted(SAMPLES.glob("*.png")):
    img = np.asarray(Image.open(p).convert("L"))
    comps = extract_bright_components(img)
    areas = [c["area"] for c in comps]
    bw = [c["bbox"][2] for c in comps]
    bh = [c["bbox"][3] for c in comps]
    rows.append({
        "sample": p.stem,
        "component_count": len(comps),
        "max_area": max(areas) if areas else 0,
        "total_area": sum(areas),
        "max_bbox_w": max(bw) if bw else 0,
        "max_bbox_h": max(bh) if bh else 0,
        # 线状度代理：最大成分的 bbox 长宽比
        "max_bbox_aspect": (max(bw) / max(bh)) if bw and bh and max(bh) > 0 else 0,
    })
gen = pd.DataFrame(rows)

# 真实钙化
real = pd.read_csv(MANIFEST)
real_rows = []
for _, r in real.iterrows():
    p = Path(str(r["image_path"]))
    if not p.exists():
        continue
    img = np.asarray(Image.open(p).convert("L"))
    comps = extract_bright_components(img)
    areas = [c["area"] for c in comps]
    bw = [c["bbox"][2] for c in comps]
    bh = [c["bbox"][3] for c in comps]
    real_rows.append({
        "calc_type": r["calc_type"],
        "component_count": len(comps),
        "max_area": max(areas) if areas else 0,
        "max_bbox_w": max(bw) if bw else 0,
        "max_bbox_h": max(bh) if bh else 0,
        "max_bbox_aspect": (max(bw) / max(bh)) if bw and bh and max(bh) > 0 else 0,
    })
real_df = pd.DataFrame(real_rows)
real_df["primary"] = real_df["calc_type"].map(lambda s: str(s).split("-")[0])

print("===== 生成器形态多样性探测（256 候选 vs 真实）=====")
print(f"\n生成 256 候选形态分布:")
for f in ["component_count", "max_area", "total_area", "max_bbox_aspect"]:
    print(f"  {f:18s} min={gen[f].min():6.1f} q25={gen[f].quantile(0.25):6.1f} med={gen[f].median():6.1f} q75={gen[f].quantile(0.75):6.1f} max={gen[f].max():6.1f}")

print(f"\n真实钙化形态分布 (n={len(real_df)}):")
for f in ["component_count", "max_area", "max_bbox_aspect"]:
    print(f"  {f:18s} med={real_df[f].median():6.1f} q75={real_df[f].quantile(0.75):6.1f} max={real_df[f].max():6.1f}")

print("\n===== 生成器能否产生 VASCULAR/FINE_LINEAR 拓扑？=====")
for morph in ["VASCULAR", "FINE_LINEAR_BRANCHING", "PLEOMORPHIC", "AMORPHOUS", "PUNCTATE"]:
    sub = real_df[real_df["primary"] == morph]
    if len(sub) == 0:
        continue
    print(f"  {morph:22s} real n={len(sub):3d} area med={sub['max_area'].median():6.1f} max={sub['max_area'].max():6.1f} comp med={sub['component_count'].median():4.1f} aspect med={sub['max_bbox_aspect'].median():4.2f}")

print("\n===== 生成候选的形态覆盖（相对真实各形态的特征范围）=====")
# 生成候选按特征分箱
for f, thr in [("max_area", 20), ("component_count", 3), ("max_bbox_aspect", 1.5)]:
    n = (gen[f] >= thr).sum()
    print(f"  生成候选 {f}>={thr}: {n}/256 ({n/256*100:.0f}%)")

gen.to_csv("/root/code/docs/research_ideas/ascr_deep_think_2026-08-05/local_ddpm_morphology_probe.csv", index=False)
real_df.to_csv("/root/code/docs/research_ideas/ascr_deep_think_2026-08-05/real_local_morphology_probe.csv", index=False)
print("\nsaved.")
