#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FP 形态归属诊断 v1
取 v3 (及对照 LeFusion / multistrength) 在 INbreast / VinDr 正常集上的假阳性候选框，
用已提取的形态学特征做形态归属分类，输出 FP 集中的形态类别。

特征字段说明（来自 fixed_threshold_active_external_fp.csv）：
- frangi_mean / frangi_p95 / frangi_max   : Frangi 线状度（vesselness），越大越像血管/线状结构
- laplacian_var                            : Laplacian 方差（边缘锐度）
- high_frequency_energy                    : 高频能量
- bright_component_count                   : 亮斑数量
- largest_bright_component_area            : 最大亮斑面积
- mean_intensity / std_intensity / max_intensity / p95_intensity / p99_intensity
"""
import pandas as pd
import numpy as np
import sys
import os

CSV = "/root/autodl-tmp/experiments/ascr/ascr-real-reference-distribution-v3/casewise_analysis/fixed_threshold_active_external_fp.csv"

# ---------- 形态归属规则（基于已提取特征，启发式） ----------
def assign_morphology(row):
    """把 FP 候选框按形态特征归类为：线状/血管样、点状簇、团状、模糊/弥散、其他"""
    frangi = row.get('frangi_p95', 0) or 0
    comp_cnt = row.get('bright_component_count', 0) or 0
    largest_area = row.get('largest_bright_component_area', 0) or 0
    hf = row.get('high_frequency_energy', 0) or 0
    lp = row.get('laplacian_var', 0) or 0
    std_i = row.get('std_intensity', 0) or 0

    # 线状/血管样：高 Frangi（血管/线状结构增强响应）
    if frangi >= 0.28:
        return 'linear_vascular'
    # 点状簇：亮斑数量多、面积小
    if comp_cnt >= 6 and largest_area <= 40:
        return 'punctate_cluster'
    # 团状：单一大亮斑
    if largest_area >= 60:
        return 'bulky'
    # 高频/锐利边缘：高频能量高 + Laplacian 高（可能为腺体边缘/纤维线）
    if hf >= 0.014 and lp >= 0.005:
        return 'sharp_highfreq'
    # 弥散/模糊：低对比、低结构
    if std_i <= 0.035:
        return 'diffuse'
    return 'other'


def main():
    print("加载 FP 候选框数据 ...")
    df = pd.read_csv(CSV)
    print(f"总行数: {len(df)}, 列: {list(df.columns)[:20]}...")

    # 只看正常集、候选框（hit=0 表示假阳性；实际上此文件都是外部正常集的候选）
    print(f"\n数据集构成: {df['dataset'].value_counts().to_dict()}")
    print(f"方法构成: {df['method'].value_counts().to_dict()}")
    print(f"fp_target 构成: {df['fp_target'].value_counts().to_dict()}")

    # 形态归属
    df['morphology'] = df.apply(assign_morphology, axis=1)

    # 固定阈值（用 fp_target=1.0 作为代表性工作点；也可看全部）
    for method in ['v3', 'lefusion', 'multistrength']:
        for ds in ['inbreast_normal', 'vindr_normal']:
            sub = df[(df['method'] == method) & (df['dataset'] == ds) & (df['fp_target'] == 1.0)]
            if len(sub) == 0:
                continue
            print(f"\n===== {method} / {ds} @1.0 FP (n={len(sub)}) =====")
            morph = sub['morphology'].value_counts()
            for k, v in morph.items():
                print(f"  {k:18s}: {v:6d} ({v/len(sub)*100:5.1f}%)")
            # 特征均值
            feats = ['frangi_p95', 'laplacian_var', 'high_frequency_energy',
                     'bright_component_count', 'largest_bright_component_area', 'std_intensity']
            print("  特征中位数:", {f: round(sub[f].median(), 4) for f in feats})

    # 对比：v3 vs lefusion 形态分布差异（卡方/比例）
    print("\n===== v3 vs LeFusion 形态分布对比（INbreast @1.0）=====")
    v3 = df[(df['method'] == 'v3') & (df['dataset'] == 'inbreast_normal') & (df['fp_target'] == 1.0)]
    lf = df[(df['method'] == 'lefusion') & (df['dataset'] == 'inbreast_normal') & (df['fp_target'] == 1.0)]
    if len(v3) and len(lf):
        v3m = v3['morphology'].value_counts(normalize=True) * 100
        lfm = lf['morphology'].value_counts(normalize=True) * 100
        for k in sorted(set(v3m.index) | set(lfm.index)):
            print(f"  {k:18s}: v3={v3m.get(k, 0):5.1f}%  lefusion={lfm.get(k, 0):5.1f}%")

    # 分数分布：高置信 FP 的形态
    print("\n===== 高分 FP（first_score>0.99）形态分布（v3 / INbreast @1.0）=====")
    hi = v3[v3['first_score'] > 0.99]
    if len(hi):
        hm = hi['morphology'].value_counts(normalize=True) * 100
        for k, v in hm.items():
            print(f"  {k:18s}: {v:5.1f}%  (n={int(hi['morphology'].value_counts().get(k, 0))})")

    out = "/root/code/docs/research_ideas/ascr_deep_think_2026-08-05/fp_morphology_diagnosis.csv"
    df.to_csv(out, index=False)
    print(f"\n完整标注已保存: {out}")


if __name__ == '__main__':
    main()
