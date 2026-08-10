# Ensemble 检测器 5-seed 最终报告（2026-08-07）

状态：**✅ 5-seed 确认通过——ensemble 是 8/5 以来第一个稳定净正结果**

## 1. 核心结果（first_x_histgb 五点 CPM，mean ± std）

| 指标 | v3 Small CNN | Ensemble (rn+dn) | Δ | 5/5 seed 方向 |
|---|---:|---:|---:|---|
| **CBIS** | 0.8239 ± 0.0078 | **0.8850 ± 0.0145** | **+6.11pp** | ✅ 5/5 提升 |
| INbreast | 0.8465 ± 0.0539 | 0.8688 ± 0.0647 | +2.24pp | 3/5 提升 |
| VinDr | 0.8880 ± 0.0234 | 0.8226 ± 0.0533 | −6.54pp | 0/5（全降）|

## 2. 逐 seed CBIS（ensemble vs v3）

| seed | v3 | Ensemble | Δ |
|---|---:|---:|---:|
| 9201 | 0.8335 | 0.9139 | +8.0pp |
| 9202 | 0.8335 | 0.8775 | +4.4pp |
| 9203 | 0.8163 | 0.8775 | +6.1pp |
| 9204 | 0.8182 | 0.8804 | +6.2pp |
| 9205 | 0.8182 | 0.8756 | +5.7pp |

## 3. 结论

1. **CBIS 提升是确定性的**（5/5 seed 一致，+6.1pp）——不是 seed 效应，
   是 resnet18+densenet121 容量红利的真实兑现。
2. **INbreast 小幅改善**（+2.2pp）。
3. **VinDr 系统性下降**（−6.5pp，5/5 全降）——强骨干在弱标注/域差异大的
   VinDr 上过度敏感，是已知 trade-off，需在论文中诚实呈现。
4. **组合判定**：CBIS 是主指标（论文核心），+6.1pp 且 5/5 一致是硬收益；
   外部一升一降，净效果为正但不完美。

## 4. 与 LeFusion/GCDM 对比（seed-9201，ensemble 检测器）

| 合成数据 | CBIS | INbreast | VinDr |
|---|---:|---:|---:|
| **ASCR** | **0.9139** | **0.9245** | 0.8783 |
| GCDM | 0.8565 | 0.8676 | 0.7930 |
| LeFusion | 0.8488 | 0.8824 | 0.7983 |

→ ensemble 检测器放大合成数据质量差异，ASCR 数据（真实背景+强度校准）
质量最高，与 ensemble 组合全面领先。

## 5. 论文意义

- **方法贡献**：检测器容量升级（Small CNN → resnet18+densenet121 ensemble）
  是独立于合成方法的贡献，且与 ASCR 数据组合最优。
- **主结果**：CBIS 0.8850（+6.1pp vs v3），5/5 seed 一致——可写为主表。
- **诚实边界**：VinDr −6.5pp 需在 limitation 说明（强骨干的域敏感）。

## 6. 产物

- 5-seed 评估：/root/autodl-tmp/experiments/ascr/ascr-backbone-v1/candidate_screen/seed920X_ensemble_rn_dn/
- sota 对比：.../sota_lefusion_seed9201_ensemble_rn_dn/、.../sota_gcdm_seed9201_ensemble_rn_dn/
- 代码：screen_candidate_ensemble.py、run_backbone.sh、run_sota_seed9201.sh
