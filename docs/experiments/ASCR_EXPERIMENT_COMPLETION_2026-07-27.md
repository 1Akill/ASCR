# ASCR 投稿前实验补齐报告

日期：2026-07-27
状态：统一 Frozen FROC、五项约束消融、外部配对统计和 INbreast 患者 bootstrap 已完成

## 1. 本轮完成内容

本轮补齐了四类直接影响论文结论的实验：

1. 使用统一 Frozen CBIS 协议重评 LeFusion 和 GCDM；
2. 从统一结果重建主要检测表、FROC 图和三项 Holm 比较；
3. 在 CBIS validation 上完成五项预设约束的 leave-one-out 消融；
4. 为 INbreast 和 VinDr-Mammo 补充 seed 配对统计，并为 INbreast 补充患者层面 bootstrap。

所有论文图继续使用 R 生成。Frozen 主结果采用相同的 1136 个正常测试图块、326 个阳性测试图块和检测器训练 seeds 9201–9205。约束消融采用相同的 66 个 locked pairs、800 个训练 steps 和 seeds 9201–9205。

## 2. 统一 Frozen CBIS FROC

### 2.1 主要结果

| 方法 | CPM mean ± SD |
|---|---:|
| LeFusion 15k | 62.663% ± 3.032% |
| Repaired ASCR | 62.429% ± 1.535% |
| GCDM 5k | 60.098% ± 2.588% |
| SPADE | 57.730% ± 1.587% |
| Real-only | 53.620% ± 3.321% |

ASCR 相对 Real-only 的配对差异为 +8.810 个百分点，95% CI 为 6.335–11.285，双侧配对 *t* 棯验 *P*=0.000588。该比较仍是当前最稳定的主要下游证据。

### 2.2 ASCR 与生成基线的预设比较

| 比较 | ASCR ΔCPM | 95% CI | 原始 *P* | Holm *P* |
|---|---:|---:|---:|---:|
| vs SPADE | +4.699% | [1.392%, 8.007%] | 0.016884 | 0.050653 |
| vs LeFusion | −0.233% | [−2.679%, 2.213%] | 0.804343 | 0.804343 |
| vs GCDM | +2.331% | [−1.588%, 6.250%] | 0.173939 | 0.347878 |

统一协议改变了旧版结果的解释。LeFusion 的平均 CPM 略高于 ASCR，但差异接近零且区间跨零。三项比较经 Holm 校正后均未达到 0.05。

### 2.3 论文允许的表述

推荐：

> Under the harmonized frozen CBIS protocol, LeFusion and ASCR achieved similar mean CPM, while none of the three prespecified synthesis-baseline comparisons remained significant after Holm correction.

不可使用：

- “ASCR 取得所有生成方法中的最高平均 CPM”；
- “ASCR 显著优于 SPADE、LeFusion 和 GCDM”；
- 旧版 LeFusion 59.57% 或 GCDM 58.06% 作为统一 Frozen 主结果。

## 3. 五项约束 leave-one-out 消融

### 3.1 Validation CPM

| 组别 | CPM mean ± SD |
|---|---:|
| Full ASCR | 65.194% ± 1.510% |
| w/o sparse high-frequency | 66.059% ± 1.252% |
| w/o component count | 65.082% ± 1.231% |
| w/o \(x_0\)/DC | 64.348% ± 2.030% |
| w/o contrast calibration | 64.852% ± 1.454% |
| w/o boundary preservation | 63.894% ± 1.111% |

### 3.2 Full ASCR 减去消融组

| 消融 | ΔCPM | 95% CI | 原始 *P* | Holm *P* |
|---|---:|---:|---:|---:|
| sparse high-frequency | −0.865% | [−2.469%, 0.739%] | 0.208834 | 0.626501 |
| component count | +0.112% | [−1.271%, 1.495%] | 0.833185 | 0.833185 |
| \(x_0\)/DC | +0.846% | [−0.409%, 2.101%] | 0.134465 | 0.537862 |
| contrast calibration | +0.342% | [−0.655%, 1.340%] | 0.394831 | 0.789661 |
| boundary preservation | +1.300% | [−0.421%, 3.021%] | 0.103976 | 0.519879 |

没有单项在 Holm 校正后显著，因此不能宣称每个约束都不可缺少。去除稀疏高频约束时平均 CPM 较高，提示可能存在过约束，但证据不足以支持修改最终模型。Frozen test 已被访问，本轮结果不得用于重新选择模型。

边界保护具有明确的生成质量证据。去除该项后：

- background MAE：0.014066 → 0.019444；
- edge MAE：0.038444 → 0.048926；
- masked SSIM：0.828724 → 0.721369；
- high-pass p95：0.059951 → 0.073704。

因此可写“边界保护改善了解剖保持”，但不能写“边界保护显著提高下游 CPM”。

## 4. 外部验证统计

外部方法均使用 CBIS validation 正常集标定的阈值，并将阈值原样迁移至 INbreast 和 VinDr-Mammo。

### 4.1 Seed 配对比较

| 数据集 | 比较 | ASCR ΔCPM | 95% CI | Holm *P* |
|---|---|---:|---:|---:|
| INbreast | vs Real-only | +3.186% | [−11.832%, 18.205%] | 0.587496 |
| INbreast | vs LeFusion | +39.961% | [32.120%, 47.802%] | 0.000435 |
| INbreast | vs GCDM | +18.216% | [5.017%, 31.415%] | 0.037180 |
| VinDr-Mammo | vs Real-only | +8.348% | [6.294%, 10.402%] | 0.001055 |
| VinDr-Mammo | vs LeFusion | +8.209% | [−2.075%, 18.492%] | 0.090983 |
| VinDr-Mammo | vs GCDM | +26.226% | [16.548%, 35.904%] | 0.003342 |

INbreast 上 ASCR 相对 Real-only 的 seed 区间跨零。VinDr-Mammo 上相对 Real-only 的改善在 Holm 校正后仍显著，但必须同时报告外部正常误报升高和弱框标注限制。

### 4.2 INbreast 患者 bootstrap

对 65 名患者进行 10,000 次 bootstrap，在固定五个 checkpoint 的条件下：

- ASCR − Real-only：+3.186 个百分点；
- 患者 bootstrap 95% CI：[1.749%, 4.703%]；
- bootstrap 中差异大于 0 的比例：1.000。

患者 bootstrap 与 seed 配对区间回答不同问题。前者反映固定 checkpoint 条件下的患者抽样不确定性；后者主要反映检测器训练随机性。正文和图注必须并列说明，不能把二者合并成一个“总体 95% CI”。

## 5. 对论文主张的影响

当前证据支持：

- ASCR 在统一 Frozen CBIS 协议下显著优于 Real-only；
- ASCR 与 LeFusion 的平均 CPM 接近；
- 验证集上较小 rectification step 相对无梯度轨迹和原始 step 0.40 有正向证据；
- 边界保护改善生成图像的背景和边缘保持；
- VinDr-Mammo 弱框图块上 ASCR 相对 Real-only 有稳定的 seed 配对改善。

当前证据不支持：

- ASCR 在所有生成方法中均值最高或显著最好；
- 每个 ASCR 约束项都不可缺少；
- INbreast 上的改善对训练 seed 稳定；
- 图块级外部结果等同于临床整图检测改善；
- 5-seed 区间覆盖患者总体抽样不确定性。

## 6. 论文产物

主要表格：

- `docs/tables/current/main_frozen_cbis_expanded.csv`
- `docs/tables/current/main_frozen_cbis_synthesis_contrasts.csv`
- `docs/tables/current/ascr_constraint_leave_one_out.csv`
- `docs/tables/current/ascr_constraint_leave_one_out_contrasts.csv`
- `docs/tables/current/main_external_paired_comparisons.csv`

R 图形：

- `docs/figures/current/figure5_frozen_cbis_froc_R.{pdf,svg,png,tiff}`
- `docs/figures/current/figureS1_full_frozen_cbis_froc_R.{pdf,svg,png,tiff}`
- `docs/figures/current/figureS2_constraint_leave_one_out_R.{pdf,svg,png,tiff}`

源码和配置：

- `ascr/confs/ascr_constraint_leave_one_out_v1.yml`
- `ascr/scripts/run_ascr_constraint_leave_one_out.py`
- `ascr/scripts/bootstrap_inbreast_by_patient.py`
- `ascr/scripts/figures/build_constraint_leave_one_out_figure.R`
- `ascr/scripts/tables/build_ascr_constraint_leave_one_out.py`
- `ascr/scripts/build_manuscript_figures_tables.R`

## 7. 尚未完成但不阻塞当前初稿的工作

- VinDr 患者或研究层面 bootstrap；
- 预先注册的其他检测器骨干验证；
- 盲法专家真实性评价；
- repaired ASCR 的完整乳腺图检测器评价；
- 目标期刊确定后的图尺寸、图注和统计报告格式终审。

这些工作可以增强外部和临床解释，但不应在再次查看 Frozen test 后用于重新选择 ASCR 配置。
