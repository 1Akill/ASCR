# ASCR、LeFusion与GCDM固定二阶段公平比较

日期：2026-07-28
状态：五个配对seed全部完成；协议与产物审计通过

## 固定协议

- 方法：ASCR、LeFusion 15k、GCDM 5k。
- 检测器seed：9201–9205；sampler、augmentation和negative-crop seed均为9101。
- 一阶段：small CNN、BCE、800步、SWA从第640步开始。
- 每种方法使用66个对应的合成阳性样本；其他训练数据和增强参数相同。
- 二阶段：每个方法、每个seed分别训练一个HistGradientBoosting模型。
- 特征：锁定的13个候选特征。
- 最终分数：`first_stage_probability * histgb_probability^4`。
- reducer训练/评价划分：`SHA256(patient_id) mod 10 < 6`用于训练，其余患者用于内部评价。
- 外部阈值：由CBIS评价分区正常图块标定后原样迁移至INbreast和VinDr。

alpha=4此前使用ASCR的外部开发结果确定。本实验只将该值原样应用于LeFusion和GCDM，没有为基线重新选择alpha。

## 主要结果

数值为五个seed的均值 ± 样本标准差。

| 方法 | CBIS患者留出CPM | INbreast固定阈值平均敏感度 | VinDr固定阈值平均敏感度 |
|---|---:|---:|---:|
| ASCR | 87.828% ± 0.894% | 75.814% ± 8.457% | 85.809% ± 2.064% |
| LeFusion 15k | 87.713% ± 1.136% | 80.843% ± 8.168% | 87.096% ± 1.619% |
| GCDM 5k | 86.641% ± 1.206% | 77.284% ± 6.464% | 82.470% ± 2.838% |

INbreast和VinDr列不是数据集内部标准CPM。它们是在五个CBIS标定阈值下获得的平均敏感度，外部实际FP坐标与0.25、0.5、1、2和4不完全相同。

## 二阶段带来的变化

| 方法 | CBIS一阶段 | CBIS固定二阶段 | 配对变化 | 95% CI | p值 |
|---|---:|---:|---:|---:|---:|
| ASCR | 68.31% | 87.83% | +19.52% | [18.25%, 20.79%] | 0.000002 |
| LeFusion 15k | 68.59% | 87.71% | +19.12% | [16.65%, 21.59%] | 0.000028 |
| GCDM 5k | 65.82% | 86.64% | +20.82% | [19.88%, 21.76%] | <0.000001 |

固定二阶段对三种合成方法均产生较大的CBIS提升。因此，旧的一阶段LeFusion/GCDM结果不能与当前二阶段ASCR直接比较。

## ASCR与SOTA基线的配对比较

Holm校正包含三个数据集 × 两个基线，共六项比较。

| 数据集 | 比较 | ASCR差值 | 95% CI | 原始p值 | Holm p值 | ASCR胜出seed |
|---|---|---:|---:|---:|---:|---:|
| CBIS | vs LeFusion | +0.115% | [−1.020%, 1.250%] | 0.792664 | 1.000000 | 3/5 |
| CBIS | vs GCDM | +1.187% | [−0.411%, 2.784%] | 0.108196 | 0.540979 | 4/5 |
| INbreast | vs LeFusion | −5.029% | [−15.104%, 5.045%] | 0.237983 | 0.951931 | 2/5 |
| INbreast | vs GCDM | −1.471% | [−13.179%, 10.238%] | 0.744883 | 1.000000 | 3/5 |
| VinDr | vs LeFusion | −1.287% | [−4.638%, 2.064%] | 0.346362 | 1.000000 | 2/5 |
| VinDr | vs GCDM | +3.339% | [1.650%, 5.029%] | 0.005370 | 0.032223 | 5/5 |

只有VinDr上的ASCR相对GCDM比较在六项Holm校正后仍达到0.05。CBIS上ASCR与LeFusion几乎相同；其余区间均跨零。

## 外部正常图块误报

下表是五个CBIS阈值迁移后的外部正常图块FP均值。

| 方法 | INbreast FP/图块 | VinDr FP/图块 |
|---|---:|---:|
| ASCR | 1.612 ± 0.362 | 4.867 ± 1.288 |
| LeFusion 15k | 1.836 ± 0.370 | 4.839 ± 1.478 |
| GCDM 5k | 1.595 ± 0.588 | 5.195 ± 1.738 |

ASCR没有在两个外部数据集上同时取得最高敏感度和最低误报。LeFusion在外部平均敏感度上数值最高；ASCR在VinDr上显著高于GCDM，但与LeFusion没有确认差异。

## 限制

1. alpha=4此前查看过INbreast和VinDr开发结果，因此这些外部结果不是全新的独立验证。
2. GCDM仍为训练出现非有限值前的最后有效5k checkpoint，不能代表其完整训练潜力。
3. 本轮评价单位是256×256图块，不等同于整张乳腺摄影的标准FROC。
4. 本轮没有再次访问Frozen CBIS测试集。

## 产物

- 运行入口：`/root/code/ascr/scripts/run_sota_fixed_two_stage.py`
- 三方法五seed汇总：`/root/autodl-tmp/dmgr-data/sota-fixed-two-stage-v1/analysis/fixed_alpha4_summary.csv`
- 逐seed结果：`/root/autodl-tmp/dmgr-data/sota-fixed-two-stage-v1/analysis/fixed_alpha4_per_seed.csv`
- 配对统计：`/root/autodl-tmp/dmgr-data/sota-fixed-two-stage-v1/analysis/ascr_sota_paired_comparisons.csv`
- LeFusion产物：`/root/autodl-tmp/dmgr-data/sota-fixed-two-stage-v1/lefusion/`
- GCDM产物：`/root/autodl-tmp/dmgr-data/sota-fixed-two-stage-v1/gcdm/`

配置审计确认十个一阶段模型均采用指定seed、800步、SWA 640、相同增强参数和66个合成样本。十个二阶段目录均包含候选分数、FROC、配置和独立reducer模型。
