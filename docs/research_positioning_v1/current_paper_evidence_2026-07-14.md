# 当前论文证据口径（更新至 2026-07-15）

本文件是论文结果表和摘要数字的当前来源。历史规划文档保留方法演进，但其中的旧 CBIS 数字不能覆盖冻结测试。

## 主结果

主任务是 CBIS-DDSM 256×256 微钙化评估块上的 lesion-level fixed-FP 检出。验证集正常块只用于阈值标定；冻结测试集只用于最终报告。CPM 为 0.25、0.5、1、2、4 FP/评估块处敏感度的均值。

| 方法 | 冻结 CBIS CPM，mean ± SD（5 seeds） | 论文角色 |
| --- | ---: | --- |
| ASCR | **0.6061 ± 0.0159** | 主方法 |
| SPADE | 0.5773 ± 0.0159 | 生成基线 |
| Real-only positive oversampling | 0.5633 ± 0.0102 | 数据量控制 |
| Poisson Blending | 0.5567 ± 0.0266 | 传统融合基线 |
| Simple Insert | 0.5562 ± 0.0514 | 简单增强基线 |
| Copy-Paste v2 | 0.5539 ± 0.0328 | 修正版复制粘贴基线 |
| DDPM Inpainting | 0.5482 ± 0.0360 | 受控扩散修复基线 |
| Real-only | 0.5362 ± 0.0332 | 无合成基线 |

ASCR 相对 Real-only：配对均值差 `+0.0699`，5/5 seed 获胜，配对 t 检验 `p=0.0065`。

## 可写入摘要的主张

> 在冻结的 CBIS-DDSM 测试集上，ASCR 在五个下游初始化中取得 `0.6061 ± 0.0159` 的 CPM，高于 Real-only 的 `0.5362 ± 0.0332`；配对差为 `+0.0699`，五个 seed 均获胜（配对 t 检验，`p=0.0065`）。

这句话只覆盖 Small CNN 和冻结 CBIS 测试。INbreast 外部结果与跨骨干诊断应作为独立证据报告，不得合并成“跨域、跨骨干普遍领先”。

## 固定阈值误报

固定原 ASCR 验证阈值后，冻结 CBIS 测试敏感度约为 `0.6485`，正常评估块 FP/块约为 `0.9646`。论文统一使用 `FP per 256×256 evaluation patch`。当前结果不能换算成整张乳腺摄影图的 FP/image。

## Paired-ASCR 的论文定位

Paired-ASCR 不能作为优于 ASCR 的新主方法。它提供的是边界和机制证据。

### v1：锁定配置的冻结结果

- 冻结 CBIS CPM：Paired-ASCR `0.6014 ± 0.0438`，canonical ASCR `0.6061 ± 0.0159`。
- 配对差：`−0.0048`，95% CI `[−0.0551,+0.0455]`。
- 预注册 `−0.02` 非劣门槛未通过，因此 v1 是有效负面结果。
- 0.25--0.5 FP/块处的探索性改善不能覆盖 CPM 主终点失败。

INbreast 上，Paired-ASCR CPM 为 `0.7943 ± 0.0305`，ASCR 为 `0.6534 ± 0.0801`，差值 `+0.1409`，95% CI `[+0.0067,+0.2751]`。但在 CBIS 4-FP 阈值下，INbreast 正常块 FP/块也从 `7.9361` 增至 `10.7773`。该结果只能写为外部敏感度--误报权衡，不能写成全面泛化改善。

### v2：BN-locked 机制诊断

- lambda-zero BN-locked 相对 canonical ASCR 的 validation CPM 差为 `+0.0412`，95% CI `[+0.0141,+0.0683]`。锁定 low 分支 BatchNorm 后，对照仍不等价于 canonical ASCR。
- BN-locked Paired-ASCR 相对自身 lambda-zero 对照的 CPM 差为 `−0.0046`，95% CI `[−0.0211,+0.0119]`。pair loss 没有确认收益。
- 固定 canonical ASCR 阈值后，平均正常 FP/块为 `2.1815`，canonical ASCR 为 `1.0000`。差异跨 seed 异质且不显著，但未建立“无明显 FP 增加”。
- v2 是 validation-only 的负面机制结果，不得与冻结主结果合并，也不应继续做完整网格、跨骨干或重复测试集评估。

论文中最稳妥的机制表述是：受控配对训练可以改变低误报区间的敏感度--误报权衡，但当前 lesion--context attraction loss 没有在其 lambda-zero 对照之上产生可确认收益。

## 不进入主表的结果

- 直接追加 19 个 AI 预标伪影负样本：有效负面实验，CPM 降至 `0.5745 ± 0.0394`。
- 低比例受控 hard negative：有效负面实验，CPM 为 `0.5741 ± 0.0317`，没有超过 `hard0` 的 `0.5790 ± 0.0178`。
- 低比例实验在 0.25--0.5 FP/块的改善只能标为探索性观察。
- Paired-ASCR v1：冻结非劣失败，可进入补充材料的负面结果表。
- Paired-ASCR v2：pair loss 不优于 lambda-zero，对照仍与 canonical ASCR 不等价；只进入机制诊断或限制讨论。
- Copy-Paste v1 与 `gray_positive_strong_v1` 为 invalid，不得作为论文证据。

## 当前论文叙事边界

可以主张：ASCR 在锁定的 Small CNN 冻结 CBIS 协议下显著优于 Real-only，并超过本项目中的传统融合、复制粘贴、SPADE 和受控小型 DDPM 基线。

不能主张：

- ASCR 已被证明跨骨干普遍有效；
- 当前 FP/块结果等于整张乳腺摄影图的 FP/image；
- Paired-ASCR 优于 canonical ASCR；
- hard-negative 或 pair loss 已解决 ASCR 的误报问题；
- INbreast 上更高 CPM 表示没有误报代价的外部泛化改善。

## 完整乳腺图评估边界

既有 Small CNN checkpoint 已完成锁定的完整乳腺图评估，不重新训练模型。CBIS validation 只用于锁定每个方法和 seed 的 raw-logit 阈值；frozen test 和 INbreast 均未调整窗口、过滤、NMS 或阈值。

- Frozen CBIS：ASCR `0.0193 ± 0.0036`，Real-only `0.0177 ± 0.0011`，SPADE `0.0163 ± 0.0037`。ASCR 相对 Real-only 差 `+0.0016`，95% CI `[−0.0038,+0.0069]`，4/5 wins，`p=0.4542`。主张门控失败。
- INbreast：ASCR `0.0098 ± 0.0031`，Real-only `0.0065 ± 0.0019`，SPADE `0.0026 ± 0.0012`。ASCR 相对 Real-only差 `+0.0033`，95% CI `[−0.0009,+0.0076]`，4/5 wins，`p=0.0949`。
- 在最高工作点，ASCR 敏感度仅为 CBIS `0.0466`、INbreast `0.0324`。现有 patch-trained detector 没有建立有实际意义的整图检出能力。

因此论文仍以 256×256 evaluation patch 为主评估单位。完整图结果必须作为负面尺度迁移实验报告，不能把原 patch-level CPM 或 FP/块改写成整图临床性能。

## 证据来源

- 注册状态：`DMGR/experiments/registry.csv`
- 冻结结果：`/root/autodl-tmp/dmgr-data/reports/froc/cbis_frozen_test_v1/`
- 固定阈值：`/root/autodl-tmp/dmgr-data/reports/froc/cbis_fixed_ascr_threshold_v1/fixed_threshold_summary.csv`
- 第一轮 AI 伪影负样本：`/root/autodl-tmp/dmgr-data/reports/froc/ascr_ai_artifact_hn_v1/diagnostic_summary.md`
- 低比例受控实验：`/root/autodl-tmp/dmgr-data/reports/froc/ascr_ai_artifact_hn_lowratio_v1/diagnostic_summary.md`
- Paired-ASCR v1 冻结结果：`/root/autodl-tmp/dmgr-data/reports/froc/paired_ascr_v1_frozen_test/report.md`
- Paired-ASCR v1 INbreast：`/root/autodl-tmp/dmgr-data/reports/froc/paired_ascr_v1_inbreast/diagnostic_summary.md`
- Paired-ASCR v2 机制结论：`/root/autodl-tmp/dmgr-data/reports/froc/paired_ascr_bnlocked_v2_gate/mechanism_conclusion.md`
- 完整图 Frozen CBIS：`/root/autodl-tmp/dmgr-data/full-mammogram-evaluation-v1/test/analysis_report.md`
- 完整图 INbreast：`/root/autodl-tmp/dmgr-data/full-mammogram-evaluation-v1/inbreast/analysis_report.md`
