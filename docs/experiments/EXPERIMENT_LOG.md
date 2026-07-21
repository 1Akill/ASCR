# DMGR CBIS-DDSM 总实验记录

更新时间：2026-07-21

说明：这份记录用于在删除旧实验目录后仍能保留完整实验脉络。因此本文尽量不依赖文件路径，而是直接记录实验设置、关键指标、筛选理由和最终结论。模型用“分支 + step + 采样器”的方式标识。

2026-07-09 文档整理说明：

- 本文件现在也是 ASCR / downstream quick-test 的唯一实验主记录。
- 以下旧文档已并入本文件并计划移除：`claude_response.md`、`DMGR/docs/ascr_generation_experiment_log.md`、`DMGR/docs/ascr_smoke_verdict.md`。
- `docs/research_positioning_v1/` 保留为研究定位和论文规划文档，不再承担实验结果汇总职责。

2026-07-18 文档与执行状态说明：

- 本文件已从项目顶层移入 `docs/experiments/`，只承担历史时间线职责；当前判断始终以 `/root/code/CURRENT_STATUS.md` 为准。
- ASCR 修复版已冻结为 `rect_step_020`，不再继续 rectification 调参。
- SOTA 比较协议已锁定 GCDM 与 LeFusion。LeFusion 使用训练损失选择的 15k checkpoint、RePaint `2/2` 和固定 66 对输入，已完成全部生成、五 seed 下游、validation、唯一一次 frozen CBIS 和锁定 INbreast 评估。Frozen CBIS CPM 为 `0.5957 ± 0.0263`，显著低于 repaired ASCR 的 `0.6243 ± 0.0154`，但显著高于 Real-only；INbreast CPM 为 `0.2880 ± 0.0658`，属于过度保守的敏感度—误报权衡。GCDM 原定 20k 训练在 step 5812 首次出现非有限损失；5k checkpoint 全部参数有限，10k、15k、20k 和 `last.ckpt` 无效。固定 5k checkpoint 已完成 66/66 推理、生成指标、五 seed 下游、CBIS validation、预先哈希锁定和唯一一次 frozen CBIS 转移。Validation CPM 为 `0.6384 ± 0.0214`；frozen CPM 为 `0.5806 ± 0.0234`。Frozen GCDM 相对 repaired ASCR 为 `−0.0437`、95% CI `[−0.0836,−0.0037]`、1/5 wins、`p=0.0385`；相对 Real-only为 `+0.0444`、95% CI `[−0.0186,+0.1074]`、4/5 wins、`p=0.1220`。其 FRDv1 `5.8362`、描述性 CleanFID `109.95`、lesion IoU `0.2981`、component recall `0.8674`、mask spill ratio `0.6354`；严重 mask spill 是主要生成缺陷。5k 登记为有效但受数值发散限制的 supporting SOTA adaptation，不代表 GCDM 的完整 20k 潜力，也不支持额外耗时稳定重训。
- 2026-07-19 补齐三项论文实验。GCDM 5k 的锁定 INbreast CPM 为 `0.5055 ± 0.1122`，显著低于 repaired ASCR、显著高于 LeFusion；平均外部 FP/评估块为 `4.9748 ± 1.6462`。最终 repaired ASCR 在各 seed 的 validation `1 FP/评估块` 阈值下，frozen sensitivity 为 `0.6816 ± 0.0408`，normal FP/评估块为 `0.9352 ± 0.0295`；旧 `0.6485/0.9646` 只属于 original ASCR。ResNet-18 和 ConvNeXt-Tiny 的 repaired-ASCR validation-only 确认门控均失败：ResNet-18 repaired−no-gradient 为 `+0.1236`、95% CI `[−0.0757,+0.3229]`、`p=0.1602`；ConvNeXt-Tiny 均值差为 `0.0000`、`p=1.0000`。不得声称 repaired rectification detector-independent，也不得进行跨骨干 frozen transfer。

---

## 2026-07-14 实验产物整理

- 新增 `DMGR/experiments/artifact_manifest.csv`，统一关联实验状态、报告、checkpoint、结论来源和保留策略。
- 19 个旧验证、quicktest、单 seed 或已被替代的 FROC 报告目录移入 `/root/autodl-tmp/dmgr-data/archive/2026-07-14/reports/froc/`。
- 5 组明确标记为 smoke 的 downstream checkpoint 和 39 个旧验证 checkpoint 分别移入日期归档。
- Paired-ASCR smoke、早期 rectification smoke、smoke 报告和 notebook cache 已移入同一归档根目录。
- 本次整理没有删除产物，没有移动 `CURRENT_STATUS.md` 或 `registry.csv` 指向的正式主产物，也没有改变任何实验结论。
- 完整旧路径与归档规则见 `DMGR/experiments/ARTIFACT_ARCHIVE_2026-07-14.md`。

---

## 2026-07-14 冻结测试与 AI 伪影 hard-negative 更新

本节优先于 2026-07-12 摘要中的 CBIS 主结果。2026-07-12 表格保留为冻结测试前的历史主协议结果，不得用其中的 `0.6297` 替代下表的冻结测试结果。INbreast 与跨骨干判断仍来自原 canonical/supporting 实验，未被本次仅 CBIS 的冻结测试替代。

### 2026-07-16 修复版 ASCR 的锁定 INbreast 外部评估

修复版 ASCR（归一化 rectification step `0.20`）复用冻结前锁定的五个 downstream checkpoint，并与相同 seed 的原 ASCR step `0.40`、Global+Local no-gradient 和 Real-only 统一评估。每组阈值只由 CBIS validation 正常块在 `0.25、0.5、1、2、4 FP/256×256 评估块`五个工作点分别确定；INbreast 未参与训练、checkpoint 选择、阈值校准或调参。

| 方法 | INbreast CPM | 五工作点平均外部 FP/评估块 | CBIS target=4 时外部 FP/评估块 |
| --- | ---: | ---: | ---: |
| 修复版 ASCR step=0.20 | **0.6876 ± 0.0543** | 5.9724 ± 0.5763 | 9.0144 ± 1.4247 |
| 原 ASCR step=0.40 | 0.6534 ± 0.0801 | 5.1761 ± 0.6957 | 7.9361 ± 1.2809 |
| Global+Local no-gradient | 0.6465 ± 0.0699 | 5.1324 ± 0.4799 | 7.7093 ± 0.9753 |
| Real-only | 0.6558 ± 0.0895 | 4.3480 ± 1.2357 | 7.2804 ± 1.7329 |

修复版相对原 ASCR、no-gradient 和 Real-only 的 CPM 配对差分别为 `+0.0342`、`+0.0412` 和 `+0.0319`，但 95% CI 均跨零，配对 `p` 值分别为 `0.2699`、`0.1148` 和 `0.5875`。修复版相对 no-gradient 的五工作点平均外部 FP/评估块增加 `+0.8400`，95% CI `[+0.0444,+1.6356]`，5/5 seed 增加，`p=0.0428`。因此该实验只支持修复版改变了外部敏感度—误报权衡，不能支持已确认的 INbreast CPM 提升，也不能支持外部误报改善。这里的一个评估图像仍是 `256×256` patch，不是完整乳腺摄影图。

### 2026-07-16 最终 FRD、位置控制与患者 bootstrap

最终指标协议锁定 66 个真实 CBIS train Local crop，并对 Single Local RePaint、Local post-hoc、original ASCR、no-gradient 和 repaired ASCR 使用相同 66 个配对生成 crop。修复版 FRDv1 为 `5.4321`，描述性 CleanFID 为 `78.82`，未优于其他四组。每组只有 66 张图，CleanFID 出现协方差奇异警告，因此 FID 不进入统计主张；FRD 也只作为固定样本池的描述性分布结果。该结果不支持“repaired ASCR 的总体生成分布最接近真实”。

修复版 lesion IoU 为 `0.6358`，component recall 为 `0.8977`，mask spill ratio 为 `0.0110`。它比 Single Local RePaint 的 spill `0.4228` 更安全，但 lesion IoU 低于 original ASCR 的 `0.8005` 和 no-gradient 的 `0.8142`。这与修复版实际亮点面积更小一致。

冻结 CBIS 的 151 名患者完成 10,000 次整患者 bootstrap。修复版相对 Real-only、original ASCR 和 no-gradient 的 ΔCPM 95% CI 分别为 `[+0.0712,+0.1055]`、`[+0.0112,+0.0247]` 和 `[+0.0101,+0.0210]`。患者 bootstrap 条件于五个固定 checkpoint，不含训练 seed 不确定性，因此不能用它把 frozen 上 repaired vs no-gradient 的 seed-level `p=0.1141` 改写为统计确认。

### 冻结 CBIS 测试：原 ASCR 历史冻结表

所有方法使用相同的五个下游模型 seed（9201--9205）。阈值只由 CBIS 验证集正常块确定。CPM 是 0.25、0.5、1、2、4 FP/256×256 评估块处敏感度的均值。

| 方法 | 冻结 CBIS CPM |
| --- | ---: |
| ASCR | **0.6061 ± 0.0159** |
| SPADE | 0.5773 ± 0.0159 |
| Real-only positive oversampling | 0.5633 ± 0.0102 |
| Poisson Blending | 0.5567 ± 0.0266 |
| Simple Insert | 0.5562 ± 0.0514 |
| Copy-Paste v2 | 0.5539 ± 0.0328 |
| DDPM Inpainting | 0.5482 ± 0.0360 |
| Real-only | 0.5362 ± 0.0332 |

原 ASCR 相对 Real-only 的配对均值差为 `+0.0699`，五个 seed 全部获胜，配对 t 检验 `p=0.0065`。这是修复版 ASCR 冻结前的历史主结果；2026-07-16 的 `rect_step_020` 已以 `0.6243 ± 0.0154` 更新论文主结果。两者都不单独证明 INbreast 外部提升、跨骨干一致性或整张乳腺摄影图上的误报改善。

### 固定原 ASCR 阈值的误报口径

在每个 seed 的原 ASCR 验证阈值下，冻结 CBIS 测试敏感度为 `0.6485 ± 0.0343`，正常块 FP/评估块为 `0.9646 ± 0.0207`。这里的一个 image 是一个 256×256 评估块，不是完整乳腺摄影图；论文和图表必须写成 `FP per 256×256 evaluation patch`，不得省略单位。

### AI 预标伪影负样本：两项负面结果

第一项实验把来自 CBIS 训练患者的 19 个 AI 预标伪影块直接追加到普通负样本池。ASCR CPM 从 `0.6061 ± 0.0159` 降至 `0.5745 ± 0.0394`，配对差 `-0.0317`，95% CI `[-0.0662, 0.0029]`，未满足 `-0.02` 非劣界值。该做法还改变 WeightedRandomSampler 的普通负样本概率图，不能作为干净的因果对照，也不得扩展。

第二项实验把普通负样本池固定，并比较每批 32 个普通负样本的 `hard0` 与 31 个普通负样本加 1 个 AI hard negative 的 `hard3p125`。`hard0` CPM 为 `0.5790 ± 0.0178`，`hard3p125` 为 `0.5741 ± 0.0317`；配对差 `-0.0049`，95% CI `[-0.0499, 0.0401]`，`p=0.7773`，2/5 seed 获胜。0.25 与 0.5 FP/块分别出现 `+0.0368` 和 `+0.0172` 的探索性信号，但整体 CPM 没有改善，非劣性也未成立。

当前决定：停止扩展这两个配方，不做跨骨干实验。若重新开启 hard-negative 路线，必须先对更大的、仅来自训练患者的候选池完成人工复核，再只在验证集上选择 hard-negative 比例；冻结测试集不得用于比例选择。

### Paired-ASCR v1 实现状态

Paired-ASCR v1 已完成 ring-only 反事实生成、配对同步增强、Small CNN 空间特征提取、吸引边际损失和 `paired_lambda0` 受控基线，并通过 8 对样本、2 step 的 CPU smoke。8/8 配对在冻结 probe 下的病灶—环带余弦相似度均下降。

中心配置 `epsilon=4/255`、`delta=0.05`、`lambda_pair=0.05` 已完成五个 seed 的 CBIS 验证评估。canonical ASCR、`paired_lambda0`、Paired-ASCR 的 CPM 分别为 `0.6297 +/- 0.0175`、`0.6659 +/- 0.0152`、`0.6733 +/- 0.0145`。Paired-ASCR 相对 canonical ASCR 的配对差为 `+0.0435`，95% CI `[+0.0190, +0.0681]`，5/5 seed 获胜，`p=0.0079`，通过 `-0.02` 非劣门槛。

固定 canonical ASCR 在验证集 1 FP/块处的 seed-specific 阈值后，Paired-ASCR 正常 FP/块为 `1.0923`，比 canonical ASCR 的 `1.0000` 高 `+0.0923`；差值 95% CI 为 `[-0.2449, +0.4296]`，`p=0.4895`。因此中心配置支持“验证 CPM 提高”，但不支持“误报降低”。收益主要集中在重新校准阈值后的 2--4 FP/块区域。

`paired_lambda0` 会让反事实图参与同批前向传播并影响 BatchNorm，不能替代普通 ASCR 正式基线；其用途仅是隔离 pair loss。当前决定是启动预注册的 36 配置、5 seed 验证网格，寻找保持 CPM 非劣且固定阈值 FP 更低的配置。Paired-ASCR 冻结测试和 INbreast 均未打开。

锁定网格随后完成 180 个训练和验证任务。36/36 配置通过 `-0.02` CPM 非劣门槛。按预注册的“非劣、固定 canonical-ASCR 阈值 FP 最低、`|A|` 更大、lambda 更小、epsilon 更小”顺序，唯一候选为 `epsilon=2/255`、`delta=0.10`、`lambda_pair=0.50`。

该候选验证 CPM 为 `0.6485 +/- 0.0355`，相对 canonical ASCR 差值 `+0.0188`，95% CI `[-0.0159, +0.0535]`，4/5 seed 获胜，`p=0.2075`。固定 canonical ASCR 在验证集 1 FP/块处的阈值后，候选正常 FP/块为 `0.9212`，相对 ASCR 为 `-0.0788`，但 95% CI `[-0.4981, +0.3404]`，`p=0.6292`；固定阈值敏感度同时下降 `-0.0747`。因此它是按锁定规则选出的 FP--敏感度权衡候选，不是已经确认的误报改善。

候选五个 checkpoint 和全部选择输入已写入不可歧义的 SHA-256 selection lock。当前允许的下一步是对这个唯一候选进行一次冻结 CBIS 测试；不得再返回验证集改变参数、seed 或选择规则，也不得先看 INbreast 再决定是否报告冻结结果。截至本次记录，Paired-ASCR 冻结测试仍未执行。

唯一锁定候选随后完成冻结 CBIS 测试。Paired-ASCR CPM 为 `0.6014 +/- 0.0438`，canonical ASCR 为 `0.6061 +/- 0.0159`；配对差 `-0.0048`，95% CI `[-0.0551, +0.0455]`，3/5 seed 获胜，`p=0.8047`。CI 下界低于 `-0.02`，所以冻结主终点未通过非劣检验，Paired-ASCR v1 记为有效负面结果。

固定原 ASCR 验证阈值下，Paired-ASCR 正常 FP/块从 `0.9646` 降至 `0.8732`，差值 `-0.0914`，但 95% CI `[-0.4481, +0.2653]`、`p=0.5162`；敏感度同时从 `0.6485` 降至 `0.5761`。因此不能声称稳定降低误报。0.25 FP/块敏感度提高 `+0.0442`，5/5 seed 获胜，`p=0.000323`，但它只是探索性工作点信号，不能覆盖整体 CPM 非劣失败。当前决定：停止 Paired-ASCR v1，不重新调参，不重复冻结测试，不进入跨骨干确认。

在不重新选型的前提下，同一锁定候选完成 INbreast 外部评估。阈值只由 CBIS 验证正常块确定。Paired-ASCR INbreast CPM 为 `0.7943 +/- 0.0305`，canonical ASCR 为 `0.6534 +/- 0.0801`；配对差 `+0.1409`，95% CI `[+0.0067, +0.2751]`，5/5 seed 获胜，`p=0.0435`。

这一外部敏感度提升伴随显著误报上升。在 CBIS 4 FP/块操作点，INbreast 正常块 FP/块从 `7.9361 +/- 1.2809` 增至 `10.7773 +/- 0.9139`，配对差 `+2.8412`，95% CI `[+0.1175, +5.5649]`，5/5 seed 增加，`p=0.0443`。因此该结果只能支持“Paired-ASCR 改变了跨域敏感度--误报权衡”，不能支持外部误报控制改善，也不能推翻冻结 CBIS 主终点失败。Paired-ASCR v1 的总体登记仍为负面。

---

## 2026-07-12 当前状态摘要

本节优先于下方按时间累积的历史“当前判断”。旧模块保留实验演进过程，其中的“下一步”“当前最佳”和“仍缺”不一定仍然成立。

### 已完成的核心比较

Small CNN 主协议已经用五个下游初始化 seed 比较八种方法：Real-only、Real-only positive oversampling、Simple Insert、修正版 Copy-Paste v2、Poisson Blending、SPADE、mask-conditioned DDPM Inpainting 和 ASCR。

同时完成 ResNet-18、DenseNet-121、EfficientNet-B0 与 ConvNeXt-Tiny 骨干诊断。实验有效性和 artifact 路径以 `DMGR/experiments/registry.csv` 为准。

### 当前主结果

| 方法 | INbreast CPM | CBIS CPM | INbreast FP/image |
| --- | ---: | ---: | ---: |
| ASCR | 0.6534 ± 0.0801 | **0.6297 ± 0.0175** | 5.1761 ± 0.6957 |
| Real-only | **0.6558 ± 0.0895** | 0.5672 ± 0.0298 | 4.3480 ± 1.2357 |
| Real-only Oversampled | 0.6420 ± 0.0913 | 0.5932 ± 0.0075 | 4.6198 ± 1.1021 |
| Simple Insert | 0.6413 ± 0.1046 | 0.5850 ± 0.0434 | 4.8289 ± 1.2662 |
| Copy-Paste v2 | 0.6295 ± 0.0639 | 0.5840 ± 0.0304 | 4.7674 ± 0.9756 |
| Poisson Blending | 0.6191 ± 0.0337 | 0.5849 ± 0.0224 | 4.3118 ± 0.4330 |
| SPADE | 0.5852 ± 0.0484 | 0.6044 ± 0.0147 | **3.9278 ± 0.4875** |
| DDPM Inpainting | 0.6056 ± 0.0828 | 0.5838 ± 0.0240 | 4.5485 ± 0.9991 |

### 当前结论边界

- 可支持：ASCR 在 Small CNN 的 CBIS CPM 上取得八种方法中的最高均值，并显著超过多项传统和生成式基线。
- 可支持：ASCR 的 INbreast CPM 与最佳 Real-only 基本持平，表现出较好的双域敏感度平衡。
- 必须同时报告：ASCR 的外部正常图像误报较高；SPADE 和 Poisson 更保守。
- 不可支持：ASCR 显著提高外部 CPM，或对所有检测器骨干都一致领先。
- 无效结果：Copy-Paste v1 与 Simple Insert 数据重复；`gray_positive_strong_v1` 使用类别依赖增强形成捷径。二者不得作为正面证据。

### 当前项目定位

当前最稳妥的论文定位不是“大型基础扩散模型 SOTA”，而是任务匹配的乳腺微钙化合成增强研究：ASCR 提供较强的 CBIS 检出能力和双域敏感度平衡，代价是更高误报和有限的跨骨干一致性。

---

## 模块 0：当前总结论

### 当前最佳组合

| 分支 | 当前最佳模型 | 采样器 | 结论 |
| --- | --- | --- | --- |
| Global | global-256 step 50k | DDPM1000 + rejection | 当前最佳 global，repetition 和 memorization 都为 0 |
| Local | local-80-v3b step 32k + rejection sampling | DDPM1000 | 当前最佳 local，分布和记忆指标最好，但 morphology 仍偏碎 |

### 当前最重要判断

- Global 分支已经比较稳，主要问题不在 global。
- Local 分支仍是瓶颈。
- local-v3b 通过 rejection sampling 把 memorization 压到 `0/256`，并把 Laplacian z 保持在 `<= 2`。
- 但 local-v3b 的 morphology 仍偏碎，components 和 border touching 仍高于保守 baseline。
- 所以 local-v3b 是当前主候选，`local-80-filtered-dense-resume step 30k + DDPM1000` 只保留为保守 baseline。

---

## 模块 1：评价指标说明

### 分布类指标

| 指标 | 含义 | 越低越好 |
| --- | --- | --- |
| CDF L1 | 生成图像和验证集灰度分布差异 | 是 |
| Spectrum MAE | 径向 log-power 频谱差异 | 是 |
| High-frequency z | 高频比例相对验证集的稳健偏移 | 接近 0 最好 |
| Laplacian z | Laplacian variance 相对验证集的稳健偏移，反映锐度/高频边缘 | 接近 0 最好 |

### 风险类指标

| 指标 | 含义 | 目标 |
| --- | --- | --- |
| Periodic | 周期性伪影风险 | 0 |
| Repetition | 生成样本内部重复风险 | 0 |
| Memorization | 生成样本疑似贴近训练样本的近邻风险 | 越低越好，理想 0-2/256 |

### Local 形态指标

| 指标 | 含义 | 当前问题 |
| --- | --- | --- |
| generated components | 生成图中被检测到的小亮点/钙化样组件数 | 太多说明碎片化 |
| area p95 ratio | 生成组件面积 p95 / 真实组件面积 p95 | 太低说明组件偏小，太高说明偏大 |
| large blob | 异常大亮块数量 | 越低越好 |
| low circularity | 形状异常组件数量 | 越低越好 |
| low edge | 边缘梯度偏低组件数量 | 越低越好 |
| border touching | 贴边组件数量 | 越低越好 |

---

## 模块 2：数据和训练集模块

### 数据版本概览

| 数据版本 | Local train | Local val | 用途 | 结论 |
| --- | ---: | ---: | --- | --- |
| 早期 local-96 数据 | 2410 | 643 | 最早 local baseline | 数据较宽泛，后续不作为主模型 |
| local-64-filtered v1 | 640 | 166 | 64px filtered local baseline | 形态不足，未入选 |
| local-80-filtered v1 | 446 | 106 | 当前 local 主数据 | dense-resume、v3 都基于此数据 |
| local-80-filtered v2 | 408 | 106 | 去掉平滑/近重复 patch 后的新数据 | val loss 更好，但采样质量不佳 |

### local-80-filtered v2 数据过滤细节

原始 train patch 数为 `446`。

过滤后：

- 保留 train patch：`408`
- 保留 val patch：`106`
- 删除最平滑 patch：`36`
- 删除近重复额外 patch：`2`
- 平滑过滤阈值：std `< 0.018`

结论：

- v2 的目标是降低平滑 patch 和近重复 patch 带来的记忆风险。
- 实际结果是 validation loss 很好，但采样分布和形态变差。
- 因此单纯删平滑/近重复 patch 不足以解决 local 生成问题。

---

## 模块 3：采样器模块

### 核心结论

DDIM 对当前医学灰度 patch 过度加噪，尤其是 local 分支非常明显。正式比较时必须使用 DDPM1000。

### Local-96 上的 DDIM100 vs DDPM1000

| 采样器 | CDF L1 | Spectrum MAE | Laplacian shift | HF shift | Bright spots mean | 风险 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| DDIM100 | 22.58 | 6.098 | 768.7 | 120.9 | 0.25 | P0/R0/M0 |
| DDPM1000 | 12.88 | 1.471 | 2.811 | 0.574 | 1.828 | P0/R0/M0 |

判断：

- DDIM100 的 Laplacian 和高频偏移极端异常。
- DDPM1000 明显更接近验证集。
- 后续 global/local 正式结论都以 DDPM1000 为准。

---

## 模块 4：Global 分支实验记录

### 4.1 Global-256 训练

训练设置：

- 图像尺寸：256
- 分支类型：global
- diffusion steps：1000
- 训练到 step 50k
- 最低验证 loss：`0.00198051`，出现在 step `47k`
- 最终选用：step `50k`

选择 step 50k 的原因：

- step 50k 在 DDPM1000 采样下稳定。
- n=256 评估中强度、频谱、高频、Laplacian 都接近验证集。
- 无重复风险，无记忆风险。

### 4.2 Global 采样器和 step 对比

| 模型 | n | 采样器 | CDF L1 | Spectrum MAE | Laplacian z | HF z | Memorization | 结论 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| global 45k | 64 | DDIM100 | 17.772 | 7.072 | 2011.88 | 113.48 | 0 | 拒绝，过噪 |
| global 50k | 64 | DDIM100 | 17.329 | 6.681 | 1538.85 | 88.25 | 0 | 拒绝，过噪 |
| global 50k | 64 | DDIM250 | 16.149 | 6.713 | 1481.20 | 99.40 | 0 | 拒绝，过噪 |
| global 50k | 64 | DDIM500 | 16.272 | 6.713 | 1480.50 | 99.57 | 0 | 拒绝，过噪 |
| global 50k | 64 | DDPM1000 | 7.168 | 0.422 | -0.015 | 0.088 | 0 | 可用 |
| global 50k | 256 | DDPM1000 + rejection | 5.425 | 0.402 | -0.034 | 0.015 | 0 | 当前最佳 global |

### 4.3 Global 最终 n=256 指标

| 指标 | 生成均值 | 验证集均值 | Robust shift |
| --- | ---: | ---: | ---: |
| intensity_mean | 0.451308 | 0.445669 | -0.00462 |
| intensity_std | 0.055854 | 0.066999 | -0.04160 |
| laplacian_variance | 0.000481 | 0.000513 | -0.03450 |
| high_frequency_ratio | 0.000969 | 0.001894 | 0.01479 |

分布距离：

- CDF L1：`5.425`
- Spectrum MAE：`0.402`

风险：

- periodic：`0`
- repetition：`0`
- memorization：`0`

结论：

- Global 50k + DDPM1000 + rejection 是当前稳定 global 分支。
- 后续主要改进重点应放在 local。

## 模块 9：当前模型排名

### Global 排名

1. global-256 step 50k + DDPM1000 + rejection  
   当前最佳 global。n=256 稳定，无重复和记忆风险。

2. global-256 DDIM100/250/500  
   全部拒绝。Laplacian/HF 极端偏高。

### Local 排名

1. local-80-v3b step 32k + DDPM1000 + rejection sampling  
   当前 Local 主候选。n=256：CDF L1 `7.892`，Spectrum MAE `0.851`，Laplacian z `1.927`，memorization `0/256`，repetition `0/256`。缺点是 morphology 仍偏碎。

2. local-80-filtered-dense-resume step 30k + DDPM1000  
   当前最稳的无 rejection local。morphology 最好，但 memorization `12/256` 仍偏高。

3. local-80-v3b step 32k + DDPM1000 direct  
   分布质量很好，但 memorization `19/256`、repetition `5/256`，不建议直接使用。

4. local-80-v3-linear step 32k + DDPM1000  
   memorization 降到 `8/256`，但 Laplacian 和 morphology 变差。

5. original local-80-filtered step 30k + DDPM1000  
   可作为 baseline，但 memorization `20/256` 太高。

6. local-80-filtered-v2  
   validation loss 很好，但 n=256 采样结果不支持替换。

7. local-64 / local-96 系列  
   早期 baseline，不作为当前候选。

---

## 模块 10：论文准备度判断

### 当前准备度估计

| 部分 | 准备度 | 原因 |
| --- | ---: | --- |
| Global branch | 85-90% | 分布稳定，n=256 无重复/记忆风险 |
| Local branch | 65-75% | v3b + rejection 已解决当前记忆风险，但形态碎片化仍明显 |
| 整体模型 | 70-75% | global 可用，local 主候选已成形，但还缺外部 baseline、下游任务和人工复核 |

### Local 论文级目标

| 指标 | 当前 Local 主候选 | 理想投稿前目标 | 差距 |
| --- | ---: | ---: | --- |
| CDF L1 | 7.892 | <= 6.5，最好 <= 6 | 还需下降 |
| Spectrum MAE | 0.851 | <= 0.6-0.7 | 还需下降 |
| Laplacian z | 1.927 | <= 1.0，最好 <= 0.8 | 还需下降 |
| Memorization | 0/256 | <= 2/256，最好 0 | 已达当前目标 |
| Generated components | 907 vs 426 | 误差 <= 10-15% | 明显偏多 |
| Border touching | 142/256 | <= 20-25/256 | 明显偏多 |

### 论文还缺的证据

1. Baseline 对比  
   至少需要和 2-3 个生成方法或强 baseline 比较。

2. 下游任务验证  
   需要证明合成数据能提升分类、检测或分割指标，例如 AUC、F1、敏感性等。

3. 隐私和近邻评估  
   需要更严格 nearest-neighbor、memorization、训练样本相似度审查。

4. 人工影像复核  
   最好有盲评或专家可读性评估。

---

## 模块 11：下一步实验建议

### 11.1 v3b 后续确认

v3b + rejection 已经达到核心筛查目标，但还需要确认稳健性：

1. 独立 seed 复核  
   用至少 2 个新 seed 重复 candidate pool + rejection，确认 memorization `0/256` 不是 seed 偶然。

2. 固定规则化 rejection sampler  
   把当前手动 rejection 规则整理成稳定脚本，输入 candidate pool，输出筛选后样本和完整 metadata。

3. v3b ablation  
   拆分 patient-balanced、dropout、weight decay、弱 contrast 的贡献，确认是哪一项主要降低记忆，哪一项主要影响 Laplacian。

### 11.2 morphology 方向

当前最大问题已经从 memorization 转移到 morphology：

- generated components 仍过多。
- border touching 明显偏高。
- local lesion/bright component 更碎。

建议优先排查 patch 提取：

- lesion 靠边 patch 是否过多。
- mask 是否过粗，是否经常覆盖整个 patch。
- patient/case 重复是否让某些局部模式过度出现。
- 是否需要用 lesion center / bbox margin 重新裁剪 local patch。

### 11.3 架构方向

如果 patch 提取修正后仍不能解决 morphology，则下一步应考虑 conditional local：

- 用 lesion size / foreground_pixels 做粗条件。
- 或用 mask/局部结构条件控制生成。
- 这比继续无条件过滤数据更有希望解决碎片化和形态不稳定问题。

---

## 模块 12：最终保留信息

### 当前应保留的模型标识

| 用途 | 模型标识 |
| --- | --- |
| best global | global-256 step 50k + rejection |
| current local main candidate | local-80-v3b step 32k + DDPM1000 + rejection |
| conservative local baseline | local-80-filtered-dense-resume step 30k |
| local baseline | original local-80-filtered step 30k |
| low-memory diagnostic | local-80-v3-linear step 32k |
| v2 diagnostic | local-80-filtered-v2 step 26k / 29k |

### 当前不建议作为主结果的模型

- local-96：早期 baseline。
- local-64-filtered：形态不够。
- local-64-relaxed-v2：形态不够。
- local-80-filtered-v2：validation loss 好但生成质量不稳定。
- local-80-v3-linear：memorization 降低但 Laplacian/形态恶化。
- local-80-v3b direct：分布质量好，但 memorization 和 repetition 偏高，必须配合 rejection。

### 当前可写进论文草稿的阶段性发现

1. DDPM1000 对医学灰度 patch 明显优于 DDIM100/250/500。
2. Global 分支可稳定生成无病灶组织 patch。
3. Local 分支的 validation loss 不能单独作为模型选择标准。
4. 去除平滑/近重复 patch 可以改变训练 loss，但不一定改善采样质量。
5. Patient-balanced 和轻正则化可以降低 memorization，但若增强过强，会导致 Laplacian 和碎片化升高。
6. v3b 减弱增强后可以把 Laplacian 拉回到 `<= 2`，但 direct sampling 会使 memorization 回升。
7. v3b + rejection sampling 可以把当前 memorization 降到 `0/256`，同时保持 Laplacian `<= 2`。
8. 当前 local 的主要短板已经转向 morphology：components 和 border touching 明显偏高。

---

## 模块 13：3090 batch-size 速度测试

### 13.1 测试目的

确认 3090 24GB 显存下，调大 batch 是否能明显加速 local-v3b 训练或 DDPM1000 采样。

### 13.2 训练 batch 测试

设置：

- local-v3b 配置
- 只跑 `200` step
- 不做 validation
- 只比较 step time、显存和估算 samples/s

| Batch size | Mean step seconds | Max GPU memory | Estimated samples/s |
| ---: | ---: | ---: | ---: |
| 48 | 0.261 | 9.82 GiB | 183.6 |
| 64 | 0.329 | 12.91 GiB | 194.6 |
| 80 | 0.394 | 16.04 GiB | 203.2 |
| 96 | 0.467 | 19.15 GiB | 205.5 |

训练结论：

- batch `96` 可以放进 24GB 显存，但显存已经到约 `19.15 GiB`。
- 从 batch `48` 到 `96`，单位样本吞吐约提升 `12%`。
- 但同样 step 数下，wall time 会变长，因为每 step 更慢。
- 对 local 这种小数据集，大 batch 还可能降低随机性、提高 memorization 风险。
- 因此正式训练不建议仅为提速直接改大 batch；如果要做新训练，batch `64` 或 `80` 可以作为折中，但必须作为新变量记录，不能和旧实验直接公平比较。

### 13.3 DDPM1000 采样 batch 测试

设置：

- local-v3b 32k checkpoint
- DDPM1000
- 生成 `64` 张
- 只改变采样 batch size

| Batch size | 64 samples elapsed seconds | Samples/s |
| ---: | ---: | ---: |
| 16 | 152.7 | 0.419 |
| 32 | 144.7 | 0.442 |
| 48 | 143.6 | 0.446 |
| 64 | 138.8 | 0.461 |

采样结论：

- batch `64` 比 batch `16` 约快 `9%`。
- 加速存在，但不大；DDPM1000 的主要瓶颈仍是 1000 个 denoise step。
- 若追求严格复现实验，继续用旧 batch。
- 若后续只做新实验或大规模候选池，采样 batch 可以设为 `64`，但同一组比较必须保持 batch、seed、sampler、生成数量一致。

---

## 模块 14：v3b + rejection 稳定性、patch 审计和后续路线

### 14.1 两个新 seed 稳定性复核

目的：

确认 v3b + rejection 的 `memorization 0/256` 不是单个 seed 偶然。

固定设置：

- checkpoint：local-80-v3b step 32k
- sampler：DDPM1000
- candidate pool：`384`
- target output：`256`
- batch size：`16`
- rejection 规则：training nearest-neighbor suspicious + generated duplicate pair

复核结果：

| Seed | Rejected | Accepted | CDF L1 | Spectrum MAE | Laplacian z | Periodic | Repetition | Memorization | NN min | Border touching | Components/image |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4701 | 36 | 348 | 7.892 | 0.851 | 1.927 | 0 | 0 | 0 | 0.000296 | 142 | 3.543 |
| 5801 | 15 | 369 | 7.024 | 0.841 | 1.938 | 1 | 0 | 0 | 0.000297 | 88 | 2.566 |
| 6901 | 31 | 353 | 8.917 | 0.844 | 1.928 | 1 | 0 | 0 | 0.000298 | 165 | 3.480 |

结论：

- v3b + rejection 在 3 个 seed 上都保持 `memorization 0/256` 和 `repetition 0/256`。
- Laplacian z 稳定在 `1.93` 左右，符合 `<= 2.0` 的阶段目标。
- CDF L1 有 seed 波动，但整体仍在 dense-resume 附近或优于 dense-resume。
- morphology 有明显 seed 波动，尤其是 border touching。

### 14.2 正式 rejection sampler

已将手动 rejection 流程固化为正式脚本。

脚本功能：

- 输入 candidate pool、manifest、kind、target count。
- 自动计算 training nearest-neighbor suspicious。
- 自动计算 generated duplicate pair。
- 输出筛选后的样本、grid、metadata、rejected samples 和 rejection summary。
- metadata 记录 candidate count、target count、拒绝原因、NN 阈值和被选中样本来源。

基础 rejection 规则：

1. 剔除 training nearest-neighbor suspicious。
2. 剔除 generated duplicate pair 中的后一个样本。
3. 若剩余样本数不足 target count，则报错，不静默补样。

新增 morphology-aware 规则：

- 可选开启。
- 自动从真实 validation local patch 中计算 image-level morphology 阈值。
- 默认阈值：
  - component_count：真实 validation p95
  - border_count：真实 validation p95
  - nearest_offset：真实 validation p95
  - max_area：真实 validation p99
- 在 NN / duplicate rejection 后，再剔除超过这些形态阈值的样本。

### 14.3 Patch 提取和 border-touching 审计

Local patch manifest 审计结果：

| Split | Patches | Patients | Cases | Max patches/patient | Max patches/case |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 446 | 208 | 317 | 11 | 2 |
| val | 106 | 46 | 76 | 8 | 2 |

Mask 审计：

| Split | Mask touches border | Full-mask patches | Negative top/left |
| --- | ---: | ---: | ---: |
| train | 446/446 | 245/446 | 3 |
| val | 106/106 | 52/106 | 2 |

解释：

- 所有 local mask patch 都触碰 patch 边界。
- 约一半 patch 的 mask 几乎覆盖整个 80x80。
- 因此当前 CBIS ROI mask 很粗，不能直接当作精细病灶边界。
- 用 mask border-touching 判断生成质量是不可靠的。

真实 bright component 审计：

| Split | Median component count | p95 component count | Border-touching patches | Nearest component offset p50 | Nearest component offset p90 | Nearest component offset p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 1 | 11.75 | 129/446 | 0.707 | 2.828 | 20.161 |
| val | 2 | 14.5 | 40/106 | 0.707 | 2.236 | 34.208 |

解释：

- 多数 patch 的最近 bright component 位于中心附近。
- 但存在少数 off-center outlier，p95 offset 很大。
- 真实 validation 本身也有 border-touching bright component。
- 所以 border-touching 不是纯生成伪影，而是数据分布中已有的一部分。

重要修正：

以前直接比较 `generated components 907` 和 `real components 426` 容易误导，因为 real validation 只有 `106` 张，而 generated 是 `256` 张。更合理的比较应使用 components/image：

- real validation：`426 / 106 = 4.019`
- v3b + rejection seed 4701：`907 / 256 = 3.543`
- v3b + rejection seed 5801：`657 / 256 = 2.566`
- v3b + rejection seed 6901：`891 / 256 = 3.480`

因此 v3b 的 component 数并不是明显超过真实，而是 seed 间形态分布不够稳定。

### 14.4 Morphology-aware rejection 试验

在 3 个 seed 的 candidate pool 上，加入 morphology-aware rejection。

| Seed | Rejected | Accepted | CDF L1 | Spectrum MAE | Laplacian z | Periodic | Repetition | Memorization | Border touching | Components/image | Area p95 ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4701 | 73 | 311 | 8.877 | 0.843 | 1.851 | 0 | 0 | 0 | 73 | 2.293 | 0.910 |
| 5801 | 39 | 345 | 7.742 | 0.838 | 1.887 | 0 | 0 | 0 | 50 | 2.039 | 0.921 |
| 6901 | 70 | 314 | 8.428 | 0.844 | 1.887 | 1 | 0 | 0 | 60 | 2.137 | 0.747 |

与基础 rejection 相比：

- memorization 继续保持 `0/256`。
- repetition 继续保持 `0/256`。
- Laplacian 仍稳定在 `<= 2`。
- border-touching 明显下降：
  - seed 4701：`142 -> 73`
  - seed 5801：`88 -> 50`
  - seed 6901：`165 -> 60`
- components/image 更稳定，但略低于真实 validation。
- CDF L1 对 seed 4701 有所变差，但仍接近 dense-resume；seed 6901 反而改善。

### 14.5 当前路线决定

当前不建议马上重新裁剪 Local patch。

原因：

1. mask 本身非常粗，全部触边，约一半 full-mask；这说明 mask 不能直接作为细边界监督。
2. 多数真实 patch 的最近 bright component 已经在中心附近，说明裁剪主逻辑不是完全错误。
3. 真实 validation 也存在 border-touching component，不能把所有边界 component 当作伪影剔除。
4. morphology-aware rejection 已经能在不重训的情况下明显降低 border-touching，并保持 memorization 为 0。

当前推荐 Local 输出协议：

1. 用 local-80-v3b step 32k 生成 candidate pool。
2. 使用 DDPM1000。
3. candidate pool 至少 `384`，target output `256`。
4. 先做 NN / duplicate rejection。
5. 再做 morphology-aware rejection。
6. 所有输出必须保存完整 rejection metadata。

下一步再考虑重新裁剪 Local patch 的条件：

- morphology-aware rejection 在更多 seed 上不稳定。
- 下游任务或人工复核显示生成 patch 仍有明显边界伪影。
- 需要训练一个无后处理也能稳定输出的 Local 主模型。

如果进入重新裁剪阶段，优先使用现有 patch 生成代码中已经支持的参数：

- `local_min_bright_components > 0`
- `local_min_peak_contrast`
- `local_max_component_area`
- `local_max_center_offset`

目标是过滤掉 off-center outlier，而不是简单因为 mask 触边就删除 patch。

---

## 模块 15：生成分支定版后进入完整方法闭环验证

### 15.1 阶段判断

当前不再继续盲目训练 Global 或 Local。

更准确的阶段名称是：

> 生成分支定版，进入完整方法闭环验证。

原因：

- Global 和 Local 两个分支已经各自可用。
- 但完整方法还没有完成，因为尚未正式证明 Global-Local 融合 / rectification 有效。
- 也还没有完成和 copy-paste、local-only、real-only 等 baseline 的下游对比。

### 15.2 冻结生成协议

当前冻结版本：

| 分支 | 冻结版本 | 协议 |
| --- | --- | --- |
| Global | global-256-ddpm1000-reject-v1 | DDPM1000，candidate 320，final 256，NN/duplicate rejection |
| Local | local-80-v3b-reject-morph-v1 | DDPM1000，candidate 384，final 256，NN/duplicate/morphology-aware rejection |

Global 直接 n=256 结果：

- CDF L1：`9.533`
- Spectrum MAE：`0.379`
- Laplacian z：`-0.046`
- Repetition：`3/256`
- Memorization：`0/256`

因为 direct Global 出现 `3/256` repetition，所以最终 Global 也改成 candidate-level rejection：

- candidate：`320`
- rejected：`3`
- accepted：`317`
- final output：`256`

Global final 结果：

| CDF L1 | Spectrum MAE | HF z | Laplacian z | Periodic | Repetition | Memorization | NN min |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9.014 | 0.383 | -0.029 | -0.044 | 0 | 0 | 0 | 0.000276 |

### 15.3 最终生成质量总表

| Branch / protocol | CDF L1 | Spectrum MAE | HF z | Lap z | Periodic | Repetition | Memorization | NN min | Components/image | Border touching |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global final | 9.014 | 0.383 | -0.029 | -0.044 | 0 | 0 | 0 | 0.000276 | NA | NA |
| Local direct | 7.848 | 0.839 | 0.060 | 1.805 | 0 | 5 | 19 | 0.000107 | 3.602 | 144 |
| Local + NN rejection | 7.892 | 0.851 | 0.075 | 1.927 | 0 | 0 | 0 | 0.000296 | 3.543 | 142 |
| Local + NN + morphology rejection | 8.877 | 0.843 | 0.042 | 1.851 | 0 | 0 | 0 | 0.000296 | 2.293 | 73 |

解释：

- Global final 和 Local final 都满足 repetition/memorization 为 0 的阶段目标。
- Local direct 虽然分布指标好，但记忆风险不可接受。
- Local morphology-aware rejection 明显降低 border-touching，同时保持 Laplacian `<= 2`。

### 15.4 下一步：Global-Local 融合 / Rectification

需要构建的 synthetic dataset 版本：

| 版本 | 用途 |
| --- | --- |
| Real-only | 下游 baseline |
| Global-only synthetic | 背景质量控制 |
| Local-only synthetic | 病灶质量控制 |
| Copy-paste lesion | 传统增强 baseline |
| Global + Local simple insert | 简单融合 baseline |
| Global + Local rectification | 完整方法 |

最小闭环执行顺序：

1. 固定当前 Global/Local 协议。
2. 生成正式 Global-only 和 Local-only 样本集。
3. 实现 copy-paste lesion 和 Global + Local simple insert。
4. 实现第一版 Global-Local rectification。
5. 做最终生成质量总表。
6. 做小规模下游预实验。
7. 根据下游 FP/recall 决定是否回头修 morphology 或重新裁剪 Local patch。

### 15.5 阶段缺口与后续状态

进入该阶段时，主要缺口是还没有正式 Global-Local fusion / rectification 脚本。

因此当时的下一步工程任务不是继续训练，而是补 synthetic composition / rectification：

- 输入：Global final samples 和 Local final samples。
- 输出：composite image、mask/box、source ids、fusion metadata。
- baseline：copy-paste lesion、simple insert。
- full method：global-local rectification。

该缺口已经在模块 16 中完成第一版工程闭环：已实现 composition / rectification 脚本，生成三组合成样本，并完成融合质量评估。当前开放问题已从“是否能融合”转为“融合后的样本是否能提升下游 recall，同时不显著增加 FP/image”。

---

## 模块 16：Global-Local 融合样本与 Rectification v1

### 16.1 工程实现

已新增合成组合脚本，支持三种模式：

1. copy-paste lesion
2. Global + Local simple insert
3. Global-Local rectification v1

共同输出：

- composite image
- lesion mask
- support mask
- alpha mask
- bbox
- background source id
- local source id
- insertion location
- fusion mode
- metadata

融合时不使用粗 ROI mask 作为 lesion mask。原因是前面已经确认 local ROI mask 全部触边，且约一半为 full-mask。当前使用 bright-component mask，并经 dilation + feathering 得到 soft alpha。

### 16.2 生成的三组合成数据

| 数据集 | 数量 | 背景来源 | 病灶来源 | 作用 |
| --- | ---: | --- | --- | --- |
| Copy-paste lesion | 256 | real Global train patch | real Local train patch | 传统增强 baseline |
| Global + Local simple insert | 256 | Global final | Local final | 简单融合 baseline |
| Global-Local rectification v1 | 256 | Global final | Local final | 当前完整方法 v1 |

### 16.3 融合质量指标

| Dataset | Outside MAE | Boundary MAE | Boundary Lap shift | Lesion contrast | Components | Tissue violation | Repetition | Memorization |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Copy-paste lesion | 0.000000 | 0.005439 | 0.004511 | 0.174417 | 2.926 | 0.002424 | 268 | 245 |
| Simple insert | 0.000000 | 0.003468 | 0.004531 | 0.173224 | 2.137 | 0.000000 | 0 | 0 |
| Rectification v1 | 0.000000 | 0.001142 | 0.001886 | 0.169784 | 2.137 | 0.000000 | 0 | 0 |

### 16.4 结果解释

1. Mask 外保持：
   三组 outside MAE 均约为 `0`，说明当前组合流程没有污染 support mask 外背景。

2. Copy-paste：
   Copy-paste 使用真实 train Global 背景，因此 NN repetition/memorization 很高。这是传统增强 baseline 的预期结果，不应按生成模型隐私失败解释。

3. Simple insert：
   Simple insert 已经可以做到 repetition `0`、memorization `0`，病灶对比度与 copy-paste 接近，但边界 Laplacian shift 仍偏高。

4. Rectification v1：
   Rectification v1 在保持 lesion contrast 接近 simple insert 的同时，明显降低边界伪影：
   - Boundary MAE：`0.003468 -> 0.001142`
   - Boundary Lap shift：`0.004531 -> 0.001886`

### 16.5 当前判断

Rectification v1 已经形成最小闭环，且比 simple insert 有可量化的边界一致性优势。

下一步可以进入小规模下游预实验，而不是继续调生成分支。

最低下游对照组：

1. Real-only
2. Real + copy-paste lesion
3. Real + simple insert
4. Real + rectification v1

优先观察：

- Recall / sensitivity 是否提升
- FP/image 是否上升
- Normal patch false positive 是否增加

如果 rectification v1 提升 recall 但 FP/image 明显升高，则说明融合边界或 Local morphology 仍会诱导假阳性，需要回头修 fusion 或 morphology。

---

## 模块 17：小规模下游预实验 Patch Classification v1

### 17.1 实验目的

Global 和 Local 生成分支已经定版，rectification v1 也已经形成第一版融合闭环。

本模块验证一个最小下游问题：

> 合成病灶增强是否能提升真实验证集上的 lesion patch recall，同时不明显增加正常 patch false positive？

该实验不是最终检测器结果，而是进入完整下游验证前的 sanity check。

### 17.2 任务定义

采用 `80 x 80` patch-level 二分类：

- positive：Local lesion patch
- negative：Global normal background crop

验证集完全固定，四个组共享同一套真实验证集：

| 类型 | 数量 |
| --- | ---: |
| real Local val positive | 106 |
| real Global val normal crop | 992 |

训练集基础部分：

| 类型 | 数量 |
| --- | ---: |
| real Local train positive | 446 |
| real Global train normal crop | 3912 |

三组合成增强组额外加入 `256` 个 synthetic positive。除 synthetic positive 来源不同外，其余训练和验证设置完全一致。

### 17.3 固定训练设置

| 设置项 | 值 |
| --- | --- |
| 模型 | small CNN |
| seed | 9101 |
| steps | 800 |
| batch size | 64 |
| optimizer | AdamW |
| learning rate | 3e-4 |
| weight decay | 1e-4 |
| sampler | class-balanced WeightedRandomSampler |
| eval set | fixed real validation set |

### 17.4 结果

| Group | AUC | AP | Recall@0.5 | Normal FP@0.5 | Balanced Acc@0.5 | TP / FN | FP / TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Real-only | 0.9887 | 0.8161 | 0.9434 | 0.0242 | 0.9596 | 100 / 6 | 24 / 968 |
| Copy-paste | 0.9868 | 0.7954 | 1.0000 | 0.0393 | 0.9803 | 106 / 0 | 39 / 953 |
| Simple insert | 0.9887 | 0.8176 | 0.9434 | 0.0222 | 0.9606 | 100 / 6 | 22 / 970 |
| Rectification v1 | 0.9878 | 0.8116 | 0.9717 | 0.0252 | 0.9732 | 103 / 3 | 25 / 967 |

### 17.5 结果解释

1. Real-only 已经较强：
   AUC 为 `0.9887`，Recall@0.5 为 `0.9434`，Normal FP@0.5 为 `0.0242`。

2. Copy-paste：
   Recall@0.5 提升到 `1.0000`，但 Normal FP@0.5 升到 `0.0393`，AP 下降到 `0.7954`。说明 copy-paste 会让模型更敏感，但也更容易把正常 patch 判为阳性。

3. Simple insert：
   Normal FP@0.5 降到 `0.0222`，但 Recall@0.5 没有提升，仍为 `0.9434`。它比较安全，但对召回帮助有限。

4. Rectification v1：
   Recall@0.5 从 `0.9434` 提升到 `0.9717`，FN 从 `6` 降到 `3`，Normal FP@0.5 仅从 `0.0242` 小幅变为 `0.0252`。Balanced Acc@0.5 从 `0.9596` 提升到 `0.9732`。

### 17.6 当前判断

这轮小规模下游预实验支持 rectification v1 作为当前 Global-Local 完整方法主版本。

主要理由：

- 相比 Real-only，rectification v1 多找回 3 个真实阳性。
- 正常 patch false positive 几乎没有明显增加。
- 相比 copy-paste，rectification v1 不会明显牺牲特异性。
- 相比 simple insert，rectification v1 有更明确的 recall 增益。

当前还不能把它作为最终论文性能结论，因为只跑了一个 seed，且任务仍是 patch-level sanity check。

下一步应该做：

1. 增加至少 2 个 seed 复核该结论。
2. 如果趋势稳定，进入 256 patch / weak detection 验证，重点看 FP/image。
3. 如果多 seed 下 rectification v1 的 FP 明显上升，再回头修 fusion boundary 或 Local morphology rejection。

---

## 模块 18：多 Seed 复核与 256 Patch Weak Detection

### 18.1 多 Seed 复核目的

为了确认 seed 9101 的下游结果不是偶然现象，新增两个 seed 进行复核。

三个 seed 使用完全一致的训练设置：

- 同一 small CNN
- 同一 patch classification 任务
- 同一训练步数、batch size、optimizer、learning rate、weight decay
- 同一 class-balanced sampler
- 同一真实验证集
- 只改变 seed

### 18.2 Patch Classification 三 Seed 结果

| Group | AUC | AP | Recall@0.5 | Normal FP@0.5 | Balanced Acc@0.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real-only | 0.9869 +/- 0.0024 | 0.8001 +/- 0.0243 | 0.9623 +/- 0.0189 | 0.0329 +/- 0.0086 | 0.9647 +/- 0.0052 |
| Copy-paste | 0.9863 +/- 0.0020 | 0.7875 +/- 0.0267 | 0.9748 +/- 0.0357 | 0.0329 +/- 0.0056 | 0.9710 +/- 0.0161 |
| Simple insert | 0.9875 +/- 0.0013 | 0.8057 +/- 0.0126 | 0.9623 +/- 0.0189 | 0.0265 +/- 0.0041 | 0.9679 +/- 0.0074 |
| Rectification v1 | 0.9874 +/- 0.0009 | 0.8039 +/- 0.0123 | 0.9780 +/- 0.0054 | 0.0289 +/- 0.0035 | 0.9745 +/- 0.0014 |

### 18.3 多 Seed 判断

Rectification v1 的趋势稳定：

- Recall@0.5 平均最高，为 `0.9780`
- Normal FP@0.5 没有升高，均值为 `0.0289`
- Balanced Acc@0.5 最高，为 `0.9745`
- 标准差小于 copy-paste，稳定性更好

Copy-paste 的 recall 有一定提升，但波动较大，且 AP 均值最低。Simple insert 较安全，但 recall 没有提升。

因此，rectification v1 可以进入 256 patch / weak detection 检查。

### 18.4 Weak Detection 设置

使用三 seed 的 patch classifier 作为弱检测器，在 `256 x 256` patch 上滑窗：

| 项目 | 设置 |
| --- | --- |
| window size | 80 x 80 |
| stride | 32 |
| windows per image | 49 |
| threshold | 0.5 |
| normal set | real Global validation normal patches |
| positive diagnostic set | held-out composition seed 7201 |

### 18.5 Normal FP/Image

| Group | FP/image | Image FP rate |
| --- | ---: | ---: |
| Real-only | 1.3364 +/- 0.4790 | 0.2718 +/- 0.0600 |
| Copy-paste | 1.4345 +/- 0.4139 | 0.3085 +/- 0.0574 |
| Simple insert | 1.1966 +/- 0.2399 | 0.2681 +/- 0.0277 |
| Rectification v1 | 1.2433 +/- 0.1297 | 0.2789 +/- 0.0190 |

### 18.6 Held-out Rectification Positive 诊断

| Group | Lesion hit rate | Non-lesion FP/image |
| --- | ---: | ---: |
| Real-only | 0.8945 +/- 0.0488 | 0.2422 +/- 0.1040 |
| Copy-paste | 0.9401 +/- 0.0148 | 0.3490 +/- 0.1411 |
| Simple insert | 0.9414 +/- 0.0135 | 0.2227 +/- 0.0413 |
| Rectification v1 | 0.9388 +/- 0.0113 | 0.2578 +/- 0.0179 |

### 18.7 当前判断

Rectification v1 仍是当前主版本：

- patch classification 中 recall 和 balanced accuracy 最稳定。
- weak detection 中 lesion hit rate 明显高于 Real-only。
- normal FP/image 没有高于 Real-only，且低于 copy-paste。

但 weak detection 暴露出新问题：

> 80x80 patch classifier 直接滑窗到 256 patch 后，FP/image 仍在约 1.2 以上。

这说明后续重点不应回到生成分支盲目训练，而应转向下游检测阶段的候选控制：

1. 固定 rectification v1。
2. 加入候选合并、NMS 或 connected component filtering。
3. 直接在 image-level 控制 FP/image。
4. 报告 sensitivity at fixed FP/image，例如 0.5、1.0、2.0 FP/image。

---

## 模块 19：正式 FROC / Fixed-FP Sensitivity

### 19.1 阶段目的

上一阶段 weak detection 只统计了滑窗后的 FP/image，尚未形成正式检测评价。

本模块将 weak detection 推进为 FROC / fixed-FP sensitivity：

1. 80x80 滑窗产生候选框。
2. 候选框经过 NMS 合并。
3. 阈值只根据 real normal validation patches 设定。
4. 在固定 FP/image 下报告 sensitivity。

这一步的目标是验证：

> Rectification v1 是否在检测式评价下仍然优于 Real-only，并且是否能与 copy-paste、simple insert 形成清楚对照。

### 19.2 固定评估设置

| 项目 | 设置 |
| --- | --- |
| 输入图 | 256x256 patch |
| window | 80x80 |
| stride | 32 |
| NMS IoU | 0.3 |
| FP targets | 0.5、1.0、2.0 FP/image |
| normal set | real Global validation normal patches |
| positive set | held-out composition seed |
| hit definition | NMS candidate 与 lesion mask 有重叠 |
| seeds | 9101、9201、9301 |

当前没有真实 256x256 lesion-level validation patch，因此 positive set 使用 held-out synthetic composition。该评价可以证明方法闭环，但不能替代最终真实检测集。

### 19.3 Held-out Rectification Positive 上的 Fixed-FP Sensitivity

| Group | 0.5 FP/image | 1.0 FP/image | 2.0 FP/image |
| --- | ---: | ---: | ---: |
| Real-only | 0.8854 +/- 0.0081 | 0.9531 +/- 0.0039 | 0.9753 +/- 0.0098 |
| Copy-paste | 0.9206 +/- 0.0137 | 0.9792 +/- 0.0060 | 0.9948 +/- 0.0023 |
| Simple insert | 0.9336 +/- 0.0103 | 0.9753 +/- 0.0081 | 0.9883 +/- 0.0039 |
| Rectification v1 | 0.9297 +/- 0.0039 | 0.9753 +/- 0.0060 | 0.9935 +/- 0.0081 |

### 19.4 相对 Real-only 的提升

| Group | 0.5 FP/image | 1.0 FP/image | 2.0 FP/image |
| --- | ---: | ---: | ---: |
| Copy-paste | +0.0352 | +0.0260 | +0.0195 |
| Simple insert | +0.0482 | +0.0221 | +0.0130 |
| Rectification v1 | +0.0443 | +0.0221 | +0.0182 |

### 19.5 结果解释

1. 三种增强都优于 Real-only：
   在 fixed-FP sensitivity 上，copy-paste、simple insert、rectification v1 均高于 Real-only。

2. Rectification v1 不是每个 FP 点绝对第一：
   在 0.5 FP/image 下，simple insert 略高；在 1.0 和 2.0 FP/image 下，copy-paste 略高。

3. Rectification v1 仍是当前主版本：
   结合前面的 patch classification、多 seed 稳定性和 weak detection normal FP/image，rectification v1 的综合表现最稳。它相比 copy-paste 更少引入 normal FP 风险，相比 simple insert 有更完整的 Global-Local 方法逻辑。

4. FROC 结果证明方向成立：
   Rectification v1 在 0.5、1.0、2.0 FP/image 下均超过 Real-only，说明它不只是 patch-level 指标好，在检测式评价下也有收益。

### 19.6 当前阶段结论

当前可以明确：

> 生成分支已经定版，Global-Local rectification v1 是当前完整方法主版本；后续重点是完善正式下游检测评价，而不是继续盲目训练生成模型。

下一步建议：

1. 若数据允许，构建真实 256x256 lesion-level validation patches。
2. 继续完善 NMS / connected component filtering。
3. 输出最终 FROC curve。
4. 形成论文实验表：Real-only、copy-paste、simple insert、rectification v1 在 fixed FP/image 下的 sensitivity。

---

## 模块 20：真实 Lesion-level FROC 决策

### 20.1 实验目的

前面的 FROC positive set 主要来自 held-out synthetic composition。为了判断当前方法能否成为最终实验主结果，本模块构建真实 lesion-level 256x256 validation positive set，并重新进行 fixed-FP FROC。

当前阶段原则：

- 生成分支冻结。
- 融合方法先冻结。
- 用真实 lesion-level FROC 决定 rectification v1 是否足够作为最终主结果。

### 20.2 真实 Lesion-level Positive Set

从真实 validation annotations 构建 256x256 lesion-level patch：

| 项目 | 数量 |
| --- | ---: |
| lesion-level positives | 322 |
| patients | 121 |
| BENIGN | 106 |
| BENIGN_WITHOUT_CALLBACK | 116 |
| MALIGNANT | 100 |

说明：CBIS ROI mask 较粗，部分 patch 的 ROI mask 会触边甚至覆盖整张 patch。因此该实验是 ROI-level FROC，不是微钙化点级 FROC。

### 20.3 Overall Real Lesion-level FROC

| Group | 0.5 FP/image | 1.0 FP/image | 2.0 FP/image |
| --- | ---: | ---: | ---: |
| Real-only | 0.3478 +/- 0.0482 | 0.6087 +/- 0.0234 | 0.7474 +/- 0.0335 |
| Copy-paste | 0.4607 +/- 0.0448 | 0.6687 +/- 0.0177 | 0.7971 +/- 0.0280 |
| Simple insert | 0.4689 +/- 0.0204 | 0.6718 +/- 0.0319 | 0.7816 +/- 0.0237 |
| Rectification v1 | 0.4327 +/- 0.0506 | 0.6366 +/- 0.0194 | 0.7671 +/- 0.0082 |

### 20.4 Malignant 子集

| Group | 0.5 FP/image | 1.0 FP/image | 2.0 FP/image |
| --- | ---: | ---: | ---: |
| Real-only | 0.2333 | 0.4467 | 0.6233 |
| Copy-paste | 0.2733 | 0.4867 | 0.6667 |
| Simple insert | 0.3133 | 0.5233 | 0.6833 |
| Rectification v1 | 0.2700 | 0.4533 | 0.6333 |

### 20.5 决策结论

真实 lesion-level FROC 支持两个结论：

1. 合成增强整体有效：
   copy-paste、simple insert、rectification v1 均高于 Real-only。

2. Rectification v1 还不能作为最终最强主结果：
   rectification v1 虽然高于 Real-only，但低于 simple insert 和 copy-paste。尤其在 malignant 子集上，simple insert 明显更强。

因此当前不能直接写：

> Rectification v1 是最终最佳方法。

更准确的阶段结论是：

> Rectification v1 证明 Global-Local 完整方法可行，但当前 image-space rectification v1 在真实 lesion-level FROC 上还没有超过强 baseline，因此需要进一步改进 lesion signal preservation 或检测后处理，才能作为论文最终主结果。

### 20.6 下一步方向

下一步不需要回到 Global / Local 生成模型训练。

优先方向：

1. 分析 rectification v1 是否削弱病灶高频或 contrast。
2. 做一个小规模 rectification-v2 fusion ablation，增强 lesion residual 保留。
3. 继续保留 simple insert 作为强 baseline。
4. 如果 v2 仍不能超过 simple insert，则论文主结果应改成“合成增强有效”，而不是强行宣称 rectification 最优。

---

## 模块 21：Rectification v2 小消融

### 21.1 背景

真实 lesion-level FROC 显示，Rectification v1 高于 Real-only，但弱于 simple insert 和 copy-paste。

因此本轮不再训练 Global / Local，而是在 fusion 层做小消融，目标是：

> 只修边界，保留 lesion core 的高频和对比度。

### 21.2 v2 版本

| Method | 设计 |
| --- | --- |
| Rectification v2-a | boundary-only rectification，只在边界 ring 做低频平滑，保留 lesion core |
| Rectification v2-d | simple insert + boundary cleanup，以 simple insert 为主体，只做轻量边界 cleanup |

### 21.3 Fusion Quality

| Method | Boundary MAE | Boundary Lap | Contrast | Peak contrast | Lesion Lap | Lesion HF | Rep | Mem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Simple insert | 0.003468 | 0.004531 | 0.173224 | 0.258860 | 0.256930 | 0.088696 | 0 | 0 |
| Rectification v1 | 0.001142 | 0.001886 | 0.169784 | 0.263757 | 0.275514 | 0.092791 | 0 | 0 |
| Rectification v2-a | 0.003323 | 0.003257 | 0.173125 | 0.258760 | 0.256930 | 0.087720 | 0 | 0 |
| Rectification v2-d | 0.003562 | 0.004680 | 0.173163 | 0.258799 | 0.256930 | 0.088450 | 0 | 0 |

v2-a 能降低 Boundary Lap，同时基本保留 lesion signal。v2-d 几乎完全保留 simple insert 的 lesion signal，但边界改善不明显。

### 21.4 Seed 9101 快筛

| Method | 0.5 FP/image | 1.0 FP/image | 2.0 FP/image |
| --- | ---: | ---: | ---: |
| Simple insert | 0.4907 | 0.6988 | 0.8075 |
| Rectification v1 | 0.4907 | 0.6584 | 0.7733 |
| Rectification v2-a | 0.4907 | 0.6584 | 0.7919 |
| Rectification v2-d | 0.5000 | 0.6894 | 0.8261 |

v2-d 有继续复核价值；v2-a 没有明显超过 simple insert 或 v1，因此不继续扩大。

### 21.5 v2-d 三 Seed 真实 Lesion-level FROC

| Group | 0.5 FP/image | 1.0 FP/image | 2.0 FP/image |
| --- | ---: | ---: | ---: |
| Real-only | 0.3478 +/- 0.0482 | 0.6087 +/- 0.0234 | 0.7474 +/- 0.0335 |
| Copy-paste | 0.4607 +/- 0.0448 | 0.6687 +/- 0.0177 | 0.7971 +/- 0.0280 |
| Simple insert | 0.4689 +/- 0.0204 | 0.6718 +/- 0.0319 | 0.7816 +/- 0.0237 |
| Rectification v1 | 0.4327 +/- 0.0506 | 0.6366 +/- 0.0194 | 0.7671 +/- 0.0082 |
| Rectification v2-d | 0.4648 +/- 0.0319 | 0.6667 +/- 0.0271 | 0.7857 +/- 0.0350 |

### 21.6 Malignant 子集

| Group | 0.5 FP/image | 1.0 FP/image | 2.0 FP/image |
| --- | ---: | ---: | ---: |
| Real-only | 0.2333 | 0.4467 | 0.6233 |
| Copy-paste | 0.2733 | 0.4867 | 0.6667 |
| Simple insert | 0.3133 | 0.5233 | 0.6833 |
| Rectification v1 | 0.2700 | 0.4533 | 0.6333 |
| Rectification v2-d | 0.3167 | 0.5067 | 0.6833 |

### 21.7 当前判断

Rectification v2-d 明显修复了 v1 的问题：

- overall 三个 FP 点均高于 v1。
- 0.5 和 1.0 FP/image 接近 simple insert。
- 2.0 FP/image 略高于 simple insert。
- malignant 0.5 FP/image 略高于 simple insert，2.0 FP/image 与 simple insert 持平。

但 v2-d 仍不能说全面超过 simple insert。最稳的结论是：

> Rectification v2-d 证明“保留 lesion signal、只做轻量边界 cleanup”的方向有效，已经把 rectification 从 v1 的落后状态拉回到接近 strong simple-insert baseline；但目前还不足以宣称 rectification 显著优于 simple insert。

下一步如果继续优化，应只做很小的参数消融：

1. boundary cleanup 权重
2. boundary ring 宽度
3. NMS IoU / threshold calibration

不建议回到生成模型训练。

---

## 模块 22：Rectification v2-d 参数小消融

### 22.1 实验目的

当前阶段不再训练 Global / Local，也不改 downstream model。

本模块只对 `rectification_v2_d` 做两个参数的小网格：

- boundary cleanup weight
- boundary ring width

目标是验证是否能在保持 lesion core 高频和 contrast 的前提下，降低 simple insert 的边界伪影，并在真实 lesion-level FROC 上达到或略超 simple insert。

### 22.2 参数网格

| Version | cleanup_weight | ring_width |
| --- | ---: | ---: |
| v2d_w025_r3 | 0.25 | 3 |
| v2d_w025_r5 | 0.25 | 5 |
| v2d_w050_r3 | 0.50 | 3 |
| v2d_w050_r5 | 0.50 | 5 |
| v2d_w075_r3 | 0.75 | 3 |
| v2d_w075_r5 | 0.75 | 5 |

### 22.3 Fusion Quality

| Method | Boundary MAE | Boundary Lap | Contrast | Peak | Lesion Lap | Lesion HF | Rep | Mem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Simple insert | 0.003468 | 0.004531 | 0.173224 | 0.258860 | 0.256930 | 0.088696 | 0 | 0 |
| Current v2-d | 0.003562 | 0.004680 | 0.173163 | 0.258799 | 0.256930 | 0.088450 | 0 | 0 |
| v2d_w025_r3 | 0.003452 | 0.004387 | 0.173186 | 0.258822 | 0.256930 | 0.088490 | 0 | 0 |
| v2d_w025_r5 | 0.003438 | 0.004214 | 0.173163 | 0.258799 | 0.256930 | 0.088490 | 0 | 0 |
| v2d_w050_r3 | 0.003439 | 0.004262 | 0.173163 | 0.258799 | 0.256930 | 0.088298 | 0 | 0 |
| v2d_w050_r5 | 0.003419 | 0.003996 | 0.173132 | 0.258768 | 0.256930 | 0.088298 | 0 | 0 |
| v2d_w075_r3 | 0.003428 | 0.004171 | 0.173155 | 0.258791 | 0.256930 | 0.088098 | 0 | 0 |
| v2d_w075_r5 | 0.003409 | 0.003883 | 0.173110 | 0.258745 | 0.256930 | 0.088098 | 0 | 0 |

六个参数版本都比 simple insert 的 Boundary MAE / Boundary Lap 更低，同时 lesion contrast 和 lesion HF 只有轻微下降，Rep/Mem 均为 0。

### 22.4 Seed 9101 筛选

| Group | 0.5 FP/image | 1.0 FP/image | 2.0 FP/image | Average |
| --- | ---: | ---: | ---: | ---: |
| Simple insert | 0.4907 | 0.6988 | 0.8075 | 0.6656 |
| Current v2-d | 0.5000 | 0.6894 | 0.8261 | 0.6718 |
| v2d_w025_r3 | 0.4969 | 0.6677 | 0.7764 | 0.6470 |
| v2d_w025_r5 | 0.5124 | 0.6801 | 0.7981 | 0.6636 |
| v2d_w050_r3 | 0.5093 | 0.6801 | 0.7950 | 0.6615 |
| v2d_w050_r5 | 0.5217 | 0.6832 | 0.8075 | 0.6708 |
| v2d_w075_r3 | 0.4907 | 0.6801 | 0.8106 | 0.6605 |
| v2d_w075_r5 | 0.5155 | 0.6832 | 0.7950 | 0.6646 |

### 22.5 Best Candidate

按筛选规则，`v2d_w050_r5` 是最合适的参数候选：

- Overall 0.5 FP/image 高于 simple insert。
- Overall 2.0 FP/image 与 simple insert 持平。
- Malignant 0.5 FP/image 不低于 simple insert。
- Boundary MAE 和 Boundary Lap 均低于 simple insert。
- Lesion contrast / lesion HF 未明显下降。
- Rep=0、Mem=0。

因此将 `cleanup_weight=0.50, ring_width=5` 记为 `rectification_v2_d_best_candidate`。

### 22.6 Best Candidate 三 Seed 结果

| Group | 0.5 FP/image | 1.0 FP/image | 2.0 FP/image | Average |
| --- | ---: | ---: | ---: | ---: |
| Real-only | 0.3478 +/- 0.0482 | 0.6087 +/- 0.0234 | 0.7474 +/- 0.0335 | 0.5680 |
| Copy-paste | 0.4607 +/- 0.0448 | 0.6687 +/- 0.0177 | 0.7971 +/- 0.0280 | 0.6422 |
| Simple insert | 0.4689 +/- 0.0204 | 0.6718 +/- 0.0319 | 0.7816 +/- 0.0237 | 0.6408 |
| Rectification v1 | 0.4327 +/- 0.0506 | 0.6366 +/- 0.0194 | 0.7671 +/- 0.0082 | 0.6121 |
| Current v2-d | 0.4648 +/- 0.0319 | 0.6667 +/- 0.0271 | 0.7857 +/- 0.0350 | 0.6391 |
| v2d_w050_r5 | 0.4700 +/- 0.0465 | 0.6553 +/- 0.0280 | 0.7795 +/- 0.0280 | 0.6349 |

### 22.7 最终判断

本轮没有找到稳定超过 simple insert 的 v2-d 参数版本。

`v2d_w050_r5` 做到了：

- FROC 接近 simple insert。
- 0.5 FP/image 略高于 simple insert。
- 1.0 和 2.0 FP/image 略低于 simple insert。
- 边界质量优于 simple insert。
- lesion signal 基本保留。

因此它可以作为 `rectification_v2_d_best_candidate`，但不能宣称优于 simple insert。

当前更稳的论文结论是：

> Simple insert remains the strongest practical composition baseline. Rectification v2-d best candidate achieves comparable detection sensitivity with lower boundary artifacts, so rectification should be presented as a boundary-aware mechanism rather than as a clearly superior detector-enhancing method.

### 22.8 下一步

不建议继续扩大 v2-d 参数搜索。

后续应进入论文结果整理：

1. 主表保留 Real-only、copy-paste、simple insert、rectification v1、current v2-d、v2d_w050_r5。
2. 参数网格作为 ablation 附表。
3. 论文表述强调合成增强有效，simple insert 是 strongest practical baseline，rectification 提供边界质量改善但 FROC 没有稳定超过 simple insert。

---

## 模块 23：最终结果收口

### 23.1 阶段定位

当前阶段进入最终结果收口，不再训练 Global / Local，不再扩大 `rectification_v2_d` 参数网格，也不修改 downstream CNN。

本模块只整理最终主表、明确论文结论，并给出后续唯一可选的 low-data 协议。

### 23.2 Final Main Result Table

| Group | 0.5 FP/image | 1.0 FP/image | 2.0 FP/image | Average | Boundary MAE | Boundary Lap | Contrast | Lesion HF | Rep | Mem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Real-only | 0.3478 +/- 0.0482 | 0.6087 +/- 0.0234 | 0.7474 +/- 0.0335 | 0.5680 +/- 0.0344 | NA | NA | NA | NA | NA | NA |
| Copy-paste | 0.4607 +/- 0.0448 | 0.6687 +/- 0.0177 | 0.7971 +/- 0.0280 | 0.6422 +/- 0.0229 | 0.005439 | 0.004511 | 0.174417 | 0.075360 | 268 | 245 |
| Simple insert | 0.4689 +/- 0.0204 | 0.6718 +/- 0.0319 | 0.7816 +/- 0.0237 | 0.6408 +/- 0.0227 | 0.003468 | 0.004531 | 0.173224 | 0.088696 | 0 | 0 |
| Rectification v1 | 0.4327 +/- 0.0506 | 0.6366 +/- 0.0194 | 0.7671 +/- 0.0082 | 0.6121 +/- 0.0254 | 0.001142 | 0.001886 | 0.169784 | 0.092791 | 0 | 0 |
| Rectification v2-d current | 0.4648 +/- 0.0319 | 0.6667 +/- 0.0271 | 0.7857 +/- 0.0350 | 0.6391 +/- 0.0300 | 0.003562 | 0.004680 | 0.173163 | 0.088450 | 0 | 0 |
| Rectification v2-d best: v2d_w050_r5 | 0.4700 +/- 0.0465 | 0.6553 +/- 0.0280 | 0.7795 +/- 0.0280 | 0.6349 +/- 0.0339 | 0.003419 | 0.003996 | 0.173132 | 0.088298 | 0 | 0 |

### 23.3 最终判断

`simple_insert` 仍然是当前最强 practical composition baseline。

`rectification_v2_d_best` 即 `v2d_w050_r5` 做到了 comparable detection sensitivity with lower boundary artifacts：0.5 FP/image 与 simple insert 基本持平且略高，Boundary MAE 和 Boundary Lap 均更低，lesion contrast / lesion HF 基本保留，Rep/Mem 为 0。

但 `rectification_v2_d_best` 没有在真实 lesion-level FROC 上稳定超过 simple insert：1.0 和 2.0 FP/image 略低，average sensitivity 也略低。因此不能把 rectification 写成最终检测性能最强方法。

更稳的论文表述是：

> Simple insert remains the strongest practical composition baseline. Rectification v2-d best provides comparable detection sensitivity with lower boundary artifacts, but rectification does not yet consistently outperform simple insert on real lesion-level FROC.

### 23.4 后续实验边界

不继续做 v2-d 参数调参，不回到 Global / Local 训练。

如果后续继续实验，只做 low-data 协议：

| Setting | Positive fraction | Groups |
| --- | ---: | --- |
| Low-data 25% | 25% positives | Real-only, Simple insert, Rectification v2-d best |
| Low-data 50% | 50% positives | Real-only, Simple insert, Rectification v2-d best |
| Full-data 100% | 100% positives | 复用当前已有结果 |

low-data 的目的不是继续证明 rectification 一定超过 simple insert，而是判断 synthetic augmentation 在真实 positive 标注减少时是否更有价值。

### 23.5 输出文件

- `final_results_summary_v1.md`
- `final_main_table.csv`
- `low_data_protocol_plan_v1.md`

这些文件用于论文主结果整理和后续低样本实验设计。

---

## 模块 24：Signal-preserving Rectification v3

### 24.1 阶段定位

上一轮 `rectification_v2_d` 没有稳定超过 simple insert，因此本轮进入 `signal-preserving rectification v3`。

本轮严格固定以下内容：

- 不训练 Global / Local。
- 不修改 downstream CNN。
- 不扩大 v2-d 参数网格。
- Global protocol 仍为 `global-256-ddpm1000-reject-v1`。
- Local protocol 仍为 `local-80-v3b-reject-morph-v1`。
- downstream training seed 先用 9101 筛选，候选再补 9201 / 9301。
- training steps 固定 800。
- FROC 使用同一 real lesion-level validation set、80x80 window、stride 32、NMS IoU 0.3。
- threshold 仍只用 real normal validation 定。

### 24.2 新增版本

新增 4 个 generated-background v3：

| Version | 设计 |
| --- | --- |
| `v3_a_core_preserve` | lesion core 保留 simple insert，只清理 boundary ring |
| `v3_b_contrast_restore` | v3_a + lesion contrast restoration |
| `v3_c_hf_restore` | v3_a + lesion high-frequency residual restoration |
| `v3_d_contrast_hf_restore` | v3_a + contrast + HF restoration |

新增 2 个 real-background diagnostic 版本：

| Version | 设计 |
| --- | --- |
| `realbg_local_v3_a` | real train negative background + generated local lesion + boundary cleanup |
| `realbg_local_v3_d` | real train negative background + generated local lesion + contrast/HF restoration |

新增 1 个 mixed augmentation 版本：

| Version | 设计 |
| --- | --- |
| `mixed_simple_v3` | 总 synthetic 数量不变，128 simple insert + 128 best v3_d |

注意：`mixed_simple_v3` 避免使用同 index 的 simple / v3_d 成对样本，否则会产生近重复。最终采用 simple insert 的前 128 个样本和 v3_d 的后 128 个样本，Rep/Mem 为 0。

### 24.3 融合质量

| Group | Boundary MAE | Boundary Lap | Contrast | HF mean | Rep | Mem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Simple insert | 0.003468 | 0.004531 | 0.173224 | 0.088696 | 0 | 0 |
| v3_a_core_preserve | 0.003421 | 0.003968 | 0.173132 | 0.086364 | 0 | 0 |
| v3_b_contrast_restore | 0.003422 | 0.003971 | 0.173785 | 0.086779 | 0 | 0 |
| v3_c_hf_restore | 0.003426 | 0.003984 | 0.191422 | 0.099194 | 0 | 0 |
| v3_d_contrast_hf_restore | 0.003426 | 0.003985 | 0.191124 | 0.098865 | 0 | 0 |
| mixed_simple_v3 | 0.003447 | 0.004263 | 0.182329 | 0.093734 | 0 | 0 |
| realbg_local_v3_a | 0.002817 | 0.003675 | 0.155393 | 0.080833 | 306 | 255 |
| realbg_local_v3_d | 0.002822 | 0.003691 | 0.172271 | 0.092766 | 306 | 255 |

质量判断：

- `v3_d_contrast_hf_restore` 和 `mixed_simple_v3` 同时满足 boundary MAE/Lap 低于 simple insert、contrast/HF 不低于 simple insert、Rep=0、Mem=0。
- `v3_a` / `v3_b` 虽然边界更好，但 HF 低于 simple insert，不作为主候选。
- real-background 两组 FROC 很强，但 Rep/Mem 很高，只能作为诊断 ablation，不能作为 privacy-safe 主结果。

### 24.4 Seed 9101 FROC 筛选

| Group | 0.5 FP/image | 1.0 FP/image | 2.0 FP/image | Average |
| --- | ---: | ---: | ---: | ---: |
| Real-only | 0.2981 | 0.5870 | 0.7236 | 0.5362 |
| Copy-paste | 0.5124 | 0.6832 | 0.7950 | 0.6636 |
| Simple insert | 0.4907 | 0.6988 | 0.8075 | 0.6656 |
| Rectification v2-d current | 0.5000 | 0.6894 | 0.8261 | 0.6718 |
| v2d_w050_r5 | 0.5217 | 0.6832 | 0.8075 | 0.6708 |
| v3_a_core_preserve | 0.6211 | 0.7143 | 0.8137 | 0.7164 |
| v3_b_contrast_restore | 0.6056 | 0.7112 | 0.8012 | 0.7060 |
| v3_c_hf_restore | 0.5745 | 0.6925 | 0.7950 | 0.6874 |
| v3_d_contrast_hf_restore | 0.6056 | 0.7205 | 0.8292 | 0.7184 |
| realbg_local_v3_a | 0.6957 | 0.8043 | 0.8789 | 0.7930 |
| realbg_local_v3_d | 0.7112 | 0.7981 | 0.8758 | 0.7950 |
| mixed_simple_v3 | 0.6615 | 0.7516 | 0.8602 | 0.7578 |

Seed 9101 上，`v3_d_contrast_hf_restore` 与 `mixed_simple_v3` 均超过 simple insert 和 copy-paste。`mixed_simple_v3` 是最强合格候选。

### 24.5 三 Seed 复核

只对候选 `v3_d_contrast_hf_restore` 和 `mixed_simple_v3` 补跑 9201 / 9301，并与已有 baseline 三 seed 对齐比较。

| Group | 0.5 FP/image | 1.0 FP/image | 2.0 FP/image | Average |
| --- | ---: | ---: | ---: | ---: |
| Real-only | 0.3478 +/- 0.0482 | 0.6087 +/- 0.0234 | 0.7474 +/- 0.0335 | 0.5680 +/- 0.0344 |
| Copy-paste | 0.4607 +/- 0.0448 | 0.6687 +/- 0.0177 | 0.7971 +/- 0.0280 | 0.6422 +/- 0.0229 |
| Simple insert | 0.4689 +/- 0.0204 | 0.6718 +/- 0.0319 | 0.7816 +/- 0.0237 | 0.6408 +/- 0.0227 |
| Rectification v1 | 0.4327 +/- 0.0506 | 0.6366 +/- 0.0194 | 0.7671 +/- 0.0082 | 0.6121 +/- 0.0254 |
| Rectification v2-d current | 0.4648 +/- 0.0319 | 0.6667 +/- 0.0271 | 0.7857 +/- 0.0350 | 0.6391 +/- 0.0300 |
| v2d_w050_r5 | 0.4700 +/- 0.0465 | 0.6553 +/- 0.0280 | 0.7795 +/- 0.0280 | 0.6349 +/- 0.0339 |
| v3_d_contrast_hf_restore | 0.5549 +/- 0.0453 | 0.6542 +/- 0.0594 | 0.7640 +/- 0.0575 | 0.6577 +/- 0.0540 |
| mixed_simple_v3 | 0.5849 +/- 0.0761 | 0.6698 +/- 0.0973 | 0.7671 +/- 0.0982 | 0.6739 +/- 0.0901 |

### 24.6 Malignant Subset

三 seed mean：

| Group | 0.5 FP/image | 1.0 FP/image | 2.0 FP/image |
| --- | ---: | ---: | ---: |
| Real-only | 0.2333 | 0.4467 | 0.6233 |
| Copy-paste | 0.2733 | 0.4867 | 0.6667 |
| Simple insert | 0.3133 | 0.5233 | 0.6833 |
| Rectification v1 | 0.2700 | 0.4533 | 0.6333 |
| Rectification v2-d current | 0.3167 | 0.5067 | 0.6833 |
| v2d_w050_r5 | 0.3167 | 0.4767 | 0.6667 |
| v3_d_contrast_hf_restore | 0.3267 | 0.4600 | 0.6167 |
| mixed_simple_v3 | 0.3733 | 0.4833 | 0.6267 |

Malignant subset 的收益主要也集中在 0.5 FP/image；1.0 / 2.0 FP/image 低于 simple insert。

### 24.7 当前结论

本轮 v3 已经找到比 simple insert 和 copy-paste 更好的候选，但结论需要写得克制：

- `mixed_simple_v3` 是当前最强候选：三 seed average sensitivity 为 0.6739 +/- 0.0901，高于 simple insert 的 0.6408 +/- 0.0227 和 copy-paste 的 0.6422 +/- 0.0229。
- `v3_d_contrast_hf_restore` 是最强纯 image-space rectification ablation：三 seed average sensitivity 为 0.6577 +/- 0.0540，也高于 simple insert / copy-paste。
- v3 的主要优势集中在低假阳性区域，尤其 0.5 FP/image。
- v3 / mixed 在 1.0 和 2.0 FP/image 上没有稳定超过 simple insert / copy-paste，不能写成全 FP 区间全面领先。
- real-background 版本虽然 FROC 最高，但 Rep/Mem 高，不能作为主结果。

更稳的论文表述是：

> Signal-preserving rectification v3 improves low-FP lesion-level sensitivity and average FROC when mixed with simple insert, while the gain is not uniformly observed at higher FP/image targets. The strongest current candidate is mixed_simple_v3, with v3_d_contrast_hf_restore serving as the pure image-space rectification ablation.

### 24.8 输出文件

- `signal_preserving_rectification_v3_summary_v1.md`
- `signal_preserving_rectification_v3_quality_seed7101.csv`
- `signal_preserving_rectification_v3_froc_seed9101.csv`
- `signal_preserving_rectification_v3_multiseed.csv`
- `signal_preserving_rectification_v3_multiseed_per_seed.csv`
- `signal_preserving_rectification_v3_malignant_multiseed.csv`

---


## 模块 25：Mixed Ratio 与检测后处理消融

### 25.1 结论摘要

- mixed ratio 和 detection post-processing 的小消融没有推翻当前主方法。
- 当前最终方法仍是 `mixed_67simple_33v3_nms0_2_lightcc`。
- `simple_insert_256_final` 作为对照，不作为最终主方法。

### 25.2 当前保留结论

- 生成分支已定版。
- 后续主要工作是论文写作、表格整理和补充实验的轻量确认，而不是继续扩大量级实验。

---

## 模块 26：ASCR 轨迹校正实验合并记录

### 26.1 阶段背景

本模块合并以下三份阶段文档中的有效结论：

- 2026-07-05 ASCR smoke verdict
- 2026-07-05 ASCR quick summary
- 2026-07-07 ASCR generation experiment log

这三份文档原本分别记录：

- 最早期 ASCR smoke 是否值得继续；
- boundary-blend / contrast-constrained v3D 变体的阶段性总结；
- x0 target 引入后的生成侧系统排查。

为避免多份文档相互覆盖，本模块只保留最终仍有参考价值的实验脉络和结论。

### 26.2 早期 smoke 结论

最早一轮 ASCR smoke 只回答一个问题：

> 相对当前 `legacy_blend` 路线，ASCR 是否已经达到值得继续推进的门槛？

结论是否定的。

关键现象：

- 修复最初 scaling bug 后，ASCR 不再出现灾难性崩塌。
- 但无论是 `Fix 0`、`Fix 1/2` 还是后续 `DC-fix`，都没有同时守住 broad lesion contrast 和 sparse peak response。
- `DC-fix` 虽然提升了 `topk_response_sum` 和 `lesion_highpass_abs_mean`，也保持 `outside_mae = 0`，但 `lesion_background_contrast` 仍明显低于预设硬门槛。

因此早期 smoke 的正式判断是：

- 不进入 downstream；
- 不把当时的 ASCR 版本视为已验证方法；
- 继续实验时只能围绕“如何避免 contrast collapse”做窄范围迭代。

### 26.3 生成侧排查与 x0 target 结果

在 Global 50k / Local 30k 检查点可用后，ASCR 进入生成侧专项排查。

这一轮的两个实现性修复：

1. 生成目录可以和真实 manifest metadata 正确对齐。
2. ASCR 新增 direct Local-to-Global `x0` target loss。

同时暴露了 top-k 相关控制项，用于约束 sparse bright response。

核心实验结论：

- 单纯增大 `dc_weight`、调整 `step_size` 或切换到 late schedule，不能根治 calcification signal 偏弱问题。
- simple insert 的上界 sanity check 证明：Local 生成池本身可以提供可见病灶信号，问题主要出在 trajectory rectification 阶段。
- 引入 `x0 target` 后，ASCR 的 broad contrast 和 peak contrast 都明显优于旧 mainline。
- `x0 target weight` 不是越大越好；`w5` 明显优于 `w10` 和 `w20`。

该轮正式 n=128 候选为：

`ascr_core_topk_x0target_w5_n128`

其意义是：

- 相对旧 ASCR mainline，contrast 和 peak contrast 明显改善；
- `outside_mae = 0`，且未检出 repetition / memorization；
- 仍未超过 simple insert 的 broad contrast 上界。

因此这一阶段的稳妥结论是：

- `x0 target w5` 是当时最合理的 ASCR 生成候选；
- 它证明了 ASCR 不是完全不可救；
- 但它还不足以单独支撑“生成侧已成熟”的结论。

### 26.4 v3D boundary-blend 变体与 downstream quick-test

后续版本进一步从“纯梯度优化”转为“梯度优化 + 显式约束”的混合模式，并加入：

- `late` lambda schedule
- 中等强度 `ascr_dc_weight`
- `ascr_x0_target_weight`
- `ascr_calibrated_x0_weight`
- contrast target constraint
- boundary blend 与 boundary guard
- `ring_width = 0`

这一版文档中记为 `ASCR v3D boundary-blend variant`。

其核心结论需要分成生成侧和下游侧两部分看。

生成侧：

- contrast 相比更早的纯梯度 ASCR 版本有明显提升；
- `outside_mae = 0` 保持稳定；
- boundary 指标优于之前多个失败变体；
- 但生成侧 contrast 仍显著低于最早 smoke 中对 broad lesion signal 的理想门槛。

下游 quick-test（3-seed frozen detector）：

- `ASCR v3D` 的 low-FP mean 和 overall CPM 略高于 `real_only`；
- 相对 `simple_insert`，在 `0.25` 和 `0.5 FP/image` 上增益最明显；
- `1.0 FP/image` 基本持平；
- `2.0 FP/image` 以后无稳定优势。

因此该版本最合理的解释不是“全谱最优”，而是：

- ASCR 的收益主要集中在 low-FP 区间；
- 这是一个可能对高精度检测更有价值的机制结果；
- 但必须配合统计检验和 test split 复核，否则不能写成稳健主结论。

### 26.5 当前 ASCR 总结论

截至 2026-07-09，ASCR 相关实验可以收敛为以下判断：

1. 最早期 ASCR smoke 是失败的，但失败主要暴露了实现缺陷和 contrast-collapse 风险，不是可直接引用的最终否定结论。
2. `x0 target` 的引入是关键改进，它证明 trajectory rectification 仍有优化空间。
3. `v3D` / boundary-blend 路线在 downstream low-FP 区间表现出正增益，但生成侧 contrast 仍偏弱。
4. 现阶段 ASCR 更适合被表述为“部分成功、方向成立但证据尚未闭环”的候选机制，而不是已经定版的最终方法。

### 26.6 ASCR 后续硬门槛

如果后续继续沿 ASCR 主线推进，必须优先补齐：

1. test split 上的独立验证；
2. per-seed breakdown 与 paired statistical test；
3. simple insert 对照在同一 protocol 下的生成侧与 downstream 复核；
4. 对 low-FP gain 与高 FP 区间回落的机制解释。

在这些证据补齐前，本项目更稳的公开结论仍然是：

- `simple_insert` 是当前 strongest practical baseline；
- `mixed_67simple_33v3_nms0_2_lightcc` 是当前主结果；
- ASCR 是值得保留的研究分支，但还不是唯一主线结论。

### 26.7 下游分类器 seed 不稳定性归因（2026-07-11）

为定位 INbreast 外部 CPM 的大幅 seed 波动，将原本耦合的随机性拆为四项：模型初始化、weighted sampler、在线增强和真实训练阴性 patch 裁剪位置。以 9101 为 reference，每次只切换一个因素到 9102 或 9103；ASCR 与 simple insert 配对训练，共 9 个配置、18 个 800-step 模型。所有外部阈值仍只由 CBIS 验证正常样本确定。

主要结果：

- ASCR 的 INbreast CPM 在受控配置中为 0.2069–0.5755，CBIS CPM 为 0.5219–0.6579，说明外部域明显放大了下游随机性。
- 对 ASCR 而言，真实训练阴性 patch 的裁剪位置造成最大的外部 CPM span（0.3613）和 INbreast 正常 FP/image span（3.4701）。
- sampler 也会造成明显波动：相对 reference，ASCR 外部 CPM 在 sampler-9102 下下降 0.3402，在 sampler-9103 下下降 0.1162。
- 模型初始化对 ASCR 和 simple insert 均有较大影响，说明一部分波动来自共同的下游分类器，而不是 ASCR 生成机制本身。
- simple insert 在全部受控配置上的 INbreast CPM 范围为 0.2363–0.8005，整体波动不小于 ASCR。因此不能把外部不稳定性整体表述为 ASCR 特有缺陷。
- negative-crop 干预对 ASCR 更不利：ASCR 相对 reference 下降 0.3613/0.2137，而 simple insert 分别变化 −0.1358/+0.0936。这是当前最明确的 ASCR 特异敏感性线索。
- 单因素配置没有复现原始全 seed-9103 的 ASCR CPM 0.7676，说明该极值更可能来自多个随机源的交互，而非一个单独因素。

当前结论：

1. 外部 seed 波动的主要可控来源是训练阴性裁剪与 batch sampler，模型初始化次之。
2. 波动大部分是小样本下游分类器与外部域偏移共同造成的，不足以直接否定 ASCR。
3. ASCR 对训练阴性背景选择更敏感，这可能解释其外部性能不稳定，后续应固定阴性 crop 集合或扩大每个病例的阴性采样覆盖。
4. 本实验复用同一个 ASCR 合成 manifest，没有检验 ASCR generator seed 的稳定性。

## 2026-07-12 — Corrected Copy-Paste and SPADE Baseline

- Root cause of the old Copy-Paste/Simple Insert equality: both modes used the same soft-alpha composition branch.
- Corrected Copy-Paste uses the hard lesion mask; Simple Insert retains the prior soft-alpha behavior. The regenerated 128 paired outputs are 0/128 pixel-identical.
- Corrected Copy-Paste (5 seeds): INbreast CPM 0.6295 +/- 0.0639, CBIS CPM 0.5840 +/- 0.0304, INbreast FP/image 4.7674 +/- 0.9756.
- SPADE was trained only on 445 CBIS local/train patches for 10,000 steps. Inference reused the fixed 128 background/location/mask conditions and preserved all pixels outside the dilated lesion support exactly.
- SPADE (5 seeds): INbreast CPM 0.5852 +/- 0.0484, CBIS CPM 0.6044 +/- 0.0147, INbreast FP/image 3.9278 +/- 0.4875.
- ASCR versus SPADE: +0.0682 INbreast CPM (5/5, paired p=0.0374), +0.0253 CBIS CPM (5/5, p=0.0403), and +1.2482 FP/image (ASCR higher; p=0.0015).
- Interpretation: ASCR significantly improves sensitivity over SPADE on both datasets, while SPADE provides significantly better external false-positive control.

## 2026-07-12 — Mask-conditioned DDPM Inpainting Baseline

- Trained only on 445 CBIS local/train patches for 30,000 steps with 200 diffusion steps and EMA weights; no CBIS validation or INbreast tuning.
- Generated 128/128 fixed-condition samples. Pixels outside the dilated lesion support were preserved exactly; mean absolute signal change inside support was 10.20 gray levels.
- Five-seed downstream result: INbreast CPM 0.6056 +/- 0.0828, CBIS CPM 0.5838 +/- 0.0240, INbreast FP/image 4.5485 +/- 0.9991.
- ASCR versus DDPM: +0.0478 INbreast CPM (4/5 ASCR wins, paired p=0.2191), +0.0459 CBIS CPM (4/5 ASCR wins, p=0.0468), and +0.6276 FP/image (p=0.1449).
- The implemented task-matched U-Net has 0.89M parameters, so this establishes a controlled pixel-DDPM baseline, not a claim against a large foundation diffusion model.

## 2026-07-14 — Paired-ASCR BN-locked v2 Mechanism Diagnostic

- The low counterfactual branch was separated from the base forward pass. Its BatchNorm modules used stored statistics without updating running mean/variance, while autograd for the pair loss remained enabled.
- The locked diagnostic used Small CNN, epsilon 4/255, delta 0.05, lambda 0.05, seeds 9201--9205, and CBIS train/validation only.
- Canonical ASCR CPM was 0.6297. Lambda-zero BN-locked reached 0.6709; its paired difference from canonical ASCR was +0.0412 with 95% CI [+0.0141,+0.0683]. Therefore BatchNorm contamination was not the only reason the v1 lambda-zero control differed from canonical ASCR.
- Paired-ASCR BN-locked reached CPM 0.6663. It exceeded canonical ASCR by +0.0366 with 95% CI [+0.0185,+0.0546], but differed from its lambda-zero control by -0.0046 with 95% CI [-0.0211,+0.0119]. The pair loss itself provided no confirmed benefit.
- At the fixed canonical-ASCR validation threshold, normal FP per 256x256 evaluation patch increased from 1.0000 to 2.1815. The difference was heterogeneous and nonsignificant, but the experiment did not establish the required absence of a material FP increase.
- Decision: negative mechanism result. Stop v2; do not run a full grid, cross-backbone study, frozen CBIS re-test, or INbreast re-test.

## 2026-07-14 — NTIS v1 Train-only Selection Diagnostic

- Scored the canonical 66 ASCR samples using five patient-disjoint CBIS train folds and 200-step probes. CBIS validation, frozen CBIS test, and INbreast were not used for selection.
- All 66 samples had positive lesion influence and negative normal-tail influence in every fold. No Pareto-safe sample was selected; the locked minimum was 16.
- Mean lesion influence was +0.8600, mean normal-tail influence was -0.8729, and the two mean coordinates had correlation -0.8999.
- This is an invalid estimator result rather than evidence that all ASCR samples are harmful. Restricting a one-step positive-sample gradient to the classifier head structurally improves the positive objective while worsening the normal-negative tail objective.
- Decision: stop before downstream training. Do not relax the selection gate. Any NTIS v1.1 attempt must measure representation-mediated effects and first pass a synthetic sign-recovery test.

## 2026-07-15 — Representation-mediated Sign Recovery v1

- Ran the locked cheap premise test for trajectory-spectral selection using 12 preregistered canonical ASCR candidates, two patient-disjoint CBIS-train folds, 200-step Small CNN base probes, and 20 candidate-versus-real-positive intervention updates. CBIS validation, frozen CBIS test, and INbreast were not used.
- All 24 candidate-control pairs started from identical model and AdamW states, retained a 32-positive/32-negative batch ratio, and produced nonzero last-convolution displacement; the minimum displacement L2 norm was 0.010346. The diagnostic is therefore valid rather than an estimator-degeneracy artifact.
- Three candidates were truly Pareto-safe in both folds: `sample_00014`, `sample_00042`, and `sample_00058`. The permutation control passed with mean correlation +0.0036.
- Classifier-head NTIS had lesion/tail/mean Spearman correlations of +0.1643/+0.1399/+0.1521. One-step last-convolution response reached +0.5140/+0.2028/+0.3584, and five-step response reached +0.4930/+0.2552/+0.3741. Five-step mean correlation improved over classifier-head NTIS by +0.2220.
- TracInCP gave the strongest lesion ordering (+0.6294) but weak tail ordering (+0.2902). The tail failure was cross-fold instability: TracInCP tail Spearman changed from +0.9580 in fold 0 to -0.3776 in fold 1; the one-step and five-step estimators showed the same sign reversal.
- Decision: valid negative gate. Representation-mediated candidate effects exist, but normal-tail utility cannot be ranked consistently across patient folds. Do not implement full TSUS, expand to 66 candidates, or use validation/test/external data to rescue the selection rule.

## 2026-07-15 — Frozen CBIS Full-mammogram Evaluation v1

- Reused the existing five-seed Small CNN checkpoints for canonical ASCR, Real-only, and SPADE. No models were retrained. Thresholds were locked from nonlesion candidates on 248 CBIS validation mammograms with 322 annotated lesions, then transferred once to 284 frozen-test mammograms with 326 lesions.
- The full-mammogram implementation used raw logits, 80×80 windows, stride 32, tissue filtering, NMS IoU 0.30, and the locked light component filter. All 15 checkpoint hashes, the protocol, and validation candidates were locked before test access.
- Frozen full-mammogram CPM was 0.0193 ± 0.0036 for ASCR, 0.0177 ± 0.0011 for Real-only, and 0.0163 ± 0.0037 for SPADE. ASCR minus Real-only was +0.0016 with 95% CI [-0.0038,+0.0069]; ASCR won 4/5 seeds but paired p=0.4542.
- ASCR sensitivity at the five target operating points was 0.0037, 0.0086, 0.0123, 0.0252, and 0.0466. Locked validation thresholds transferred conservatively, producing 0.1923, 0.3669, 0.7430, 1.5190, and 3.0894 realized FP/full mammogram.
- Decision: valid negative result. The existing 256×256 patch-level frozen benefit remains canonical, but it does not transfer into a confirmed full-mammogram advantage. Do not describe the old FP/patch values as clinical FP/image. INbreast full-mammogram evaluation, if run, is external boundary analysis only and cannot rescue this failed gate.

### Locked INbreast full-mammogram boundary analysis

- Evaluated all 410 INbreast DICOM mammograms and 408 eligible calcification clusters. The lesion count exactly matches the existing `lesion_patch_v2_cluster3` cohort, and all thresholds came unchanged from the CBIS validation lock.
- Full-mammogram CPM was 0.0098 ± 0.0031 for ASCR, 0.0065 ± 0.0019 for Real-only, and 0.0026 ± 0.0012 for SPADE. ASCR minus Real-only was +0.0033 with 95% CI [-0.0009,+0.0076], 4/5 wins, and paired p=0.0949.
- At the five transferred thresholds, ASCR sensitivity was 0, 0, 0.0039, 0.0127, and 0.0324. Realized FP/full mammogram was only 0.0102, 0.0283, 0.0771, 0.1498, and 0.3561, so the CBIS thresholds transferred conservatively.
- External direction favored ASCR but remained unconfirmed and clinically weak in absolute sensitivity. This supporting boundary result does not rescue the negative frozen CBIS full-mammogram gate.

## 2026-07-16 — ASCR Dynamic Rectification Repair v1

- Diagnosed the previous mechanism-ablation reversal using 16 locked pairs and rectification traces at timesteps 199, 150, 100, 50, 10, and 0. Gradient normalization forced the mean active-pixel update to 0.60 at every traced step despite large changes in raw gradient magnitude. DC, contrast, x0-target, and calibrated-x0 terms accounted for approximately 93--95% of the weighted gradient direction. Loss directions were mostly aligned rather than broadly conflicting.
- Ran a locked step-size dose screen at 0.01, 0.04, 0.10, and 0.20, plus a 0.04 decay schedule and a texture-only control. All groups reused the same 66 backgrounds, Local sources, masks, support regions, coordinates, generation seed, and signal-calibration procedure. A quality gate required exact support-exterior preservation, anatomy noninferiority, improved high-frequency shift, and calibrated signal within 80--120% of the no-gradient reference.
- `rect_step_020` was the only candidate to pass every quality gate. Relative to the no-gradient trajectory, support-background edge MAE decreased by 0.00357, masked SSIM increased by 0.00851, support-background MAE decreased by 0.00049, support-exterior error remained exactly zero, and calibrated signal reached 0.840 of the no-gradient reference.
- In the locked five-seed, 800-step CBIS validation confirmation, `rect_step_020` CPM was 0.6519. It exceeded the no-gradient trajectory by +0.0200 with 95% CI [+0.0017,+0.0383], 5/5 wins, and paired p=0.0388. It exceeded original ASCR by +0.0222 with 95% CI [+0.0075,+0.0369], 5/5 wins, and paired p=0.0136.
- The candidate manifest and five checkpoint hashes were frozen before one test transfer. On frozen CBIS patch-level evaluation, `rect_step_020` reached CPM 0.6243 ± 0.0154 versus 0.6087 ± 0.0119 for the no-gradient trajectory and 0.6061 ± 0.0159 for original ASCR. The gain over original ASCR was +0.0182 with 95% CI [+0.0015,+0.0348], 5/5 wins, and paired p=0.0389. The gain over no-gradient was +0.0156 with 95% CI [-0.0059,+0.0371], 4/5 wins, and paired p=0.1141.
- Against the previously frozen Real-only checkpoints, `rect_step_020` improved CPM by +0.0881 with 95% CI [+0.0633,+0.1128], 5/5 wins, and paired p=0.0006.
- Decision: the dynamic-rectification reversal is repaired. The mechanism claim is supported on locked validation and transfers directionally to frozen CBIS. Describe frozen superiority over original ASCR as confirmed; describe superiority over the no-gradient trajectory on frozen CBIS as directional, not statistically confirmed. Do not tune the step size further using frozen-test results.

## 2026-07-20 — External False-positive Repair Branch Closed

- The canonical model remains repaired ASCR `rect_step_020`: frozen CBIS CPM `0.6243 ± 0.0154`, locked INbreast CPM `0.6876 ± 0.0543`, and INbreast FP per 256×256 evaluation patch `5.9724 ± 0.5763`.
- The source-balanced `w100` candidate reached frozen CBIS CPM `0.6312 ± 0.0090` and reduced INbreast FP per evaluation patch to `4.4082`, but reduced INbreast CPM to `0.6013 ± 0.1144`. It is a failed sensitivity–FP trade-off and does not replace the canonical model.
- In the corrected five-seed 2×2 factorial, balance-only improved clean CPM by `+0.0350` (`p=0.0206`) and mean-stress CPM by `+0.0295` (`p=0.0228`), but increased worst-stress FP by `+0.1522` and reduced worst-stress CPM by `−0.0182`. The joint gate failed.
- Negative-only fresh augmentation was dominated by balance-only at the diagnostic seed and did not advance. The original factorial v1 is invalid because its weighted sampler did not emit draw indices.
- Disabling the component filter did not restore blur/noise performance, localizing the failure primarily to classifier representation rather than candidate post-processing.
- Equal-weight bilateral consistency reduced noise FP but collapsed noise-positive CPM. A 4× positive-preservation variant caused moving-anchor collapse, reducing clean CPM by `−0.1543` and mean-stress CPM by `−0.1579` relative to legacy at seed 9201.
- Decision: close the external-FP repair branch. Do not run additional seeds, frozen transfers, external evaluations, or weight/augmentation grids for these candidates. The paper may report a sensitivity–false-positive trade-off and valid negative repairs, but must not claim that external false positives were fixed.
- Canonical report: `/root/code/docs/experiments/ASCR_EXTERNAL_FP_REPAIR_FINAL_REPORT_2026-07-20.md`.

## 2026-07-21 — VinDr-Mammo 256×256 External Cohort Frozen Before Evaluation

- Locked only the official VinDr `test` split before any VinDr model inference: all 105 calcification-positive images from 54 studies and 800 images from 200 density-stratified pure BI-RADS 1 studies.
- Decoded and provenance-hashed 905/905 DICOMs with no errors. Positive and normal studies are disjoint.
- Generated 115 positive patches, one per official calcification bounding-box annotation, and 800 normal patches, one deterministic maximum-tissue-coverage patch per normal image.
- Two official boxes extend several pixels beyond the declared image width; both were clipped to the DICOM boundary and retained. Positive masks are explicitly recorded as bounding-box weak labels, not pixel-level masks.
- The locked evaluation unit is one 256×256 patch and the false-positive unit is `FP per 256×256 evaluation patch`.
- No model result exists yet. VinDr cannot be used for checkpoint, threshold, post-processing or protocol selection. The next allowed action is one transfer with already locked CBIS-derived settings.
- Freeze report: `/root/code/docs/experiments/VINDR_EXTERNAL_PATCH256_FREEZE_REPORT_2026-07-21.md`.

## 2026-07-21 — VinDr-Mammo One-shot Locked External Evaluation

- Transferred the fixed CBIS validation thresholds and post-processing once to the frozen VinDr manifests for repaired ASCR, original ASCR, no-gradient, Real-only, finite GCDM 5k and LeFusion 15k, with five seeds per method.
- Repaired ASCR achieved the highest weak-box patch CPM, `0.8278 ± 0.0238`. Real-only reached `0.7443 ± 0.0186`; the paired delta was `+0.0835`, 95% CI `[+0.0629,+0.1040]`, 5/5 wins and `p=0.00035`.
- Repaired ASCR also had the highest mean VinDr normal FP per evaluation patch, `9.1437 ± 0.1799`, versus `7.6797 ± 1.1284` for Real-only. The paired increase was `+1.4640`, 95% CI `[+0.1455,+2.7825]`, `p=0.0368`.
- Original ASCR, no-gradient, LeFusion and GCDM CPM values were `0.7993`, `0.7913`, `0.7457` and `0.5656`, respectively. Repaired ASCR exceeded the first three internal comparators and GCDM with five-seed intervals above zero; its gain over LeFusion was unconfirmed.
- The raw command evaluated five extra `ascr` checkpoints found in the augmentation-baseline directories. Their 75 metric rows were excluded by fixed run-directory identity and did not enter the six-method analysis.
- Decision: supporting held-out external evidence only. VinDr uses official bounding-box weak labels and shows a sensitivity–false-positive trade-off; do not retune any method or claim full-mammogram utility.
- Formal report: `/root/code/docs/experiments/VINDR_EXTERNAL_EVALUATION_REPORT_2026-07-21.md`.
