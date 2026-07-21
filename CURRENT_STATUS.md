# DMGR / ASCR 项目当前状态

更新时间：2026-07-21

这是项目当前状态的唯一入口。需要判断“现在在做什么、哪个结果有效、下一步做什么”时，以本页为准。

- `docs/experiments/EXPERIMENT_LOG.md` 保存完整实验历史，不再承担当前状态判断。
- `DMGR/experiments/registry.csv` 保存逐实验有效性和产物索引。
- 历史计划、旧报告和目录名称不能覆盖本页结论。

## 1. 项目任务和模型定义

### 任务

当前任务是乳腺摄影微钙化检测，不是乳腺肿块检测，也不是整图分类。

- 训练输入：`80×80` 单通道钙化或非钙化 patch。
- 训练输出：patch 含钙化的二分类概率。
- 论文主评估：在 `256×256` 评估块内使用 `80×80` 滑窗、stride 32、NMS IoU 0.3 和 light component filter 产生候选框。
- 论文主指标：0.25、0.5、1、2、4 FP/评估块处敏感度的平均值（五点 CPM）。
- 已完成边界评估：使用既有 patch-trained 模型在完整乳腺摄影图上按相同五个 `FP/full mammogram` 工作点评估；该实验是负面尺度迁移结果，不替代 patch 级主结果。
- 数据划分：CBIS-DDSM patient-disjoint train/validation/test；INbreast 只作外部评估。
- 重要口径：当前 `FP/image` 实际是 `FP per 256×256 evaluation patch`，不是每张完整乳腺摄影图。

### 正式方法：ASCR

ASCR 是当前论文主方法。它使用任务匹配的乳腺背景与钙化信号合成流程，为下游检测器增加合成阳性 patch。2026-07-16 的锁定机制修复将归一化动态 rectification 步长从 0.40 降至 0.20；其余生成参数、66 个配对源、下游协议和五个模型 seed 保持不变。修复版已在 validation 上严格超过无梯度轨迹，并完成一次预锁定 frozen CBIS 转移。后续主线以 `rect_step_020` 为正式 ASCR 配置；原 0.40 版本保留为历史对照。

### 下游检测器

- 主检测器 Small CNN：Conv `1→32→64→128→128`，全局池化，Linear `128→1`。
- 支持性骨干：ResNet-18、DenseNet-121、EfficientNet-B0、ConvNeXt-Tiny。
- 跨骨干实验只支持鲁棒性诊断，不支持“ASCR 对所有检测器都更好”。

### Paired-ASCR

Paired-ASCR 已完成 v1、锁定网格、冻结 CBIS、INbreast 和 BN-locked v2 机制诊断。它通过配对反事实图像和病灶—环带特征约束尝试改变敏感度—误报权衡。

Paired-ASCR 不是当前正式主方法：v1 冻结 CBIS 主终点未通过非劣检验；v2 的 pair loss 没有优于 lambda-zero 对照。Paired-ASCR 当前状态为有效负面机制结果，停止继续调参、重复冻结测试和跨骨干扩展。

## 2. 当前正式结果

### 冻结 CBIS 测试：论文主表

五个下游模型 seed 为 9201–9205。阈值只由 CBIS 验证正常块确定。

| 方法 | 冻结 CBIS CPM |
| --- | ---: |
| ASCR rectification repaired v1 | **0.6243 ± 0.0154** |
| ASCR（原 step=0.40） | 0.6061 ± 0.0159 |
| LeFusion 15k（2.5D 适配） | 0.5957 ± 0.0263 |
| GCDM 5k（最后有限 checkpoint） | 0.5806 ± 0.0234 |
| SPADE | 0.5773 ± 0.0159 |
| Real-only positive oversampling | 0.5633 ± 0.0102 |
| Poisson Blending | 0.5567 ± 0.0266 |
| Simple Insert | 0.5562 ± 0.0514 |
| Copy-Paste v2 | 0.5539 ± 0.0328 |
| DDPM Inpainting | 0.5482 ± 0.0360 |
| Real-only | 0.5362 ± 0.0332 |

修复版 ASCR 相对 Real-only：`+0.0881`，95% CI `[+0.0633,+0.1128]`，5/5 seed 获胜，配对 t 检验 `p=0.0006`。相对原 ASCR 提升 `+0.0182`，95% CI `[+0.0015,+0.0348]`，5/5 seed 获胜，`p=0.0389`。相对无梯度轨迹平均提升 `+0.0156`，4/5 seed 获胜，但冻结测试 CI 跨零，`p=0.1141`；无梯度对照的严格优越性只在锁定 validation 上确认。

LeFusion 相对 repaired ASCR 低 `−0.0286`，95% CI `[−0.0514,−0.0058]`，0/5 seed 获胜，`p=0.0252`；相对 Real-only 高 `+0.0595`，95% CI `[+0.0229,+0.0961]`，5/5 seed 获胜，`p=0.0107`。因此它是有效且有增强收益的 supporting SOTA baseline，但没有超过 repaired ASCR。

GCDM 5k 是原定 20k 训练中最后一个数值有限的 checkpoint；该训练从 step 5812 开始出现非有限损失，10k、15k、20k 和 `last.ckpt` 均无效。唯一一次 frozen CBIS CPM 为 `0.5806 ± 0.0234`。相对 repaired ASCR 为 `−0.0437`，95% CI `[−0.0836,−0.0037]`，1/5 seed 获胜，`p=0.0385`；相对 Real-only 为 `+0.0444`，95% CI `[−0.0186,+0.1074]`，4/5 seed 获胜，`p=0.1220`。它是有效但受数值发散限制的 supporting SOTA adaptation，显著落后于 repaired ASCR，且没有确认优于 Real-only。

### 最终生成质量与患者级统计

在固定的 66 个真实/生成 Local crop 协议下，修复版 ASCR 的 FRDv1 为 `5.4321`、描述性 CleanFID 为 `78.82`，均未优于 original ASCR、no-gradient、Local post-hoc 或 Single Local RePaint。由于每组只有 66 张图且 FID 协方差出现奇异警告，FID 只能作为兼容性附加结果；当前不支持“修复版具有最佳总体生成分布”的主张。

修复版的 lesion IoU、component recall 和 mask spill ratio 分别为 `0.6358`、`0.8977` 和 `0.0110`。它保持较低的 mask 外病灶污染，但 IoU 和 component recall 低于 original ASCR 与 no-gradient，说明下游收益并非来自更完整填充目标 mask。

对 frozen CBIS 的 151 名患者做 10,000 次整患者 bootstrap 后，修复版相对 Real-only、original ASCR 和 no-gradient 的条件患者级 ΔCPM 95% CI 分别为 `[+0.0712,+0.1055]`、`[+0.0112,+0.0247]` 和 `[+0.0101,+0.0210]`。这些区间条件于五个固定 checkpoint，不包含训练 seed 方差，不能替代 seed 层面的配对检验。

### INbreast 外部结果

| 方法 | INbreast CPM | INbreast FP/评估块 |
| --- | ---: | ---: |
| ASCR rectification repaired v1 | **0.6876 ± 0.0543** | 5.9724 ± 0.5763 |
| Real-only | **0.6558 ± 0.0895** | 4.3480 ± 1.2357 |
| ASCR（原 step=0.40） | 0.6534 ± 0.0801 | 5.1761 ± 0.6957 |
| Global+Local, no gradient | 0.6465 ± 0.0699 | 5.1324 ± 0.4799 |
| Real-only Oversampled | 0.6420 ± 0.0913 | 4.6198 ± 1.1021 |
| Simple Insert | 0.6413 ± 0.1046 | 4.8289 ± 1.2662 |
| Copy-Paste v2 | 0.6295 ± 0.0639 | 4.7674 ± 0.9756 |
| Poisson Blending | 0.6191 ± 0.0337 | 4.3118 ± 0.4330 |
| DDPM Inpainting | 0.6056 ± 0.0828 | 4.5485 ± 0.9991 |
| SPADE | 0.5852 ± 0.0484 | **3.9278 ± 0.4875** |
| GCDM 5k（最后有限 checkpoint） | 0.5055 ± 0.1122 | 4.9748 ± 1.6462 |
| LeFusion 15k（2.5D 适配） | 0.2880 ± 0.0658 | **2.0689 ± 0.6173** |

修复版 ASCR 相对原 ASCR、无梯度轨迹和 Real-only 的 CPM 差分别为 `+0.0342`、`+0.0412` 和 `+0.0319`，但五 seed 配对检验均未达到 `p<0.05`。其五个 CBIS 校准工作点上的平均 INbreast 正常块 FP/评估块为 `5.9724`；相对无梯度轨迹增加 `+0.8400`，95% CI `[+0.0444,+1.6356]`，5/5 seed 增加，`p=0.0428`。因此只能称为外部敏感度—误报权衡，不能主张已确认的外部泛化提升或误报改善。

LeFusion 相对 repaired ASCR 的外部 CPM 低 `−0.3996`，95% CI `[−0.4780,−0.3212]`，0/5 seed 获胜，`p=0.000145`；平均外部 FP/评估块也低 `−3.9035`，95% CI `[−4.7883,−3.0187]`，`p=0.000255`。相对 Real-only 同样表现为显著更低敏感度和更低误报。因此 LeFusion 的外部结果是过度保守的敏感度—误报权衡，不能称为外部泛化成功。

GCDM 5k 相对 repaired ASCR 的外部 CPM 低 `−0.1822`，95% CI `[−0.3141,−0.0502]`，0/5 seed 获胜，`p=0.0186`；相对 LeFusion 高 `+0.2175`，95% CI `[+0.0961,+0.3388]`，5/5 seed 获胜，`p=0.0076`。它相对 Real-only 的 CPM 差为 `−0.1503`，但未确认。GCDM 因此补齐了外部表，但仍只代表最后有限的 5k checkpoint。

### VinDr-Mammo 未参与选择的外部结果

VinDr 官方 test 子队列及 256×256 manifest 在模型推理前冻结。所有阈值继续来自 CBIS validation 正常块；VinDr 未用于训练、checkpoint、阈值或后处理选择。

| 方法 | VinDr CPM | VinDr 正常 FP/评估块 |
| --- | ---: | ---: |
| Repaired ASCR | **0.8278 ± 0.0238** | 9.1437 ± 0.1799 |
| Original ASCR | 0.7993 ± 0.0173 | 8.3780 ± 0.5517 |
| No-gradient | 0.7913 ± 0.0124 | 8.4577 ± 0.6484 |
| LeFusion 15k | 0.7457 ± 0.0651 | 6.4360 ± 1.1146 |
| Real-only | 0.7443 ± 0.0186 | 7.6797 ± 1.1284 |
| GCDM 5k | 0.5656 ± 0.0855 | 6.0264 ± 1.2380 |

Repaired ASCR 相对 Real-only 的 CPM 增益为 `+0.0835`，95% CI `[+0.0629,+0.1040]`，5/5 seed，`p=0.00035`；相对 original ASCR 和 no-gradient 的增益也为正且五 seed 配对区间不跨零。代价是相对 Real-only 的平均正常块误报增加 `+1.4640`，95% CI `[+0.1455,+2.7825]`，`p=0.0368`。VinDr 使用官方 bounding-box 弱标注，结果只能作为 patch 级 supporting 外部证据，不能解释为像素级或完整乳腺图临床性能。

### 固定阈值

最终 repaired ASCR 在每个 seed 自身的 CBIS validation `1 FP/评估块` 阈值下，转移至 frozen CBIS 后得到：

- 测试敏感度：`0.6816 ± 0.0408`；
- 测试正常块 FP/评估块：`0.9352 ± 0.0295`；
- 测试正常块 image FP rate：`0.4039 ± 0.0033`。

旧版 ASCR 的对应历史结果为：

- 冻结 CBIS 测试敏感度：`0.6485 ± 0.0343`。
- 正常块 FP/评估块：`0.9646 ± 0.0207`。
- 结论：验证阈值迁移稳定；ASCR 的误报问题不能简单解释为阈值校准失效。

### 外部误报修复支线：已关闭

围绕 repaired ASCR 外部误报开展的 source-balanced training、fresh augmentation、negative-fresh、component-filter 归因和双侧一致性实验已经结束。没有候选同时通过五 seed 稳定性、外部敏感度非劣和误报改善门控，canonical 模型仍为 `rect_step_020`。

- `w100` 将 INbreast FP/评估块从 `5.9724` 降至 `4.4082`，但 CPM 从 `0.6876` 降至 `0.6013`，属于不可接受的敏感度—误报交换。
- balance-only 五 seed 提高 clean CPM `+0.0350` 和 mean-stress CPM `+0.0295`，但 worst-stress FP增加 `+0.1522`，worst-stress CPM下降 `−0.0182`，联合门控失败。
- 关闭 component filter 没有恢复 blur/noise 表现，说明主要问题位于分类器表征而非候选后处理。
- 双侧一致性 v1 损伤 noise-positive CPM；v2 出现 moving-anchor collapse。该路线停止，不再调一致性权重。

完整结果与论文证据边界见 [`docs/experiments/ASCR_EXTERNAL_FP_REPAIR_FINAL_REPORT_2026-07-20.md`](docs/experiments/ASCR_EXTERNAL_FP_REPAIR_FINAL_REPORT_2026-07-20.md)。不得声称 ASCR 的跨域误报问题已经修复。

### Repaired ASCR 跨骨干确认

在严格 validation-only 协议下，ResNet-18 与 ConvNeXt-Tiny 均比较 Real-only、no-gradient 和 repaired ASCR，五个模型 seed 与其余随机源控制和 Small CNN 消融一致。

| 骨干 | Real-only CPM | No-gradient CPM | Repaired ASCR CPM | Repaired−No-gradient | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| ResNet-18 | 0.7694 ± 0.0477 | 0.6564 ± 0.1428 | 0.7800 ± 0.0254 | +0.1236，95% CI [−0.0757,+0.3229]，p=0.1602 | 门控失败 |
| ConvNeXt-Tiny | 0.5749 ± 0.0423 | 0.5915 ± 0.0253 | 0.5915 ± 0.0237 | 0.0000，95% CI [−0.0547,+0.0547]，p=1.0000 | 门控失败 |

ResNet-18 的方向为正且 5/5 wins，但 no-gradient 的 seed 方差极大，无法确认；ConvNeXt-Tiny 没有平均收益。修复后的 rectification 仍不能声称 detector-independent，且本诊断禁止转移至 frozen CBIS。

### 完整乳腺图冻结边界评估

该实验只复用 ASCR、Real-only 和 SPADE 的五 seed Small CNN checkpoint，没有重新训练。阈值和全部后处理参数在 CBIS validation 锁定后，才运行 CBIS frozen test 和 INbreast。

| 数据集 | ASCR CPM | Real-only CPM | ASCR−Real-only | 配对检验 |
| --- | ---: | ---: | ---: | ---: |
| CBIS frozen test | 0.0193 ± 0.0036 | 0.0177 ± 0.0011 | +0.0016，95% CI [−0.0038,+0.0069] | p=0.4542 |
| INbreast | 0.0098 ± 0.0031 | 0.0065 ± 0.0019 | +0.0033，95% CI [−0.0009,+0.0076] | p=0.0949 |

- CBIS 上 ASCR 在 0.25、0.5、1、2、4 FP/full mammogram 的敏感度为 0.0037、0.0086、0.0123、0.0252、0.0466。
- INbreast 使用同一 CBIS 验证锁，ASCR 对应敏感度为 0、0、0.0039、0.0127、0.0324。
- 两个数据集方向上均为 ASCR 4/5 seed 获胜，但差异未确认，且绝对敏感度极低。
- 结论：完整乳腺图主张门控停止。该结果不推翻 canonical patch 级 ASCR，但禁止把 patch 级 CPM 或 FP/块解释成临床整图性能。

### 当前允许的论文结论

- 修复版 ASCR 在 Small CNN 的冻结 CBIS patch 级测试中达到 `0.6243 ± 0.0154`，高于原 ASCR 和既有生成基线。
- 修复版 ASCR 显著超过冻结测试的 Real-only，并在五个 seed 中全部获胜。
- 将归一化 rectification 步长从 0.40 降至 0.20 修复了原机制消融倒退：validation 上严格超过无梯度轨迹，冻结测试保持正向但对无梯度的差异未达到统计确认。
- ASCR 的 INbreast CPM 接近最佳 Real-only，体现较好的双域敏感度平衡。
- 代价是较高的外部误报，且跨骨干优势不一致。

### 当前禁止的论文结论

- ASCR 在整张乳腺摄影图上降低误报。
- ASCR 显著提高 INbreast 外部 CPM。
- ASCR 对所有检测器骨干一致领先。
- Paired-ASCR 已经在不损失 CPM 的前提下降低误报。
- AI 预标 hard negatives 已经改善 ASCR。

## 3. 实验分类

### 正式（canonical）

- 八方法 Small CNN 主比较。
- 修正版 Copy-Paste v2 比较。
- SPADE 和 mask-conditioned DDPM 对照。
- 五 seed 冻结 CBIS 测试。

### 支持性（supporting）

- 五检测器骨干诊断：ASCR 优势不是 detector-independent。
- 随机源诊断：负样本 crop 和 sampler 是外部方差的重要来源。
- 固定原 ASCR 阈值误报分析。
- Paired-ASCR 的 INbreast 结果：外部敏感度提高但误报也显著增加，只能解释为权衡变化。

### 探索性（exploratory）

- Counterfactual response filter：小幅且不一致，背景项退化。
- Paired-ASCR v1 中心验证与 36 配置验证网格：只用于选择和机制探索，不能覆盖冻结测试失败。
- Paired-ASCR 在冻结 CBIS `0.25 FP/块` 的敏感度增益：5/5 seed、`p=0.000323`，但只是次要工作点结果。
- 低比例 AI hard-negative 在 `0.25–0.5 FP/块` 的信号：未改善整体 CPM。

### 失败/负面（negative）

- Counterfactual ring filter：降低平均 CPM。
- Full-replacement 和 25%/50% mixed hard-negative：缺乏稳定外部收益。
- 19 个 AI 预标伪影负样本直接追加：CPM 从 `0.6061` 降到 `0.5745`，非劣失败。
- 每 batch 1 个 AI hard negative：`0.5741` 对 `hard0 0.5790`，`p=0.7773`，非劣未成立。
- Paired-ASCR v1 冻结 CBIS：`0.6014` 对 ASCR `0.6061`，差值 `-0.0048`，95% CI `[-0.0551,+0.0455]`，非劣失败。
- Paired-ASCR BN-locked v2：pair loss 相对 lambda-zero 差值 `-0.0046`，没有确认的机制收益。
- Representation-sign recovery：12 个候选中 3 个跨 fold Pareto-safe，五步 last-conv 比 classifier-head NTIS 的平均相关增益为 `+0.2220`，但 normal-tail 排名跨 fold 反号，TSUS 门控停止。
- 完整乳腺图冻结评估：CBIS 与 INbreast 的 ASCR 优势均未确认，且最高锁定工作点的绝对敏感度分别只有 `0.0466` 和 `0.0324`。

### 无效（invalid）

- Copy-Paste v1：与 Simple Insert 数据重复，已由 Copy-Paste v2 取代。
- `gray_positive_strong_v1`：类别依赖增强造成捷径，不能作为正面结果。
- 冻结测试候选不得用于 hard-negative 训练；任何使用它们训练的结果都属于数据泄漏。

## 4. 已完成与未完成事项

### 已完成

- 8 种训练/生成方法的 Small CNN 五 seed 主比较。
- 4 个新增骨干 × 3 种方法 × 5 seed 的 60 个跨骨干模型。
- SPADE 与 mask-conditioned DDPM 生成模型和下游比较。
- 修正版 Copy-Paste v2。
- 冻结 CBIS 测试和固定阈值误报分层。
- 训练集无泄漏误报挖掘。
- 两轮 AI 预标 hard-negative 实验。
- Paired-ASCR v1、验证网格、选择锁、冻结 CBIS、INbreast 和 BN-locked v2 机制诊断。
- NTIS classifier-head premise check 与 representation-sign recovery 受控诊断；结论均不支持继续 TSUS。
- 既有 ASCR、Real-only、SPADE 模型的 CBIS 和 INbreast 完整乳腺图冻结评估。
- 代码级患者泄漏检查、可复现实验配置和回归测试。
- 修复版 ASCR 最终锁、FRD/位置控制/患者 bootstrap 指标及统一机制消融报告。
- GCDM 与 LeFusion 上游仓库锁定、CBIS 数据适配、第三方补丁导出和固定 66 对输入准备。
- LeFusion 训练损失选定的 15k checkpoint 已完成 RePaint 2/2 固定 66 对推理与打包；raw image、raw mask、packaged image 和 manifest 均为 66 条且数值有限。
- LeFusion 15k 已完成固定 66 crop 的生成指标：FRDv1 `5.6068`、描述性 CleanFID `103.40`、lesion IoU `0.0396`、component recall `0.1010`、mask spill ratio `0.0850`。
- LeFusion 15k 已完成 Small CNN 五 seed、800-step 下游训练。真实 patch validation 的 AUC 为 `0.9914 ± 0.0015`、AP 为 `0.8820 ± 0.0122`、1% FPR 敏感度为 `0.6925 ± 0.0331`；五个 checkpoint 和训练配置均完整。
- LeFusion validation 五点 CPM 为 `0.6609 ± 0.0256`。相对 repaired ASCR 为 `+0.0090`，95% CI `[−0.0134,+0.0313]`，4/5 seed 获胜，`p=0.3284`；相对 original ASCR 为 `+0.0312`，95% CI `[+0.0191,+0.0433]`，5/5 seed 获胜，`p=0.0020`。五个 checkpoint 已写入 frozen transfer lock。
- LeFusion 唯一一次 frozen CBIS test 已完成，CPM 为 `0.5957 ± 0.0263`；它显著低于 repaired ASCR，但显著高于 Real-only。该结果已冻结，不允许重选 checkpoint 或修改 RePaint 参数。
- GCDM 最后一个有限的 5k checkpoint 已完成固定 66 对推理、产物审计、生成指标、Small CNN 五 seed 训练和 CBIS validation。Validation CPM 为 `0.6384 ± 0.0214`；相对 repaired ASCR 和 LeFusion 的差异均未确认。
- GCDM 生成指标为 FRDv1 `5.8362`、描述性 CleanFID `109.95`、lesion IoU `0.2981`、component recall `0.8674`、mask spill ratio `0.6354`；严重区域外 spill 是主要缺陷。
- GCDM 20k 训练的数值失败已审计：首次非有限 loss 在 step 5812，5k 有限，10k/15k/20k/last 无效。当前不启动耗时稳定重训。
- GCDM 5k 已在 transfer lock 全哈希通过后完成唯一一次 frozen CBIS 转移，CPM 为 `0.5806 ± 0.0234`；它显著低于 repaired ASCR，且没有确认优于 Real-only。
- GCDM 5k 已完成锁定 INbreast 外部评估，CPM 为 `0.5055 ± 0.1122`，显著低于 repaired ASCR、显著高于 LeFusion。
- repaired ASCR 已完成最终固定阈值转移：frozen sensitivity `0.6816 ± 0.0408`，normal FP/评估块 `0.9352 ± 0.0295`。
- repaired ASCR 已完成 ResNet-18 与 ConvNeXt-Tiny 的五 seed validation-only 确认；两个预设门控均失败，进一步确认 detector dependence。
- 外部误报修复支线已完成并关闭：`w100` 外部转移、修正 2×2 factorial、negative-fresh、component-filter 归因和两版双侧一致性均未产生可替换 canonical 模型的候选。
- 项目文档统一归入 `/root/code/docs/` 六类目录；`DMGR/docs/` 只保留迁移入口。
- VinDr-Mammo 的未参与选择外部队列已在模型推理前冻结：905 张官方 test DICOM 生成 115 个官方钙化框阳性块和 800 个纯 BI-RADS 1正常块，阳性/正常 study 无重叠，全部来源及输出均已哈希；随后完成唯一一次六方法锁定外部转移。

### 未完成

- VinDr-Mammo 未参与选择的外部评估已完成；结果支持更高弱框敏感度，同时确认外部误报显著增加。
- 训练集 hard-negative 的医学专家复核；现有 19 条只是 AI 预标。
- ASCR 误报类别在完整乳腺图尺度上的定量归因。
- Introduction、Methods、Discussion、主图、补充材料和可发布代码/数据清单；Results v1、冻结主表和证据边界已经完成。
- 最终 provenance 与统一计算成本表已完成：三种方法的 66 个 locked pair、各五个 detector checkpoint、生成 checkpoint、frozen evaluation 配置/manifest、关键适配源码、软件环境和逐文件 SHA256 已统一审计。

## 5. 下一步

锁定 SOTA 基线比较已经完成，不再继续调 ASCR rectification 或生成基线。

1. 以已更新的 Results v1、VinDr supporting 报告、外部误报支线终结报告和证据边界为准，补 canonical ASCR 数学定义与最小参数表，然后起草 Methods。
2. 不再运行或重调 VinDr；不运行 GCDM 稳定 10k 重训，不进行跨骨干 frozen transfer，也不再调整 ASCR、LeFusion、TSUS、Paired-ASCR、hard-negative、外部FP修复或完整乳腺图分支。
3. 投稿前先提交或打 tag 当前 dirty 工作区；已生成的 provenance 能锁定产物身份，但不能替代可检出的源码版本。

## 6. 正式产物路径

### 状态与有效性

| 产物 | 路径 |
| --- | --- |
| 当前唯一状态页 | `/root/code/CURRENT_STATUS.md` |
| 完整历史实验日志 | `/root/code/docs/experiments/EXPERIMENT_LOG.md` |
| 实验有效性注册表 | `/root/code/DMGR/experiments/registry.csv` |
| 实验产物统一清单 | `/root/code/DMGR/experiments/artifact_manifest.csv` |
| 2026-07-14 归档映射 | `/root/code/DMGR/experiments/ARTIFACT_ARCHIVE_2026-07-14.md` |
| 架构与评估协议 | `/root/code/docs/engineering/ARCHITECTURE.md` |
| 论文 Results v1 | `/root/code/docs/manuscript/RESULTS_DRAFT_V1.md` |
| 论文证据边界 | `/root/code/docs/manuscript/EVIDENCE_BOUNDARIES_V1.md` |
| frozen CBIS 论文主表 | `/root/code/docs/tables/main_frozen_cbis_comparison.tex` |
| 统一计算成本表 | `/root/code/docs/tables/compute_cost_comparison.csv` |
| 最终成本与 provenance 报告 | `/root/code/docs/experiments/FINAL_COMPUTE_COST_AND_PROVENANCE_REPORT_2026-07-20.md` |
| 机器可读 provenance 包 | `/root/code/DMGR/experiments/final_provenance_v1/` |
| VinDr 256×256 外部队列冻结报告 | `/root/code/docs/experiments/VINDR_EXTERNAL_PATCH256_FREEZE_REPORT_2026-07-21.md` |
| VinDr 冻结 manifest 与来源锁 | `/root/autodl-tmp/dmgr-data/external/vindr-mammo-v1/processed/patch256_frozen_v1/` |
| VinDr 锁定外部评估报告 | `/root/code/docs/experiments/VINDR_EXTERNAL_EVALUATION_REPORT_2026-07-21.md` |
| VinDr 机器可读结果与 provenance | `/root/autodl-tmp/dmgr-data/reports/froc/vindr_external_frozen_v1/analysis/` |

产物管理规则：`registry.csv` 判断实验结论是否有效；`artifact_manifest.csv` 关联报告、checkpoint、结论来源和保留状态。`/root/autodl-tmp/dmgr-data/archive/` 仅保存 smoke、quicktest、旧验证和已被替代产物，不得作为新论文主结果来源。

### Canonical 主结果

| 产物 | 路径 |
| --- | --- |
| 主增强比较 | `/root/autodl-tmp/dmgr-data/reports/froc/augmentation_baselines_v1/froc_metrics.csv` |
| 冻结 CBIS core | `/root/autodl-tmp/dmgr-data/reports/froc/cbis_frozen_test_v1/core/` |
| 冻结 Copy-Paste v2 | `/root/autodl-tmp/dmgr-data/reports/froc/cbis_frozen_test_v1/copy_paste_v2/` |
| 冻结 SPADE | `/root/autodl-tmp/dmgr-data/reports/froc/cbis_frozen_test_v1/spade/` |
| 冻结 DDPM | `/root/autodl-tmp/dmgr-data/reports/froc/cbis_frozen_test_v1/ddpm_inpainting/` |
| Copy-Paste v2 主比较 | `/root/autodl-tmp/dmgr-data/reports/froc/copy_paste_v2/froc_metrics.csv` |
| SPADE 主比较 | `/root/autodl-tmp/dmgr-data/reports/froc/spade_v1/froc_metrics.csv` |
| DDPM 主比较 | `/root/autodl-tmp/dmgr-data/reports/froc/ddpm_inpainting_v1/froc_metrics.csv` |

### 支持与诊断

| 产物 | 路径 |
| --- | --- |
| 跨骨干比较 | `/root/autodl-tmp/dmgr-data/reports/froc/backbone_comparison_v1/froc_metrics.csv` |
| 随机源诊断 | `/root/autodl-tmp/dmgr-data/reports/seed_instability/v1/report.md` |
| 固定阈值结果 | `/root/autodl-tmp/dmgr-data/reports/froc/cbis_fixed_ascr_threshold_v1/fixed_threshold_summary.csv` |
| 测试误报分层 | `/root/autodl-tmp/dmgr-data/reports/froc/cbis_fixed_ascr_threshold_v1/fp_stratification_normal/` |
| 训练集无泄漏候选 | `/root/autodl-tmp/dmgr-data/reports/froc/cbis_train_fixed_ascr_threshold_v1/fp_stratification_normal/` |

### Hard-negative 负面实验

| 产物 | 路径 |
| --- | --- |
| AI 负样本直接追加 | `/root/autodl-tmp/dmgr-data/reports/froc/ascr_ai_artifact_hn_v1/diagnostic_summary.md` |
| AI 负样本低比例受控 | `/root/autodl-tmp/dmgr-data/reports/froc/ascr_ai_artifact_hn_lowratio_v1/diagnostic_summary.md` |

### Paired-ASCR

| 产物 | 路径 |
| --- | --- |
| 中文研究方案 | `/root/code/archive/research_runs/idea_run_ascr_fp_20260712/phase4/idea.std.zh.md` |
| v1 协议 | `/root/code/docs/protocols/PAIRED_ASCR_PROTOCOL.md` |
| v1 配置 | `/root/code/DMGR/confs/paired_ascr_v1.yml` |
| 验证中心配置 | `/root/autodl-tmp/dmgr-data/reports/froc/paired_ascr_v1_center_validation_gate/diagnostic_summary.md` |
| 锁定网格选择 | `/root/autodl-tmp/dmgr-data/reports/froc/paired_ascr_v1_locked_grid_val/selection_report.md` |
| 选择锁 | `/root/autodl-tmp/dmgr-data/reports/froc/paired_ascr_v1_locked_grid_val/selection_lock.json` |
| 冻结 CBIS 结果 | `/root/autodl-tmp/dmgr-data/reports/froc/paired_ascr_v1_frozen_test/report.md` |
| INbreast 外部结果 | `/root/autodl-tmp/dmgr-data/reports/froc/paired_ascr_v1_inbreast/diagnostic_summary.md` |
| BN-locked v2 结论 | `/root/autodl-tmp/dmgr-data/reports/froc/paired_ascr_bnlocked_v2_gate/mechanism_conclusion.md` |

### TSUS 与完整乳腺图边界结果

| 产物 | 路径 |
| --- | --- |
| Representation-sign recovery | `/root/autodl-tmp/dmgr-data/representation-sign-recovery-v1/seed9401/analysis_report.md` |
| CBIS 完整乳腺图冻结结果 | `/root/autodl-tmp/dmgr-data/full-mammogram-evaluation-v1/test/analysis_report.md` |
| INbreast 完整乳腺图结果 | `/root/autodl-tmp/dmgr-data/full-mammogram-evaluation-v1/inbreast/analysis_report.md` |

### SOTA 基线比较（已完成并锁定）

| 产物 | 路径 |
| --- | --- |
| 锁定比较协议 | `/root/code/DMGR/confs/sota_comparison_v1.yml` |
| GCDM CBIS 覆盖配置 | `/root/code/DMGR/confs/sota_gcdm_cbis_override_v1.yml` |
| GCDM 5k 有限 checkpoint | `/root/autodl-tmp/dmgr-data/sota-cbis-v1/gcdm/training_v1/runs/2026-07-18T22-22-52_gcdm_cbis_v1/checkpoints/trainstep_checkpoints/epoch=000008-step=000005000.ckpt` |
| GCDM 5k 锁定输出 | `/root/autodl-tmp/dmgr-data/sota-cbis-v1/gcdm/locked_outputs/step5000/` |
| GCDM validation 分析 | `/root/autodl-tmp/dmgr-data/sota-cbis-v1/gcdm/froc_validation/analysis_report.md` |
| GCDM frozen transfer lock | `/root/autodl-tmp/dmgr-data/sota-cbis-v1/gcdm/frozen_transfer_lock.json` |
| GCDM frozen CBIS 分析 | `/root/autodl-tmp/dmgr-data/sota-cbis-v1/gcdm/froc_frozen_test/analysis_report.md` |
| GCDM INbreast 分析 | `/root/autodl-tmp/dmgr-data/sota-cbis-v1/gcdm/froc_inbreast/analysis_report.md` |
| Repaired ASCR 固定阈值分析 | `/root/autodl-tmp/dmgr-data/reports/froc/cbis_fixed_repaired_ascr_threshold_v1/analysis_report.md` |
| Repaired ASCR 跨骨干确认 | `/root/autodl-tmp/dmgr-data/repaired-ascr-backbone-confirmation-v1/analysis_report.md` |
| 固定 66 对映射 | `/root/autodl-tmp/dmgr-data/sota-cbis-v1/locked_pair_mapping.csv` |
| LeFusion 训练损失选定 15k checkpoint | `/root/autodl-tmp/dmgr-data/sota-cbis-v1/lefusion/checkpoints/model-3.pt` |
| LeFusion 15k 锁定输出 | `/root/autodl-tmp/dmgr-data/sota-cbis-v1/lefusion/locked_outputs/step15000/` |
| LeFusion validation FROC | `/root/autodl-tmp/dmgr-data/sota-cbis-v1/lefusion/froc_validation/` |
| LeFusion frozen transfer lock | `/root/autodl-tmp/dmgr-data/sota-cbis-v1/lefusion/frozen_transfer_lock.json` |
| LeFusion frozen CBIS analysis | `/root/autodl-tmp/dmgr-data/sota-cbis-v1/lefusion/froc_frozen_test/analysis_report.md` |
| LeFusion INbreast analysis | `/root/autodl-tmp/dmgr-data/sota-cbis-v1/lefusion/froc_inbreast/analysis_report.md` |
| 第三方兼容补丁 | `/root/code/DMGR/vendor_patches/` |

LeFusion 的 15k checkpoint 是按训练前约定的 1000-step 平均训练损失选择，不是 validation-best。RePaint 2/2 锁定推理和打包已完成；packaged manifest SHA-256 为 `d8356ca841091a800355873692bb06a7c9bf5a80039ddca6ba23138105b6af98`。

| 方法 | FRDv1 ↓ | CleanFID ↓ | lesion IoU ↑ | component recall ↑ | mask spill ratio ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| GCDM 5k | 5.8362 | 109.95 | 0.2981 | 0.8674 | 0.6354 |
| LeFusion 15k | 5.6068 | 103.40 | 0.0396 | 0.1010 | 0.0850 |
| Repaired ASCR | 5.4321 | 78.82 | 0.6358 | 0.8977 | 0.0110 |

LeFusion 在五项生成指标上均未超过 repaired ASCR，尤其指定病灶位置的有效微钙化成分召回很低。GCDM 的 component recall 较高，但 mask spill ratio 达 `0.6354`，说明生成了大量指定区域外高频候选。这里的 spill 是高通候选落在 mask 外的比例，不等同于像素覆盖范围。CleanFID 在每组 66 张和协方差可能奇异的条件下只作描述性附加指标。GCDM 5k validation CPM 没有超过 repaired ASCR 或 LeFusion；它只代表最后一个有限 checkpoint，不代表完整 20k 潜力。

### Checkpoint 根目录

| 模型 | 路径 |
| --- | --- |
| Canonical 主比较 | `/root/autodl-tmp/dmgr-data/downstream/augmentation_baselines_v1/` |
| Copy-Paste v2 | `/root/autodl-tmp/dmgr-data/downstream/copy_paste_v2/` |
| SPADE | `/root/autodl-tmp/dmgr-data/downstream/spade_v1/` |
| DDPM | `/root/autodl-tmp/dmgr-data/downstream/ddpm_inpainting_v1/` |
| 跨骨干 | `/root/autodl-tmp/dmgr-data/downstream/backbone_comparison_v1/` |
| Paired-ASCR v1 网格与锁定候选 | `/root/autodl-tmp/dmgr-data/paired-ascr-v1/` |
| Paired-ASCR BN-locked v2 | `/root/autodl-tmp/dmgr-data/paired-ascr-bnlocked-v2/` |

## 7. 一句话当前判断

Canonical ASCR 已证明其在 Small CNN、256×256 评估块级冻结 CBIS 测试上的检出优势，但该优势没有迁移成已确认或实用的完整乳腺图性能；ASCR 修复已经冻结，LeFusion 和 GCDM 的锁定 SOTA 比较也已完成，当前应停止模型调参并收口论文表格与 Results。
