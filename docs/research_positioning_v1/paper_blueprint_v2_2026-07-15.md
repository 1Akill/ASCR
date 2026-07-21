# ASCR 论文蓝图 v2（2026-07-15）

本文件锁定当前证据能够支撑的论文论证、结果结构和缺失项。结果有效性仍以 `DMGR/experiments/registry.csv` 为准；本文件不把 exploratory、negative 或 invalid 实验升级为主证据。

## 1. 一句话论证

在 256×256 乳腺摄影评估块上的微钙化检出任务中，我们使用 anatomy-conditioned score-consistency rectification（ASCR）生成合成阳性训练样本，并在患者互斥、五 seed、阈值锁定的冻结 CBIS-DDSM 测试中观察到相对 Real-only 的稳定 CPM 提升；这一结论仅由 Small CNN 和评估块级 FROC 直接支持，外部误报和跨骨干结果限定了其适用范围。

对应英文工作句：

> In patch-based mammographic microcalcification detection, anatomy-conditioned score-consistency rectification augments positive training examples and improves frozen-test CPM over real-only training under a patient-disjoint five-seed protocol, while external false positives and detector-dependent effects bound the generality of the gain.

## 2. 术语表

| 术语 | 统一写法 | 禁止混用 |
| --- | --- | --- |
| 主方法 | anatomy-conditioned score-consistency rectification (ASCR) | 不把 Paired-ASCR 或 TSUS 写成 ASCR 主方法的一部分 |
| 任务 | microcalcification detection | 不写 mass detection 或 whole-image classification |
| 评估单元 | 256×256 evaluation patch | 不写 full mammogram |
| 误报单位 | FP per 256×256 evaluation patch | 不简写成临床含义不明的 FP/image |
| 主指标 | five-point CPM | 定义为 0.25、0.5、1、2、4 FP/评估块处敏感度均值 |
| 内部数据 | CBIS-DDSM | validation 用于阈值，frozen test 用于最终报告 |
| 外部数据 | INbreast | evaluation-only，不用于选择 |
| 主检测器 | Small CNN | 跨骨干结果只作诊断 |
| 冻结主方法 | canonical ASCR | 不用 Paired-ASCR 验证结果覆盖它 |

## 3. 论文贡献，最多三条

1. 提出并实现 ASCR，在冻结的 Global/Local 扩散生成器之间进行采样轨迹约束，以生成用于微钙化检测训练的合成阳性 patch。
2. 在患者互斥、五 seed、统一下游训练和冻结测试协议下，与 Real-only、阳性过采样、Simple Insert、Poisson Blending、Copy-Paste v2、SPADE 和受控 DDPM Inpainting 进行公平比较；ASCR 在 Small CNN 的冻结 CBIS 测试上取得最高 CPM。
3. 通过固定阈值、INbreast、跨骨干、hard-negative、Paired-ASCR 和 train-only 样本效用诊断，刻画 ASCR 的边界：内部检出收益不等于外部误报改善，也不保证检测器无关或可由简单负样本/配对约束进一步提升。

第三条是边界贡献，不应写成“我们解决了误报”。

## 4. Claim–evidence map

| Claim | Evidence | 状态 | 正文措辞边界 |
| --- | --- | --- | --- |
| ASCR 提高冻结 CBIS 检出性能 | ASCR 0.6061±0.0159；Real-only 0.5362±0.0332；差 +0.0699；5/5 wins；p=0.0065 | supported | 仅 Small CNN、CBIS、评估块级 CPM |
| ASCR 优于本项目中的多种生成/增强基线 | 八方法冻结主表，ASCR 均值最高 | supported | 不写成优于所有现有生成模型 |
| 验证阈值可以迁移到冻结 CBIS | 固定阈值敏感度 0.6485；正常 FP/块 0.9646 | supported | 不能外推为整图 FP |
| ASCR 具有外部敏感度竞争力 | INbreast CPM 0.6534±0.0801，接近 Real-only 0.6558±0.0895 | supported | 不声称显著外部提升；同时报告更高 FP/块 |
| ASCR 对检测器骨干普遍有效 | 多骨干优势不一致 | contradicted | 明确写 detector-dependent |
| hard-negative 已解决误报 | 两个受控实验整体 CPM 均未改善 | contradicted | 只作为负面边界或补充材料 |
| Paired-ASCR 无损降低误报 | 冻结 CPM 非劣失败；固定阈值敏感度下降 | contradicted | 低 FP 工作点只作探索性观察 |
| 可稳定预测单个合成样本的联合效用 | 3/12 候选跨 fold Pareto-safe，但 tail 排序跨 fold 反转 | contradicted | 不继续 TSUS 或 66 候选选择 |
| ASCR 在整张乳腺摄影图上保持收益 | CBIS：0.0193 对 0.0177，差 +0.0016，p=0.4542；INbreast：0.0098 对 0.0065，差 +0.0033，p=0.0949；绝对敏感度极低 | contradicted | 作为尺度迁移负面结果；不得声称临床整图收益 |

## 5. 推荐标题

最稳妥版本：

> Anatomy-conditioned score-consistency rectification improves frozen-test microcalcification detection in mammographic patches

比较研究版本：

> A frozen-test comparison of synthetic augmentation methods for mammographic microcalcification detection

边界导向版本：

> Synthetic microcalcification augmentation improves internal detection but exposes false-positive and detector-dependent limits

首选第一项。若目标期刊更重视 benchmark 而不是方法新颖性，再改用第二项。

## 6. 摘要骨架

1. 临床/任务背景：微钙化稀疏、阳性训练数据有限，合成增强可能改善检出。
2. 缺口：生成质量不直接等于固定误报条件下的 lesion-level 检出收益，现有比较容易混用阈值、后处理和数据划分。
3. 方法：ASCR + patient-disjoint、统一下游训练、五 seed、冻结测试协议。
4. 主结果：冻结 CBIS 上 ASCR 0.6061±0.0159，对 Real-only 0.5362±0.0332，差 +0.0699，5/5 wins，p=0.0065。
5. 外部与边界：INbreast CPM 接近最佳 Real-only，但 FP/评估块更高；跨骨干收益不一致。
6. 结论：ASCR 能在锁定的 patch-based 内部协议下提高检出，但冻结整图评估未确认该收益，且不能推断检测器无关泛化。

摘要应最后写。若提及 `whole mammogram`，只能报告未确认且绝对敏感度很低的负面尺度迁移结果。

## 7. Introduction 结构

采用 `application-first → technical bottleneck → evaluation gap → present study`。

1. 微钙化检出依赖稀疏高频病灶，阳性样本和病灶形态覆盖有限。
2. 复制粘贴、融合、GAN/扩散生成可以扩大训练集，但图像逼真度不能保证固定误报下的病灶检出收益。
3. 现有合成增强比较常受数据泄漏、阈值重标定、后处理差异和单 seed 波动影响，因此需要冻结的 lesion-level 检测协议。
4. 本文提出 ASCR，并在八方法、五 seed、CBIS 冻结测试及 INbreast 外部评估中检验其收益与边界。

Introduction 不提前展开 Paired-ASCR、NTIS 或 TSUS。

## 8. Methods 结构

1. **Task and data partitions**：CBIS patient-disjoint train/validation/test；INbreast evaluation-only。
2. **Global and Local generative branches**：背景与局部病灶生成器的输入、训练数据和冻结方式。
3. **ASCR sampling**：任务定义、采样轨迹、x0 target、稀疏响应与边界约束；每个模块按 motivation–mechanism–ablation hook 描述。
4. **Synthetic training set construction**：背景、位置、mask、病灶来源和数量匹配。
5. **Downstream detector**：Small CNN、统一优化器、seed、增强和数据量控制。
6. **Lesion-level FROC**：滑窗、stride、NMS、component filter、命中规则、五个 FP 工作点和 CPM。
7. **Statistics and locking**：阈值来源、paired test、冻结测试访问规则。
8. **External and diagnostic analyses**：INbreast、跨骨干、固定阈值和负面实验的预设角色。

方法章节当前最大缺口是没有一份紧凑的 canonical ASCR 数学定义与参数表。应从最终 v7a 配置和 `dmgr_medical/ascr.py` 提取，不从历史方案拼接。

## 9. Results 证据阶梯

### R1. ASCR generation and protocol validity

- 展示 ASCR pipeline、代表性图像、mask 外保真、重复/记忆审计和患者划分。
- 目标是证明比较可执行且无明显泄漏，不把生成指标写成临床有效性。

### R2. Frozen CBIS primary comparison

- 八方法主表。
- ASCR 对 Real-only 的逐 seed paired difference。
- 五工作点 FROC 曲线或点图。
- 这是全文唯一主性能结论。

### R3. Fixed-threshold behavior

- 固定原 ASCR validation 阈值后的敏感度和正常 FP/评估块。
- 区分重新校准 CPM 与固定阈值部署行为。

### R4. External evaluation and detector dependence

- INbreast CPM 与 FP/评估块并列报告。
- 多骨干结果只用于说明收益依赖检测器，不做普遍性主张。

### R5. Full-mammogram scale-transfer boundary

- CBIS frozen test：ASCR `0.0193±0.0036`，Real-only `0.0177±0.0011`，差 `+0.0016`，95% CI `[−0.0038,+0.0069]`，`p=0.4542`。
- INbreast：ASCR `0.0098±0.0031`，Real-only `0.0065±0.0019`，差 `+0.0033`，95% CI `[−0.0009,+0.0076]`，`p=0.0949`。
- 两个数据集的绝对敏感度均极低；该结果否定把 patch 级增益直接外推到完整乳腺图的主张。

### R6. Failure modes and unsuccessful mitigation

- 主文只保留一个紧凑边界段落或一张汇总图。
- hard-negative、Paired-ASCR、NTIS 和 representation-sign recovery 的完整数字放补充材料。
- 结果句只报告观察；“为什么失败”放 Discussion。

## 10. 主图与主表

| 编号 | 内容 | 一句话结论 |
| --- | --- | --- |
| Fig. 1 | 数据划分、Global/Local 生成与 ASCR 采样、下游 FROC pipeline | 方法和冻结协议如何避免信息混用 |
| Fig. 2 | 代表性合成 patch、mask、差分图和边界/信号指标 | ASCR 生成可用于受控下游比较 |
| Table 1 | 八方法冻结 CBIS CPM，mean±SD | ASCR 在 Small CNN 主比较中最高 |
| Fig. 3 | 五工作点 FROC + ASCR−Real-only 逐 seed 差值 | 主收益跨五个 seed 稳定 |
| Table 2 | CBIS 固定阈值与 INbreast CPM/FP | 内部收益伴随外部误报边界 |
| Fig. 4 | 多骨干效应图或 forest plot | ASCR 收益不是 detector-independent |

补充材料：全部 per-seed 表、生成参数、Copy-Paste v2 修正、SPADE/DDPM 细节、随机源诊断、hard-negative、Paired-ASCR、NTIS 和 representation-sign recovery。

## 11. Discussion 论证

1. ASCR 的核心价值是冻结内部协议下稳定提高微钙化检出，而不是生成图像视觉质量本身。
2. INbreast 和固定阈值结果表明，重新校准的敏感度收益不自动转化为更低误报。
3. 跨骨干差异表明合成数据收益与下游归纳偏置、采样轨迹和负背景选择相互作用。
4. hard-negative 与 Paired-ASCR 的失败排除了两个简单解释：增加少量伪影负样本或施加病灶–环带吸引约束不足以稳定改变联合效用。
5. representation-sign recovery 发现候选级效应存在，但正常尾部排序跨患者 fold 反转，说明数据选择代理比病灶收益预测更难。
6. 主要限制：主优势的评估单位是 256×256 patch，且仅由 Small CNN 支持；完整乳腺图冻结评估绝对敏感度很低；专家误报分类和新确认集尚缺失。

## 12. 审稿风险与处理

| 风险 | 当前判断 | 处理 |
| --- | --- | --- |
| 方法贡献看起来像复杂增强配方 | needs revision | 给出 canonical 数学定义；把每个约束连接到明确失败模式；避免罗列参数 |
| 缺少干净的 ASCR 组件消融 | needs evidence | 优先整理已有 validation-only 受控演进；若无法形成同协议消融表，弱化组件级因果主张 |
| FP/image 单位可能误导 | pass if corrected | 全文统一为 FP per 256×256 evaluation patch |
| 外部泛化并未改善 | pass if bounded | CPM 与 FP 同表；写竞争性敏感度而非外部领先 |
| 跨骨干不稳定 | pass if bounded | 作为 detector-dependence 发现，不隐藏负结果 |
| 冻结测试已被多次查看 | pass for canonical only | 不再用该测试选择或修改 ASCR；新变体结果不能覆盖 canonical 主结论 |
| patch 级收益不能迁移到整图临床单位 | contradicted | 正文报告冻结负面结果；不继续用 test 调整整图 pipeline 或模型 |

## 13. 下一步顺序

1. 从现有 validation 历史中审计是否能构成同协议 ASCR 组件消融；不能则明确删除组件因果 claim。
2. 生成 Table 1、Fig. 3、Table 2 和完整乳腺图边界结果的可复现数据表与绘图输入。
3. 先写 Results，再写 Introduction/Conclusion、Methods、Discussion，最后写 Abstract。
4. 目标期刊确定后再调整 Related Work 独立成节还是并入 Introduction。

## 14. 当前缺失输入

- 目标期刊、字数和版式。
- canonical ASCR 的最终数学定义、最小参数表与可复现配置映射。
- 能否从已有 validation 实验形成无协议漂移的组件消融。
- 代码、checkpoint、合成数据和患者数据的公开范围。
