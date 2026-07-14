# paper_storyline_v1 — 可写进开题/论文/实验计划的主线版本

> 历史论文规划快照（2026-07-04）：其中“当前缺失”和候选题目尚未按后续实验重写，不能直接作为当前论文正文。最新可支持的主张见 `current_paper_evidence_2026-07-14.md`、registry 与主实验日志顶部摘要。

日期：2026-07-04
定位：这份文件把前四份审计（innovation_audit / downstream_task_and_metrics / baseline_and_sota_plan / architecture_innovation_plan）收敛成一条可执行的论文主线。用直白语言写，不写空话。

## 2026-07-14 当前优先主线

本节覆盖下方 7 月 4 日的候选计划。下方 SMCR、A0-score、困难样本判决线和“尚无冻结测试”等内容只保留为历史设计，不代表当前论文状态。

当前最可辩护的论文定位是：**在严格锁定的 lesion-level fixed-FP 协议下，系统比较微钙化合成增强方法，并证明 ASCR 在 Small CNN 的冻结 CBIS 测试上带来稳定检出收益，同时揭示误报控制、外部域和显式病灶--背景配对约束的边界。**

主证据链：

1. ASCR 在冻结 CBIS 上达到 `0.6061 ± 0.0159` CPM，Real-only 为 `0.5362 ± 0.0332`；配对差 `+0.0699`，5/5 seed 获胜，`p=0.0065`。
2. 同一冻结协议包含 Real-only oversampling、Simple Insert、Poisson Blending、Copy-Paste v2、SPADE 和受控 DDPM Inpainting，避免只和弱基线比较。
3. 固定原 ASCR 验证阈值后，测试敏感度为 `0.6485`，正常 FP 为 `0.9646/256×256 evaluation patch`。该单位不能表述为整幅乳腺摄影图的 FP/image。
4. 跨骨干结果是诊断性证据，不能支持“检测器无关”的普遍优势。
5. 两种 AI 伪影 hard-negative 方案均未提高整体 CPM；低 FP 区间信号只能作为探索性观察。
6. Paired-ASCR v1 未通过冻结 CPM 非劣门槛。v2 锁定 low 分支 BatchNorm 后，pair loss 仍不优于 lambda-zero 对照，并且没有建立固定阈值误报控制。

建议的论文贡献不超过三条：

1. 在 patient-disjoint、五 seed、锁定阈值与冻结测试协议下，给出多类生成/增强方法的公平 lesion-level 检测比较。
2. 证明 ASCR 在 Small CNN 冻结 CBIS 上相对无合成训练产生稳定 CPM 收益。
3. 通过固定阈值、外部数据、hard-negative 和 Paired-ASCR 诊断，刻画增益的适用边界：更高重新校准敏感度不自动意味着更低误报或跨域、跨骨干普遍有效。

推荐结果组织：主文放冻结 CBIS 方法比较、ASCR 对 Real-only 的逐 seed 差值和固定阈值结果；补充材料放跨骨干、INbreast、hard-negative、Paired-ASCR v1/v2 和所有 invalid/negative 审计说明。

当前不应继续提出新的 Paired-ASCR 网格或重复使用已经看过的冻结 CBIS/INbreast。若论文仍需要独立外部确认，必须先锁定一个此前未用于选择的新数据集或新评估设计。

---

## 0. 先说最重要的一句

当前项目**还没有论文级方法创新**。已有的最强结果（`mixed_67simple_33v3 + NMS0.2/lightCC`, FROC Avg 0.7602）是"数据增广配方 + 检测后处理"的工程组合，相对最公平的对手（simple insert final 0.7181）只高 +0.042，n=3 配对检验 p=0.27，不显著。两个曾被寄望的方法贡献（anatomy gate、calc-specific consistency）都是负结果。

但审计也发现了一个**真正的机会**：DMGR 的核心机制——score/gradient 级 rectification（原文式11–15）——**在这个项目里从未被实现过**。现有所有"rectification"都是图像域 alpha 混合。所以用户提出的"双流形 + 采样期 score/gradient 耦合"不是换皮，而是第一次真正把 DMGR 的机制在钼靶上实现并检验。这条路径有资格作为论文主贡献。

下面给两个版本：**主推版本（走 score rectification 新方法）**和**保底版本（诚实的负结果/实用配方研究）**。风险点在最后写明如何收缩。

---

## 1. 论文暂定题目

**主推（若新方法在 BI-RADS 4 / malignant 上打出显著增量）：**

> Score-Space Manifold-Coupled Rectification for Microcalcification Synthesis: Anatomy-Aware Trajectory Guidance and Lesion-Level Detection Gains on CBIS-DDSM

中文工作名：**面向乳腺微钙化合成的分数空间双流形耦合校正（SMCR）**

**保底（若新方法不显著）：**

> When Manifold Rectification Fails on Sparse Lesions: A Fair Study of Diffusion-Based Microcalcification Augmentation for Lesion-Level Detection

---

## 2. 研究问题

一句话：**能否让"病灶纹理真实、解剖背景不乱、mask 外不污染、微钙化高频保留"这四个约束在扩散采样过程中被同时满足，并让下游 lesion-level 检测（尤其困难样本）真正受益？**

拆成三个可证伪的子问题：
1. **RQ1（机制）** 把 Global/Local 两个流形的耦合从"图像域 alpha 混合"升级为"采样期 score/gradient 级投影"，是否在 mask 外保真（ΔOUT）和边界一致性上明显优于混合式融合？
2. **RQ2（诊断原语）** 用稀疏 top-k / 高频一致性作为**采样期投影约束**（而非事后像素编辑），是否比均匀 L1/L2 一致性更能保住微钙化信号？
3. **RQ3（下游价值）** 上述机制是否在真实 lesion-level FROC 上、尤其在 BI-RADS 4 与 malignant 子集上，稳健（多 seed、held-out test）优于强 baseline（simple insert final / copy-paste final）？

---

## 3. 核心假设

- **H1** DMGR 在 PCB 上有效是因为背景低方差、缺陷是单一拓扑原语；直接搬到钼靶失败，是因为"保护背景"的一致性会同时抹掉稀疏高频钙化信号（已被现有负结果证实）。
- **H2** 若把一致性约束**重构为对稀疏点集/高频不变的采样期投影**，并让它只在低解剖复杂度处生效（anatomy-gated），则可以在不抹掉钙化的前提下压住背景污染。
- **H3** 这种机制的收益应集中在**困难样本**（BI-RADS 4、malignant、dense breast），因为那正是"背景高方差 vs 病灶微弱"冲突最强的地方；在简单样本（BI-RADS 2）上收益会被 baseline 追平。

H3 是全篇的判决线：**如果收益不落在困难样本，领域适配 claim 不成立**（与 `DMGR_乳腺钼靶适配方案.md` §4 的红线一致）。

---

## 4. 方法一句话

在冻结的 Global（解剖）与 Local（病灶）两个扩散流形之间，于反向采样每一步用**anatomy-gated、诊断原语感知的 score/gradient 投影**耦合二者，使合成样本同时满足解剖保真、mask 外零污染与微钙化高频保留。

---

## 5. 主要创新点（≤3 条）

1. **分数空间双流形耦合校正（SMCR core）** — 首次在钼靶上实现 DMGR 式 score-level rectification：不是把 Local 的 `pred_x0` 混进 Global，而是把"向 Local 病灶流形靠近"表达为对 Global 反向轨迹的梯度投影项，逐步注入。这是相对现有 image-blend 融合的机制级改动，也是相对原始 DMGR 的领域适配（把单一 L_consist 换成钙化专用投影）。
2. **诊断原语感知的采样期一致性（calc-primitive projection）** — 把 top-k 稀疏响应 / 高频能量一致性做成**采样期可微投影约束**（而非事后像素 cleanup），解决"L2 一致性把稀疏钙化抹成模糊斑块"的失败模式。
3. **Anatomy-gated 空间门控（content-adaptive gate）** — 用自监督局部复杂度场 ρ(p) 调制上面两项的**空间作用范围**，让 score 投影在致密腺体处收紧、在病灶核心处放开。这是"anatomy gate 作为门控而非直接抑制信号"的修正版——旧版 gate 作为独立负结果保留为消融。

> 若只能保 1 条：保创新点 1（score-space 耦合），另两条作为其组件消融。

---

## 6. 下游任务（冻结）

**CBIS-DDSM 微钙化 lesion-level 合成增强 + ROI-level FROC 检测验证（calcification-only）。**

- 输入：256×256 real normal 背景 + 冻结 Global/Local 生成的合成钙化病灶。
- 输出：合成 composite 图 + lesion mask/bbox + 融合 metadata；下游为检测器训练的额外正样本。
- 划分：patient-disjoint train / val / test。**必须启用现有但未用的 test split（326 cases）**，所有方法/超参选择只在 val，最终数字在 test 报一次。
- mass 明确列 future work。

（历史设计依据见 `../../archive/research_positioning_2026-07-04/downstream_task_and_metrics.md` 任务2。）

---

## 7. 主指标

- **主指标：real lesion-level FROC，average sensitivity over {0.25, 0.5, 1.0, 2.0, 4.0} FP/image（CPM 式平均）**，在 held-out test 上、≥5 seed、报 mean±std。
- **并列主指标（判决线）：BI-RADS 4 子集 与 malignant 子集的同口径 average sensitivity。**
- 辅指标：ΔOUT（mask 外保真，方法1/3的直接证据）、calc radiomics/HF 一致性（方法2的直接证据）、Rep/Mem（隐私，合成相对 copy-paste 的唯一硬优势）。

历史规划要求升级 FROC 的三个弱点：加 IoU/centroid 命中判据、扩到 5 个 FP 点算 CPM、换 ≥1 个真检测器（见 `../../archive/research_positioning_2026-07-04/baseline_and_sota_plan.md` 任务3/4）。完成状态以 `../../CURRENT_STATUS.md` 为准。

---

## 8. Baseline（最低可接受集）

**必须有（同后处理、同 seed、test 上）：**
- Real-only
- Copy-paste（含 Rep/Mem，用来立"合成不复制真实像素"的优势）
- Simple insert final（**最致命对手**，同后处理三 seed 已做：Avg 0.7181±0.0192，mixed−simple=+0.042，paired-t p=0.27，seed 9301 为负；仍缺 patient-level held-out test 行）
- A0 DMGR-as-is（现 image-blend 版）
- **A0-score = 真正的 score-level DMGR（新实现的机制基线，用来隔离"score vs blend"）** ← 现在完全缺失，必补
- 完整方法 SMCR

**最好有：**
- mask-conditioned diffusion inpaint（AnomalyDiffusion 式，真扩散版，非现在的 Telea）
- class-conditional diffusion

**来不及只讨论：** MedSyn / 乳腺专用 GAN 合成 / RoentGen 类文本条件模型（related work 讨论即可）。

（历史完整清单与理由见 `../../archive/research_positioning_2026-07-04/baseline_and_sota_plan.md`。）

---

## 9. 消融实验

按"在 A0-score 基础上逐个加"的加法式消融：

| 组 | 配置 | 隔离的机制 |
|---|---|---|
| A0-blend | 现有 image-blend 融合 | 旧机制基线 |
| A0-score | 真正 score-level rectification（均匀 L_consist） | score vs blend 的净效应 |
| +calc-proj | A0-score + 诊断原语投影（创新点2） | 稀疏/HF 投影是否救回钙化信号 |
| +anat-gate | 上 + ρ(p) 门控（创新点3） | 内容自适应门控是否降 ΔOUT / 涨困难样本 |
| SMCR full | 全量 | 是否互补 |
| (neg) image-space anatomy gate | 旧负结果 | 说明"作为抑制项"为何失败 |
| (neg) post-hoc calc cleanup | 旧负结果 | 说明"事后编辑"为何不够 |

每组都按 BI-RADS 分层报，重点看 **+calc-proj 和 +anat-gate 在 BI-RADS 4 / malignant 上的增量**——这是全篇最硬的两个数字。

---

## 10. 预期结果

- **强**：SMCR full 在 test 上 overall CPM 显著高于 simple insert final（多 seed，配对检验 p<0.05），且 BI-RADS 4 / malignant 增量 ≥ 2×std，ΔOUT 明显低于 blend。→ 主推版本成立。
- **中**：overall 与 simple insert 持平，但 BI-RADS 4 / malignant 稳健更高，且 ΔOUT/HF 一致性有清晰机制证据。→ 仍可作方法论文，主打困难样本 + 机制。
- **弱/负**：overall 与困难样本都不显著超过 simple insert。→ 收缩为保底版本（负结果/警示研究 + 实用配方 + Rep/Mem 优势）。

历史判据（见 `../../archive/research_positioning_2026-07-04/baseline_and_sota_plan.md` 任务5）：单 seed 提升一律不作数（本项目已被 hybrid 0.8478→0.7112 的崩塌证明 seed 敏感）；至少 5 seed；overall +0.04 且困难样本 ≥2×std 才算强。

---

## 11. 风险点

1. **seed 敏感性（最高风险）**：本 pipeline 单 seed 波动能到 ±0.12。缓解：≥5 seed、held-out test、配对检验、报 per-seed。
2. **score rectification 可能仍抹钙化**：这正是要测的假设。缓解：calc-proj 投影 + anatomy gate 双保险；先 n=16/64 质量门控（ΔOUT、HF、contrast）再上 FROC，别盲跑。
3. **弱检测器**：sliding-window patch-CNN 命中判据太松。缓解：升级判据 + 加真检测器；否则审稿人可一击否定。
4. **无 test split 的历史包袱**：过去所有选择都在 val。缓解：立刻切 test，最终数字只在 test 报一次；val 只用于选型。
5. **A0 标签合法性**：现有 A0 不是 score-level DMGR。缓解：实现 A0-score，Related Work 诚实说明"我们首次公平实现了 DMGR 机制"。
6. **算力/时间**：score rectification 要改采样循环、多 seed、多检测器。缓解：Global/Local 冻结不动，只改采样期算子；先小 n 门控再放大。

---

## 12. 如果结果不理想，如何收缩贡献

按优先级从高到低收缩，每一步都仍可发表：

1. **保 overall 不显著、困难样本显著** → 论文主打"困难样本 + 机制证据（ΔOUT/HF）"，overall 诚实标注持平。
2. **困难样本也不显著，但 score-vs-blend 有清晰机制差异** → 定位为"首次在钼靶公平实现并剖析 DMGR score rectification"的机制研究 + 负结果，主结论："topology-preserving rectification 对稀疏高频病灶原语是错误归纳偏置"。这是真实、诚实、可发（期刊/workshop）的领域贡献。
3. **全部不显著** → 保底版本：诚实的公平对比研究，结论是"扩散式病灶合成对 lesion-level 检测只有边际、noisy 的收益，simple insert 是强 practical baseline，合成法唯一硬优势是 Rep/Mem=0（不复制真实像素）"。补齐 §5 缺失 baseline + test split + 统计检验即可成文。

**红线**：任何版本都不得在不同后处理下比较、不得单 seed 下结论、不得把 val 选型当 test 结果。这三条是本项目最容易被审稿人一击即溃的地方。

---

## 附：与现有资产的衔接

- 可直接复用：冻结的 Global/Local checkpoint、composition/FROC/patch-classifier 脚手架、quality.py 的频谱/NN 骨架、BI-RADS/pathology 分层。
- 必须新建：采样期 score-level rectification 算子（改 `_rectified_ddpm_batch`）、采样期 calc-proj 投影、test split 评估、真检测器、CPM/IoU 判据、ΔOUT/radiomics 指标。
- 必须保留为消融/负结果：image-blend 融合、image-space anatomy gate、post-hoc calc cleanup。
