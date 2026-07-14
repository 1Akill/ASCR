# Baseline / SOTA 对比计划 + 结果充分性判据（Task 4 & 5）

> 归档说明：本文件是 2026-07-04 的 baseline 规划，完成度和结果已被当前状态页及实验注册表取代。

> 历史快照（2026-07-04）：基线需求表不再表示当前完成度。修正版 Copy-Paste、Poisson、SPADE 和 mask-conditioned DDPM 已完成；旧 Copy-Paste v1 已判无效。以 `../../DMGR/experiments/registry.csv` 为准。

日期：2026-07-04
状态：本文件列出**必须对比的 baseline / SOTA**，并回答"指标大概要达到什么程度才有说服力"。所有判据基于现有 322 val 例 + 326 test 例、3 seed、patch-CNN 检测器的前提，若换更大数据集或真检测器则需重估。

---

## Part A：Baseline / SOTA 对比对象（Task 4）

### A 组：生成方法 baseline（最关键）

| 对比对象 | 类型 | 为什么要比 | 是否必须实验对比 | 是否只需文献讨论 | 当前项目是否已有 |
| --- | --- | --- | --- | --- | --- |
| **Real-only** | 数据地板 | 下游地板线 | **必须** | 否 | 有 |
| **Copy-paste lesion** | 非生成 baseline | **最便宜增广**，Rep/Mem 高但能拿到合成的数据增量 | **必须** | 否 | 有 |
| **Random crop / CutMix** | 非生成 baseline | 传统 augmentation 对照 | 应有 | 否 | 缺 |
| **DMGR 原版 (A0)** | 框架迁移 baseline | **最关键**：量化"适配增量 vs 框架贡献" | **必须** | 否 | 有（但见疑点 §A.9） |
| **Simple insert (100%)** | 组合 baseline | 当前 mixed 是 67% simple，必须有 100% simple 同后处理的对照才能声称 mixed 本身有价值 | **必须** | 否 | **已有**（matched simple-insert control）|
| **Unconditional DDPM (local-only)** | 单模型 baseline | 只用病灶分支能否成立 | 应有 | 否 | 有（local-only 样本，但未进 FROC 主表） |
| **Unconditional DDPM (global-only)** | 单模型 baseline | 只用背景分支，理论上敏感度大跌 | 应有 | 否 | 有（但未正式进主表） |
| **Mask-conditioned inpainting** | 单流生成 baseline | AnomalyDiffusion / RePaint 式 | 应有 | 否 | **有**（`mask_inpaint_baseline`，supplemental） |
| **Class-conditional diffusion** | conditional generation | 把 pathology/assessment 当 class label | 建议有 | 可只讨论 | 缺 |
| **Latent diffusion (Stable Diffusion 式)** | 潜空间生成 | 医学图像生成主流 | 可只讨论 | 应讨论 | 缺 |

**最低可接受组合（baseline）**：
- **必须有**：Real-only、Copy-paste、A0-DMGR-as-is、Simple-insert (100% 同后处理)。
- **最好有**：Random-crop/CutMix、local-only、mask-inpaint。
- **来不及可只讨论**：Class-conditional、Latent diffusion。

**关于 Simple insert 100% + NMS0.2/lightCC 对照（已完成，勘误）**：此对照**已经跑过**。结论不是"缺"，而是"已做且不利于 mixed"：simple_insert_256_final Avg = 0.7181 ± 0.0192，mixed_256_final Avg = 0.7602 ± 0.0586，**mixed − simple = +0.0421，paired-t p=0.2694，且 seed 9301 为负（−0.013）**。也就是说 mixed 相对最公平对手在 n=3 下不显著。因此真正缺的不是这个 baseline，而是**独立 patient-level held-out test + 更多 seed**，用来判断这 +0.042 是否稳定存在。

### A.9 关于 A0 的澄清（innovation_audit 已确认）

`A0 (DMGR-as-is)` 在代码里是 `_rectified_ddpm_batch` 的 `legacy_blend` 模式，是**两个冻结模型的 `pred_x0` 逐步 alpha 融合 + RePaint 背景约束**，**不是** DMGR 原文的 score-level gradient rectification（式11–15）。因此：
- 若把 A0 标为"DMGR 原版逐式照搬"，会误导审稿人。
- 应改标为"Dual-branch x0-blending with RePaint constraint"，并在 Related 里诚实说明：DMGR 的 score-rectification 机制在本工作中未实现，本文测试的是双模型 alpha 融合变体。
- 或者，真正实现一个 score-level 版本作为 A0（见 architecture_innovation_plan），那才能叫"DMGR-as-is"。

### B 组：下游检测 baseline（次要但应有）

| 对比对象 | 为什么要比 | 是否必须 | 当前是否已有 |
| --- | --- | --- | --- |
| Detector without synthetic data | = Real-only | **必须** | 有 |
| Detector + traditional augmentation | 非生成增广对照 | 应有 | 缺（无 random-crop/flip/contrast） |
| Detector + original DMGR synthetic data | = A0 | **必须** | 有 |
| Detector + current proposed method | 当前 mixed | **必须** | 有 |
| Detector + real-data upper bound | 若能做，真实"test"正样本全加训练 | 建议 | 缺 |

### C 组：乳腺钙化检测 / 生成相关 SOTA

必须在 Related / Discussion 讨论，**至少 2–3 篇需要实验对比**。

**钙化检测 SOTA（必须讨论，1–2 篇最好对比）**：
- **INbreast / DDSM CAD 竞赛方法**（Mordang 2016, Bria 2016, Chougrad 2018）：经典钙化 CAD，通常报 FROC / CPM，可直接对齐。
- **深度检测器 on CBIS-DDSM**（Al-Masni 2018 YOLO, Shen 2019 Faster-RCNN, Jung 2021）：这几篇在 CBIS 上报了 calc detection 指标，应至少引用、最好复现其中一个作为真检测器对照（而非只有 patch-CNN）。
- **Mass & Calc 联合检测**（Ribli 2018, Tong 2019）：若将来扩 mass，需对比。

**医学图像生成 / 数据增强 SOTA（必须讨论）**：
- **GAN-based lesion synthesis**（Frid-Adar 2018 liver, Bermudez 2018 brain, Muramatsu 2020 mammo mass）：最早的病灶 GAN 增强，应至少文献对比。
- **Diffusion for medical imaging**（Khader 2023 brain MRI pathology, Wolleb 2022 anomaly diffusion）：扩散生成医学图像近期 work，应引。
- **Calcification 专项合成**（若有）：搜 "calcification synthesis / microcalcification generation"，截至 2024 是否有 diffusion-based calc 工作。若有，必对比；若无，是加分项（gap）。

**已知需讨论但可不对比的（Related Work 即可）**：
- ControlNet / T2I-Adapter：mask-controlled generation 通用框架，可作为"条件生成"讨论，但不强求医学域复现。
- Stable Diffusion / Latent Diffusion：潜空间生成，应讨论为何本文在像素域（医学高频细节 + 单通道小 patch）。
- DDPM / DDIM / RePaint 原文：必引，作为本文扩散骨架来源。

### 对比表格（最低要求）

| 对比对象 | 类型 | 是否必须实验对比 | 是否只需文献讨论 | 当前项目是否已有 |
| --- | --- | --- | --- | --- |
| Real-only | 地板 | **必须** | 否 | 有 |
| Copy-paste | 非生成 | **必须** | 否 | 有 |
| A0 dual-branch blend | 框架迁移 | **必须** | 否 | 有（需改标签） |
| Simple insert 100% | 组合 baseline | **必须补** | 否 | **缺** |
| Mask inpaint | 单流生成 | 建议 | 否 | 有（supplemental） |
| Local-only DDPM | 单模型 | 建议 | 否 | 有（未进主表） |
| INbreast/DDSM CAD | 钙化检测 SOTA | 最好 1–2 篇 | 应讨论 | 缺 |
| Deep detector on CBIS | 真检测器 | 最好 1 篇 | 应讨论 | 缺 |
| GAN-based lesion synthesis | 生成 SOTA | 可只讨论 | **必须讨论** | 缺 |
| Diffusion medical imaging | 生成 SOTA | 可只讨论 | **必须讨论** | 缺 |

---

## Part B：结果充分性判据（Task 5）

### B.1 FROC 敏感度提升需要多大才有说服力？

基于现有 322 val 例（121 患者）、3 seed、patch-CNN 检测器的前提：

**强结果（可以作为主贡献写）**：
- **average sensitivity 提升 ≥0.04**（相对 Real-only 或 A0），**且在至少 2 个 seed 上一致、paired t-test p<0.05**。
- 同时 **BI-RADS-4 子集提升 ≥0.05 且 malignant 子集提升 ≥0.04**（困难样本有效）。
- FP/image 不升高（若升高，必须 <0.2 FP/image 且可临床解释）。

**中等结果（可以写，但要诚实标注不确定性）**：
- average sensitivity 提升 **0.02–0.04**，至少 2/3 seed 一致，p<0.10。
- BI-RADS-4 / malignant **至少一个子集提升 ≥0.03**，另一个不下降。
- FP/image 不升高。
- **必须明确说明"n=3 seed，322 例，non-definitive"**。

**弱结果（可以写成 pilot / workshop，不建议投顶会）**：
- average sensitivity 提升 **0.01–0.02**，seed 间波动大，p≥0.10。
- 或者整体不涨但在某个**极小子集**（如 assessment=5 或某个 density）涨，但该子集 <30 例。
- 必须写成"exploratory study"或"pilot validation"。

**不建议投稿结果（negative / inconclusive，应转 warning 定位或补实验）**：
- average sensitivity 提升 <0.01。
- 或者提升但 **BI-RADS-4 / malignant 反降**（说明增益来自简单样本，困难样本更差）。
- 或者提升但 **FP/image 升高 >0.3**（假阳爆炸）。
- 或者只在 val 选、未在独立 test 确认（当前状态）。

### B.2 单 seed 是否足够？

**否。** 理由：
1. 现有 3-seed 实验已显示 seed-to-seed 波动 std≈0.06–0.12。单 seed 结果完全可能是随机波动。
2. 审稿人会要求至少 3 seed（医学 AI 标准）或 5 seed（更严格）。
3. 当前 hybrid trajectory (模块 28) 就是单 seed 涨、三 seed 跌的例子，若只报单 seed 会误导。

**至少需要 3 个 seed**，且应报 per-seed 值 + mean±std，便于读者自判。若资源充足，5 seed 更好。

### B.3 如果平均提升很小，但在 malignant / assessment=4 / dense breast / difficult samples 上提升明显，是否能作为贡献？

**可以，但需满足三个条件**：
1. 该子集 **至少有 50 例以上**（否则统计功效不足）。现有 malignant=100、assessment=4≈135，够；若是更小子集（如 density-D + malignant 交集）可能不够。
2. 提升 **≥0.05 且 paired p<0.05**（子集小，需更大 effect size）。
3. **整体不能下降**（允许持平，不能为了子集牺牲大盘）。

若满足，可写成"the method preferentially improves sensitivity on clinically challenging BI-RADS-4 / malignant cases"，是合理的 targeted 贡献。但仍需在 Limitation 里说明"overall gain is modest"。

### B.4 如果 overall 提升但困难样本下降，是否应该否定？

**应该。** 这说明方法在学简单样本的统计规律、对困难样本失效，临床价值存疑。审稿人会问"为什么要用你的方法，而不是只在简单样本上多标几个真实数据"。

唯一例外：若能证明困难样本下降是因为 baseline 在困难样本上**过拟合 / 记忆**，而新方法虽然困难样本略降、但整体泛化更好 + Rep/Mem=0。这需要额外 memorization 分析支撑。

### B.5 什么结果可以写成主论文？什么只能写 negative / ablation？

| 结果模式 | 主论文 | Negative / workshop |
| --- | --- | --- |
| overall ↑ ≥0.04 且 BI-RADS-4 ↑ ≥0.05 | **主论文（method track）** | — |
| overall ↑ 0.02–0.04，BI-RADS-4 ↑ 0.03–0.05，3 seed | 主论文（application track / 期刊） | — |
| overall ↑ 0.01–0.02，seed 波动大 | — | workshop / short |
| overall 平、仅某小子集 ↑ | — | workshop / negative |
| **anatomy-gate / calc-specific 下降或平**（当前状态） | — | **warning study / negative** |
| mixed ≈ simple insert 100%（若补后确认） | — | practical recipe，非 method |

**当前项目若补完 §A.1 的缺失 baseline 后，大概率落在哪一档？**
- 若 `simple insert 100% + NMS0.2/lightCC` 三 seed 结果 ≈ 当前 mixed（0.7602），则 **mixed 本身无方法贡献**，只能定位成"实用配方 + negative rectification study"。
- 若 simple 100% 明显低于 mixed（>0.03），则 mixed 勉强算 practical contribution，但仍需在独立 test 确认。
- 无论哪种，anatomy-gate / calc-specific 都是 negative，应作为"迁移失败分析"写。

### B.6 标准表述模板（根据结果档位）

**若强结果**：
> "Our anatomy-adaptive rectification improves lesion-level sensitivity from 0.568 (real-only) to 0.XXX (p<0.05, 3 seeds, 322 test lesions), with pronounced gains on BI-RADS-4 challenging cases (0.YYY vs 0.ZZZ baseline, p<0.01)."

**若中等结果**：
> "The proposed method achieves moderate improvement in average sensitivity (0.XXX vs baseline 0.YYY, mean over 3 seeds, p=0.08), with the gain more evident in malignant subset (0.AAA vs 0.BBB). Given the limited test set size (n=322), further validation on held-out patients is warranted."

**若负结果（anatomy-gate）**：
> "Contrary to expectation, anatomy-aware gating did not improve—and in fact slightly degraded—sensitivity on BI-RADS-4 challenging cases (0.597 vs 0.605 baseline). This negative result suggests that background-consistency mechanisms effective on engineered PCB defects may suppress detector-relevant signal for sparse high-frequency microcalcifications."

**若只是配方（mixed ≈ simple）**：
> "We find that a moderate mixture of simple insertion with post-processed variants, combined with stricter NMS, yields practical detection gains. However, the underlying trajectory-rectification mechanism does not outperform simple insertion, indicating that the benefit arises primarily from data augmentation scale and post-processing rather than architectural innovation."

---

## Part C：与 SOTA 对齐的数字参考

### 钙化检测文献典型指标（CBIS-DDSM / INbreast）

| 工作 | 数据集 | 指标 | 值 | 备注 |
| --- | --- | --- | --- | --- |
| Mordang 2016 | INbreast | FROC sensitivity @0.5 FP/image | ≈0.80 | 经典 CAD baseline |
| Al-Masni 2018 | CBIS-DDSM | mAP (calc) | 0.74 | YOLO-based |
| Shen 2019 | CBIS-DDSM | sensitivity @1.0 FP/image | ≈0.85 | Faster-RCNN + RPN |
| 当前 Real-only | CBIS-DDSM val | sensitivity @1.0 FP/image | 0.609 | patch-CNN，非真检测器 |
| 当前 mixed | CBIS-DDSM val | sensitivity @1.0 FP/image | 0.755 | patch-CNN + NMS0.2 |

**对齐建议**：
- 若补一个真检测器（Faster-RCNN / RetinaNet / YOLOv8），应至少报 Real-only 在该检测器上的 baseline，再报 +synthetic 的提升。
- 当前 patch-CNN 数字无法和文献直接比（任务不同：文献是全图检测，本文是 patch 分类滑窗）。应在 Method 明确说明、或补一个真检测器。

---

## 总结：最低要求清单

**必须补的 baseline（优先级递减）**：
1. **独立 patient-level held-out test split（326 例）上的主结果确认**（方法学必须）。
2. **5+ seed 重跑 simple-insert final vs mixed final**（当前 n=3，p=0.27 不显著；需更多 seed 判断 +0.042 是否稳定）。
3. Random crop / flip / contrast 等传统 augmentation baseline（对齐常规做法）。
4. 至少一个真检测器（Faster-RCNN / YOLO）的 Real-only + mixed 对比（对齐钙化检测文献）。

**必须讨论的 SOTA（Related Work）**：
- 钙化检测：Al-Masni 2018、Shen 2019、Ribli 2018（至少 2 篇）。
- 医学生成：Frid-Adar 2018 GAN、Khader 2023 / Wolleb 2022 diffusion（至少 3 篇）。
- 扩散生成骨架：DDPM / DDIM / RePaint（必引）。

**结果充分性下限**：
- **强结果下限**：Avg +0.04、BI-RADS-4 +0.05、3 seed、p<0.05、独立 test。
- **可发下限**：Avg +0.02、至少一个子集 +0.03、3 seed、p<0.10、test 确认、诚实标注不确定性。
- **不建议投稿**：<0.01 或困难样本降或只在 val 选未 test。
