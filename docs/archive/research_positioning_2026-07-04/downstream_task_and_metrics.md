# 下游任务冻结 + 指标体系（Task 2 & 3）

> 归档说明：本文件是 2026-07-04 的任务与指标设计快照。当前任务和评估口径见 `/root/code/CURRENT_STATUS.md`。

> 历史快照（2026-07-04）：任务设计仍可参考，但“已有/缺失”状态已过时。项目现已完成五点 CPM、INbreast 外部验证和多骨干诊断；最新状态见 registry 与主实验日志。

日期：2026-07-04
状态：本文件锁定论文下游任务定义，并给出三层指标体系。所有数字来自先前的内部实验汇总，未做新实验。

---

## Part A：下游任务冻结（Task 2）

### A.0 一句话结论

> **当前论文主任务应锁定为：CBIS-DDSM 微钙化病灶合成增强 + lesion-level fixed-FP 敏感度（FROC 式）检测验证，calcification-only，patient-level 划分，含 BI-RADS / malignant 分层。**
>
> 即候选 **A**，但必须补三个当前缺失的支柱：**独立 held-out test split、真正的检测 hit 判据（IoU/中心距离而非"框碰到任一 mask 像素"）、以及至少一个真实检测器（不能只有 sliding-window patch-CNN）**。

### A.1 为什么是 A，不是 B/C/D

| 候选 | 取舍 | 理由 |
| --- | --- | --- |
| **A. calc 合成 + lesion-level FROC** | **推荐（主任务）** | 与已冻结资产完全对齐：Global-256 + Local-80-v3b 已冻结、calc manifest / assessment / pathology 字段齐全、`evaluate_froc.py` 已存在。设计文档 §4 明确锁定 calcification-only 打穿。 |
| B. mass + calc 联合 | 否 | repo 全链路 calcification-only（`grep mass` 在 `dmgr_medical/` 零命中）。做 mass 要从零建 patch pipeline + 训练 mass local model + ingest 形状字段，是设计文档判定的最高风险项，会拖垮主线。详见 A.6。 |
| C. 只做合成质量评价 | 否 | 评价不能作为方法论文唯一新颖性（设计文档 §0 明确）。且当前连 FID/KID/radiomics 都没有，纯质量路线证据更薄。 |
| D. 只做检测器改进 | 否 | 项目核心资产是生成分支，检测器只是 SmallPatchCNN sanity harness。放弃生成等于放弃全部已投入工作。 |
| E. 其他 | 否 | 见任务 6 的架构方案——即使换方法，下游任务仍应是 A。 |

### A.2 任务名称（论文写法）

> **Anatomy-adaptive diffusion synthesis of mammographic microcalcifications for lesion-level detection augmentation on CBIS-DDSM.**

如果最终走"负结果/warning"定位（见 paper_storyline），题目改为：
> **When background-consistency rectification hurts: a controlled study of diffusion-based microcalcification synthesis for mammographic detection.**

### A.3 输入 / 输出

**生成阶段**
- 输入：冻结 Global-256 背景样本 + 冻结 Local-80 病灶样本 + lesion support mask + 解剖复杂度场 ρ(p)（推理期在线算）。
- 输出：256×256 合成含钙化 patch + lesion mask + bbox + fusion/rectification metadata（source ids、alpha、rejection 记录）。

**下游检测阶段**
- 输入：256×256 图像（真实或含合成正样本训练出的检测器扫描）。
- 输出：候选框 + 分数 → NMS → 在固定 FP/image 下的 lesion 命中判定。

### A.4 数据划分（必须改为 patient-level 三分）

当前 calc manifest 已有 **train 1224 / val 322 / test 326**（case 级），但**全流程只用了 train/val，test 从未触碰**。这是当前最严重的方法学缺口。

冻结要求：
1. **划分单位 = patient_id**，不是 case，杜绝同患者跨 split 泄漏。（当前 val lesion set 121 患者，需核对与 train 无 patient 交叠。）
2. **generator 训练、rejection、composition、mixed ratio、NMS/CC、阈值** 全部只在 train + val 上做。
3. **test（326 case）只在最终主结果跑一次**，跑完不再回改任何超参。
4. 报告时明确写出：val = 选择集，test = 报告集。

> 若不补 test split，本工作只能定位成 val-set 上的经验配方，无法声称检测提升（`critical_review_memo_v1.md` 疑点 1 已指出，所有选择都在同一 `real_lesion_val` 上做）。

### A.5 合成样本如何进入下游

沿用现有机制并冻结：合成正样本作为**额外正 patch**加入检测器训练正样本池（`--extra-synthetic-manifest`），真实负样本与验证集在各组间保持完全一致，唯一变量是合成正样本来源。默认 `--synthetic-limit 256`。

### A.6 这个任务验证的到底是什么

**是"数据增强有效性 + 医学结构保持"的组合，不是单纯生成质量。** 精确拆解：
- 主验证：合成 calc 正样本能否提升真实 lesion-level 敏感度（数据增强有效性）。
- 次验证：合成是否保持钙化高频/稀疏形态（医学结构保持）+ mask 外不污染（解剖保真）。
- **不是**验证"生成图像好看"（无 FID 也能立论，因为下游检测是功能性代理）。

### A.7 为什么只做 calc、不做 mass

- calc 是"高频稀疏点簇原语 vs 高方差解剖背景"冲突最尖锐的病灶类型，最能体现方法动机（设计文档 §4.3）。
- mass 是低频形状原语，需要边界/形状一致性目标 + 尺度归一化 patch，与 calc 的一致性目标不共享，会使主线发散。
- DMGR 原文也只在单一数据集/单一缺陷族打穿。calc 打穿比两类都做半吊子更有说服力。

### A.8 若要做 mass + calc，需要补什么（以及为何不建议现在做）

需补：(1) mass patch 提取 pipeline（含尺度归一化）；(2) 从零训 mass local diffusion；(3) ingest mass margin/shape 字段；(4) mass 专属边界一致性目标（式12-mass）。
结论：**列为 future work。** 现在做会同时引入"新数据 + 新模型 + 新目标"三个未验证变量，主线失焦。

---

## Part B：三层指标体系（Task 3）

### 第一层：下游检测指标（主）

**FROC / fixed-FP sensitivity 说明**

1. **横轴 = false positives per image（FP/image）**；**纵轴 = lesion-level sensitivity（命中的病灶比例）**。
2. **报告点位：0.5、1.0、2.0 FP/image**（已有）。建议**扩展到标准 FROC 网格 0.125/0.25/0.5/1/2/4 FP/image**，否则只有 3 点不能画连续曲线、审稿人会质疑。
3. **必须报 average sensitivity**（现有 Avg 即 3 点均值；补网格后改为标准点位均值）。
4. **建议补 CPM（Competition Performance Metric）** = 标准 7 个 FP 点位（1/8…8）敏感度均值。这是钙化检测文献（如 INbreast/DDSM CAD）的通行主指标，能直接和文献对齐。
5. **当前 FROC 计算方式有三个必须修的问题**（`evaluate_froc.py` 已确认）：
   - **hit 判据过弱**：当前只要框覆盖 lesion mask 任一像素即算命中，无 IoU、无中心距离，会系统性高估敏感度。必须改为 **IoU≥阈值 或 中心落在 lesion 内**。
   - **不是真检测器**：backbone 是 80×80 patch-CNN 滑窗，非检测网络。至少补一个真实检测器（见 baseline_and_sota_plan C 组）。
   - **阈值域不一致**：阈值在 992 正常 patch 上标定，正样本却来自另一 322 patch 集——需在同一图像域标定或明确声明。
6. **patient / image / lesion 三级区分**：当前每个 256×256 正样本 patch 恰好含一个病灶，所以"image-level"≈"lesion-level"，但**没有 patient-level 聚合**。论文应至少报 lesion-level（主）+ patient-level（次，按 patient 聚合命中）。
7. **为什么 calc 用 lesion-level FROC 而非 mAP**：钙化是亚毫米稀疏点簇，bbox 定义本身模糊，IoU-based mAP 对微小目标极不稳定且对框回归敏感；临床关心的是"这簇钙化有没有被标出来"（敏感度@可接受假阳），FROC 正是 CAD 领域为此设计的标准协议。

### 第二层：生成质量 / 医学一致性指标

| 指标 | 是否需要 | 定位 | 现状 |
| --- | --- | --- | --- |
| **radiomics consistency（分特征族 MMD）** | **需要** | **主**（医学可信度核心） | 缺，必须补（设计文档 §2.3(i)） |
| **mask outside contamination（ΔOUT）** | **需要** | **主**（"不污染"直接证据，也是解剖门控的 ablation 证据） | 部分有（outside MAE=0），需补 SSIM+radiomics 版 |
| **calcification morphology metrics（top-k 亮点、component count、contrast、HF）** | 需要 | 主（calc 专属） | 已有（`calc_metrics.py`） |
| FID / KID | 建议补 | 辅（对齐生成文献惯例） | 缺 |
| SSIM / PSNR | 仅用于 mask 外 | 辅（ΔOUT 的一项） | 缺 |
| LPIPS | 不建议 | — | 灰度医学图上语义不明，易误导 |
| breast density / background preservation | 建议 | 辅 | density 字段有，未接入 |
| BI-RADS / assessment 分层 | **需要** | **主**（反驳"只是套框架"的最锋利武器） | 已有（assessment 分层） |
| malignant / benign 分层 | **需要** | 主 | 已有 |
| difficult sample analysis（assessment=4） | **需要** | 主 | 已有 |
| CDF-L1 / spectrum MAE / Laplacian z / NN memorization | 保留 | 辅（分布+隐私） | 已有，是当前生成筛选主力 |

**主指标（生成侧）**：radiomics consistency（分族）、ΔOUT、calc morphology、BI-RADS-4 / malignant 分层。
**辅指标**：FID/KID、mask 外 SSIM、density preservation、CDF-L1/spectrum/Laplacian/NN。
**不建议**：LPIPS、单一聚合 radiomics 总距离（会抹掉局部语义）。

### 第三层：消融指标（证明架构创新有效）

针对任务 6 的架构方案，每个机制单独 on/off，报同一套下游 FROC + ΔOUT + BI-RADS-4：

| 消融项 | 隔离的机制 | 关键观测指标 |
| --- | --- | --- |
| no rectification（= simple insert） | 有无轨迹耦合 | FROC Avg、boundary MAE |
| global-only | 只背景 | 敏感度应大跌 |
| local-only | 只病灶 patch | FP/image 应升高 |
| anatomy-only（ρ 门控 on，无 calc 目标） | 解剖门控单独贡献 | ΔOUT ↓、BI-RADS-4 |
| lesion-only（calc 目标 on，无 ρ 门控） | 稀疏一致性单独贡献 | calc HF/top-k、malignant |
| no mask protection（去掉 support 约束） | RePaint 约束价值 | ΔOUT 应大涨 |
| no difficulty-aware schedule | 相位/λ 调度 | 0.5 FP 点敏感度 |
| no class-relative phase control | 高频早注入 | calc HF、spectrum |
| **no score rectification（当前状态）** | **是否真做 score-level** | **这是最关键消融——见下** |

> **消融的头号目标**：区分"真正的 score-level rectification"与"image/x0-domain alpha blending"。当前代码是后者（见 innovation_audit）。若新方法引入真 score rectification，此消融就是主贡献的核心证据。

### 最终指标表

| 指标类别 | 指标名称 | 为什么需要 | 是否主指标 | 当前项目是否已有 | 需要补什么 |
| --- | --- | --- | --- | --- | --- |
| 下游检测 | lesion-level sensitivity @ FP/image | 功能性代理，calc 检测通行 | **主** | 有（3 点） | 扩到标准 FROC 网格 |
| 下游检测 | average sensitivity | 单数字汇总 | **主** | 有 | 改标准点位均值 |
| 下游检测 | CPM | 对齐钙化 CAD 文献 | 主 | 无 | 新增 |
| 下游检测 | patient-level sensitivity | 临床聚合 | 次 | 无 | 按 patient 聚合 |
| 下游检测 | BI-RADS-4 子集 sensitivity | 反驳"套框架" | **主** | 有 | 移到 test split |
| 下游检测 | malignant 子集 sensitivity | 临床价值 | **主** | 有 | 移到 test split |
| 检测判据 | IoU / 中心距离 hit | 当前判据过弱 | **主（前置）** | 无（碰像素即命中） | 重写 hit 判据 |
| 生成质量 | radiomics MMD（分族） | 医学可信度 | **主** | 无 | 接 PyRadiomics |
| 生成质量 | ΔOUT（mask 外保真） | "不污染"证据 | **主** | 部分 | 补 SSIM+radiomics |
| 生成质量 | calc morphology（top-k/comp/HF） | calc 专属 | **主** | 有 | — |
| 生成质量 | FID / KID | 生成惯例 | 辅 | 无 | 可补 |
| 生成质量 | CDF-L1/spectrum/Lap/NN | 分布+隐私筛选 | 辅 | 有 | — |
| 隐私 | Rep / Mem（NN） | 合成相对 copy-paste 唯一硬优势 | 主（安全性） | 有 | — |
| 消融 | 各机制 on/off × 上述指标 | 证明创新有效 | **主** | 部分 | 按任务 6 补 |
