# DMGR → 乳腺钼靶（CBIS-DDSM）方法论文适配方案

日期：2026-07-02
定位：这是一份支撑「方法论文」的技术路线文档，不是复现计划。核心目标是把 DMGR 的 trajectory rectification 框架做**领域适配式的实质改造**，并准备好向审稿人证明「这不是换数据集的复现」。

> **已锁定范围（2026-07-02 决策）：calcification-only 打穿。** 论文主线 = 方向一（做深，主贡献）+ 方向三（验证骨架）+ 方向二的 calc 半边（式13'/式12-calc，建立在现有冻结 calc local model 上）。**mass 分支明确列为 future work**——不从零新建 mass patch pipeline / mass local model。下文 §4 的排序与 §2.2 的 mass 部分据此阅读：mass 相关内容保留为「设计说明 + future work 依据」，本轮不实现。

---

## 0. 先说结论（批判性总览，请先读这一段）

**一句话主线（论文 thesis）：**

> DMGR 的整套调度是 **content-agnostic** 的——rectification 强度、频段权重、门控范围、相位切换，全部只由 timestep / SNR（√ᾱ_t、σ_t）驱动，与图像内容无关。这在 PCB 上成立，是因为 PCB 背景是「设计出来的、近零类内方差」的单一拓扑，缺陷也是单一物理原语（拓扑破坏）。乳腺钼靶里这两个前提都不成立：**背景（腺体解剖）是高方差、患者相关的**，而**病灶原语是二分且频谱互斥的**（mass=形状/边缘，calcification=稀疏高频点簇）。因此 rectification 必须从「只由 SNR 驱动」升级为「由解剖复杂度 + 病灶类别共同驱动」。

**三个方向的诚实分级（不为讨好而虚报）：**

| 方向 | 若做成「浅版本」 | 是否够撑方法论文 | 我的判断 |
|---|---|---|---|
| 方向一 解剖流形条件化 | 只把 density 作为条件塞进 Global U-Net（FiLM/cross-attn） | **不够**。这就是标准 conditional diffusion，审稿人一句「conditional generation 早有人做」就打回 | 必须升级为**对 rectification 门控本身**的解剖自适应（见 §2.1），且用「自监督局部复杂度场」而非仅 density。这才是含金量所在，也是我建议的**论文锚点** |
| 方向二 双病灶纹理流形 | 只给 mass/calc 两套 w_k 频段权重 | **不够**。这是「按类调超参」，不是方法 | 必须升级为**按诊断原语重构一致性目标**（mass→边界/形状一致性，calc→稀疏点集一致性），见 §2.2。够做第二贡献，但**成本最高、风险最大**（要从零建 mass 分支） |
| 方向三 临床可信度评价 | 加 PyRadiomics + outside-mask 指标 | 作为**唯一**卖点**不够**（评价贡献不能当方法论文主新颖性） | 但它是**方向一/二可信度的直接证据**，且 BI-RADS 4 分层是反驳「你只是套框架」的最锋利武器。**必做，作为验证骨架**，不作为主贡献 |

**如果算力/时间有限，优先级：方向一（做深）＞方向三（并行必做）＞方向二（先做 calc 半边，mass 半边作 future work）。** 理由见 §4。

---

## 1. 逐条对照表：DMGR 原始机制 vs 乳腺钼靶适配版

这张表是你在 Method / Rebuttal 里「说清楚这不是复现」的核心素材。每行都给出「为什么 PCB 不需要、乳腺需要」。

| # | DMGR 原始机制（式号） | PCB 为何够用 | 乳腺钼靶为何不够 / 适配版 |
|---|---|---|---|
| C1 | **Global Background Manifold** 学单一 defect-free 拓扑，一致性约束只靠 SNR 时变（式8、9） | PCB 背景近零类内方差，一个 manifold 就是「标准模板」 | 乳腺无标准模板：腺体密度 A→D、脂肪/腺体比例患者相关。单一 manifold 会把致密腺体的正常结构当「异常」去修（over-repair 的解剖版）。**适配：把一致性/门控强度条件化于解剖复杂度**（见 §2.1），不是只条件化于 SNR |
| C2 | **Rectification Field** 由单一 L_consist 的梯度给出（式11、12），对所有缺陷类共享 | 六类 PCB 缺陷都是「拓扑破坏」这一种物理原语，可共享目标 | mass（中低频、形状/边缘诊断）与 calc（高频、稀疏点簇诊断）是**两种物理原语**。共享 L_consist 会用「平滑纹理对齐」抹掉 calc 的颗粒性、又用「像素对齐」惩罚 mass 的边缘毛刺。**适配：按诊断原语分设一致性目标**（见 §2.2） |
| C3 | **Dynamic Multi-Scale Loss**，Laplacian 金字塔，**w_k=1/K 均匀频段权重**（式13） | 缺陷跨频段均匀，均权合理 | 频谱先验已知且互斥：calc 能量集中在最高 1–2 个金字塔层，mass 集中在低频层 + 边界。均权会把梯度预算浪费在无诊断意义的频段。**适配：类相关频段权重 w_k^{(class)}**，且 calc 需要**高频band早期介入**（打破 DMGR「先低频后高频」的固定 coarse-to-fine） |
| C4 | **Uncertainty-Adaptive Gating** m_t(p)，各向同性高斯，半径 R 固定，方差随 σ_t 单调收缩（式14） | 缺陷紧凑、近圆，各向同性够用；「广→窄」为了让电路走线自然改道 | calc 是**簇状分布**（distribution 字段：clustered/linear/segmental），单个各向同性高斯覆盖不了整簇的空间构型；mass 边界方向性强（spiculated 毛刺）。**适配：calc 用簇级多中心门控、mass 用形状先验各向异性门控** |
| C5 | **Asymmetric Collaborative Evolution** 三相位（结构锚定→自由探索→纹理共振），阈值 Ts/Te 全局固定（式16、17、Alg.1） | 单一缺陷族，一套相位阈值全局最优 | calc 高频细节必须早注入（否则被低频腺体统计淹没，正是 DMGR 自己 Fig.2 的 over-repair 机制），mass 则要延后纹理、强化中期形状锚定。**适配：相位阈值 (Ts,Te) 类相关**，calc 缩短甚至跳过 Phase II 自由探索 |
| C6 | **评价：KID/LPIPS + YOLO mAP/Recall**；作者自己承认（Sec V-E）KID/LPIPS 抓不到拓扑正确性，用下游检测做功能性代理 | 工业场景「拓扑对不对」可由 detector 隐式验证 | 医学「可信度」不等于「detector 涨点」。合成 calc 可能骗过 detector 却在**放射组学特征分布**上失真（临床医生/CAD 读的是 radiomics 语义）。**适配：放射组学一致性 + mask 外解剖保真 + BI-RADS 4 分层验证**（见 §2.3） |
| C7 | **Local model 在 64×64 patch 上训练**，patch 由标注裁剪 | 缺陷尺度单一，64×64 够 | mass 直径跨度极大（几 mm→数 cm），calc 单点 <1mm。**单一 patch 尺寸对 mass 不成立**：你的 repo 已经在 local 64→80 之间反复调（confs 里 local_64/80/v2/v3b），这正是尺度问题的征兆。**适配：calc 保持小 patch；mass 需要尺度归一化或多尺度 patch** |

<!-- METHOD_PLACEHOLDER -->

---

## 2. 三个方向的数学表述与设计

沿用 DMGR 记号：全局模型 ε_θG、局部模型 ε_θL，ROI 裁剪算子 r(·)，clean 估计 x̂₀（式7/10），门控 m_t，一致性损失 L_consist，rectification 更新式15。下面所有改动都表述为对式 8–17 的**具体替换**，便于直接写进 Method。

### 2.1 方向一 —— 解剖自适应 rectification（论文主锚点）

**问题的精确形式。** DMGR 的门控与梯度强度 (式14、15、17) 只依赖 σ_t / √ᾱ_t，对图像内容一视同仁。在乳腺里，同一个 σ_t 下，脂肪型乳腺（BI-RADS density A）背景近乎平坦、rectification 可以放心大范围传播；致密型（density D）背景本身就是高频腺体纹理，大范围传播会把正常腺体「改写」成病灶样纹理 —— 这就是 mask 外污染 + 假阳性的根源。

**核心设计（两层，缺一不可）：**

**(a) 患者级解剖协变量条件化。** 引入解剖条件向量 `a = [density∈{A,B,C,D}, view∈{CC,MLO}]`（CBIS 已有字段，见 §3）。**不要**只把它当 label 塞进 U-Net——那只是 conditional generation。关键是让它**调制 rectification 调度本身**。定义解剖敏感的强度标量：

```
ζ_anat(a) = ζ_base · g_ρ(a)          (式8')
```

其中 g_ρ(a) 是一个极小 MLP（2 层，输入 one-hot a，输出正标量），随主流程一起学。density 越高，g_ρ 学到越小的值 → 致密乳腺自动收敛 rectification 强度。

**(b) 自监督局部解剖复杂度场（这是比 density 更硬的贡献）。** density 是 4 级粗标签、且是**乳腺级**的；真正决定「这里能不能安全 rectify」的是**像素邻域的局部纹理复杂度**。定义局部复杂度场 ρ(p)（推理时对当前 x̂₀^G 在线计算，无需标注）：

```
ρ(p) = 归一化局部频谱能量 = σ_local( HP(x̂₀^G) )(p) ∈ [0,1]     (式8'')
        （HP = 高通/Laplacian 残差，σ_local = 局部窗口标准差）
```

然后把 DMGR 各向同性、只随 σ_t 收缩的门控（式14）替换为**解剖调制门控**：

```
m_t^anat(p) = m_t(p) · exp( -γ · ρ(p) )                        (式14')
```

直觉：背景越复杂（ρ 大）的像素，门控越收紧 → rectification 不敢碰致密腺体，只在低复杂度（脂肪、真正病灶核心）处施力。**这一条同时服务了「解剖不乱」和「mask 外不污染」两个 claim，而且完全自监督、零额外标注。**

**注入方式的取舍（回答你的具体提问）：**
- **FiLM ＞ cross-attention ＞ 分层多模型**。理由：(1) 你的 Global U-Net 已冻结（`global-256-ddpm1000-reject-v1`），FiLM 只在若干 ResBlock 后加 (γ,β) 仿射，参数量 <0.1%，可在冻结主干上轻量微调；cross-attention 要改注意力块、开销大且对 4 级离散条件是杀鸡用牛刀。(2) **按 density 分层训 4 个 Global U-Net 明确不建议**：CBIS density D 样本量少，分层后每个模型数据不足，且 4× 显存/训练成本，收益不抵。写进 future work 一句即可。
- 式8'' 的 ρ(p) **不进 U-Net**，只进门控——所以它不需要重训任何扩散模型，纯推理期算子。这是它成本极低的原因。

**为什么这条够撑主贡献：** 它把 DMGR「content-agnostic、SNR-only」的调度，改成「anatomy-aware、内容自适应」的调度，是**机制层面的改动**，不是加条件。审稿人问「和 conditional diffusion 有何区别」——答：条件调制的是 rectification 的**空间门控与强度**，不是生成分布本身；式14' 里 ρ(p) 是推理期从当前轨迹在线估计的，是闭环反馈，conditional generation 没有这个回路。

### 2.2 方向二 —— 双病灶纹理流形（第二贡献，成本最高）

**先给诚实的可行性警告：** 你的 repo 现在是 **calcification-only**（`grep mass` 在 dmgr_medical/ 下零命中）。做方向二等于**从零加一条 mass 分支** + 重建 mass 的一致性目标。这是三个方向里工程量最大、最可能拖垮 timeline 的。建议按 §4 的取舍先做 calc 半边。

**(a) 类相关频段权重（替换式13的 w_k=1/K）。**

```
L_DMS^(c) = (1-λ_t) Σ_k w_k^(c) · ‖L_k(r(x̂₀^G)) − L_k(x̂₀^L)‖₁  +  λ_t‖r(x̂₀^G) − x̂₀^L‖₁    (式13')
```

- calc：`w^(calc)` 在最高 1–2 个金字塔层（k=0,1）赋大权，低频层近零。诊断信息=颗粒点，低频对齐无意义。
- mass：`w^(mass)` 在中低频层赋权，最高频层降权（避免学乳腺噪声当纹理）。

**(b) 更硬的贡献：按诊断原语重构一致性目标（不只是调权重）。**

均匀 L1/L2 对 calc 是错的度量：calc 是**稀疏点集**，像素级 L1 会因为「点位置差一格」给巨大惩罚，逼模型生成模糊斑块（钙化最怕的失败模式）。改为**对稀疏性/形态不变的目标**：

```
calc:  L_consist^calc = ‖ Φ_topk(r(x̂₀^G)) − Φ_topk(x̂₀^L) ‖  +  β·|N̂_G − N_L|      (式12-calc)
       Φ_topk = 只保留 top-k 高响应点的软响应图；N = 点计数（匹配簇密度）
```

mass 的诊断特征是**边缘不规则度与形状**，不是内部纹理。改为**边界一致性**主导：

```
mass:  L_consist^mass = ‖ ∂(r(x̂₀^G)) − ∂(x̂₀^L) ‖₁  +  β·(1 − IoU_soft(seg_G, seg_L))   (式12-mass)
       ∂ = 边界/梯度算子，第二项对齐软形状掩膜
```

**(c) 相位阈值类相关（替换式16/17固定 Ts,Te）。**

```
calc:  Ts,Te 前移，Phase II（自由探索）压缩或跳过 —— 高频必须早注入，否则被腺体低频统计淹没
mass:  Ts,Te 靠后，延长 Phase I 结构锚定 —— 形状先稳，纹理后填
```

**批判性提醒：** 如果最后 mass 那半边只做出「换了 w_k 和 Ts/Te」，审稿人会认为方向二是调参。式12-calc / 式12-mass 的**目标函数重构**才是方向二能不能算「方法」的分水岭。若时间不够做到目标重构，宁可把方向二缩为「calc 专项 + mass 定性 future work」，也不要两边都只调参。

### 2.3 方向三 —— 临床可信度评价（验证骨架，必做）

DMGR 只有 KID/LPIPS + mAP。你的 repo 现有 quality.py 是 spectrum-MAE / Laplacian-variance / bright-spot / NN 特征——**没有 PyRadiomics，没有显式 mask 外保真指标**。补三层：

**(i) 放射组学特征一致性（替代「只看深度特征 KID」）。** 用 PyRadiomics 对合成病灶 vs 真实病灶提取 shape / GLCM / GLRLM / firstorder 特征，比较分布距离：

```
D_radiomics = MMD²( F_radiomics(合成), F_radiomics(真实) )   ，分 calc / mass 分别报
```

关键：**分特征族报**（shape 族对 mass、texture/firstorder 族对 calc），而不是混一个总距离——否则又落回 DMGR「聚合掉局部语义」的坑。

**(ii) mask 外解剖保真（「不污染」的直接证据）。** 这是 DMGR 完全没有、而你 claim 里最重的一条：

```
ΔOUT = radiomics_dist( 原图_{mask外}, 合成图_{mask外} )  +  (1 − SSIM_{mask外})
```

对每张合成图，mask 外区域理论上应与原图**逐像素相同**（理想 rectification 不越界）。ΔOUT 越接近 0，越能证明式14'（解剖门控）真的把污染挡住了。**这条同时是方向一的 ablation 证据**——去掉 ρ(p) 门控，ΔOUT 应显著变大。

**(iii) BI-RADS 4 困难样本专项（反驳「只是套框架」的最锋利武器）。** 不报整体平均，而是**按 assessment 分层**（CBIS `assessment` 字段就是 BI-RADS 0–5）报所有指标，重点 assessment=4：

- BI-RADS 4 = 「不确定、需活检」，是解剖-纹理边界最模糊的样本，最考验方法。
- 论证逻辑：如果你的方法只在 BI-RADS 2（明显良性）涨点、在 4 类不涨，说明增益来自简单样本，框架换数据集也能得到；**只有在 4 类上显著优于「DMGR 原版直接套用」，才证明领域适配真的有用。**
- 下游任务上：报 BI-RADS 4 子集的 detector sensitivity @ fixed FP/image，以及 benign/malignant 分类在 4 类上的 AUC。

<!-- FEASIBILITY_PLACEHOLDER -->

---

## 3. 每个改动的可行性评估

| 改动 | 额外数据/标注 | CBIS 现有字段够吗 | 计算成本增量 | 新超参 & 调试难度 |
|---|---|---|---|---|
| §2.1(a) density 条件化 ζ_anat | 无 | **够**：`breast_density`、view 已在 `cbis_ddsm.py:163-165` 解析 | 极小（MLP<0.1% 参数，FiLM 微调冻结主干可选） | ζ_base 沿用；γ_ρ、g_ρ 初始化。低难度 |
| §2.1(b) 复杂度门控 ρ(p) | 无（自监督） | 不依赖任何标注 | 推理期 +每步一次局部 std 卷积，≈可忽略 | γ（门控敏感度）1 个。**中低**——需扫 γ 找「挡污染 vs 别掐死病灶」平衡点 |
| §2.2(a) 类相关频段权重 | 无 | `abnormality_type` 已区分 calc/mass | 无 | 每类 K 个 w_k，但可用频谱先验直接设、非全搜。中 |
| §2.2(b) 目标重构 (式12-calc/mass) | **mass 需要 seg 掩膜做 IoU_soft** | **部分**：CBIS 有 ROI mask（DICOM），但 mass margin/shape 字段当前**未 ingest**，需扩 manifest builder | calc: top-k 算子轻量；mass: 边界算子 + 软 seg，中等 | β、k（calc 点数）。**高**——calc 的 top-k 可微化、mass 的软 IoU 稳定性都要调 |
| §2.2 mass 分支本身 | mass patch 提取 pipeline（当前 repo 无） | 需新写：mass 尺度跨度大，要尺度归一化 | **大**：从零训一个 mass local diffusion（≈ 与现有 local 同量级训练） | patch 尺寸/尺度归一化策略。**最高** |
| §2.3(i) PyRadiomics | 无 | 够（用现有 ROI mask 提特征） | 离线，中等（PyRadiomics 慢但一次性） | 特征族分组。低 |
| §2.3(ii) mask 外保真 ΔOUT | 无 | 够 | 离线，轻 | 无。低 |
| §2.3(iii) BI-RADS 4 分层 | 无 | **够**：`assessment` 字段已解析（`cbis_ddsm.py:170`） | 仅分层统计，≈0 | 无。低——**高性价比，先做** |

**关键可行性结论：**
- **方向一 + 方向三 几乎零额外标注成本**，CBIS 现有字段（density / assessment / abnormality_type）全部到位，且大部分是推理期/离线算子，不需重训冻结的扩散模型。**这是它们该优先的现实理由。**
- **方向二的 mass 半边是唯一的重工程项**：要新建 mass patch pipeline + 训练 mass local model + ingest mass 形状字段。这是 timeline 风险点。

---

## 4. 取舍建议（明确排序）

**排序：方向一（做深，主贡献）＞ 方向三（并行必做，验证骨架）＞ 方向二-calc半边 ＞ 方向二-mass半边（future work）。**

**理由：**

1. **方向一性价比最高且新颖性最硬。** 零额外标注、可在冻结主干上轻量加，而「anatomy-aware content-adaptive rectification」是对 DMGR「SNR-only」调度的机制级改写，单独就能立论。你的 repo 已经把 Global/Local 冻结、进入收口阶段——方向一恰好**不需要动这两个冻结模型**（ρ(p) 门控是推理期算子，FiLM 是可选轻量微调），落地最快。

2. **方向三必须与方向一同步做**，因为方向一的两个 claim（解剖不乱、mask 外不污染）**只能靠方向三的 ΔOUT 和 BI-RADS 4 分层来证明**。没有方向三，方向一就是「我觉得更好」。而且方向三里 BI-RADS 4 分层几乎零成本（`assessment` 字段现成），应**第一周就先把它接进现有 eval**。

3. **方向二拆两半。** calc 半边（式13'/式12-calc）建立在你**已有的 calc local model**上，是增量改造，可做。mass 半边要从零起，风险最大——**建议作为 future work 明确写出**，并在 Related/Limitation 里诚实说明「本文聚焦 calcification 这一最能体现高频-稀疏原语与解剖背景冲突的病灶类型，mass 的低频形状原语留待后续」。这不是偷懒，而是**把 calc 这一条打穿**远比两类都做半吊子更有说服力（DMGR 自己也只在一个数据集上打穿）。

4. **如果算力真的紧张到只能保一个方向**：保方向一 + 方向三，calc-only。产出一篇「anatomy-adaptive trajectory rectification for calcification synthesis」的完整方法论文完全成立。方向二退为 future work。

**反向的诚实提醒：** 如果你发现方向一的 ρ(p) 门控在消融里**并不显著优于 DMGR 原版**（ΔOUT 没有明显下降、BI-RADS 4 不涨），那说明「乳腺背景高方差」这个 motivation 在 CBIS 的图像分辨率/预处理下没被充分激活——这时应老实报负结果，并转而把方向二-calc 的目标重构（式12-calc）作为主贡献。**两个方向里至少要有一个在 BI-RADS 4 上打出显著增量，否则这篇论文的领域适配 claim 不成立**，这一点请在早期消融就验证，不要拖到最后。

---

## 5. 消融实验设计（证明「增益来自方法，不是换数据集/换检测器」）

**设计原则：控制变量到「除了被测机制，一切相同」。检测器、数据划分、augmentation 规模、随机种子全部锁死（照搬 DMGR 的 fixed-seed + repeatability check 做法）。**

**第 0 组（最关键 baseline，审稿人一定会问）：**

| 组 | 配置 | 回答的问题 |
|---|---|---|
| **A0** | **DMGR 原版逐式照搬到 CBIS**（式8–17 原样，w_k=1/K，各向同性门控，全局固定 Ts/Te，无解剖条件） | **量化「领域适配增量」的基准线。** 所有后续组都相对 A0 报增量。这一组直接反驳「你只是套框架」——如果 A0 已经很好，说明适配无用；A0 与完整版的差距就是你的方法贡献 |
| A1 | 真实数据无增强 | 下游任务地板 |
| A2 | copy-paste / CutMix | 非生成式基线 |
| A3 | mask-conditioned inpainting（AnomalyDiffusion 式） | 单流生成基线 |

**第 1 组（方向一逐组件，在 A0 基础上逐个加）：**

| 组 | = A0 + | 隔离的机制 |
|---|---|---|
| B1 | + density 条件 ζ_anat（式8'） | 患者级解剖条件是否有用 |
| B2 | + 复杂度门控 ρ(p)（式14'） | **核心**：内容自适应门控是否降低 ΔOUT / 涨 BI-RADS 4 |
| B3 | B1+B2 全量方向一 | 两者是否互补 |

**第 2 组（方向二逐组件，calc）：**

| 组 | = 方向一 + | 隔离的机制 |
|---|---|---|
| C1 | + 类相关 w_k（式13'） | 频段权重是否够（预期：不够，只小涨） |
| C2 | + 目标重构 L_consist^calc（式12-calc） | 目标重构是否是真贡献（预期：显著涨 radiomics texture 一致性） |
| C3 | + 相位类相关 Ts/Te | 高频早注入是否有效 |

**第 3 组（证明「不是换检测器带来的」）：**
- 用**≥2 个下游检测器**跑主结果（如 YOLOv11n **和** RetinaNet/FCOS 各一）。若增益在两个检测器上一致，排除「特定检测器耦合」。DMGR 只用了 YOLOv11n，这是你可以做得更严谨的一点。

**第 4 组（规模与低样本，照 DMGR 的 1×–6× + 你计划的 5/10/25%）：**
- 1×/3×/6× 增广 × {5%,10%,25%,100%} 阳性——证明增益在数据稀缺时更大（医学核心痛点）。

**每组都要报的指标（全部按 BI-RADS 分层）：** mAP@50-95 / sensitivity@fixed-FP、D_radiomics（分特征族）、ΔOUT、BI-RADS 4 子集专项。**ΔOUT 在 B2 组的下降 + BI-RADS 4 在 B2/C2 的增量，是整篇论文最硬的两个数字。**

---

## 6. Related Work：如何定位 DMGR（可直接用的草稿）

> **实事求是版（建议采用，主动承认框架来源）：**
>
> Our work builds directly upon the trajectory-rectification framework of Dual-Manifold Gradient Rectification (DMGR) [Luo et al., 2026], which decomposes conditional defect synthesis into a global Base Structural Field and a local Rectification Field derived from a manifold-consistency constraint, and schedules their interaction along the diffusion trajectory. DMGR was designed for—and validated on—industrial PCB inspection, where the background manifold is a low-variance, engineered topology and defects share a single physical primitive (topological disruption). We adopt DMGR's dual-manifold decomposition and its consistency-driven rectification as our starting point.
>
> Our contribution is orthogonal to, and does not overlap with, DMGR's: we identify that DMGR's rectification schedule is *content-agnostic*, governed solely by the diffusion signal-to-noise ratio. This assumption is safe for engineered backgrounds but breaks down for mammographic tissue, whose anatomical structure is patient-dependent and high-variance, and whose lesion primitives (low-frequency mass morphology vs. high-frequency sparse microcalcification clusters) are spectrally disjoint. We therefore introduce (i) an anatomy-adaptive rectification gate driven by a self-supervised local complexity field and patient-level density covariates, replacing DMGR's SNR-only isotropic gating; (ii) diagnosis-primitive-specific consistency objectives that reformulate—rather than merely reweight—the rectification target for calcification and mass; and (iii) a clinical-fidelity evaluation protocol (radiomics consistency, outside-mask anatomical preservation, and BI-RADS-4 stratified validation) addressing the same "perceptual-metrics-are-insufficient" limitation that DMGR itself acknowledges (DMGR, Sec. V-E), but with medically grounded surrogates. We report a *DMGR-as-is* baseline (transferring [Luo et al., 2026] verbatim to CBIS-DDSM) to isolate the gains attributable to domain adaptation from those attributable to the underlying framework.

**写作红线（避免被读成掩盖来源）：**
- 第一句就点名 DMGR 且用「builds directly upon」，不要藏在段落中间。
- 明确「adopt ... as our starting point」——承认继承。
- 用「replacing / reformulating rather than reweighting」界定增量边界。
- **A0（DMGR-as-is）baseline 必须在正文出现**，这是你「我量化了框架 vs 适配」最有力的诚信声明。
- 不要用「inspired by」这种模糊措辞——审稿人会追问到底继承了多少。直接说继承了 §IV-A 的分解和一致性 rectification，改造了 §IV-B/C 的调度。

---

## 7. 落地补充（结合你 repo 现状）

- repo 已 **calcification-only 且 Global/Local 冻结**。方向一（ρ(p) 门控 + FiLM）**不要求解冻**，可在现有 `dmgr_medical/sampling.py` 的 rectification 步注入——落地路径最短，先做。
- `dmgr_medical/quality.py` 已有频谱/Laplacian 骨架，方向三的 PyRadiomics / ΔOUT 是**在旁边加模块**，不冲突。BI-RADS 4 分层只需在现有 eval 里按 `assessment` 字段 groupby。
- mass 分支涉及 `scripts/build_cbis_manifest.py` 与 `generate_cbis_patches.py` 的扩展（现在只处理 calc），是方向二的工程起点，按 §4 排到最后或 future work。
- 建议第一步就把 **A0（DMGR-as-is）** 在 CBIS 上固化成一个可复现 config——它既是最重要 baseline，也是你验证「适配到底有没有用」的试金石。若 A0 已接近上限，尽早知道比最后知道好。




