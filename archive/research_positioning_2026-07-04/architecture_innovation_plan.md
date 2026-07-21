# 架构创新方案（Task 6）

> 归档说明：本文件是 2026-07-04 的候选机制设计，不代表当前实现或实验结论。当前状态见 `/root/code/CURRENT_STATUS.md`。

> 历史设计快照（2026-07-04）：本文描述候选机制与证伪路线，不表示这些机制均已实现或被当前结果支持。当前代码结构见 `../../docs/engineering/ARCHITECTURE.md`，实验判决见 registry 与主实验日志。

日期：2026-07-04
状态：设计文档，未实现。除非明确批准，不写代码、不跑实验。
前置结论依据：`innovation_audit.md`、`critical_review_memo_v1.md`、`sample_global_local_rectified.py:363-477`。

---

## 0. 先回答你的核心问题：你的思路是否合理？

**合理，而且比你以为的更有价值——因为你想做的那个东西，这个项目从来没真正做过。**

你的思路是：
> 全局解剖拓扑流形 + 局部病灶纹理流形，在采样过程中用 gradient / score rectification 动态耦合。

审计的硬事实（`sample_global_local_rectified.py:363-477`，两个 agent + 我本人独立读码确认）：

- 当前所谓 "rectification" 在每个 timestep 做的是
  `rectified = global_crop * (1 - alpha) + local_pred * alpha`
  ——这是**两个独立冻结模型的 `pred_x0` 在像素空间做凸性 alpha 混合**，再走标准 DDPM posterior。
- 没有一致性损失（L_consist），没有梯度项，没有 score 修正，没有任何一个模型看到另一个模型的输出去调整自己的去噪方向。
- 主表里的 rectification v1/v2/v3 数字，甚至来自**采样之后**的图像域合成（`compose_synthetic_dataset.py`），连采样循环都没进。

也就是说：**DMGR 论文的真正机制（式 11-15 的 score/gradient 级 rectification）在乳腺钼靶上从未被实现、从未被公平测试过。** 项目里所有"rectification 无效"的结论，测的都是 alpha-blend，不是 score rectification。

这有两个直接后果：

1. 你的思路**不是**"再拼一个模块"。它是把项目宣称做了、实际没做的那件事**第一次真正做出来**。这从"工程拼接"里跳出来了。
2. 但也要冷静：`critical_review_memo_v1.md` 已经预警——在稀疏高频病灶上，任何"稳定背景"的一致性约束都可能同时抹掉钙化信号。所以真正的 score rectification 也**可能是负结果**。这恰恰是它值得做的原因：无论正负，都是对 DMGR 机制在医学域可迁移性的**第一个严格回答**，这本身就是贡献。

**一句话：你的方向合理，但它的价值定位不是"性能一定更高"，而是"第一次让 DMGR 的核心机制在乳腺钼靶上可被证伪"。请带着这个定位往下读。**

---

## 1. 暂定模型名称

**ASCR — Anatomy-conditioned Score-Consistency Rectification for calcification synthesis**

（中文可用："解剖条件化 score 一致性校正"。）

命名理由：三个词各锁一个创新点——Anatomy-conditioned（解剖门控进入 score）、Score-Consistency（真正的 score 级一致性，区别于 alpha-blend）、Rectification（继承 DMGR 谱系，写作时可诚实说 "builds upon DMGR"）。

---

## 2. 筛选：哪些机制进主贡献，哪些砍掉

你列了 8 个候选方向。全塞进去就是你最担心的"工程堆叠"。下表是我的取舍。

| 候选机制 | 创新性 | 实现难度 | 与当前代码兼容性 | 对 calcification 是否关键 | 是否建议作为主贡献 |
|---|---|---|---|---|---|
| **真·score/gradient 级双流形耦合** | 高（项目从未做过，DMGR 真机制的首次医学实现） | 中（需在采样循环里加 x̂₀ 一致性梯度，不需重训） | 高（改 `_rectified_ddpm_batch` 一处） | 关键（决定信号是否被保住） | **是——第一主贡献** |
| **calc-specific 稀疏高频一致性目标（式12-calc）作为 score 引导项** | 高（把"错误度量 L2"换成稀疏点集不变的度量，是目标重构不是调权） | 中高（top-k 软响应可微化 + 稳定性） | 中（新损失，接进上面同一循环） | 关键（正是钙化原语） | **是——第二主贡献** |
| **anatomy-aware 门控 ρ(p) 进入 score（不是进 alpha）** | 中（DMGR 是 SNR-only，这里是 content-adaptive） | 低（ρ 图已实现，重新接线到梯度） | 高 | 中（可能抑制信号，需消融） | **降为消融/条件项**，不单独当主贡献 |
| difficulty-aware sampling schedule | 中 | 中 | 中 | 低 | 否（易与 seed 噪声混淆，见 §7 风险） |
| detector-aware hard positive mining | 中 | 高 | 低 | 中 | **否——这是选择泄漏温床**，项目已被 seed 9101 泄漏坑过一次 |
| class-relative phase control（Ts/Te 类相关） | 低（calc-only 时只有一类，退化成调超参） | 低 | 中 | 低 | 否（calc-only 下无对照类，无法立论） |
| radiomics consistency constraint | 中（作为损失有意思，但慢、难可微） | 高 | 低 | 中 | **否作为损失；是作为评价指标（见 metrics 报告）** |
| mask-protected rectification | 低（已实现且已是 0 污染） | — | 已有 | 已解决 | 否（已经是既有能力，不算新） |

**最终选定 2 个核心机制 + 1 个条件化插件：**

1. **M1 — 真·score 级双流形一致性耦合**（第一主贡献）
2. **M2 — 钙化稀疏高频一致性目标**（第二主贡献，替换 L2 这个"错误度量"）
3. **M3 — 解剖复杂度门控 ρ(p)**（不是独立贡献，是 M1 的空间调制项 + 关键消融轴）

砍掉：detector-aware mining、difficulty schedule、phase control、radiomics-as-loss。理由统一——要么在 calc-only 下无法立论，要么是选择泄漏/seed 噪声的温床，要么把主线做散。

---

## 3. 模块结构（文字版）

```
                    ┌─────────────────────────────────────────────┐
                    │      冻结资产（不重训，沿用当前定版）        │
                    │  Global U-Net εθG  (global-256-...-v1)       │
                    │  Local  U-Net εθL  (local-80-v3b-...-v1)     │
                    └───────────────┬─────────────────────────────┘
                                    │
   每个反向 timestep t：            ▼
   ┌──────────────────────────────────────────────────────────────────┐
   │ (1) 双流形 x̂₀ 预测                                                 │
   │     x̂₀^G = 全画布 Global 去噪的 pred_x0   (256×256 解剖流形)       │
   │     x̂₀^L = 病灶 patch  Local  去噪的 pred_x0 (80×80 纹理流形)      │
   ├──────────────────────────────────────────────────────────────────┤
   │ (2) M3 解剖复杂度场 ρ(p) = 归一化局部 Laplacian 能量(x̂₀^G)         │
   │     门控 g(p) = exp(-γ · ρ(p))   —— 推理期在线，无标注             │
   ├──────────────────────────────────────────────────────────────────┤
   │ (3) M1+M2 score 级一致性梯度（核心，替换现在的 alpha-blend）       │
   │     L_consist = L_calc(式12-calc) 定义在 lesion core              │
   │     score 修正： x̂₀^G ← x̂₀^G - η(t)·g(p)·∇_{x̂₀^G} L_consist       │
   │     —— 不是把 x̂₀^L 贴上去，而是让 Global 的去噪目标朝            │
   │        "与 Local 病灶原语一致"的方向移动一步                       │
   ├──────────────────────────────────────────────────────────────────┤
   │ (4) mask 保护（既有能力，保留）                                    │
   │     support 外强制回到 Global 背景轨迹（0 污染，已验证）          │
   ├──────────────────────────────────────────────────────────────────┤
   │ (5) DDPM posterior → x_{t-1}                                       │
   └──────────────────────────────────────────────────────────────────┘
                                    │ 反复 T 步
                                    ▼
                        合成 256×256 病灶图 + mask/box
                                    │
                                    ▼
        下游冻结检测流程（sliding-window CNN + FROC，完全不动）
```

关键对照：**当前代码在第 (3) 步做的是 `x̂₀ = (1-α)x̂₀^G + α·x̂₀^L`（贴图）。ASCR 在第 (3) 步做的是 `x̂₀^G ← x̂₀^G - η·g·∇L_consist`（沿一致性梯度走一步）。** 这一行的差别就是"图像域拼接" vs "score 级校正"的分水岭，也是整篇论文的方法核心。

---

## 4. 每个模块的输入/输出/损失/作用

### M1 — 双流形 score 一致性耦合

- **输入**：当前步 `x̂₀^G`（Global 的 clean 估计）、`x̂₀^L`（Local 的 clean 估计）、lesion core mask、门控 g(p)、步权 η(t)。
- **输出**：修正后的 `x̂₀^G`，随后进 DDPM posterior。
- **损失（采样期引导，非训练损失）**：一致性能量 `L_consist`（由 M2 定义），对 `x̂₀^G` 求梯度。
- **作用**：让全局解剖流形在病灶区朝局部纹理流形的**统计/原语一致**方向收敛，而不是被硬替换。区别于 alpha-blend 的本质：blend 是"我不信 Global，直接盖掉"；score rectification 是"Global 继续负责解剖连续性，只在一致性梯度方向被推一步"，因此边界不再是两张图拼缝，而是同一条反向轨迹内生出来的。
- **训练阶段？采样阶段？**：**纯采样阶段**。不重训任何扩散模型。η(t) 是调度超参。

### M2 — 钙化稀疏高频一致性目标（式12-calc）

- **输入**：`r(x̂₀^G)`（病灶区裁剪）、`x̂₀^L`。
- **输出**：标量能量 `L_consist^calc`，及其对 `x̂₀^G` 的梯度。
- **损失定义**：
  ```
  L_consist^calc = || Φ_topk(r(x̂₀^G)) − Φ_topk(x̂₀^L) ||₁  +  β·| N̂(x̂₀^G) − N(x̂₀^L) |
  ```
  - `Φ_topk`：只保留 top-k 高响应点的**软**响应图（用 soft-topk / 温度 softmax 近似，保证可微）。
  - `N`：亮点计数的软估计（对簇密度对齐）。
  - 直觉：钙化诊断信息是"稀疏亮点的分布 + 密度"，不是逐像素灰度。L2 会因为点位差一格给巨大惩罚，逼出模糊斑块（钙化最怕的失败模式）。top-k 软响应对"点位平移"不敏感、对"该有几个点/多亮"敏感——这才是对的度量。
- **作用**：这是把 `critical_review_memo` 里那句负结论
  > "simple top-k / frequency consistency is insufficient; improvement likely requires **sampler-level score rectification**"
  真正兑现的地方。此前 top-k 只在采样后做像素编辑（C1/C2/C3，负结果）；M2 把它变成采样期的 score 引导，机制层级完全不同。
- **训练阶段？采样阶段？**：**采样阶段**。`dmgr_medical/calc_metrics.py` 已有 `bright_response_map` / `topk_bright_mask` / `bright_component_count`，需改造成可微版本接入。

### M3 — 解剖复杂度门控 ρ(p)（条件项 / 消融轴）

- **输入**：`x̂₀^G`。
- **输出**：门控图 `g(p) = exp(-γ·ρ(p)) ∈ (0,1]`，逐像素缩放 M1 的梯度强度。
- **损失**：无（是梯度的空间权重，不是独立目标）。
- **作用**：致密腺体（ρ 大）处收紧校正、脂肪/病灶核心（ρ 小）处放开。服务"解剖不乱 + mask 外不污染"两个 claim。
- **关键区别于既有负结果**：项目里 anatomy gate（`_apply_anatomy_gate`）是乘在 **alpha-blend 的 α** 上——门控的是"贴多少图"。ASCR 里 ρ 门控的是 **score 梯度的强度**——门控的是"校正往哪个方向、走多远"。前者已被证明负（抑制信号），后者未被测试，且因为不再是硬替换，抑制信号的风险机制不同。**这正是 §7 要早验证的头号风险。**
- **训练阶段？采样阶段？**：采样阶段，推理期在线算子，零标注。

---

## 5. 相对原始 DMGR 的关键创新点

1. **Score 级 vs 图像级**：DMGR 原文是 score/gradient 级 rectification；本项目此前退化成图像域 alpha-blend。ASCR 把它拉回 score 级——这是"忠实实现 DMGR 机制"+"在医学域首次检验"的双重定位。
2. **Content-agnostic → anatomy-conditioned**：DMGR 的调度只由 SNR（√ᾱ_t、σ_t）驱动；ASCR 的校正强度由推理期在线的解剖复杂度 ρ(p) 逐像素调制，是闭环内容自适应，conditional generation 没有这个回路。
3. **一致性目标按诊断原语重构**：DMGR 用统一 L_consist（对 PCB 拓扑破坏够用）；ASCR 对钙化用稀疏 top-k 一致性替换 L2——是**目标函数重构**，不是频段调权。

---

## 6. 为什么它不是"简单模块拼接"

- **拼接的定义**：把 A 的输出接到 B 的输入，各模块目标互不影响。当前 alpha-blend 就是拼接——Global 出图、Local 出图、按权重叠加，两个模型永远不知道对方存在。
- **ASCR 不是拼接**：M1 让 Global 的去噪目标被"与 Local 一致"这个能量的**梯度**改写，两个流形在同一条反向 SDE 轨迹里耦合，不存在"先跑完再合并"的边界。去掉 M2，M1 没有校正方向；去掉 M3，M1 的校正没有空间选择性；三者是同一个 score 修正式的三个不可分离的因子（方向、度量、门控），不是三个可插拔盒子。
- **可证伪性判据**：如果三个机制是拼接，逐个消融应该各自独立地加分。ASCR 的预测是**交互效应**——M2 单独（采样后像素编辑）已被证明无效（C 系列负结果），只有 M2 作为 M1 的采样期梯度方向时才可能有效。这个"同样的度量，进采样循环 vs 采样后"的对照，是拼接做不出来的。

---

## 7. 它如何服务 calcification detection

- 合成样本作为下游检测器的额外阳性 patch（沿用现有注入协议，`train_downstream_patch_classifier.py`，不改）。
- 机制假设：alpha-blend 之所以在真实 lesion-level FROC 上不如 simple insert，是因为贴图产生的边界不连续/纹理断层被检测器学成了"合成伪影特征"，泛化到真实病灶时反而拖累。score rectification 若成功，病灶是从 Global 轨迹内生的，无拼缝，合成-真实分布差更小 → 检测器学到更可迁移的钙化特征。
- **验证只认一个东西**：真实 lesion-level FROC average sensitivity，在**独立 test split**（当前缺，见风险），相对 `simple_insert` 和 `A0-alpha-blend` 两个 matched-postproc baseline 的增量，3 seed。

---

## 8. 是否可扩展到 mass？

- **可以，但本轮不做，明确列 future work。** 理由与设计文档 §4 一致：mass 需要从零建 patch pipeline + 训练 mass local model + ingest 形状字段，是唯一的重工程项，会把主线做散。
- **扩展点（写进 future work 一段）**：M2 的一致性目标换原语即可——calc 用 top-k 稀疏点集，mass 用边界/形状一致性 `L_consist^mass = ||∂(r(x̂₀^G)) − ∂(x̂₀^L)||₁ + β(1−IoU_soft)`。M1/M3 框架不变。这说明 ASCR 是"按诊断原语可重构一致性目标"的通用框架，calc 是第一个实例——这个"可扩展性"本身是 M2 作为方法（而非调参）的佐证。
- **现在不做的诚实理由**：calc-only 打穿 > 两类都半吊子（DMGR 自己也只在一个数据集打穿）。

---

## 9. 最终推荐架构（收敛）

**ASCR = M1（score 级双流形一致性耦合）+ M2（钙化稀疏 top-k 一致性目标）作为双主贡献，M3（解剖复杂度 score 门控）作为条件化组件与关键消融轴。**

实现落点：只改 `sample_global_local_rectified.py` 的第 (3) 步（当前的 alpha-blend 分支），把凸混合换成
`x̂₀^G ← x̂₀^G − η(t)·g(p)·∇_{x̂₀^G} L_calc(r(x̂₀^G), x̂₀^L)`。
不重训 Global/Local，不改下游。`calc_metrics.py` 的 top-k 算子改可微。工程量：中，1 个文件为主。

**但是——落地前，先做 §10 的两个杀手级前置验证。**

---

## 10. 落地前必须先回答的两个问题（不要跳过直接写代码）

`critical_review_memo_v1.md` 已经用事实预警，这里升级为硬门槛：

1. **[必须先补] 独立 test split。** 当前 calcification manifest 有 test（326 cases），但训练/FROC 全程只用 val，所有超参（mixed ratio、NMS、CC）都在 seed 9101 的 val 上选。ASCR 若还在 val 上选参 + val 上报，无论数字多好都不可信（seed 9101 泄漏已经坑过一次，hybrid 从 0.8478 崩到 0.7112）。**第一步：把 test split 接进 FROC，选参在 val、报数在 test。**

2. **[必须先做 smoke] M1+M2 是否抑制信号。** 在 n=16 上先验证：score rectification 后的 lesion contrast / top-k 亮度是否 ≥ simple insert。如果和 anatomy-gate 一样"保真↑信号↓"，那就是 `critical_review_memo` 预言的负结果——**这时不要硬调参，直接把论文定位成"DMGR score 机制在稀疏高频病灶上的失败分析"**（见 `paper_storyline_v1.md` 的 Plan B）。

**判定规则：先做 (1)(2)，用事实决定 ASCR 是主贡献（正结果）还是核心证据（负结果）。两种都能成文，但必须诚实。**
