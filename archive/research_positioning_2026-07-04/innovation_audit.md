# 任务 1：DMGR-CBIS 创新性审计

> 归档说明：本文件记录 2026-07-04 时点的创新性审计，早于冻结测试、hard-negative 与 Paired-ASCR 实验。

> 历史快照（2026-07-04）：本文保留当时的代码与证据审计，不代表当前实验完成度。最新有效性状态见 `../../DMGR/experiments/registry.csv`，当前结论见 `../../CURRENT_STATUS.md`；完整历史见 `../../docs/experiments/EXPERIMENT_LOG.md`。

日期：2026-07-04
定位：这是一次**基于代码/配置/实验记录的证据性审计**，不是收口确认，也不是鼓励继续跑实验。目标只回答一个问题：**当前相对原始 DMGR 到底改了什么，其中哪些算方法创新，哪些只是工程/数据适配/后处理。**

已交叉核实的三个来源：
1. 源码 `/root/code/DMGR/`（含未提交的工作区文件）
2. 先前的内部实验记录与汇总
3. 先前的批判复核笔记

---

## 0. 一句话结论（先读这段）

> **当前版本还不具备论文级方法创新。** 名义上的核心机制"Global-Local trajectory rectification"在代码里是**两个独立冻结模型的 `pred_x0` 逐步 alpha 融合 + RePaint 背景约束**，既不是原始 DMGR 的 score/gradient rectification，也没有任何训练目标改动。两个真正想当贡献的机制（anatomy-aware gate、calc-specific consistency）在自己的三 seed / 单 seed 实验里都是**负结果**。最终存活的 `mixed_67simple_33v3 + NMS0.2/lightCC` 是一个**经验性数据增广 + 检测后处理配方**，不是方法。而且它是在**唯一的 val 集**上选出并报告的，没有独立 test。

这与项目自己的 `critical_review_memo_v1.md` 结论一致，本审计进一步用代码确认了其中最关键的疑点（A0 是不是真正的 score rectification）——**答案是否定的**。

---

## 1. 关键事实校正：原始 "DMGR" 是什么

必须先厘清，否则"创新性"无从谈起。

- 仓库里最初的 DMGR（初始 commit、`confs/pcb_gen.yml`、`Gen.py`、`guided_diffusion/ddim.py`）是一个 **PCB（印刷电路板）缺陷生成**扩散模型，是 `openai/guided-diffusion` 的 fork（Huawei 版权头、CC BY-NC-SA）。
- 其核心机制是 **RePaint 式 mask-conditioned inpainting** + 若干自定义 DDIM sampler（`DDIMSampler / O_DDIMSampler / FJ_DDIMSampler`）+ 一个 `DifferenceConvNet` 缺陷一致性掩膜。
- 设计文档 `DMGR_乳腺钼靶适配方案.md` 把 DMGR 描述为"dual-manifold gradient rectification / 式8–17 的 score 级 rectification"。**这是文档对 DMGR 的重述，仓库里这套 PCB 机制并没有被医学 pipeline 复用**——医学线是另写的一套两模型采样循环。

含义：项目里所谓的"DMGR-as-is (A0) baseline"并不是把 DMGR 的 score rectification 原样迁移过来，而是一个**新写的图像域融合采样器的退化配置**（见 §3）。这直接动摇了"我量化了框架 vs 适配增量"这一诚信声明的前提。

---

## 2. 相对原始 DMGR，到底改了什么（分类）

| 层面 | 具体改动 | 类别 |
| --- | --- | --- |
| 网络结构 | UNet `in_channels` 3→1（支持单通道钼靶）；`np.int`→`np.int64` 兼容修复；宽度/attention 分辨率靠 config 选 | 工程 / config，**无结构创新** |
| 训练目标 | 无。`training.py:333` 直接用 stock `diffusion.training_losses(...)["loss"]`（标准 DDPM MSE/hybrid），**任何分支、任何轮次都没有改损失** | **无训练目标改动** |
| 数据适配 | CBIS-DDSM manifest 构建、Global-256 / Local-80 两尺度 patch 提取、morphology-aware 过滤/rejection、patient-balanced 采样 | 数据适配 + 工程 |
| 采样策略 | `_rectified_ddpm_batch`：两个冻结模型每步各出 `pred_x0`，在病灶框内把 Global 的 x̂₀ 向 Local x̂₀ 做**凸组合 alpha 融合**，框外用 RePaint 强制回到冻结背景轨迹 | **算法改动，但是手工 alpha 融合，非 score/gradient** |
| 医学先验 | (a) anatomy gate `exp(-γ·ρ)`，ρ=局部 Laplacian 能量；(b) calc-specific consistency（top-k 亮点 / HF 能量 / 对比度匹配） | 真实医学先验，但实现为**门控标量 / 有界像素后编辑**，且效果为负 |
| 后处理 | copy-paste / simple-insert / rectification v1/v2a/v2d/v3 composition，core contrast/HF restore，ring cleanup，mask-inpaint(Telea) baseline | **经典 CV 后处理**（alpha 融合 + 高斯平滑 + 统计匹配） |
| 下游检测验证 | SmallPatchCNN patch 分类器 + 滑窗 + NMS 的 fixed-FP "FROC"，assessment/pathology 分层 | 标准评测工程 |

**一个极易混淆、且很关键的点（代码审计确认）：** 项目里有**两套**互不相同的 "rectification"：
- **轨迹级** `sample_global_local_rectified.py`（trajectory / A0 / anatomy-gate track）；
- **纯图像域** `compose_synthetic_dataset.py`（`rectification_v1/v2d/v3`，主表用的就是这套）。

主表里的 "Rectification v1 / v2-d / v3_d / mixed" 数字来自**后处理那一套**，不是轨迹采样器。两套都在做图像域融合，**都不是 DMGR 的 score rectification**。

---

## 3. 名义核心机制的真实身份（最重要的一节）

`_rectified_ddpm_batch`（`sample_global_local_rectified.py:363-477`）每个反向步做的事：

```python
global_out = global_diffusion.p_mean_variance(global_model, sample, t, ...)   # 冻结 Global
local_out  = local_diffusion.p_mean_variance(local_model, local_t, t, ...)    # 冻结 Local
pred_x0 = global_out["pred_xstart"].clone()
alpha = blend_mask * factor(t) * exp(-γ·ρ)                 # 时变 λ(t) × anatomy gate
rectified = global_crop*(1-alpha) + local_pred*alpha       # ← 病灶框内凸组合
pred_x0[..., box] = rectified
mean,_,_ = global_diffusion.q_posterior_mean_variance(x_start=pred_x0, x_t=sample, t=t)
sample = mean + nonzero_mask * exp(0.5*log_var) * noise
sample = sample*support + background_prev*(1-support)      # ← RePaint 硬约束，框外锁死
```

这就是全部。**没有一致性损失 L_consist，没有对 x̂₀ 求梯度，没有 score 修正项，没有 rectification field。** 所谓 rectification = "用一个病灶专家模型的去噪目标，按固定时变权重替换全局模型在病灶区的去噪目标"。它本质是**带第二个专家模型的 RePaint 变体 + 硬 mask 合成**，融合权重是预设 schedule，不是学出来的。

设计文档 §2.1 反复强调"要改的是 rectification 的空间门控与强度，是闭环 score 反馈，不是 conditional generation"。**代码里并不存在这个 score 闭环**：ρ 门控只是乘在 alpha 上的一个标量场，融合发生在 x̂₀ 像素域。因此文档承诺的"机制级改写"在实现层面没有落地。

---

## 4. 审计表：逐改动点

| 改动点 | 所在文件/配置/报告 | 属于什么类型 | 是否有创新性 | 能否作为主贡献 | 问题 |
| --- | --- | --- | --- | --- | --- |
| 两模型 Global/Local 分离训练 + 两尺度 patch | `confs/cbis_global.yml`、`cbis_local_80_v3b.yml`、`data/patches.py` | 数据适配 + 结构安排 | 弱（组合已有组件） | 否 | 只是"分别训两个无条件 DDPM"，无联合训练、无共享隐空间 |
| 轨迹级 rectification（alpha 融合） | `sample_global_local_rectified.py:_rectified_ddpm_batch` | 采样策略 | **名义有，实质弱** | 否 | 是手工 x̂₀ alpha 融合 + RePaint，非 score rectification；FROC 不如 simple insert |
| 图像域 rectification v1/v2d/v3 | `compose_synthetic_dataset.py` | 后处理 | 否 | 否 | 经典 alpha 融合 + 高斯缝合 + 统计匹配 |
| anatomy-aware gate `exp(-γρ)` | `sample_global_local_rectified.py:266-314`、`confs/cbis_a0_anatomy_gate_gamma*.yml`、早期 anatomy-gate 实验 | 医学先验（采样门控） | 概念有，实现简单 | **否（负结果）** | γ=1.0 三 seed：0.6801 vs A0 0.6812（噪声内），Assessment=4 / malignant 反而下降 |
| calc-specific consistency C1/C2/C3 | `apply_calc_specific_consistency.py`、`calc_metrics.py`、早期 calc-specific 实验 | 医学先验（后编辑一致性） | 概念有，实现为像素后编辑 | **否（负结果）** | seed9101 最好 C3=0.7112 vs A0 0.7091，噪声内；未进三 seed |
| signal-preserving mixed（67 simple + 33 v3d） | 早期后处理消融 | 数据增广配方 | 否（经验配方） | **勉强算实用贡献，非方法** | 在 val 上选比例/后处理再在同一 val 报告；已补对照：simple-insert 同后处理 0.7181，mixed 0.7602，delta +0.042，p=0.27（不显著） |
| NMS0.2 + light CC 后处理 | `evaluate_froc.py`、模块 25 | 检测后处理 | 否 | 否 | 单独后处理就把 A0 从 0.6001→0.6812，吃掉 headline 一大块 |
| rejection sampling（NN/dup/morphology） | `reject_generated_samples.py` | 后处理筛选 | 否 | 否 | 隐私/记忆控制手段，工程价值有，非方法 |
| 训练目标 | — | — | **无改动** | 否 | 全程 stock DDPM loss |
| 下游 FROC 验证骨架 | `train_downstream_patch_classifier.py`、`evaluate_froc.py` | 下游检测验证 | 否（标准） | 否（作验证骨架） | 是 patch 分类器滑窗，非真检测器；hit 判据弱；无 test split；无 CPM |

---

## 5. 直白结论

**5.1 当前是否具备论文级创新？**
否。理由三条，按严重程度：

1. **核心机制名不副实。** "Global-Local trajectory rectification" 在代码里是图像域 alpha 融合 + RePaint，不是 DMGR 的 score rectification，也没改训练目标。审稿人对照代码会立刻发现"这是带第二模型的 RePaint 合成"，"dual-manifold gradient rectification"的措辞撑不住。
2. **想当贡献的两个机制都是负结果。** anatomy gate 和 calc-specific consistency 在项目自己的实验里都没稳定超过 A0，且 anatomy gate 在困难样本上更差。这恰好正面印证了设计文档 §4 的红线："没有任何一个方向在 BI-RADS 4 上打出稳健增量，领域适配的方法 claim 不成立。"
3. **存活结果是配方 + 有确认偏误。** `mixed_67simple_33v3 + NMS0.2/lightCC` 是增广比例 + 后处理调出来的；headline 0.5680→0.7602 里很大一块是后处理（A0 单靠后处理就 +0.081），且比例/NMS/CC 都在唯一的 val 上选、又在同一 val 上报，缺独立 test。**关键对照已完成**：100% simple-insert 同后处理三 seed = 0.7181，mixed = 0.7602，mixed − simple = **+0.042，paired-t p=0.2694，三 seed 中 9301 为负（−0.013）**——即在最公平的对照下，mixed 相对 simple-insert 的增益不显著。

**5.2 缺的到底是什么？**
- 一个**真正落在 score/采样动力学层面、且能被消融证明有效**的机制（现在的融合是像素域、且效果不如 simple insert）。
- 一个**独立 held-out test**（现有 train/val/test 里 test=326 例从未用过）。
- 一个**公平主表**：所有行同后处理、同 seed 数（100% simple insert 同后处理三 seed 已完成），并做配对统计检验。
- 一个**真正的病灶级评价**（现在是 patch 分类器滑窗 + 弱 hit 判据 + 3 个 FP 点，非标准 FROC/CPM）。

**5.3 哪些方向应停止继续投入？**
- ❌ 继续扩 rectification v2-d / v3 参数网格、mixed 比例、NMS/CC 调参——已被模块 22–25 证明是收益递减的调参，且加剧 val 过拟合。
- ❌ 继续在图像域做 boundary/contrast/HF cleanup 的小 sweep（trajectory 那一长串 postbg/contrast 轮次已反复证明进不了 FROC 或不敌 mixed）。
- ❌ 把 anatomy gate / calc-specific 当作正向主贡献包装——它们是负结果，应作为证据而非卖点。
- ✅ 应该转向：要么把负结果诚实写成"迁移失败分析 + 实用配方"（低风险），要么**真正实现一个 score/采样级机制并在独立 test 上验证**（见 architecture_innovation_plan.md）。
