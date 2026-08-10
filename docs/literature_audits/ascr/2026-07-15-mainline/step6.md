# 第 6 步——与拟议创新逐轴比较

时间：2026-07-15 UTC

- **拟议工作**
  - 题目：Anatomy-conditioned score-consistency rectification（ASCR）
  - 日期：2026
  - 来源：`/root/code/ascr/dmgr_medical/ascr.py`；canonical 证据以项目注册表为准
  - 问题设定：生成微钙化阳性乳腺摄影 patch，并通过冻结的下游病灶级 FROC 评估。
  - 核心机制：独立的 Global 解剖/背景扩散先验与 Local 病灶纹理扩散先验；在每个反向步骤使用 Local 稀疏高频、数量和 DC 目标，以梯度更新 Global `pred_x0`；在支持区域外恢复源背景。
  - 关键洞见：轨迹级耦合可以在注入稀疏病灶信号的同时保持全局上下文，并限制支持区域外变化。
  - 应用领域：乳腺微钙化合成和 patch 级检测。

- **先前工作 A**
  - 题目：Bi-Directional MS Lesion Filling and Synthesis Using DDIM-based Lesion Repainting
  - 日期：2024-10
  - 来源：arXiv:2410.05027
  - 问题设定：为下游医学图像分析插入/去除病灶。
  - 核心机制：一个 mask-conditioned DDPM；每一步执行 RePaint 式硬空间替换。
  - 关键洞见：病灶 mask 控制合成，repaint mask 保持所有其他像素。
  - 应用领域：T1/FLAIR MRI 医学病灶合成。
  - 重叠轴数：3/4（问题、关键洞见、宽泛应用领域）；机制不同。
  - 等级：**Level 2——高度重叠（仅一个轴不同）**。

- **先前工作 B**
  - 题目：Blended Diffusion for Text-driven Editing of Natural Images
  - 日期：2021-11
  - 来源：arXiv:2111.14818；CVPR 2022
  - 问题设定：使用 ROI mask 进行局部内容插入/编辑。
  - 核心机制：通过预测 `x0` 进行梯度引导，并在每一步融合 mask 外的加噪源图。
  - 关键洞见：语义引导与精确背景保持需要轨迹级耦合，而不能只在最后融合。
  - 应用领域：自然图像文本编辑。
  - 重叠轴数：2/4（核心机制类别和关键洞见）；问题与领域不同。
  - 等级：**Level 3——中度重叠（两个轴不同）**。

- **先前工作 C**
  - 题目：Test-time generative augmentation for medical image segmentation
  - 日期：2024-06
  - 来源：arXiv:2406.17608
  - 问题设定：为分割生成测试时变体。
  - 核心机制：masked inversion、multi-condition CFG 和双空间去噪路径。
  - 关键洞见：不同路径在身份保持和局部变化之间取得平衡。
  - 应用领域：医学图像分割。
  - 重叠轴数：2/4（关键洞见和应用领域）；问题设定与精确机制不同。
  - 等级：**Level 3——中度重叠（两个轴不同）**。

- **先前工作 D**
  - 题目：Lesion-Aware Generative AI for Virtual Contrast-Enhanced Mammography
  - 日期：2025-05
  - 来源：arXiv:2505.03018
  - 问题设定：从 LE 图像转换到 DES 乳腺图，并保持病灶增强。
  - 核心机制：同时使用全局和病灶 masked 训练损失的 Seg-CycleGAN。
  - 关键洞见：结合全局一致性与病灶局部监督。
  - 应用领域：乳腺摄影。
  - 重叠轴数：2/4（关键洞见和领域）；任务与轨迹机制不同。
  - 等级：**Level 3——中度重叠（两个轴不同）**。

- **先前工作 E**
  - 题目：The creation of a large set of realistic synthetic microcalcification clusters
  - 日期：2022-04
  - 来源：DOI:10.1117/12.2611393
  - 问题设定：合成微钙化簇，用于插入与虚拟成像。
  - 核心机制：模拟簇库和图像插入，不使用双先验扩散校正。
  - 关键洞见：受控模拟簇可以缓解稀有阳性数据不足。
  - 应用领域：乳腺微钙化。
  - 重叠轴数：2/4（问题和精确领域）；机制与关键洞见不同。
  - 等级：**Level 3——中度重叠（两个轴不同）**。

- **先前工作 F**
  - 题目：RePaint
  - 日期：2022-08
  - 来源：arXiv:2201.09865；CVPR 2022
  - 问题设定：任意 mask 图像补全。
  - 核心机制：在每个反向步骤组合模型生成的未知像素与前向加噪后的已知像素，再通过重采样改善协调性。
  - 关键洞见：采样时条件控制无需重训即可保持已知内容。
  - 应用领域：自然图像。
  - 重叠轴数：1/4（采样时保持这一洞见）；任务、双先验机制和领域不同。
  - 等级：**Level 4——低度重叠（三个轴不同）**。

## 总体判断

按照最坏情况取最低等级：**Level 2——高度重叠**。该方法没有被完整抢先，但可辩护的创新主要依赖一个技术差异：分别学习解剖先验和病灶先验，并在采样时通过病灶导出的可微目标作用于全局干净图像预测，从而耦合二者。
