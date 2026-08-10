# Step 3 — Abstract-level triage

Timestamp: 2026-08-03T11:51:30+00:00

Overlap is the number of the four proposed-work axes plausibly matched at abstract level. Records marked “abstract unavailable” are conservatively triaged from verified title and metadata and are not treated as full-paper evidence.

## 1. Skin Lesion Classification Using Latent Diffusion Models with Low-Rank Adaptation for Synthetic Data Augmentation

- **Title:** Skin Lesion Classification Using Latent Diffusion Models with Low-Rank Adaptation for Synthetic Data Augmentation
- **Date:** 2026-05-06
- **Problem framing:** 用LDM+LoRA生成皮肤病灶数据以改善分类。
- **Core mechanism:** 潜空间扩散与低秩适配；摘要不可得。（摘要不可得）
- **Key insight:** 低成本适配生成器可缓解标注数据不足。
- **Application domain:** 皮肤影像分类。
- **Overlap score:** 2/4
- **Source:** https://doi.org/10.1109/sds70563.2026.00029

## 2. Partial-Path Rectification in Diffusion Sampling

- **Title:** Partial-Path Rectification in Diffusion Sampling
- **Date:** 2026
- **Problem framing:** 以部分扩散路径校正改善采样。
- **Core mechanism:** 部分路径rectification；摘要不可得，具体目标与更新式不明。（摘要不可得）
- **Key insight:** 并非所有采样步都需同等校正。
- **Application domain:** 通用扩散采样。
- **Overlap score:** 1/4
- **Source:** https://doi.org/10.1109/tmm.2026.3718271

## 3. Papular skin lesion (on mammography)

- **Title:** Papular skin lesion (on mammography)
- **Date:** 2026-04-02
- **Problem framing:** 报告乳腺摄影上可见的丘疹性皮肤病变。
- **Core mechanism:** 病例记录，无生成机制。（摘要不可得）
- **Key insight:** 影像表象与皮肤病变对应。
- **Application domain:** 乳腺摄影病例。
- **Overlap score:** 1/4
- **Source:** https://doi.org/10.53347/rid-232630

## 4. MammoWise: Multi-Model Local RAG Pipeline for Mammography Report Generation

- **Title:** MammoWise: Multi-Model Local RAG Pipeline for Mammography Report Generation
- **Date:** 2026-02-25
- **Problem framing:** 用本地多模型RAG生成乳腺摄影报告并分类BI-RADS等标签。
- **Core mechanism:** VLM、RAG与QLoRA。
- **Key insight:** 本地可复现多模型组合能改善报告和分类。
- **Application domain:** 乳腺摄影报告生成。
- **Overlap score:** 1/4
- **Source:** http://arxiv.org/abs/2602.22462v1

## 5. Gradient-manifold alignment scheduling for physics-guided diffusion

- **Title:** Gradient-manifold alignment scheduling for physics-guided diffusion
- **Date:** 2026-05-27
- **Problem framing:** 让物理引导扩散中的梯度与流形几何协调。
- **Core mechanism:** 梯度—流形对齐调度；摘要不可得。（摘要不可得）
- **Key insight:** 物理梯度方向需要随采样几何调整。
- **Application domain:** 物理引导扩散。
- **Overlap score:** 1/4
- **Source:** https://doi.org/10.1117/12.3105598

## 6. Dual-Manifold Gradient Rectification: Reconciling Topology and Texture in Industrial Anomaly Synthesis

- **Title:** Dual-Manifold Gradient Rectification: Reconciling Topology and Texture in Industrial Anomaly Synthesis
- **Date:** 2026
- **Problem framing:** 合成不破坏结构背景的工业异常。
- **Core mechanism:** 拓扑与纹理双流形扩散轨迹梯度校正。（摘要不可得）
- **Key insight:** 结构背景拓扑与随机高频缺陷纹理存在冲突，应在采样期耦合。
- **Application domain:** 工业异常合成。
- **Overlap score:** 3/4
- **Source:** https://doi.org/10.1109/access.2026.3661342

## 7. Value Gradient Sampler: Learning Invariant Value Functions for Equivariant Diffusion Sampling

- **Title:** Value Gradient Sampler: Learning Invariant Value Functions for Equivariant Diffusion Sampling
- **Date:** 2025-02-18
- **Problem framing:** 从非归一化目标密度进行对称性保持采样。
- **Core mechanism:** 以价值函数梯度驱动粒子，诱导等变梯度流。
- **Key insight:** 不变价值网络可替代更复杂的等变采样网络。
- **Application domain:** 分子/统计采样。
- **Overlap score:** 1/4
- **Source:** http://arxiv.org/abs/2502.13280v3

## 8. Using deep learning to construct microcalcification clusters in a mammography prediction model

- **Title:** Using deep learning to construct microcalcification clusters in a mammography prediction model
- **Date:** 2025-01-01
- **Problem framing:** 在乳腺摄影中分割和预测微钙化簇。
- **Core mechanism:** U-Net/V-Net、预处理、增强和组合损失。
- **Key insight:** 预处理与增强可改善小病灶分割。
- **Application domain:** 乳腺摄影微钙化。
- **Overlap score:** 1/4
- **Source:** https://www.semanticscholar.org/paper/8d80f87d5815a078bda62adc1d48c7af41153e3a

## 9. Optimization of microcalcification cluster detection in wide-angle flying focal spot digital breast tomosynthesis and synthetic mammography: A virtual imaging study

- **Title:** Optimization of microcalcification cluster detection in wide-angle flying focal spot digital breast tomosynthesis and synthetic mammography: A virtual imaging study
- **Date:** 2025-12
- **Problem framing:** 用虚拟成像比较DBT和合成乳腺摄影中的微钙化检测。
- **Core mechanism:** 物理虚拟成像与检测优化；摘要不可得。（摘要不可得）
- **Key insight:** 成像系统参数决定小钙化可检出性。
- **Application domain:** DBT/合成乳腺摄影微钙化。
- **Overlap score:** 2/4
- **Source:** https://doi.org/10.1016/j.ejmp.2025.105676

## 10. MSRepaint: Multiple Sclerosis Repaint with Conditional Denoising Diffusion Implicit Model for Bidirectional Lesion Filling and Synthesis

- **Title:** MSRepaint: Multiple Sclerosis Repaint with Conditional Denoising Diffusion Implicit Model for Bidirectional Lesion Filling and Synthesis
- **Date:** 2025-10-02
- **Problem framing:** 统一完成MS病灶填充、合成及下游分割增强。
- **Core mechanism:** mask条件DDIM、repainting、contrast dropout、多视图反演融合。
- **Key insight:** 编辑区外解剖保持与显式空间控制可兼顾病灶合成和下游效用。
- **Application domain:** 多发性硬化MRI。
- **Overlap score:** 3/4
- **Source:** https://www.semanticscholar.org/paper/6ebfb4a18485f0dd74a7c599cc045bea9042a28e

## 11. Lesion-Aware Generative Artificial Intelligence for Virtual Contrast-Enhanced Mammography in Breast Cancer

- **Title:** Lesion-Aware Generative Artificial Intelligence for Virtual Contrast-Enhanced Mammography in Breast Cancer
- **Date:** 2025-05-05
- **Problem framing:** 从低能乳腺图生成虚拟对比增强图。
- **Core mechanism:** Seg-CycleGAN加病灶分割图和局部病灶损失。
- **Key insight:** 病灶感知局部约束可改善诊断区域重建。
- **Application domain:** 对比增强乳腺摄影。
- **Overlap score:** 2/4
- **Source:** http://arxiv.org/abs/2505.03018v1

## 12. Joint Holistic and Lesion Controllable Mammogram Synthesis via Gated Conditional Diffusion Model

- **Title:** Joint Holistic and Lesion Controllable Mammogram Synthesis via Gated Conditional Diffusion Model
- **Date:** 2025-07-25
- **Problem framing:** 联合生成完整乳腺图和可控局部病灶。
- **Core mechanism:** 潜扩散拼接软解剖mask，门控选择几何与放射组学条件。
- **Key insight:** 全局语义保证粗解剖一致性，局部条件保证细病灶控制。
- **Application domain:** 乳腺摄影肿块合成。
- **Overlap score:** 3/4
- **Source:** http://arxiv.org/abs/2507.19201v1; https://www.semanticscholar.org/paper/6c279109143354d495e78f14c8e5fe6c6f9df69f

## 13. Impact of synthetic data on training a deep learning model for lesion detection and classification in contrast-enhanced mammography

- **Title:** Impact of synthetic data on training a deep learning model for lesion detection and classification in contrast-enhanced mammography
- **Date:** 2025-04-28
- **Problem framing:** 用模拟微钙化增强真实CEM病灶检测和分类。
- **Core mechanism:** 按局部纹理模拟钙化簇及增强信号，混合真实/合成训练并外部验证。
- **Key insight:** 合成数据有用但比例和分布决定敏感度—精度权衡。
- **Application domain:** 对比增强乳腺摄影微钙化。
- **Overlap score:** 3/4
- **Source:** https://www.semanticscholar.org/paper/62090c4fab88411e901a614dbd446fe247fa9631

## 14. FSampler: Training Free Acceleration of Diffusion Sampling via Epsilon Extrapolation

- **Title:** FSampler: Training Free Acceleration of Diffusion Sampling via Epsilon Extrapolation
- **Date:** 2025-11-12
- **Problem framing:** 在不训练新模型的前提下减少扩散NFE。
- **Core mechanism:** 历史epsilon有限差分外推、锚点和稳定器。
- **Key insight:** 部分模型调用可由受控外推替代。
- **Application domain:** 通用图像/视频扩散加速。
- **Overlap score:** 0/4
- **Source:** http://arxiv.org/abs/2511.09180v1

## 15. Diffusion-Based User-Guided Data Augmentation for Coronary Stenosis Detection

- **Title:** Diffusion-Based User-Guided Data Augmentation for Coronary Stenosis Detection
- **Date:** 2025
- **Problem framing:** 以扩散生成的用户引导数据增强冠脉狭窄检测。
- **Core mechanism:** 用户引导扩散增强；摘要不可得。（摘要不可得）
- **Key insight:** 可控合成能改善病灶检测数据覆盖。
- **Application domain:** 冠脉影像。
- **Overlap score:** 2/4
- **Source:** https://www.semanticscholar.org/paper/bbf2d6112d73e310ac4c45783c9aa8dec5849534

## 16. Advancing Neurodiagnostic with Generative AI: Synthetic Data-Driven Lesion Detection in MRI

- **Title:** Advancing Neurodiagnostic with Generative AI: Synthetic Data-Driven Lesion Detection in MRI
- **Date:** 2025
- **Problem framing:** 用生成式AI合成MRI病灶数据以训练检测。
- **Core mechanism:** 具体生成机制和验证摘要不可得。（摘要不可得）
- **Key insight:** 合成病灶可缓解神经影像数据不足。
- **Application domain:** 脑MRI。
- **Overlap score:** 1/4
- **Source:** https://www.semanticscholar.org/paper/a574d6e29428457e03babe9c54bc7dac690c80c2

## 17. Accelerated Diffusion-Weighted Imaging via Diffusion Gradient Alternation in Radial k-Space Sampling

- **Title:** Accelerated Diffusion-Weighted Imaging via Diffusion Gradient Alternation in Radial k-Space Sampling
- **Date:** 2025-11-19
- **Problem framing:** 通过交替扩散梯度加速DWI径向k空间采样。
- **Core mechanism:** MRI采集梯度序列设计，不是生成扩散模型。（摘要不可得）
- **Key insight:** 采集梯度交替可提高重建效率。
- **Application domain:** 扩散加权MRI采集。
- **Overlap score:** 0/4
- **Source:** https://doi.org/10.1109/icbme68496.2025.11392574

## 18. Spatial Matching of 2D Mammography Images and Specimen Radiographs: Towards Improved Characterization of Suspicious Microcalcifications

- **Title:** Spatial Matching of 2D Mammography Images and Specimen Radiographs: Towards Improved Characterization of Suspicious Microcalcifications
- **Date:** 2024-05-21
- **Problem framing:** 匹配乳腺摄影和标本X线中的可疑微钙化。
- **Core mechanism:** 以钙化为地标的模板匹配。
- **Key insight:** 钙化空间模式可连接影像与病理标本。
- **Application domain:** 乳腺摄影微钙化表征。
- **Overlap score:** 1/4
- **Source:** http://arxiv.org/abs/2405.13237v1

## 19. SkinDiff: A Novel Data Synthesis Method Based on Latent Diffusion Model for Skin Lesion Segmentation

- **Title:** SkinDiff: A Novel Data Synthesis Method Based on Latent Diffusion Model for Skin Lesion Segmentation
- **Date:** 2024
- **Problem framing:** 用潜扩散合成皮肤病灶数据增强分割。
- **Core mechanism:** 潜扩散；摘要不可得。（摘要不可得）
- **Key insight:** 合成数据可缓解分割标注不足。
- **Application domain:** 皮肤病灶分割。
- **Overlap score:** 2/4
- **Source:** https://www.semanticscholar.org/paper/9c5e7dc0ab4cab917efffb8edb1b0b685accd31f

## 20. LeFusion: Controllable Pathology Synthesis via Lesion-Focused Diffusion Models

- **Title:** LeFusion: Controllable Pathology Synthesis via Lesion-Focused Diffusion Models
- **Date:** 2024-03-21
- **Problem framing:** 从无病灶扫描生成病灶—mask对并增强分割。
- **Core mechanism:** 病灶区域扩散损失、逐步前向噪声背景替换、直方图/多通道/Mask控制。
- **Key insight:** 不应浪费容量重建正常解剖，应聚焦病灶并逐步保持背景。
- **Application domain:** 肺结节CT和心脏病灶MRI。
- **Overlap score:** 3/4
- **Source:** http://arxiv.org/abs/2403.14066v2

## 21. Everything to the Synthetic: Diffusion-driven Test-time Adaptation via Synthetic-Domain Alignment

- **Title:** Everything to the Synthetic: Diffusion-driven Test-time Adaptation via Synthetic-Domain Alignment
- **Date:** 2024-06-06
- **Problem framing:** 用扩散把目标域输入对齐到源域以进行测试时适配。
- **Core mechanism:** 条件/无条件扩散组合生成合成域，再用其微调源模型。
- **Key insight:** 视觉相似不代表深网特征对齐，需以合成域重新适配模型。
- **Application domain:** 通用分类、分割和多模态模型。
- **Overlap score:** 1/4
- **Source:** http://arxiv.org/abs/2406.04295v2

## 22. High-Fidelity Image Synthesis from Pulmonary Nodule Lesion Maps using Semantic Diffusion Model

- **Title:** High-Fidelity Image Synthesis from Pulmonary Nodule Lesion Maps using Semantic Diffusion Model
- **Date:** 2023-11-15
- **Problem framing:** 从肺结节mask生成CT并改善检测/定位。
- **Core mechanism:** 语义扩散模型从分割图生成影像。
- **Key insight:** 生成质量应同时由下游检测和定位验证。
- **Application domain:** 肺结节CT。
- **Overlap score:** 2/4
- **Source:** https://doi.org/10.33140/jeee.02.04.12

## 23. DDGM: Solving inverse problems by Diffusive Denoising of Gradient-based Minimization

- **Title:** DDGM: Solving inverse problems by Diffusive Denoising of Gradient-based Minimization
- **Date:** 2023-07-11
- **Problem framing:** 用扩散去噪先验求解断层逆问题。
- **Core mechanism:** 梯度最小化、逐步加噪和去噪交替。
- **Key insight:** 简单梯度动力学与去噪可替代复杂后验采样。
- **Application domain:** 电子断层重建。
- **Overlap score:** 1/4
- **Source:** http://arxiv.org/abs/2307.04946v1

## 24. Accurate Detection of Mediastinal Lesions with nnDetection

- **Title:** Accurate Detection of Mediastinal Lesions with nnDetection
- **Date:** 2023-03-20
- **Problem framing:** 检测纵隔病灶并用FROC评估。
- **Core mechanism:** nnDetection、伪mask、大patch和集成。
- **Key insight:** 尺度与定位增强可改善小病灶检测。
- **Application domain:** 纵隔病灶CT。
- **Overlap score:** 1/4
- **Source:** http://arxiv.org/abs/2303.11214v1

## 25. Synthetic data of simulated microcalcification clusters to train and explain deep learning detection models in contrast-enhanced mammography

- **Title:** Synthetic data of simulated microcalcification clusters to train and explain deep learning detection models in contrast-enhanced mammography
- **Date:** 2022
- **Problem framing:** 模拟微钙化簇并用于CEM检测训练与解释。
- **Core mechanism:** 三维体素簇模拟和图像插入；摘要不可得。（摘要不可得）
- **Key insight:** 匹配真实簇数量与尺寸分布可产生可控有效增强。
- **Application domain:** CEM微钙化。
- **Overlap score:** 3/4
- **Source:** https://doi.org/10.1117/12.2621195

## 26. RePaint: Inpainting using Denoising Diffusion Probabilistic Models

- **Title:** RePaint: Inpainting using Denoising Diffusion Probabilistic Models
- **Date:** 2022-08
- **Problem framing:** 在任意mask中进行自由形状图像修补。
- **Core mechanism:** 无条件DDPM；已知区取前向噪声源图，未知区去噪，并前后重采样。
- **Key insight:** 无需mask特定训练即可在推理期保持已知区并协调未知区。
- **Application domain:** 自然图像修补。
- **Overlap score:** 1/4
- **Source:** https://arxiv.org/abs/2201.09865

## 27. Lesion detection in contrast enhanced spectral mammography

- **Title:** Lesion detection in contrast enhanced spectral mammography
- **Date:** 2022-07-20
- **Problem framing:** 在患者级划分的CESM中检测和分类病灶并报告FROC。
- **Core mechanism:** 标准深度检测架构。
- **Key insight:** 真实多中心数据可达到临床相关敏感度—FP权衡。
- **Application domain:** 对比增强乳腺摄影。
- **Overlap score:** 2/4
- **Source:** http://arxiv.org/abs/2207.09692v1

## 28. The impact on lesion detection via a multi‐vendor study: A phantom‐based comparison of digital mammography, digital breast tomosynthesis, and synthetic mammography

- **Title:** The impact on lesion detection via a multi‐vendor study: A phantom‐based comparison of digital mammography, digital breast tomosynthesis, and synthetic mammography
- **Date:** 2021-10
- **Problem framing:** 比较DM、DBT和合成乳腺摄影的小细节与病灶可检出性。
- **Core mechanism:** 多厂商物理模体检测实验。
- **Key insight:** 合成乳腺摄影可能降低微小细节可检出性。
- **Application domain:** 乳腺摄影/DBT物理质控。
- **Overlap score:** 1/4
- **Source:** https://doi.org/10.1002/mp.15171

## 29. Evaluation of microcalcification contrast in clinical images for digital mammography and synthetic mammography

- **Title:** Evaluation of microcalcification contrast in clinical images for digital mammography and synthetic mammography
- **Date:** 2021-07
- **Problem framing:** 测量临床数字与合成乳腺摄影的微钙化对比度。
- **Core mechanism:** 成像质量比较；摘要不可得。（摘要不可得）
- **Key insight:** 成像模式影响钙化对比度。
- **Application domain:** 乳腺摄影微钙化。
- **Overlap score:** 1/4
- **Source:** https://doi.org/10.1016/j.ejrad.2021.109751

## 30. Unsupervised Lesion Detection via Image Restoration with a Normative Prior

- **Title:** Unsupervised Lesion Detection via Image Restoration with a Normative Prior
- **Date:** 2020-04-30
- **Problem framing:** 从健康规范先验恢复图像并无监督检测脑病灶。
- **Core mechanism:** 网络先验下的MAP恢复与像素差异检测。
- **Key insight:** 限制恢复偏离可降低先验投影造成的假阳性。
- **Application domain:** 脑MRI病灶检测。
- **Overlap score:** 1/4
- **Source:** http://arxiv.org/abs/2005.00031v1

## 31. Patterns of Microcalcification in Mammography Done In Benign and Malignant Breast Lesions

- **Title:** Patterns of Microcalcification in Mammography Done In Benign and Malignant Breast Lesions
- **Date:** 2020-12-12
- **Problem framing:** 描述良恶性乳腺病灶中的微钙化模式。
- **Core mechanism:** 观察性影像分析；摘要不可得。（摘要不可得）
- **Key insight:** 形态模式具有诊断意义。
- **Application domain:** 乳腺摄影微钙化。
- **Overlap score:** 1/4
- **Source:** https://doi.org/10.18535/jmscr/v8i12.17

## 32. Mini Lesions Detection on Diabetic Retinopathy Images via Large Scale CNN Features

- **Title:** Mini Lesions Detection on Diabetic Retinopathy Images via Large Scale CNN Features
- **Date:** 2019-11-19
- **Problem framing:** 检测眼底图中的微小病灶。
- **Core mechanism:** 大尺度特征金字塔和候选策略。
- **Key insight:** 保持高分辨率特征可改善小目标敏感度。
- **Application domain:** 糖网眼底。
- **Overlap score:** 1/4
- **Source:** http://arxiv.org/abs/1911.08588v1

## 33. Computer Aided Diagnosis in Mammography Microcalcification Analysis

- **Title:** Computer Aided Diagnosis in Mammography Microcalcification Analysis
- **Date:** 2019-04-20
- **Problem framing:** 用模体和阈值处理增强乳腺微钙化可见性。
- **Core mechanism:** 碳酸钙模体与ImageJ阈值。
- **Key insight:** 局部对比增强有助于微小钙化观察。
- **Application domain:** 乳腺摄影微钙化。
- **Overlap score:** 1/4
- **Source:** https://doi.org/10.24203/ajas.v7i2.5591

## 34. Sampling from manifold-restricted distributions using tangent bundle projections

- **Title:** Sampling from manifold-restricted distributions using tangent bundle projections
- **Date:** 2018-11-13
- **Problem framing:** 从受流形约束的分布高效重要性采样。
- **Core mechanism:** 切丛投影和重加权。
- **Key insight:** 局部切空间可近似高成本流形采样。
- **Application domain:** 贝叶斯/几何采样。
- **Overlap score:** 0/4
- **Source:** http://arxiv.org/abs/1811.05494v3

## 35. Jeu de taquin, uniqueness of rectification, and ultradiscrete KP

- **Title:** Jeu de taquin, uniqueness of rectification, and ultradiscrete KP
- **Date:** 2018-03-03
- **Problem framing:** 研究杨表rectification与超离散KP。
- **Core mechanism:** 组合算法与热带可积系统。
- **Key insight:** 组合整直可转写为时间演化。
- **Application domain:** 代数组合。
- **Overlap score:** 0/4
- **Source:** http://arxiv.org/abs/1803.01208v3

## 36. SYNTHETIC BRAIN STROKE DIFFUSION-WEIGHTED MRI FOR ENHANCED STROKE LESION DETECTION

- **Title:** SYNTHETIC BRAIN STROKE DIFFUSION-WEIGHTED MRI FOR ENHANCED STROKE LESION DETECTION
- **Date:** unknown
- **Problem framing:** 用合成脑卒中DWI增强病灶检测。
- **Core mechanism:** 具体生成机制和实验摘要不可得。（摘要不可得）
- **Key insight:** 合成病灶数据可能提高检测。
- **Application domain:** 脑卒中DWI。
- **Overlap score:** 1/4
- **Source:** https://doi.org/10.26226/morressier.5f5a58d42c3338b5c13cd118

## 37. SE-Attention U-Net: A Hybrid Loss-Optimized Model for Small Breast Lesion Segmentation in Mammography

- **Title:** SE-Attention U-Net: A Hybrid Loss-Optimized Model for Small Breast Lesion Segmentation in Mammography
- **Date:** unknown
- **Problem framing:** 在CBIS-DDSM上分割小乳腺病灶。
- **Core mechanism:** SE块、注意力门和类不平衡损失的U-Net。
- **Key insight:** 显式处理小前景和不平衡可降低漏检。
- **Application domain:** 乳腺摄影病灶分割。
- **Overlap score:** 1/4
- **Source:** https://doi.org/10.21203/rs.3.rs-6800663/v1

## 38. Manifold Geometric Prior and Structural Rectification for Infrared Small Target Detection

- **Title:** Manifold Geometric Prior and Structural Rectification for Infrared Small Target Detection
- **Date:** unknown
- **Problem framing:** 在复杂背景中检测红外小目标并抑制结构假阳性。
- **Core mechanism:** LLE流形先验、残差低秩建模和ADMM分离。
- **Key insight:** 全局低秩会抹平高频背景，局部流形残差需单独吸收结构伪影。
- **Application domain:** 红外小目标检测。
- **Overlap score:** 1/4
- **Source:** https://doi.org/10.2139/ssrn.6754125
