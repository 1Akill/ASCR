# 与 ASCR 当前下游任务相似的论文及写作结构

检索日期：2026-07-27
检索范围：2018–2026 年，另保留项目中已核验的直接相关文献
目标任务：乳腺微钙化或小病灶合成增强、病灶/图块级检测、FROC/CPM、内部与外部验证

## 1. 检索说明

检索概念被拆成四组：

1. `mammography + microcalcification + synthetic data + detection`；
2. `medical lesion synthesis + diffusion + downstream detection`；
3. `mammography + lesion detection + FROC/false positives`；
4. `external validation + synthetic augmentation`。

优先使用 PubMed/Europe PMC 和 Crossref 元数据，并与项目中已下载核验的 LeFusion、GCDM 和相关文献审计去重。统一多源脚本尝试访问 OpenAlex/Crossref/Semantic Scholar/arXiv 时遭遇限流，原始错误为：`Rate limited. Waiting 3 seconds...`。后续 Crossref 批量查询返回 `HTTP 429: Too Many Requests`，因此没有把未返回的数据计入结果。

## 2. 最值得先读的论文

| 优先级 | 论文 | 与当前任务的相似点 | 最值得学习的写法 |
| --- | --- | --- | --- |
| 1 | [Impact of synthetic data on training a deep learning model for lesion detection and classification in contrast-enhanced mammography](https://doi.org/10.1117/1.JMI.12.S2.S22006) | 合成微钙化加入训练；真实内部与外部验证；同时讨论敏感度和精确率代价 | 摘要、实验设计、结果边界和 Discussion |
| 2 | [Synthetic data of simulated microcalcification clusters to train and explain deep learning detection models in contrast-enhanced mammography](https://doi.org/10.1117/12.2621195) | 微钙化模拟、合成训练数据、下游检测，任务对象最接近 | 如何从微钙化数据不足切入；如何把合成数据与检测效用连接起来 |
| 3 | [A context-sensitive deep learning approach for microcalcification detection in mammograms](https://doi.org/10.1016/j.patcog.2018.01.009) | 微钙化检测、局部病灶与周围背景、FROC 和误报控制 | 下游任务定义、FROC 结果和背景上下文的重要性 |
| 4 | [Image synthesis with disentangled attributes for chest X-ray nodule augmentation and detection](https://doi.org/10.1016/j.media.2022.102708) | 可控病灶合成、合成增强、病灶检测；方法论文结构完整 | “属性分解—模块设计—生成质量—下游检测”的方法叙事 |
| 5 | [LeFusion: Controllable Pathology Synthesis via Lesion-Focused Diffusion Models](https://arxiv.org/abs/2403.14066) | 背景保持、局部病灶扩散、合成数据下游验证 | 方法动机、模块描述、背景保持和病灶控制的论证顺序 |
| 6 | [Joint Holistic and Lesion Controllable Mammogram Synthesis via Gated Conditional Diffusion Model](https://doi.org/10.1145/3746027.3755292) | 同为乳腺影像；联合全局解剖与局部病灶控制 | 同模态 Related Work、整体框架图、生成质量与任务效用的双重评价 |
| 7 | [Anomaly Detection of Calcifications in Mammography Based on 11,000 Negative Cases](https://doi.org/10.1109/TBME.2021.3126281) | 钙化检测、正常背景建模、低阳性样本、FP/image | 大量正常病例的作用、测试队列描述、固定误报水平下的敏感度写法 |
| 8 | [Detection of pulmonary nodules in chest radiographs: novel cost function for effective network training with purely synthesized datasets](https://doi.org/10.1007/s11548-024-03227-7) | 正负配对合成、合成训练、真实数据检测、固定 FP/image | 如何利用配对图像降低误报；如何区分合成训练与真实测试 |

## 3. 全部保留结果

### 3.1 PubMed/Europe PMC：任务与评价最相关

| # | 论文 | 年份/来源 | DOI | 保留理由 |
| --- | --- | --- | --- | --- |
| P1 | Impact of synthetic data on training a deep learning model for lesion detection and classification in contrast-enhanced mammography | 2025, Journal of Medical Imaging | [10.1117/1.JMI.12.S2.S22006](https://doi.org/10.1117/1.JMI.12.S2.S22006) | 当前最相似的完整下游任务论文 |
| P2 | Image synthesis with disentangled attributes for chest X-ray nodule augmentation and detection | 2023, Medical Image Analysis | [10.1016/j.media.2022.102708](https://doi.org/10.1016/j.media.2022.102708) | 可控合成与下游检测并重 |
| P3 | A context-sensitive deep learning approach for microcalcification detection in mammograms | 2018, Pattern Recognition | [10.1016/j.patcog.2018.01.009](https://doi.org/10.1016/j.patcog.2018.01.009) | 微钙化、背景上下文、FROC |
| P4 | Anomaly Detection of Calcifications in Mammography Based on 11,000 Negative Cases | 2022, IEEE Transactions on Biomedical Engineering | [10.1109/TBME.2021.3126281](https://doi.org/10.1109/TBME.2021.3126281) | 钙化检测、低阳性、误报控制 |
| P5 | A Screening CAD Tool for the Detection of Microcalcification Clusters in Mammograms | 2019, Journal of Digital Imaging | [10.1007/s10278-019-00249-5](https://doi.org/10.1007/s10278-019-00249-5) | 三个数据集报告固定敏感度下 FP/image |
| P6 | Ultra-high resolution, multi-scale, context-aware approach for detection of small cancers on mammography | 2022, Scientific Reports | [10.1038/s41598-022-15259-7](https://doi.org/10.1038/s41598-022-15259-7) | 小病灶、分辨率、上下文、外部/多队列检测 |
| P7 | Detection of pulmonary nodules in chest radiographs: novel cost function for effective network training with purely synthesized datasets | 2024, International Journal of Computer Assisted Radiology and Surgery | [10.1007/s11548-024-03227-7](https://doi.org/10.1007/s11548-024-03227-7) | 合成正负配对训练与真实测试 |
| P8 | Bi-directional MS lesion filling and synthesis using denoising diffusion implicit model-based lesion repainting | 2025, SPIE Medical Imaging | [10.1117/12.3047407](https://doi.org/10.1117/12.3047407) | 背景保持的 DDIM lesion repainting |

### 3.2 Crossref：合成与下游任务相关

| # | 论文 | 年份/来源 | DOI | 保留理由 |
| --- | --- | --- | --- | --- |
| C1 | Synthetic data of simulated microcalcification clusters to train and explain deep learning detection models in contrast-enhanced mammography | 2022, IWBI/SPIE | [10.1117/12.2621195](https://doi.org/10.1117/12.2621195) | 直接的微钙化合成增强研究，是 P1 的前期工作 |
| C2 | High-Fidelity Image Synthesis from Pulmonary Nodule Lesion Maps using Semantic Diffusion Model | 2023, Journal of Electrical Electronics Engineering | [10.33140/JEEE.02.04.12](https://doi.org/10.33140/JEEE.02.04.12) | 同时报告 FID、检测准确率和定位 AP50 |
| C3 | Joint Holistic and Lesion Controllable Mammogram Synthesis via Gated Conditional Diffusion Model | 2025, ACM Multimedia | [10.1145/3746027.3755292](https://doi.org/10.1145/3746027.3755292) | 同模态、全局与局部可控扩散生成 |
| C4 | LeFusion: Controllable Pathology Synthesis via Lesion-Focused Diffusion Models | 2025, ICLR | [arXiv:2403.14066](https://arxiv.org/abs/2403.14066) | 医学病灶背景保持扩散的主要近邻 |
| C5 | Contrastive-inspired feature optimization in generative diffusion augmented learning for lesion detection in digital breast tomosynthesis | 2026, SPIE Medical Imaging | [10.1117/12.3087703](https://doi.org/10.1117/12.3087703) | 最新的乳腺断层合成增强与检测工作；需取得全文后再评价证据质量 |

## 4. 别人的论文如何组织论证

### 4.1 最接近你的任务：Van Camp et al., 2025

这篇论文的摘要采用严格的 `Purpose—Approach—Results—Conclusions`：

1. **Purpose**：先指出模型对增强肿块的检测优于非增强微钙化簇，再提出“合成微钙化是否能改善训练”的单一问题。
2. **Approach**：交代合成对象、患者数量、真实与合成数据混合比例、检测模型以及内部和外部真实数据集。
3. **Results**：同时写收益和代价。合成数据提高恶性病灶敏感度，但降低 precision；性能在 sensitivity 0.80 左右出现平台；集成模型反而变差。
4. **Conclusions**：没有写“合成数据显著提升一切”，而是把结论限定为数据分布和模型设置合适时有效，并强调最适合补充真实数据。

对 ASCR 最有价值的不是其具体生成算法，而是这种结果纪律。你的摘要也应采用同样顺序：微钙化数据困难 → ASCR → 冻结 CBIS 主要提升 → Holm 后未确认全部基线优势 → 外部敏感度/误报边界。

### 4.2 方法型写法：Shen et al., LeFusion 与 GCDM

这三篇论文采用相近的算法论文结构：

`现有方法缺少某种控制 → 将困难拆成若干属性或模块 → 对每个模块给出机制 → 分别评价图像质量、可控性和下游效用 → 用消融连接模块与结果`。

- Shen et al. 把结节拆成 shape、size 和 texture，再按相同顺序介绍三个模块和实验。
- LeFusion 先论证“无需重新生成健康背景”，再介绍病灶聚焦扩散、直方图控制、多通道分解和掩膜扩散。
- GCDM 先写全局乳腺合成，再写局部病灶控制分支，实验对应全局解剖、病灶位置和下游效用。

ASCR 可以借用这种结构，但必须把当前消融边界写清楚：Global/Local 双先验、整体 rectification 和 step size 已有证据；五个约束项尚不能逐项声称必要。

### 4.3 FROC 检测型写法：Wang、Hou、Karale 与 Rangarajan

这些论文通常先把误报写成检测任务的核心矛盾，再报告一个或多个具有临床含义的固定工作点：

- Wang et al. 直接以“局部正常纹理造成假阳性”开篇，并在 292 张乳腺图上同时评价单个微钙化和微钙化簇的 FROC。
- Hou et al. 强调正例稀缺，使用 11,000 个阴性病例学习正常乳腺背景，最终报告 75% sensitivity at 2.5 FP/image。
- Karale et al. 在三个数据集上报告达到 100% sensitivity 时的 FP/image，突出跨数据集误报差异。
- Rangarajan et al. 把高分辨率、多尺度和上下文分别作为可检验因素，并报告小病灶队列在 0.3 FP/image 处的敏感度变化。

你的 Results 应模仿这种“先定义工作点，再给敏感度”的写法，同时始终使用 `FP/256×256 evaluation patch`，避免与完整乳腺图的 FP/image 混淆。

### 4.4 合成训练—真实测试写法：Hanaoka et al., 2024

Hanaoka 等利用人工病灶生成正负配对，只用合成数据训练，再在真实胸片上评价。其写作重点不是证明合成图“看起来真实”，而是解释为什么配对信息能进入损失函数、怎样减少假阳性，以及真实测试是否支持该机制。该论文很适合参考你对 66 个 locked pairs 的方法描述，也提醒你：锁定配对本身是公平比较设计，不等于样本量充分。

## 5. 推荐阅读顺序

1. **Van Camp et al., 2025**：先看完整任务论文如何写摘要、实验和限制。
2. **Wang & Yang, 2018**：看微钙化 FROC 和局部背景误报问题如何表述。
3. **Shen et al., 2023**：看“可控合成 + 下游检测”的方法论文骨架。
4. **LeFusion, 2025**：看背景保持型病灶扩散方法如何写动机和模块。
5. **GCDM, 2025**：看同模态乳腺可控扩散如何组织图表和 Related Work。
6. **Hanaoka et al., 2024**：看配对合成训练与真实检测评价。
7. **Hou et al., 2022**：看大量正常图像、误报和固定工作点的报告方式。

## 6. 对 ASCR 稿件的直接写作建议

### 标题

优先使用“方法 + 合成对象 + 下游任务”的信息型标题，例如：

> Dual-scale diffusion trajectory rectification for mammographic microcalcification synthesis and lesion-level detection augmentation

避免在标题中写 `superior`、`significant improvement` 或 `generalizable`，因为当前多重比较和外部结果不支持这些词。

### 摘要

建议采用 Van Camp 的四步结构：

1. 微钙化稀疏且阳性数据有限；
2. ASCR 如何分离全局解剖与局部病灶先验；
3. 冻结 CBIS 相对 Real-only 的主要结果；
4. 生成基线 Holm 校正和外部误报限制。

### 引言

推荐四段：

1. 微钙化检测为什么需要局部高频与背景上下文；
2. 传统插入和单模型生成为什么难以同时保持二者；
3. 现有 RePaint、LeFusion、GCDM 和双流形校正解决了什么、仍缺什么；
4. 本文提出 ASCR，并给出内部主终点、机制消融和外部边界。

### Results

建议顺序：

1. 66 个 locked pairs 证明比较输入一致；
2. validation 消融证明完整 rectification 的整体作用；
3. frozen CBIS 的 ASCR vs Real-only 是主要确认性结果；
4. 统一协议后再写 SPADE、LeFusion、GCDM 直接比较；
5. INbreast 与 VinDr 分开写，并同时报告 CPM 与实际正常误报；
6. 最后写生成分布指标与下游效用不一致。

### Discussion

最值得模仿 Van Camp 2025：主动报告性能平台、precision/FP 代价和失败的集成结果。你的对应内容是：Holm 后比较未确认、LeFusion/GCDM 协议暂不一致、INbreast 仅数值改善、VinDr 误报升高、组件级消融尚缺。

## 7. 最关键的判断

当前稿件不应该完全模仿纯生成论文。更合适的定位是：

> **以医学病灶合成为方法主体、以锁定的 lesion-level FROC 为主要证据、以外部误报和协议审计为结论边界的算法验证论文。**

写作风格建议以 Van Camp 2025 的临床任务纪律为主，以 Shen 2023、LeFusion 和 GCDM 的方法组织为辅，再用 Wang 2018 和 Hou 2022 的 FROC 报告方式写结果。
