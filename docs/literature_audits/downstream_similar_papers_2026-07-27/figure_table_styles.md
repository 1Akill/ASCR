# 相似论文正文图表与版式审计

审计对象为与 ASCR 下游任务最接近的 7 篇论文。这里把“正文”与补充材料/附录分开；表中数量仅计正文，GCDM 的附录表 4–6 另行注明。图表内容来自论文全文的图注、表题和版面，不根据摘要推测。

## 总览

| 论文 | 正文图 | 正文表 | 主要证据组织 | 版式特征 |
|---|---:|---:|---|---|
| Van Camp et al., JMI 2025 | 11 | 0 | 队列—合成流程—内部/外部验证—错误案例 | 临床论文风；大留白；多面板曲线；统一紫/橙色；95% CI 阴影 |
| Wang & Yang, Pattern Recognition 2018 | 7 | 3 | 标注与上下文—网络—训练诊断—两级 FROC—检测案例 | 传统 CAD 风；简单线图；红/绿/蓝线型兼用；图内误差条 |
| Shen et al., MedIA 2023 | 8 | 4 | 方法拆解—定性/可控性—消融—下游检测 | 两栏方法论文风；灰度图像密集网格；浅色模块图；紧凑三线表 |
| LeFusion, ICLR 2025 | 6 | 2 | 核心思想—训练/推理—控制变量—下游分割—可视化 | 宽幅流程图和大表；图像网格紧密；重点用蓝/红色标识显著变化 |
| GCDM, ACM MM 2025 | 5 | 3 | 方法—评估流程—SOTA 定量/定性—软标签—可控性 | 彩色模块示意；全宽乳腺图像网格；红色列标题、黄色箭头；粗体/下划线表格 |
| Hanaoka et al., IJCARS 2024 | 6 | 2 | 合成—损失—LOCO 训练—FROC/ROC—成功案例 | 医学工程风；简洁示意；默认办公软件配色；FROC 使用对数横轴 |
| Hou et al., IEEE TBME 2022 | 10 | 4 | 数据/模型选择—残差图—阈值案例—FROC—FP 分布 | 工程验证风；整幅乳腺网格；红/蓝轮廓；带关键工作点注释的 FROC |

## 逐篇图表清单

### 1. Van Camp et al., 2025

正文没有正式编号的主表，数据规模、训练组合和数值补充表主要放在 Supplementary Material。正文用 11 张图完成完整证据链：

1. Fig. 1：临床数据筛选及内部/外部队列流程图。
2. Fig. 2：微钙化簇与增强信号的生成、模板化和插入流程。
3. Fig. 3：未检出病灶增强值的归一化概率分布，用于解释模拟参数来源。
4. Fig. 4：预测模型训练流程和不同真实/合成训练组合。
5. Fig. 5：良恶性合成微钙化簇的案例网格，上排低能图、下排重组图。
6. Fig. 6：内部验证的 5 面板结果，包括肿块/钙化簇敏感度、总体敏感度、精确率和 AUC。
7. Fig. 7：与 Fig. 6 同构的外部验证结果。
8. Fig. 8：内部验证的集成模型结果。
9. Fig. 9：外部验证的集成模型结果。
10. Fig. 10：外部验证中单模型的真阳性、漏检和假阳性案例。
11. Fig. 11：集成模型正确与错误分类案例。

样式：队列图只用紫色圆角矩形；生成流程将真实影像、mask、直方图和箭头串成横向两行；性能图统一为 2×2 加一个下方小面板，紫/粉/橙曲线配半透明 95% CI；案例图保持灰度，不做装饰性着色。它最值得 ASCR 借鉴的是“内部结果和外部结果完全同构”，读者可以直接比较泛化变化。

### 2. Wang & Yang, 2018

正文图：

1. Fig. 1：微钙化 ROI 与逐个钙化点标注。
2. Fig. 2：局部钙化窗口和大范围背景窗口的尺度关系。
3. Fig. 3：local/global 双分支上下文 DNN 架构。
4. Fig. 4：训练误差和验证误差随迭代次数的变化。
5. Fig. 5：单个微钙化检测的 FROC，含误差条。
6. Fig. 6：微钙化簇检测的 FROC。
7. Fig. 7：两例 ROI 上不同分类器的检测位置对比，红圈为真值、蓝色加号为检出。

正文表：

1. Table 1：global subnetwork 的不同层数结构。
2. Table 2：local subnetwork 的不同层数结构。
3. Table 3：不同 local/global 结构组合的验证误差。

样式：图形很克制，网络图和窗口示意以黑白为主；FROC 是典型 MATLAB 风格，白底网格、粗曲线、线型和颜色双编码，图例置于图内。它适合作为 ASCR 的 FROC 信息架构参照，但不建议照搬过大的字体、厚重图例框和高饱和红绿配色。

### 3. Shen et al., 2023

正文图：

1. Fig. 1：真实结节 patch 及对应粗框 mask，说明任务难点。
2. Fig. 2：从正常胸片裁剪到形状生成、尺度调制、纹理合成的总框架。
3. Fig. 3：Shape Generator 结构。
4. Fig. 4：Texture Generator 结构。
5. Fig. 5：基于 hard-example mining 的合成数据增强闭环。
6. Fig. 6：4 个病例 × 输入/5 个基线/本文方法/真值的定性网格。
7. Fig. 7：形状与尺寸组合的可控性案例。
8. Fig. 8：shape mask 与 two-stage 设计的视觉消融。

正文表：

1. Table I：SOTA 合成质量比较，同时报告 full patch 与 masked region 的 MAE、PSNR、SSIM、FID。
2. Table II：shape mask 和 two-stage 的组件消融。
3. Table III：不同合成样本数量对两个检测器下游性能的影响。
4. Table IV：不同数据增强方法的下游检测 AUC 和 NODE21 Score。

样式：总框架使用浅黄底分区、虚线边框和少量红/蓝/绿；定性图则完全让灰度影像占主导，每列一个方法、每行一个固定病例。表格不使用底色，依靠分组标题、细横线和粗体最佳值组织。它最值得 ASCR 借鉴的是把“合成质量”“组件消融”“下游效用”分成三张表，而不是塞入一个超宽总表。

### 4. LeFusion, 2025

正文图：

1. Fig. 1：标准条件扩散与 lesion-focused diffusion 的概念对照。
2. Fig. 2：LeFusion 训练与推理上下两行的完整流程。
3. Fig. 3：结节纹理直方图分布及聚类，用于定义控制信号。
4. Fig. 4：DiffMask 的病灶 mask 扩散与位置/尺度控制。
5. Fig. 5：LIDC 和 Emidec 上不同方法生成结果的跨数据集网格。
6. Fig. 6：不同直方图控制条件下的生成变化及 pairwise PSNR/SSIM。

正文表：

1. Table 1：LIDC 下游结节分割，按真实/合成来源和 mask 来源分组，跨 nnU-Net、SwinUNETR 报 Dice 与 NSD。
2. Table 2：Emidec 两类心脏病灶的下游分割，分组结构与 Table 1 一致。

样式：流程图是横向细长型，训练和推理用虚线大框分隔；定性图采用“数据集分区 × 病理/正常背景 × 方法列”的高密度布局；主表很大，但通过组标题行分割实验协议。显著负变化用红色、显著正变化用蓝色、最佳结果用粗体。其优点是实验协议在表内显式出现；缺点是缩到双栏后字号和图像块偏小。

### 5. GCDM, 2025

正文图：

1. Fig. 1：mass feature extraction、gated fusion 和 mammogram synthesis 三段式框架。
2. Fig. 2：生成质量与条件一致性的定量评估流程。
3. Fig. 3：5 个乳腺病例 × Real/Mask/6 种生成方法的全宽定性网格。
4. Fig. 4：乳腺 soft mask 平滑程度的连续变化。
5. Fig. 5：无病灶、单病灶、多病灶的可控生成。

正文表：

1. Table 1：SOTA 生成质量与一致性比较，包括 FID、Mass IoU、Breast IoU、PA。
2. Table 2：Lesion Condition Branch、Radiomics Features、Gated Fusion 的逐步组件消融。
3. Table 3：hard label 与不同 soft-label 方差的比较。

附录另有 Table 4–6，分别是合成增强后的分类性能、分割工具敏感性和不同分辨率/显存比较。

样式：方法图使用低饱和蓝、绿、橙、紫模块，三段用虚线圆角框分区；定性网格用红色方法名、黄色箭头指病灶，视觉指向强；表格只用横线，最佳值粗体、次优值下划线。适合 ASCR 借鉴框架图和方法列网格，但黄色小箭头在乳腺高亮区域上对比不足，且红色列标题不利于灰度打印。

### 6. Hanaoka et al., 2024

正文图：

1. Fig. 1：3D 结节创建、Glow 正常图生成、结节嵌入与潜空间插值。
2. Fig. 2：训练阶段提出的损失函数关系。
3. Fig. 3：leave-one-case-out 微调和测试流程。
4. Fig. 4：RetinaNet、SSD、本文方法及微调版本的 FROC，横轴为对数尺度。
5. Fig. 5：对应方法的 ROC。
6. Fig. 6：两个小而淡结节的成功分割案例，上排全图、下排局部放大。

正文表：

1. Table 1：本文方法及对照方法的结果。
2. Table 2：与既往 JSRT 研究的横向比较。

样式：流程图是简洁的“示意图 + 实际影像”混排；曲线图采用蓝/橙/灰/黄色办公软件默认配色，网格较重；案例图用绿色半透明真值叠加并提供局部放大。它对 ASCR 最有价值的是 FROC 对数横轴和“全图 + ROI 放大”的案例表达；原图的刻度拥挤和默认配色不宜直接复制。

### 7. Hou et al., 2022

正文图：

1. Fig. 1：微钙化检测、模型选择和测试 FROC 的总体流程。
2. Fig. 2：不同下采样深度的 autoencoder 架构。
3. Fig. 3：由人工标注、传统算法、U-Net 到最终参考标准的 mask 演化。
4. Fig. 4：训练图像数量与验证集 AUROC/AUPRC 的关系。
5. Fig. 5：输入、重建、absolute-error residual 和 DSSIM residual 的正负案例。
6. Fig. 6：正负病例在 2.5、1、0.5 FP/image 三个阈值下的检出区域。
7. Fig. 7：不同正常训练集规模对应的测试集 FROC。
8. Fig. 8：三个工作点下每张图假阳性数的箱线图。
9. Fig. 9：训练集中混入 0/5/10 个恶性病例后的整体 FROC。
10. Fig. 10：恶性病例与良性病例的分层 FROC。

正文表：

1. Table I：训练、验证、测试集病例和图像数。
2. Table II：不同训练集规模及其验证性能。
3. Table III：autoencoder 宽度/潜空间结构比较。
4. Table IV：不同下采样结构的像素级 AUROC。

样式：案例图通常整页全宽，灰度乳腺图上用红/蓝轮廓编码预测与真值；阈值案例严格按列对应三个 FP/image 工作点。FROC 用黑/紫/橙三条粗线，并直接在曲线上标注 0.5、1、2.5 FP/image 的敏感度。它很适合 ASCR 借鉴“工作点—案例—FROC”三者一致的表达，但标题、图例和点标记偏大，现代期刊版式可进一步收敛。

## 对 ASCR 的直接映射

| ASCR 图表 | 最适合借鉴 | 建议版式 |
|---|---|---|
| Figure 1 方法框架 | GCDM Fig. 1 + Shen Fig. 2 | 三段式：全局生成、局部双先验、rectification；用 3 个低饱和主色，输入/输出影像保持灰度 |
| Figure 2 定性合成比较 | GCDM Fig. 3 + Shen Fig. 6 | 行固定为预定义代表病例，列固定为 Real/Mask/SPADE/LeFusion/GCDM/ASCR；增加统一 ROI 放大，不用主观挑例 |
| Figure 3 生成质量定量比较 | Shen Tables I–II + GCDM Table 1 | 图中只保留关键质量/保真指标；完整数值放表；full image 与 lesion/support region 分组 |
| Figure 4 外部泛化 | Van Camp Figs. 6–7 | CBIS、INbreast、VinDr 使用同构面板和相同纵轴；均值加 95% 区间；不在图中写“显著提升” |
| Figure 5 Frozen CBIS FROC | Wang Figs. 5–6 + Hou Figs. 6/9 | 色盲友好颜色加线型双编码；突出 0.25/0.5/1/2/4 FP/image；seed 95% t 区间用浅阴影；图注明确正常集和 split |
| 主结果表 | LeFusion Tables 1–2 | 把训练数据来源、评估 split、FP 标定集写成独立列或分组标题，禁止混合协议后只留一个“CPM”列 |
| 消融表 | GCDM Table 2 + Shen Table II | 组件行采用 leave-one-out；validation 与 frozen test 分开；主文只给关键消融，细项放补充材料 |

## 总体样式判断

1. 最接近 ASCR 下游证据结构的是 Van Camp，而不是 GCDM 或 LeFusion。后两者更适合借鉴方法图和定性网格。
2. 下游论文普遍不靠一张“大而全”的总表完成论证，而是把生成质量、消融、内部检测、外部验证和案例分析分开。
3. FROC 的关键不是做得花，而是让协议可读：横轴定义、正常图像集、工作点、误差区间和统计单位必须在图注中出现。
4. ASCR 当前最稳妥的视觉语言是“灰度医学影像 + 低饱和方法色 + 线型冗余编码 + 少量重点标注”。应避免红绿作为唯一编码、默认 Excel 配色、过大的图例框和缩小后不可读的密集流程图。

## 来源

- Van Camp et al.: [DOI](https://doi.org/10.1117/1.JMI.12.S2.S22006), [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12036226/)
- Wang & Yang: [DOI](https://doi.org/10.1016/j.patcog.2018.01.009), [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC6242284/)
- Shen et al.: [DOI](https://doi.org/10.1016/j.media.2022.102708), [arXiv](https://arxiv.org/abs/2207.09389)
- LeFusion: [arXiv](https://arxiv.org/abs/2403.14066)
- GCDM: [DOI](https://doi.org/10.1145/3746027.3755292), [arXiv](https://arxiv.org/abs/2507.19201)
- Hanaoka et al.: [DOI](https://doi.org/10.1007/s11548-024-03227-7), [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11442563/)
- Hou et al.: [DOI](https://doi.org/10.1109/TBME.2021.3126281), [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12364302/)
