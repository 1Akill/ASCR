# DMGR 全部实验与指标总账

更新时间：2026-07-16

## 1. 统计口径

- 正式实验以 `experiments/registry.csv` 为唯一有效性入口。
- 当前登记实验共 27 项：`canonical` 6 项、`supporting` 6 项、`exploratory` 3 项、`negative` 9 项、`invalid` 3 项。
- `canonical` 可作为论文核心结果；`supporting` 只能作为辅助证据；`exploratory` 尚未完成正式确认；`negative` 是有效的失败实验；`invalid` 不得作为论文性能证据。
- 本文同时收录 `EXPERIMENT_LOG.md` 中未登记的生成分支和早期下游诊断。它们只用于解释技术演进，不改变注册表结论。
- 除特别注明外，patch 级 CPM 是 0.25、0.5、1、2、4 FP/256×256 评估块五个工作点敏感度的平均值。它不是整张乳腺摄影图的 FP/image。
- `mean ± SD` 通常表示五个训练 seed 的均值和标准差；患者 bootstrap 表示给定固定 checkpoint 后的患者抽样不确定性，两者不能互相替代。

## 2. 当前全部指标字典

### 2.1 下游检测与分类

| 指标 | 含义 | 方向或使用方式 |
| --- | --- | --- |
| Sensitivity@0.25/0.5/1/2/4 FP | 各锁定误报工作点的病灶敏感度 | 越高越好 |
| CPM | 五个 FROC 敏感度的平均值 | 当前 patch 检测主指标，越高越好 |
| Decision threshold | 达到指定验证 FP 工作点的分数阈值 | 必须锁定后转移到测试集 |
| Realized FP/patch | 测试集实际每个 256×256 评估块误报数 | 越低越好；不可称为整图 FP |
| FP/full mammogram | 每张完整乳腺摄影图误报数 | 临床解释使用的单位 |
| Image FP rate / any-positive rate | 至少产生一个误报的正常图像比例 | 越低越好 |
| Non-lesion FP | 阳性图像中病灶区域外的误报 | 越低越好 |
| Lesion hit/detection rate | 至少命中病灶的比例 | 越高越好 |
| Patient detection rate | 患者级至少检出一个病灶的比例 | 越高越好 |
| AUROC | patch 分类排序性能 | 历史诊断指标，越高越好 |
| AP | 阳性稀疏条件下的 precision–recall 面积 | 历史诊断指标，越高越好 |
| Recall@0.5 | 固定 0.5 阈值的阳性召回 | 历史诊断指标 |
| Normal FP@0.5 | 固定 0.5 阈值的正常 patch 阳性率 | 越低越好 |
| Balanced accuracy@0.5 | 正负类准确率的平衡平均 | 越高越好 |

### 2.2 生成分布、质量和隐私风险

| 指标 | 含义 | 方向或使用方式 |
| --- | --- | --- |
| FRDv1 | 医学表征空间中真实与生成病灶总体分布距离 | 当前生成质量主距离，越低越好 |
| CleanFID | Inception 表征分布距离 | 仅作与既有论文兼容的描述性指标 |
| CDF L1 | 灰度累积分布差异 | 越低越好 |
| Spectrum MAE | 径向 log-power 频谱差异 | 越低越好 |
| High-frequency z | 高频比例相对真实集的稳健标准化偏移 | 绝对值越接近 0 越好 |
| Laplacian z | 锐度/高频边缘相对真实集的稳健偏移 | 绝对值越接近 0 越好 |
| Periodic artifacts | 周期伪影样本数 | 目标为 0 |
| Repetition | 生成池内部近重复样本数 | 目标为 0 |
| Memorization | 疑似贴近训练样本的近邻数 | 目标为 0 |
| NN minimum distance | 生成样本到训练集的最近距离 | 与固定阈值一起解释 |
| Rejection count/rate/yield | 候选池拒绝数、比例与最终可用产量 | 描述采样效率和筛选代价 |

### 2.3 解剖保持、病灶真实性和区域控制

| 维度 | 当前指标 | 方向 |
| --- | --- | --- |
| 解剖保持 | support-background MAE、edge MAE | 越低越好 |
| 解剖保持 | masked SSIM | 越高越好 |
| 病灶形态 | component count、total area、area p95 ratio、compactness、cluster span | 与真实分布匹配，而非单调优化 |
| 病灶对比/纹理 | peak contrast、mean contrast、high-pass mean/p95 | 与真实分布匹配 |
| 形态风险 | large blob、low circularity、low edge、border touching | 通常越低越好，但须参照真实集 |
| 区域外保真 | outside-mask mean/max absolute error | 越低越好 |
| 区域外保真 | outside-support mean/max absolute error | 理想值严格为 0 |
| 位置控制 | lesion IoU | 越高越好 |
| 位置控制 | component-level recall | 越高越好 |
| 位置控制 | mask spill ratio | 越低越好 |

### 2.4 机制、选择与统计指标

| 指标 | 用途 |
| --- | --- |
| Pair margin A、paired cosine similarity | Paired-ASCR 配对特征机制诊断 |
| Lesion influence、normal-tail influence | 候选样本对病灶收益和正常尾部风险的估计 |
| Pareto-safe count/rate | 同时满足病灶收益与误报约束的候选数 |
| Jaccard overlap | 不同选择器/折之间的入选一致性 |
| Spearman correlation | 影响估计与短重训真值的排序一致性 |
| Fold sign stability | 影响方向在训练折之间是否稳定 |
| Parameter displacement | 候选短干预造成的参数移动量 |
| Paired Δ、95% CI、two-sided p、wins | 五 seed 配对比较 |
| Patient bootstrap 95% CI、P(Δ>0) | 固定 checkpoint 下的患者抽样不确定性 |
| 非劣界值 | 判断新方法是否至少不显著劣于基线 |

## 3. 核心检测结果

### 3.1 Small CNN：旧主协议 CBIS validation 与 INbreast

| 方法 | CBIS CPM | INbreast CPM | INbreast FP/评估块 |
| --- | ---: | ---: | ---: |
| Original ASCR | **0.6297 ± 0.0175** | 0.6534 ± 0.0801 | 5.1761 ± 0.6957 |
| Real-only | 0.5672 ± 0.0298 | **0.6558 ± 0.0895** | 4.3480 ± 1.2357 |
| Real-only oversampled | 0.5932 ± 0.0075 | 0.6420 ± 0.0913 | 4.6198 ± 1.1021 |
| Simple Insert | 0.5850 ± 0.0434 | 0.6413 ± 0.1046 | 4.8289 ± 1.2662 |
| Copy-Paste v2 | 0.5840 ± 0.0304 | 0.6295 ± 0.0639 | 4.7674 ± 0.9756 |
| Poisson | 0.5849 ± 0.0224 | 0.6191 ± 0.0337 | 4.3118 ± 0.4330 |
| SPADE | 0.6044 ± 0.0147 | 0.5852 ± 0.0484 | **3.9278 ± 0.4875** |
| Mask-conditioned DDPM | 0.5838 ± 0.0240 | 0.6056 ± 0.0828 | 4.5485 ± 0.9991 |

解释：旧版 ASCR 的主要优势在 CBIS patch-level CPM；INbreast CPM 与 Real-only 接近，但外部 FP/块更高。不能据此声称 ASCR 在外部数据上显著领先。

### 3.2 锁定 CBIS frozen test

| 方法 | Frozen CBIS CPM |
| --- | ---: |
| **Repaired ASCR, step=0.20** | **0.6243 ± 0.0154** |
| Original ASCR, step=0.40 | 0.6061 ± 0.0159 |
| SPADE | 0.5773 ± 0.0159 |
| Real-only oversampled | 0.5633 ± 0.0102 |
| Poisson | 0.5567 ± 0.0266 |
| Simple Insert | 0.5562 ± 0.0514 |
| Copy-Paste v2 | 0.5539 ± 0.0328 |
| Mask-conditioned DDPM | 0.5482 ± 0.0360 |
| Real-only | 0.5362 ± 0.0332 |

| Repaired ASCR 对比 | ΔCPM | Seed 95% CI | 胜场 | p 值 | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| vs Real-only | +0.0881 | [+0.0633,+0.1128] | 5/5 | 0.0006 | confirmed |
| vs Original ASCR | +0.0182 | [+0.0015,+0.0348] | 5/5 | 0.0389 | confirmed |
| vs No-gradient | +0.0156 | [−0.0059,+0.0371] | 4/5 | 0.1141 | directional only |

原 ASCR 相对 Real-only 的冻结差值为 +0.0699，5/5 seed 获胜，`p=0.0065`。

### 3.3 修复版干净机制消融：锁定 CBIS validation-only

| 方法 | Global prior | Local prior | 联合轨迹 | Gradient rectification | CPM |
| --- | :---: | :---: | :---: | :---: | ---: |
| Single Local RePaint | — | ✓ | — | — | 0.6223 ± 0.0170 |
| Local post-hoc | — | ✓ | — | — | 0.6351 ± 0.0201 |
| Global+Local, no gradient | ✓ | ✓ | ✓ | — | 0.6320 ± 0.0132 |
| Original ASCR, step=0.40 | ✓ | ✓ | ✓ | ✓ | 0.6297 ± 0.0175 |
| **Repaired ASCR, step=0.20** | ✓ | ✓ | ✓ | ✓ | **0.6519 ± 0.0151** |

| Repaired ASCR 对比 | ΔCPM | 95% CI | 胜场 | p 值 |
| --- | ---: | ---: | ---: | ---: |
| vs Single Local RePaint | +0.0296 | [+0.0028,+0.0564] | 4/5 | 0.0375 |
| vs Local post-hoc | +0.0169 | [−0.0046,+0.0383] | 4/5 | 0.0942 |
| vs No-gradient | +0.0200 | [+0.0017,+0.0383] | 5/5 | 0.0388 |
| vs Original ASCR | +0.0222 | [+0.0075,+0.0369] | 5/5 | 0.0136 |

### 3.4 锁定 INbreast 外部评估

| 方法 | CPM | 五工作点平均 FP/评估块 | CBIS target=4 阈值下 FP/评估块 |
| --- | ---: | ---: | ---: |
| Repaired ASCR | **0.6876 ± 0.0543** | 5.9724 ± 0.5763 | 9.0144 ± 1.4247 |
| Original ASCR | 0.6534 ± 0.0801 | 5.1761 ± 0.6957 | 7.9361 ± 1.2809 |
| No-gradient | 0.6465 ± 0.0699 | 5.1324 ± 0.4799 | 7.7093 ± 0.9753 |
| Real-only | 0.6558 ± 0.0895 | **4.3480 ± 1.2357** | **7.2804 ± 1.7329** |

所有 CPM 差值均未达到统计确认。Repaired ASCR 相对 no-gradient 的平均 FP/块增加 +0.8400，95% CI `[+0.0444,+1.6356]`，5/5 seed，`p=0.0428`。因此外部结果是敏感度–误报权衡，不是无代价增益。

### 3.5 固定阈值误报

| 协议 | Sensitivity | Normal FP/评估块 | 单位 |
| --- | ---: | ---: | --- |
| Original ASCR 验证阈值转移至 frozen CBIS | 0.6485 | 0.9646 | 256×256 评估块 |

## 4. 生成质量、三轴性质与位置控制

### 4.1 FRD、FID 与病灶位置

每组使用 66 个锁定配对样本。FRD 是当前主分布距离；CleanFID 在小样本下出现协方差奇异，只能描述性报告。

| 方法 | FRDv1 ↓ | CleanFID ↓ | Lesion IoU ↑ | Component recall ↑ | Mask spill ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single Local RePaint | **5.3008** | **66.75** | 0.3058 | 0.8409 | 0.4228 |
| Local post-hoc | 5.3448 | 67.32 | 0.7058 | 0.9003 | 0.1459 |
| Original ASCR | 5.3997 | 70.95 | 0.8005 | **0.9444** | 0.0356 |
| No-gradient | 5.4194 | 74.04 | **0.8142** | 0.9293 | **0.0064** |
| Repaired ASCR | 5.4321 | 78.82 | 0.6358 | 0.8977 | 0.0110 |

修复版在下游 CPM 上最好，但没有在 FRD、FID、IoU 或 component recall 上领先。当前证据支持“检测效用提高”，不支持“总体病灶分布最真实”。

### 4.2 解剖、纹理与区域外保真

| 方法 | 背景 MAE ↓ | 边缘 MAE ↓ | Masked SSIM ↑ | 亮点数量 | 总面积 | 峰值对比度 | 高频 p95 相对真实偏移 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single Local RePaint | 0.01914 | 0.05296 | 0.6842 | 1.303 | 5.970 | 0.1651 | +12.94 SD |
| Local post-hoc | **0.00973** | **0.03404** | **0.8476** | 1.242 | 7.515 | 0.1647 | +11.69 SD |
| No-gradient | 0.01456 | 0.04201 | 0.8202 | 1.424 | 6.197 | 0.1305 | +10.01 SD |
| Repaired ASCR | 0.01407 | 0.03844 | 0.8287 | 1.318 | 4.455 | 0.1113 | **+8.95 SD** |

- 所有组 support 外 mean/max absolute error 均严格为 0。
- Repaired ASCR 的 mask 外 MAE 为 `9.18×10⁻⁵`，mask 外最大绝对误差为 `0.0557`。
- 修复版相对 no-gradient 改善背景 MAE、边缘 MAE、SSIM 和高频偏移，但生成病灶仍明显偏离真实分布。
- Global-only RePaint 的亮点数量仅 `0.045`、总面积仅 `0.061 pixel`，不能充当合成阳性训练组，只保留为生成侧负对照。

### 4.3 冻结 CBIS 患者级 bootstrap

151 名患者，10,000 次整患者有放回重采样。

| 对比 | ΔCPM | 患者 bootstrap 95% CI | P(Δ>0) |
| --- | ---: | ---: | ---: |
| Repaired − Real-only | +0.0881 | [+0.0712,+0.1055] | 1.000 |
| Repaired − Original ASCR | +0.0182 | [+0.0112,+0.0247] | 1.000 |
| Repaired − No-gradient | +0.0156 | [+0.0101,+0.0210] | 1.000 |

这些区间条件于五个固定 checkpoint，不包含重新训练造成的 seed 方差。因此 Repaired vs No-gradient 的患者 CI 虽不跨零，仍不能覆盖 seed 配对检验 `p=0.1141` 的不确定性。

## 5. 其他正式登记实验结果

### 5.1 Paired-ASCR

| 阶段 | Paired-ASCR | 对照 | ΔCPM / 其他结果 | 结论 |
| --- | ---: | ---: | --- | --- |
| Center validation | 0.6733 | ASCR 0.6297 | +0.0435，CI `[+0.0190,+0.0681]` | 探索性正面 |
| Lambda-zero control | 0.6659 | ASCR 0.6297 | +0.0362 | 配对损失并非唯一来源 |
| Locked grid selection | 0.6485 | ASCR 0.6297 | 选中 ε=2/255、δ=0.10、λ=0.50；fixed FP=0.9212，sensitivity=0.6616 | 只完成 validation 选择 |
| Frozen CBIS | 0.6014 | ASCR 0.6061 | −0.0048，CI `[−0.0551,+0.0455]`，p=0.8047 | 非劣失败 |
| Frozen 0.25 FP 点 | — | ASCR | +0.0442，p=0.000323 | 仅探索性局部工作点 |
| INbreast | 0.7943 | ASCR 0.6534 | +0.1409，CI `[+0.0067,+0.2751]` | CPM 提高但 FP 上升 |
| INbreast target=4 FP | 10.7773 | ASCR 7.9361 | +2.8412，p=0.0443 | 显著增加外部误报 |
| BN-locked mechanism | paired−lambda0 −0.0046 | — | CI `[−0.0211,+0.0119]`；fixed FP 2.1815 vs 1.0 | 配对机制门控停止 |

Paired-ASCR 尚不能替代主线 Repaired ASCR。其 frozen CBIS 失败，INbreast 的高 CPM 同时伴随显著 FP 代价。

### 5.2 Hard-negative 系列

| 实验 | 主要结果 | 结论 |
| --- | --- | --- |
| Fixed multicrop | INbreast ΔCPM −0.1982；CBIS +0.0909 | 域内增益以外部崩塌为代价 |
| Full hard-negative replacement | INbreast −0.0568；CBIS +0.1078 | 失败 |
| hard25 | INbreast −0.0424；CBIS +0.0339 | 无稳定收益 |
| hard50 | INbreast +0.0225，SD 0.1415，仅 2/5 seed 获胜 | 高方差，不成立 |
| 19 个 AI artifact negatives 直接追加 | 0.5745 vs ASCR 0.6061；Δ−0.0317，CI `[−0.0662,+0.0029]` | 非劣失败且采样轨迹被改变 |
| 每 batch 1 个 AI HN | 0.5741 vs hard0 0.5790；Δ−0.0049，p=0.7773 | 整体无提升；低 FP 区仅探索性 |

### 5.3 候选选择与表示影响诊断

| 实验 | 指标结果 | 状态 |
| --- | --- | --- |
| Counterfactual response filter | ASCR 0.5795±0.0188；selected 0.5840±0.0306；random 0.5693±0.0074 | 小幅且不稳定，exploratory |
| Counterfactual ring filter | ring-selected 0.5550±0.0405，低于 ASCR 0.5795 | negative |
| NTIS classifier-gradient | 66/66 lesion influence 为正；66/66 normal-tail influence 为负；Pareto-safe 0/66；相关 −0.8999 | 结构性失效，invalid |
| Representation sign recovery | 真正 Pareto-safe 3/12；5-step lesion Spearman +0.4930、tail +0.2552；TracIn lesion +0.6294、tail +0.2902 | tail 排序弱且跨 fold 反号，negative |

### 5.4 Full-mammogram 边界评估

| 数据集 | ASCR CPM | Real-only CPM | SPADE CPM | ASCR−Real Δ、95% CI、p |
| --- | ---: | ---: | ---: | --- |
| Frozen CBIS | 0.0193±0.0036 | 0.0177±0.0011 | 0.0163±0.0037 | +0.0016；`[−0.0038,+0.0069]`；p=0.4542 |
| INbreast | 0.0098±0.0031 | 0.0065±0.0019 | 0.0026±0.0012 | +0.0033；`[−0.0009,+0.0076]`；p=0.0949 |

ASCR 五点全图敏感度：

- CBIS：0.0037、0.0086、0.0123、0.0252、0.0466。
- INbreast：0、0、0.0039、0.0127、0.0324。

现有模型是 patch-trained classifier，不能声称已建立临床可用的整图检测性能。

### 5.5 跨骨干结果

CBIS validation CPM：

| Backbone | Real-only | Simple Insert | ASCR |
| --- | ---: | ---: | ---: |
| ResNet18 | 0.7694 | 0.7664 | 0.6947 |
| DenseNet121 | 0.7316 | 0.7690 | 0.7081 |
| EfficientNet-B0 | 0.6761 | 0.6590 | **0.6978** |
| ConvNeXt-Tiny | 0.5749 | 0.5797 | **0.5833** |

INbreast CPM：

| Backbone | Real-only | Simple Insert | ASCR |
| --- | ---: | ---: | ---: |
| ResNet18 | 0.9839 | **0.9899** | 0.9656 |
| DenseNet121 | **0.9718** | 0.9470 | 0.9501 |
| EfficientNet-B0 | 0.9273 | **0.9789** | 0.9698 |
| ConvNeXt-Tiny | 0.5569 | **0.5685** | 0.5668 |

ASCR 优势不是 detector-independent；多个大骨干的外部结果还存在高 FP/块和近饱和问题。

### 5.6 随机源不稳定性

- 最大 ASCR 外部 CPM 范围来自 negative-crop 随机源：`0.3613`。
- 最大外部 FP/块范围也来自 negative-crop：`3.4701`。
- 该实验是单因素分析，不含随机源交互，也未量化 generator-seed 方差。

## 6. 早期生成分支与下游诊断

本节结果来自实验日志，未作为独立 experiment_id 登记，不能替代正式 FROC 结果。

### 6.1 冻结生成分支

| Branch / protocol | CDF L1 | Spectrum MAE | HF z | Laplacian z | Periodic | Repetition | Memorization | NN min | Components/image | Border touching |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global final | 9.014 | 0.383 | −0.029 | −0.044 | 0 | 0 | 0 | 0.000276 | NA | NA |
| Local direct | 7.848 | 0.839 | 0.060 | 1.805 | 0 | 5 | 19 | 0.000107 | 3.602 | 144 |
| Local + NN rejection | 7.892 | 0.851 | 0.075 | 1.927 | 0 | 0 | 0 | 0.000296 | 3.543 | 142 |
| Local + NN + morphology rejection | 8.877 | 0.843 | 0.042 | 1.851 | 0 | 0 | 0 | 0.000296 | 2.293 | 73 |

Global 50k + DDPM1000 曾在另一组 n=256 评估中取得 CDF L1 `5.425`、Spectrum MAE `0.402`、Laplacian z `−0.034`、HF z `0.015`、memorization `0`。数值来自不同输出协议，不应与最终 candidate-rejection 表直接做排名。

DDIM100 在 Local-96 上的 CDF L1/Spectrum MAE/Laplacian shift/HF shift 为 `22.58/6.098/768.7/120.9`；DDPM1000 为 `12.88/1.471/2.811/0.574`。因此正式采样固定为 DDPM1000。

### 6.2 早期 patch classification，三 seed

| 方法 | AUROC | AP | Recall@0.5 | Normal FP@0.5 | Balanced accuracy@0.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real-only | 0.9869±0.0024 | 0.8001±0.0243 | 0.9623±0.0189 | 0.0329±0.0086 | 0.9647±0.0052 |
| Copy-paste | 0.9863±0.0020 | 0.7875±0.0267 | 0.9748±0.0357 | 0.0329±0.0056 | 0.9710±0.0161 |
| Simple insert | 0.9875±0.0013 | 0.8057±0.0126 | 0.9623±0.0189 | **0.0265±0.0041** | 0.9679±0.0074 |
| Rectification v1 | 0.9874±0.0009 | 0.8039±0.0123 | **0.9780±0.0054** | 0.0289±0.0035 | **0.9745±0.0014** |

### 6.3 早期 weak detection，三 seed

| 方法 | Normal FP/image | Image FP rate | Lesion hit rate | Non-lesion FP/image |
| --- | ---: | ---: | ---: | ---: |
| Real-only | 1.3364±0.4790 | 0.2718±0.0600 | 0.8945±0.0488 | 0.2422±0.1040 |
| Copy-paste | 1.4345±0.4139 | 0.3085±0.0574 | 0.9401±0.0148 | 0.3490±0.1411 |
| Simple insert | **1.1966±0.2399** | **0.2681±0.0277** | **0.9414±0.0135** | **0.2227±0.0413** |
| Rectification v1 | 1.2433±0.1297 | 0.2789±0.0190 | 0.9388±0.0113 | 0.2578±0.0179 |

## 7. 27 个登记实验逐项总表

| # | Experiment ID | 状态 | Seeds | 主指标/关键结果 | 论文使用边界 |
| ---: | --- | --- | ---: | --- | --- |
| 1 | `augmentation_baselines_v1` | canonical | 5 | 八方法 Small CNN CPM；ASCR CBIS 0.6297，INbreast 0.6534 | 核心旧主协议；必须报告较高外部 FP |
| 2 | `copy_paste_v2` | canonical | 5 | ASCR 高于修正 Copy-Paste v2 的 CBIS CPM | 外部优势不显著 |
| 3 | `spade_v1` | canonical | 5 | ASCR 在两队列 CPM 均高于 SPADE | SPADE 外部 FP 更低 |
| 4 | `ddpm_inpainting_v1` | canonical | 5 | ASCR CBIS CPM 高于 mask-conditioned DDPM | 小型受控 DDPM，不是 foundation diffusion |
| 5 | `ascr_rectification_repaired_v1` | canonical | 5 | validation 0.6519；frozen 0.6243；修复原 step=0.40 倒退 | frozen 对 no-gradient 未确认 |
| 6 | `backbone_comparison_v1` | supporting | 5 | 4 个骨干的 CBIS/INbreast CPM | 证明 ASCR 优势非骨干独立 |
| 7 | `seed_instability_v1` | supporting | 9 | negative-crop 导致 CPM range 0.3613、FP range 3.4701 | 单因素，不含交互与 generator seed |
| 8 | `counterfactual_response_filter` | exploratory | 3 | selected 0.5840 vs ASCR 0.5795 | 小幅不稳定；背景项退化为零 |
| 9 | `counterfactual_ring_filter` | negative | 3 | 0.5550 vs ASCR 0.5795 | 32-pixel 打分与下游 patch 不同 |
| 10 | `fixed_multicrop_hard_negative` | negative | 5 | CBIS 提高、INbreast −0.1982 | CBIS-specific hard negatives 伤害外部域 |
| 11 | `mixed_hard_negative_ratio` | negative | 5 | hard25/hard50 无稳定外部收益 | sampler 与早期协议不同 |
| 12 | `gray_positive_strong_v1` | invalid | 5 | 类别依赖增强形成 shortcut | 高外部 CPM 不得作为有效结果 |
| 13 | `copy_paste_v1` | invalid | 5 | 与 Simple Insert 图像重复 | 已由 v2 替代 |
| 14 | `cbis_frozen_test_v1` | canonical | 5 | ASCR 0.6061 vs Real-only 0.5362；Δ+0.0699；p=0.0065 | CBIS patch-level frozen test |
| 15 | `cbis_fixed_ascr_threshold_v1` | supporting | 5 | sensitivity 0.6485；FP/patch 0.9646 | 单位不是整张乳腺图 |
| 16 | `ascr_ai_artifact_hn_v1` | negative | 5 | 0.5745 vs 0.6061；非劣失败 | 追加样本改变 sampler 轨迹，非干净因果对照 |
| 17 | `ascr_ai_artifact_hn_lowratio_v1` | negative | 5 | 0.5741 vs 0.5790；p=0.7773 | 低 FP 局部改善仅探索性 |
| 18 | `paired_ascr_v1_center` | exploratory | 5 | 0.6733 vs 0.6297；Δ+0.0435 | validation-only，FP 增加 |
| 19 | `paired_ascr_v1_grid_selection` | exploratory | 5 | 选中 ε=2/255、δ=.10、λ=.50；CPM 0.6485 | 选择结果不是 frozen 证据 |
| 20 | `paired_ascr_v1_frozen_test` | negative | 5 | 0.6014 vs 0.6061；非劣失败 | 0.25 FP 点增益仅探索性 |
| 21 | `paired_ascr_v1_inbreast` | supporting | 5 | 0.7943 vs 0.6534；Δ+0.1409 | target=4 FP 显著增加 |
| 22 | `paired_ascr_bnlocked_v2` | negative | 5 | paired−lambda0 −0.0046；fixed FP 2.1815 | 配对损失独立贡献不成立 |
| 23 | `ntis_v1_classifier_gradient` | invalid | 5 folds | Pareto-safe 0/66 | 结构性符号冲突；未训练下游模型 |
| 24 | `representation_sign_recovery_v1` | negative | 2 folds | Pareto-safe 3/12；tail Spearman 弱且反号 | 仅短重训诊断，无下游比较 |
| 25 | `full_mammogram_evaluation_v1` | negative | 5 | CBIS 0.0193；INbreast 0.0098；均未确认 | 禁止扩展成临床整图优势 |
| 26 | `ascr_rectification_repaired_v1_inbreast` | supporting | 5 | repaired 0.6876；四组 CPM 差均未确认 | 相对 no-gradient FP/块显著增加 |
| 27 | `ascr_final_metrics_v1` | supporting | 5 | FRD、FID、IoU、recall、spill、患者 bootstrap | repaired 不领先分布/位置；bootstrap 条件于 checkpoint |

## 8. 当前可以和不可以写入论文的结论

### 可以作为核心主张

1. Original ASCR 在锁定 frozen CBIS patch 评估中显著优于 Real-only。
2. 将 normalized rectification step 从 0.40 降到 0.20 修复了 validation 机制消融倒退。
3. Repaired ASCR 在 frozen CBIS 上显著优于 Original ASCR。
4. 锁定 validation 消融支持双先验联合轨迹相对单 Local RePaint，以及修复版 gradient rectification 相对 no-gradient 的独立贡献。
5. 所有机制组 support 外误差严格为 0。

### 只能作为辅助或方向性结论

1. Repaired ASCR 在 frozen CBIS 上相对 no-gradient 为正，但 seed 级 CI 跨零。
2. Repaired ASCR 在 INbreast 上 CPM 均值最高，但差值未确认且 FP/块增加。
3. Repaired ASCR 相对 Local post-hoc 的 validation 增益未达到统计确认。
4. Paired-ASCR 的 INbreast CPM 提升伴随显著 FP 增加，不能覆盖 frozen CBIS 失败。

### 当前证据明确不支持

1. ASCR 在所有 detector backbone 上一致领先。
2. ASCR 已建立完整乳腺摄影图上的临床可用检测性能。
3. Repaired ASCR 具有最佳 FRD、FID、lesion IoU 或 component recall。
4. 生成病灶已完全匹配真实病灶纹理分布。
5. Hard-negative、NTIS、TSUS/representation recovery 或 Paired-ASCR 已成为可替换主线的新方法。

## 9. 主要证据文件

- 注册表：`/root/code/DMGR/experiments/registry.csv`
- 完整历史：`/root/code/docs/experiments/EXPERIMENT_LOG.md`
- 修复版正式消融：`/root/code/docs/experiments/ASCR_REPAIRED_MECHANISM_ABLATION_REPORT.md`
- Frozen CBIS：`/root/autodl-tmp/dmgr-data/reports/froc/cbis_frozen_test_v1/core/froc_summary_mean_std.csv`
- 固定阈值：`/root/autodl-tmp/dmgr-data/reports/froc/cbis_fixed_ascr_threshold_v1/fixed_threshold_summary.csv`
- Repaired frozen test：`/root/autodl-tmp/dmgr-data/ascr-rectification-diagnosis-v1/frozen_test/froc_metrics.csv`
- Repaired INbreast：`/root/autodl-tmp/dmgr-data/reports/froc/ascr_rectification_repaired_v1_inbreast/diagnostic_summary.md`
- FRD/FID：`/root/autodl-tmp/dmgr-data/ascr-rectification-diagnosis-v1/final_metrics/generation_quality_v1/distribution_quality.csv`
- 位置控制：`/root/autodl-tmp/dmgr-data/ascr-rectification-diagnosis-v1/final_metrics/generation_quality_v1/lesion_location_summary.csv`
- 患者 bootstrap：`/root/autodl-tmp/dmgr-data/ascr-rectification-diagnosis-v1/final_metrics/patient_bootstrap/patient_bootstrap_paired_comparisons.csv`
- Full mammogram：`/root/autodl-tmp/dmgr-data/full-mammogram-evaluation-v1/test/analysis_report.md`
