# DMGR / ASCR 项目当前状态

更新时间：2026-07-14

这是项目当前状态的唯一入口。需要判断“现在在做什么、哪个结果有效、下一步做什么”时，以本页为准。

- `EXPERIMENT_LOG.md` 保存完整实验历史，不再承担当前状态判断。
- `DMGR/experiments/registry.csv` 保存逐实验有效性和产物索引。
- 历史计划、旧报告和目录名称不能覆盖本页结论。

## 1. 项目任务和模型定义

### 任务

当前任务是乳腺摄影微钙化检测，不是乳腺肿块检测，也不是整图分类。

- 训练输入：`80×80` 单通道钙化或非钙化 patch。
- 训练输出：patch 含钙化的二分类概率。
- 当前部署评估：在 `256×256` 评估块内使用 `80×80` 滑窗、stride 32、NMS IoU 0.3 和 light component filter 产生候选框。
- 主指标：0.25、0.5、1、2、4 FP/评估块处敏感度的平均值（五点 CPM）。
- 数据划分：CBIS-DDSM patient-disjoint train/validation/test；INbreast 只作外部评估。
- 重要口径：当前 `FP/image` 实际是 `FP per 256×256 evaluation patch`，不是每张完整乳腺摄影图。

### 正式方法：ASCR

ASCR 是当前论文主方法。它使用任务匹配的乳腺背景与钙化信号合成流程，为下游检测器增加合成阳性 patch。正式主张来自原 ASCR，不来自后续 hard-negative 或 Paired-ASCR 变体。

### 下游检测器

- 主检测器 Small CNN：Conv `1→32→64→128→128`，全局池化，Linear `128→1`。
- 支持性骨干：ResNet-18、DenseNet-121、EfficientNet-B0、ConvNeXt-Tiny。
- 跨骨干实验只支持鲁棒性诊断，不支持“ASCR 对所有检测器都更好”。

### Paired-ASCR

Paired-ASCR 已完成 v1、锁定网格、冻结 CBIS、INbreast 和 BN-locked v2 机制诊断。它通过配对反事实图像和病灶—环带特征约束尝试改变敏感度—误报权衡。

Paired-ASCR 不是当前正式主方法：v1 冻结 CBIS 主终点未通过非劣检验；v2 的 pair loss 没有优于 lambda-zero 对照。Paired-ASCR 当前状态为有效负面机制结果，停止继续调参、重复冻结测试和跨骨干扩展。

## 2. 当前正式结果

### 冻结 CBIS 测试：论文主表

五个下游模型 seed 为 9201–9205。阈值只由 CBIS 验证正常块确定。

| 方法 | 冻结 CBIS CPM |
| --- | ---: |
| ASCR | **0.6061 ± 0.0159** |
| SPADE | 0.5773 ± 0.0159 |
| Real-only positive oversampling | 0.5633 ± 0.0102 |
| Poisson Blending | 0.5567 ± 0.0266 |
| Simple Insert | 0.5562 ± 0.0514 |
| Copy-Paste v2 | 0.5539 ± 0.0328 |
| DDPM Inpainting | 0.5482 ± 0.0360 |
| Real-only | 0.5362 ± 0.0332 |

ASCR 相对 Real-only：`+0.0699`，5/5 seed 获胜，配对 t 检验 `p=0.0065`。这是当前最强、可以放入论文摘要的 CBIS 结果。

### INbreast 外部结果

| 方法 | INbreast CPM | INbreast FP/评估块 |
| --- | ---: | ---: |
| Real-only | **0.6558 ± 0.0895** | 4.3480 ± 1.2357 |
| ASCR | 0.6534 ± 0.0801 | 5.1761 ± 0.6957 |
| Real-only Oversampled | 0.6420 ± 0.0913 | 4.6198 ± 1.1021 |
| Simple Insert | 0.6413 ± 0.1046 | 4.8289 ± 1.2662 |
| Copy-Paste v2 | 0.6295 ± 0.0639 | 4.7674 ± 0.9756 |
| Poisson Blending | 0.6191 ± 0.0337 | 4.3118 ± 0.4330 |
| DDPM Inpainting | 0.6056 ± 0.0828 | 4.5485 ± 0.9991 |
| SPADE | 0.5852 ± 0.0484 | **3.9278 ± 0.4875** |

ASCR 的外部 CPM 与最佳 Real-only 基本持平，但误报更高。不能主张 ASCR 显著提高外部 CPM或改善外部误报。

### 固定原 ASCR 阈值

- 冻结 CBIS 测试敏感度：`0.6485 ± 0.0343`。
- 正常块 FP/评估块：`0.9646 ± 0.0207`。
- 结论：验证阈值迁移稳定；ASCR 的误报问题不能简单解释为阈值校准失效。

### 当前允许的论文结论

- ASCR 在 Small CNN 的冻结 CBIS 测试中取得八种方法最高 CPM。
- ASCR 显著超过冻结测试的 Real-only，并在五个 seed 中全部获胜。
- ASCR 的 INbreast CPM 接近最佳 Real-only，体现较好的双域敏感度平衡。
- 代价是较高的外部误报，且跨骨干优势不一致。

### 当前禁止的论文结论

- ASCR 在整张乳腺摄影图上降低误报。
- ASCR 显著提高 INbreast 外部 CPM。
- ASCR 对所有检测器骨干一致领先。
- Paired-ASCR 已经在不损失 CPM 的前提下降低误报。
- AI 预标 hard negatives 已经改善 ASCR。

## 3. 实验分类

### 正式（canonical）

- 八方法 Small CNN 主比较。
- 修正版 Copy-Paste v2 比较。
- SPADE 和 mask-conditioned DDPM 对照。
- 五 seed 冻结 CBIS 测试。

### 支持性（supporting）

- 五检测器骨干诊断：ASCR 优势不是 detector-independent。
- 随机源诊断：负样本 crop 和 sampler 是外部方差的重要来源。
- 固定原 ASCR 阈值误报分析。
- Paired-ASCR 的 INbreast 结果：外部敏感度提高但误报也显著增加，只能解释为权衡变化。

### 探索性（exploratory）

- Counterfactual response filter：小幅且不一致，背景项退化。
- Paired-ASCR v1 中心验证与 36 配置验证网格：只用于选择和机制探索，不能覆盖冻结测试失败。
- Paired-ASCR 在冻结 CBIS `0.25 FP/块` 的敏感度增益：5/5 seed、`p=0.000323`，但只是次要工作点结果。
- 低比例 AI hard-negative 在 `0.25–0.5 FP/块` 的信号：未改善整体 CPM。

### 失败/负面（negative）

- Counterfactual ring filter：降低平均 CPM。
- Full-replacement 和 25%/50% mixed hard-negative：缺乏稳定外部收益。
- 19 个 AI 预标伪影负样本直接追加：CPM 从 `0.6061` 降到 `0.5745`，非劣失败。
- 每 batch 1 个 AI hard negative：`0.5741` 对 `hard0 0.5790`，`p=0.7773`，非劣未成立。
- Paired-ASCR v1 冻结 CBIS：`0.6014` 对 ASCR `0.6061`，差值 `-0.0048`，95% CI `[-0.0551,+0.0455]`，非劣失败。
- Paired-ASCR BN-locked v2：pair loss 相对 lambda-zero 差值 `-0.0046`，没有确认的机制收益。

### 无效（invalid）

- Copy-Paste v1：与 Simple Insert 数据重复，已由 Copy-Paste v2 取代。
- `gray_positive_strong_v1`：类别依赖增强造成捷径，不能作为正面结果。
- 冻结测试候选不得用于 hard-negative 训练；任何使用它们训练的结果都属于数据泄漏。

## 4. 已完成与未完成事项

### 已完成

- 8 种训练/生成方法的 Small CNN 五 seed 主比较。
- 4 个新增骨干 × 3 种方法 × 5 seed 的 60 个跨骨干模型。
- SPADE 与 mask-conditioned DDPM 生成模型和下游比较。
- 修正版 Copy-Paste v2。
- 冻结 CBIS 测试和固定阈值误报分层。
- 训练集无泄漏误报挖掘。
- 两轮 AI 预标 hard-negative 实验。
- Paired-ASCR v1、验证网格、选择锁、冻结 CBIS、INbreast 和 BN-locked v2 机制诊断。
- 代码级患者泄漏检查、可复现实验配置和回归测试。

### 未完成

- 整张乳腺摄影图级检测与 `FP/full mammogram` 评估。
- 新的、未参与方法选择的确认性测试集。
- 训练集 hard-negative 的医学专家复核；现有 19 条只是 AI 预标。
- ASCR 误报类别在完整乳腺图尺度上的定量归因。
- 论文正文、主图、补充材料和可发布代码/数据清单。
- 对生成数据、checkpoint 和报告建立统一 provenance manifest。

## 5. 下一步唯一实验

### 全乳腺图像级冻结评估（不训练新模型）

在任何新误报抑制模型之前，先回答当前 `FP/image` 是否能迁移到临床可解释的整图单位。

- 方法：canonical ASCR、Real-only、SPADE。
- 模型：现有 Small CNN 五个 seed，不重新训练。
- 阈值：只在 patient-disjoint CBIS validation 完整乳腺图上锁定。
- 测试：一次性评估 CBIS test 完整乳腺图；参数锁定后再评估 INbreast。
- 指标：0.25、0.5、1、2、4 `FP/full mammogram` 的敏感度和五点 CPM；同时报告每张图候选数、病灶命中和正常图 FP 分布。
- 判决：确认 ASCR 的冻结 CBIS 敏感度优势在整图级是否保留，并量化其真实整图误报代价。
- 禁止：使用现有 CBIS test 结果调阈值、NMS、滑窗、component filter 或选择模型。

在该实验完成前，不再启动新的 Paired-ASCR、hard-negative 比例或跨骨干误报抑制实验。

## 6. 正式产物路径

### 状态与有效性

| 产物 | 路径 |
| --- | --- |
| 当前唯一状态页 | `/root/code/CURRENT_STATUS.md` |
| 完整历史实验日志 | `/root/code/EXPERIMENT_LOG.md` |
| 实验有效性注册表 | `/root/code/DMGR/experiments/registry.csv` |
| 实验产物统一清单 | `/root/code/DMGR/experiments/artifact_manifest.csv` |
| 2026-07-14 归档映射 | `/root/code/DMGR/experiments/ARTIFACT_ARCHIVE_2026-07-14.md` |
| 架构与评估协议 | `/root/code/DMGR/docs/ARCHITECTURE.md` |

产物管理规则：`registry.csv` 判断实验结论是否有效；`artifact_manifest.csv` 关联报告、checkpoint、结论来源和保留状态。`/root/autodl-tmp/dmgr-data/archive/` 仅保存 smoke、quicktest、旧验证和已被替代产物，不得作为新论文主结果来源。

### Canonical 主结果

| 产物 | 路径 |
| --- | --- |
| 主增强比较 | `/root/autodl-tmp/dmgr-data/reports/froc/augmentation_baselines_v1/froc_metrics.csv` |
| 冻结 CBIS core | `/root/autodl-tmp/dmgr-data/reports/froc/cbis_frozen_test_v1/core/` |
| 冻结 Copy-Paste v2 | `/root/autodl-tmp/dmgr-data/reports/froc/cbis_frozen_test_v1/copy_paste_v2/` |
| 冻结 SPADE | `/root/autodl-tmp/dmgr-data/reports/froc/cbis_frozen_test_v1/spade/` |
| 冻结 DDPM | `/root/autodl-tmp/dmgr-data/reports/froc/cbis_frozen_test_v1/ddpm_inpainting/` |
| Copy-Paste v2 主比较 | `/root/autodl-tmp/dmgr-data/reports/froc/copy_paste_v2/froc_metrics.csv` |
| SPADE 主比较 | `/root/autodl-tmp/dmgr-data/reports/froc/spade_v1/froc_metrics.csv` |
| DDPM 主比较 | `/root/autodl-tmp/dmgr-data/reports/froc/ddpm_inpainting_v1/froc_metrics.csv` |

### 支持与诊断

| 产物 | 路径 |
| --- | --- |
| 跨骨干比较 | `/root/autodl-tmp/dmgr-data/reports/froc/backbone_comparison_v1/froc_metrics.csv` |
| 随机源诊断 | `/root/autodl-tmp/dmgr-data/reports/seed_instability/v1/report.md` |
| 固定阈值结果 | `/root/autodl-tmp/dmgr-data/reports/froc/cbis_fixed_ascr_threshold_v1/fixed_threshold_summary.csv` |
| 测试误报分层 | `/root/autodl-tmp/dmgr-data/reports/froc/cbis_fixed_ascr_threshold_v1/fp_stratification_normal/` |
| 训练集无泄漏候选 | `/root/autodl-tmp/dmgr-data/reports/froc/cbis_train_fixed_ascr_threshold_v1/fp_stratification_normal/` |

### Hard-negative 负面实验

| 产物 | 路径 |
| --- | --- |
| AI 负样本直接追加 | `/root/autodl-tmp/dmgr-data/reports/froc/ascr_ai_artifact_hn_v1/diagnostic_summary.md` |
| AI 负样本低比例受控 | `/root/autodl-tmp/dmgr-data/reports/froc/ascr_ai_artifact_hn_lowratio_v1/diagnostic_summary.md` |

### Paired-ASCR

| 产物 | 路径 |
| --- | --- |
| 中文研究方案 | `/root/idea_run_ascr_fp/phase4/idea.std.zh.md` |
| v1 协议 | `/root/code/DMGR/docs/PAIRED_ASCR_PROTOCOL.md` |
| v1 配置 | `/root/code/DMGR/confs/paired_ascr_v1.yml` |
| 验证中心配置 | `/root/autodl-tmp/dmgr-data/reports/froc/paired_ascr_v1_center_validation_gate/diagnostic_summary.md` |
| 锁定网格选择 | `/root/autodl-tmp/dmgr-data/reports/froc/paired_ascr_v1_locked_grid_val/selection_report.md` |
| 选择锁 | `/root/autodl-tmp/dmgr-data/reports/froc/paired_ascr_v1_locked_grid_val/selection_lock.json` |
| 冻结 CBIS 结果 | `/root/autodl-tmp/dmgr-data/reports/froc/paired_ascr_v1_frozen_test/report.md` |
| INbreast 外部结果 | `/root/autodl-tmp/dmgr-data/reports/froc/paired_ascr_v1_inbreast/diagnostic_summary.md` |
| BN-locked v2 结论 | `/root/autodl-tmp/dmgr-data/reports/froc/paired_ascr_bnlocked_v2_gate/mechanism_conclusion.md` |

### Checkpoint 根目录

| 模型 | 路径 |
| --- | --- |
| Canonical 主比较 | `/root/autodl-tmp/dmgr-data/downstream/augmentation_baselines_v1/` |
| Copy-Paste v2 | `/root/autodl-tmp/dmgr-data/downstream/copy_paste_v2/` |
| SPADE | `/root/autodl-tmp/dmgr-data/downstream/spade_v1/` |
| DDPM | `/root/autodl-tmp/dmgr-data/downstream/ddpm_inpainting_v1/` |
| 跨骨干 | `/root/autodl-tmp/dmgr-data/downstream/backbone_comparison_v1/` |
| Paired-ASCR v1 网格与锁定候选 | `/root/autodl-tmp/dmgr-data/paired-ascr-v1/` |
| Paired-ASCR BN-locked v2 | `/root/autodl-tmp/dmgr-data/paired-ascr-bnlocked-v2/` |

## 7. 一句话当前判断

Canonical ASCR 已经证明其在 Small CNN 冻结 CBIS 测试上的钙化检出优势，并保持接近最佳的 INbreast 外部敏感度；但它仍以较高误报为代价。现有 hard-negative 与 Paired-ASCR 方案均未在冻结 CBIS 主终点上证明可以无损降低误报，因此下一步只做完整乳腺图级冻结评估，不继续调模型。
