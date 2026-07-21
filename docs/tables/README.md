# 论文表格导出

本目录保存修复版 ASCR 机制消融、配对比较、三轴性质和锁定 SOTA 对比的 CSV 与 LaTeX 表格。表格是报告的导出物；数值解释见 [`../experiments/ASCR_REPAIRED_MECHANISM_ABLATION_REPORT.md`](../experiments/ASCR_REPAIRED_MECHANISM_ABLATION_REPORT.md) 与 [`../experiments/SOTA_LOCKED_COMPARISON_REPORT.md`](../experiments/SOTA_LOCKED_COMPARISON_REPORT.md)。

论文主表使用 `main_frozen_cbis_comparison.csv/.tex`；`sota_locked_comparison.csv/.tex` 单独比较 repaired ASCR、LeFusion 和 GCDM 的检测与生成指标。

`sota_inbreast_external.csv/.tex` 是三种方法和 Real-only 的锁定外部表；`repaired_ascr_backbone_confirmation.csv/.tex` 是 ResNet-18 与 ConvNeXt-Tiny 的 validation-only 负面确认表。

`vindr_external_comparison.csv` 是六方法在冻结 VinDr 256×256 弱框外部队列上的 supporting 对比；误报单位始终是每个 evaluation patch，不是完整乳腺图。

`compute_cost_comparison.csv/.tex` 统一报告 repaired ASCR、LeFusion 和 GCDM 的推理参数、保留日志可恢复的单 GPU 训练时间、66 张锁定输出的端到端摊销推理时间和相同下游训练成本。缺失日志对应字段保留为 `N/A`，不得当作零成本。
