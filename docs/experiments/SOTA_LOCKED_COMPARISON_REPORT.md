# 锁定 SOTA 基线比较报告

更新时间：2026-07-19

## 最终结果

| 方法 | CBIS validation CPM | frozen CBIS CPM | FRDv1 ↓ | lesion IoU ↑ | component recall ↑ | mask spill ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| repaired ASCR | 0.6519 ± 0.0151 | **0.6243 ± 0.0154** | **5.4321** | **0.6358** | **0.8977** | **0.0110** |
| LeFusion 15k | **0.6609 ± 0.0256** | 0.5957 ± 0.0263 | 5.6068 | 0.0396 | 0.1010 | 0.0850 |
| GCDM 5k | 0.6384 ± 0.0214 | 0.5806 ± 0.0234 | 5.8362 | 0.2981 | 0.8674 | 0.6354 |

所有方法使用相同的 66 对生成条件、Small CNN、五个模型 seed、800-step 下游训练和五点 FROC 协议。LeFusion 使用官方 3D core 的 repeated-depth 2.5D 适配。GCDM 使用官方 2D 架构；5k 是训练数值发散前最后一个有限 checkpoint，不是完成的 20k 结果。

## 统计结论

- LeFusion 在 validation 上方向性高于 repaired ASCR，但差值未确认；转移到 frozen CBIS 后显著低于 repaired ASCR：ΔCPM `−0.0286`，95% CI `[−0.0514,−0.0058]`，`p=0.0252`。
- GCDM 在 validation 上没有超过 repaired ASCR；frozen CBIS 显著低于 repaired ASCR：ΔCPM `−0.0437`，95% CI `[−0.0836,−0.0037]`，`p=0.0385`。
- GCDM 相对 Real-only 的 frozen 增益为 `+0.0444`，但 95% CI `[−0.0186,+0.1074]`、`p=0.1220`，不能称为已确认增强收益。
- repaired ASCR 同时取得最佳 frozen CPM、FRD、位置 IoU、component recall 和最低 spill。其优势不是仅靠单一感知指标定义，而是与锁定下游终点一致。

## 失败模式和证据边界

- LeFusion 的主要问题是病灶位置控制不足：component recall 仅 `0.1010`。它在 INbreast 上又表现为低敏感度、低误报的过度保守权衡。
- GCDM 能命中多数目标成分，但 mask spill 达 `0.6354`，说明大量高频病灶候选出现在指定区域外。该缺陷与较差 FRD/FID 和 frozen CPM 一致。
- GCDM 的 10k、15k、20k 与 `last.ckpt` 含非有限权重，不能纳入比较。5k 结果只能支持“最后有限 checkpoint 的任务适配表现”，不能用于声称完整 GCDM 的上限。
- CleanFID 每组仅 66 张且协方差可能奇异，只作与既有工作兼容的描述性指标，不承担主要结论。
- frozen CBIS 结果已经锁定，不能用于重新选择 checkpoint、修改推理参数或继续调整 ASCR。

## 决策

停止 ASCR、LeFusion 和 GCDM 调参，不运行 GCDM 稳定 10k 重训。论文主表使用 repaired ASCR、LeFusion 15k 和 GCDM 5k 的锁定结果，并在脚注明确两种 SOTA 适配方式及 GCDM 数值发散限制。GCDM INbreast 只在论文明确要求所有基线具有双域结果时补跑，且只能作为外部边界分析。

表格导出：`/root/code/docs/tables/archive/sota_locked_comparison.csv` 和 `/root/code/docs/tables/archive/sota_locked_comparison.tex`。
