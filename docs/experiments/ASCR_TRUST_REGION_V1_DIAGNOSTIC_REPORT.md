# ASCR confidence-controlled rectification trust region v1

日期：2026-07-16  
范围：CBIS train/validation only  
状态：generation-quality gate stopped；未进入下游训练

## 1. 实验目的

在不改变 Global 解剖先验、Local 病灶先验、动态 gradient
rectification 和 support 外硬投影的前提下，检验以下更新控制：

1. 使用活动梯度绝对值 q75 作为稳健尺度；
2. 对每步平均更新和最大像素更新设置 trust-region 上限；
3. 在 ASCR 实际激活的最后 20% 轨迹内使用 cosine time ramp；
4. 使用 Global–Local 高频 cosine 作为一致性置信度。

所有候选使用相同的 66 个背景、Local 来源、mask、support、插入坐标、
生成 seed 和 batch 边界。

## 2. Trace 验证

最终 time ramp 使用整个扩散进度的 0.80–0.98 区间，与
`lambda_schedule=late` 的真实激活窗口一致。

| Timestep | Time confidence | Agreement confidence | Total confidence | Mean update | Max update |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 199 | 0.2500 | 0.5940 | 0.1485 | 0.0407 | 0.0644 |
| 150 | 0.3832 | 0.6127 | 0.2348 | 0.0636 | 0.0991 |
| 100 | 0.6895 | 0.6439 | 0.4439 | 0.1190 | 0.1893 |
| 50 | 0.9496 | 0.6461 | 0.6135 | 0.1483 | 0.2141 |
| 10 | 1.0000 | 0.7909 | 0.7909 | 0.1770 | 0.2365 |
| 0 | 1.0000 | 0.9725 | 0.9725 | 0.1977 | 0.2679 |

所有 96 条 trace：

- 最大最终更新不超过 0.35；
- pre-clip fraction 为 0；
- 诊断字段无缺失；
- 梯度分量大多同向。

## 3. 有界候选筛查

| 候选 | Mean/max cap | Confidence | Signal ratio vs no-grad | High-pass shift | Quality gate |
| --- | --- | --- | ---: | ---: | --- |
| Repaired control | 无 trust cap | 无 | 0.8399 | 8.9504 SD | pass |
| Trust cap v1 | 0.20/0.35 | constant | 0.7042 | 7.2067 SD | stop |
| Trust confidence v1 | 0.20/0.35 | strict | 0.7011 | 7.1441 SD | stop |
| Trust cap v2 | 0.25/0.45 | constant | 0.7650 | 7.9620 SD | stop |
| Trust confidence v2 | 0.25/0.45 | relaxed | 0.7575 | 7.9021 SD | stop |
| Trust cap v3 | 0.30/0.50 | constant | 0.7855 | 8.1336 SD | stop |
| Trust confidence v3 | 0.30/0.50 | relaxed | 0.7745 | 8.0165 SD | stop |

预设 signal-ratio 门槛为 `[0.80, 1.20]`。所有 trust-region
候选均低于下限，因此不得进入下游训练。不能通过降低门槛、查看
INbreast 或 frozen CBIS 来挽救候选。

## 4. 三轴性质

| 方法 | 背景 MAE ↓ | 边缘 MAE ↓ | SSIM ↑ | Component count | Total area | Peak contrast | HP p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No-gradient | 0.014560 | 0.042012 | 0.820214 | 1.424 | 6.197 | 0.1305 | 0.0653 |
| Repaired step=0.20 | 0.014066 | 0.038444 | 0.828724 | 1.318 | 4.455 | 0.1113 | 0.0600 |
| Trust cap v3 | 0.013951 | 0.037568 | 0.830080 | 1.318 | 4.106 | 0.1012 | 0.0558 |
| Trust confidence v3 | 0.013928 | 0.037445 | 0.830202 | 1.288 | 4.045 | 0.0996 | 0.0552 |

所有组的 support 外 mean/max absolute error 均为 0。

Trust region 稳定改善了解剖保持和高频偏移，但同时继续降低病灶面积、
对比度和校准信号。它目前实现的是“更保守、更自然但信号不足”，尚未
实现“保持检测信号的安全更新”。

## 5. 机制判断

cap 从 0.20 放宽到 0.30 后，signal ratio 从约 0.70 提高到
0.77–0.79，但仍未达到 0.80。v3 的 mean cap 已接近 repaired 更新的
典型均值，继续只放宽 cap 的收益趋缓。

当前较强的解释是：q75 robust scale 本身通常大于活动梯度的 mean
scale，因此它在 cap 生效前已经系统性缩小更新。该解释与 trace 中
q75 scale 高于 raw mean，以及 cap-only 候选同样信号下降一致，但仍需
通过 scale-mode 消融确认。

## 6. 决策和下一步

本轮按协议停止：

- 不训练 trust-region 下游模型；
- 不读取 frozen CBIS 或 INbreast；
- 不继续放宽 cap；
- Repaired ASCR step=0.20 仍是当前正式主版本。

下一轮只修改稳健尺度，不改其他组件：

1. `mean_floor`：`scale=max(mean_abs_gradient, floor)`；
2. q75 scale 作为当前负对照；
3. 保留 mean/max cap 和 time/agreement confidence；
4. 先用同一 66 对样本检查 signal ratio 是否恢复到至少 0.80；
5. 只有通过原质量门控后才进入下游训练。

主要产物：

- Trace：`/root/autodl-tmp/dmgr-data/ascr-rectification-trust-region-v1/trace/current_ascr/rectification_trace.csv`
- 三轴审计：`/root/autodl-tmp/dmgr-data/ascr-rectification-trust-region-v1/audit/three_axis_summary.csv`
- 候选门控：`/root/autodl-tmp/dmgr-data/ascr-rectification-trust-region-v1/audit/candidate_quality_gate.csv`
- 门控状态：`/root/autodl-tmp/dmgr-data/ascr-rectification-trust-region-v1/audit/quality_gate.json`
