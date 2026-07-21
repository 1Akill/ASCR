# ASCR mean-floor trust region v1 正式诊断报告

日期：2026-07-17  
范围：CBIS train/validation only  
状态：有效负面结果；五 seed validation 确认未支持替换 repaired ASCR

## 1. 方法

本实验保持 Global 解剖先验、Local 病灶先验、step=0.20、rectification
损失、support 外硬投影和下游协议不变，仅将失败的 q75 梯度尺度替换为：

```text
scale = max(mean(abs(active_gradient)), 0.05)
```

并设置：

- mean update cap：0.30；
- max update cap：0.50；
- confidence 候选在扩散进度 0.80–0.98 使用 cosine ramp；
- Global–Local agreement confidence floor：0.60。

所有生成组使用相同的 66 个背景、Local 来源、mask、support、插入坐标、
生成 seed 和 batch 边界。

## 2. Trace

mean-floor 恢复了 repaired 的名义平均更新，同时保留更新上限：

| Timestep | Time confidence | Total confidence | Pre-cap mean update | Final mean update | Final max update |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 199 | 0.5000 | 0.3751 | 0.3000 | 0.1125 | 0.1840 |
| 150 | 0.5888 | 0.4487 | 0.3000 | 0.1346 | 0.2170 |
| 100 | 0.7930 | 0.6202 | 0.3000 | 0.1858 | 0.2986 |
| 50 | 0.9664 | 0.7629 | 0.3000 | 0.2277 | 0.3328 |
| 10 | 1.0000 | 0.9029 | 0.3000 | 0.2683 | 0.3615 |
| 0 | 1.0000 | 0.9874 | 0.3000 | 0.2944 | 0.3955 |

全部 trace 的 pre-clip fraction 为 0，最大更新不超过 0.50，诊断字段无缺失。

## 3. 生成质量门控

| 方法 | Signal ratio vs no-grad | HP shift ↓ | 背景 MAE ↓ | 边缘 MAE ↓ | SSIM ↑ | Support 外 max error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repaired step=0.20 | 0.8399 | 8.9504 SD | 0.014066 | 0.038444 | 0.828724 | 0 |
| Mean-floor cap-only | 0.8222 | 8.3972 SD | 0.014028 | 0.038183 | 0.829287 | 0 |
| Mean-floor confidence | 0.8133 | 8.3448 SD | 0.013996 | 0.038026 | 0.829620 | 0 |

两个 mean-floor 候选均通过原始 `[0.80,1.20]` 信号门槛，同时在解剖保持
和 high-pass shift 上优于 repaired。

## 4. 一 seed 下游筛查

| 方法 | Validation CPM | Δ vs no-gradient | 决策 |
| --- | ---: | ---: | --- |
| Repaired step=0.20 | 0.7104 | +0.0053 | reference |
| Mean-floor cap-only | 0.7095 | +0.0044 | 进入五 seed 确认 |
| Mean-floor confidence | 0.7033 | −0.0019 | stop |
| No-gradient | 0.7051 | — | reference |

完整 time/agreement confidence 虽通过生成质量门控，但在一 seed 下游筛查中
低于 no-gradient，因此停止。cap-only 候选进入五 seed 确认。

## 5. 五 seed validation 确认

| Seed | Repaired step=0.20 | Mean-floor cap-only | No-gradient |
| ---: | ---: | ---: | ---: |
| 9201 | 0.6734 | 0.6753 | 0.6311 |
| 9202 | 0.6547 | 0.6547 | 0.6355 |
| 9203 | 0.6557 | 0.6513 | 0.6442 |
| 9204 | 0.6336 | 0.6255 | 0.6100 |
| 9205 | 0.6423 | 0.6218 | 0.6392 |
| **Mean ± SD** | **0.6519 ± 0.0151** | **0.6457 ± 0.0222** | **0.6320 ± 0.0132** |

配对比较：

| 对比 | ΔCPM | 95% CI | 胜场 | p 值 | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| Mean-floor cap − repaired | −0.0062 | [−0.0173,+0.0048] | 1/5 | 0.1925 | 不支持替换 repaired |
| Mean-floor cap − no-gradient | +0.0137 | [−0.0138,+0.0413] | 4/5 | 0.2386 | 方向为正但未确认 |

## 6. 结论

mean-floor 修复了 q75 trust region 的信号衰减问题，并在生成侧实现了更好的
解剖保持和高频分布；但这些改善没有转化为更高的五 seed CPM。cap-only
候选平均低于 repaired step=0.20，完整 confidence 候选更早在一 seed
下游门控失败。

因此：

- 不进入 frozen CBIS；
- 不运行 INbreast；
- 不替换当前 repaired ASCR；
- repaired step=0.20 继续作为正式主版本；
- 不能声称 trust region 改善了下游检测性能。

这个结果说明当前 repaired 的部分检测收益依赖较强的病灶更新。进一步压缩
更新可以改善生成质量，但会牺牲下游效用。下一步应从 Local 病灶形态与目标
校准入手，而不是继续缩放同一梯度。

## 7. 主要产物

- Trace：`/root/autodl-tmp/dmgr-data/ascr-rectification-trust-region-mean-floor-v1/trace/current_ascr/rectification_trace.csv`
- 质量门控：`/root/autodl-tmp/dmgr-data/ascr-rectification-trust-region-mean-floor-v1/audit/candidate_quality_gate.csv`
- 一 seed 结果：`/root/autodl-tmp/dmgr-data/ascr-rectification-trust-region-mean-floor-v1/analysis_diagnostic/report.md`
- 五 seed CPM：`/root/autodl-tmp/dmgr-data/ascr-rectification-trust-region-mean-floor-v1/confirmation/analysis/per_seed_cpm.csv`
- 配对统计：`/root/autodl-tmp/dmgr-data/ascr-rectification-trust-region-mean-floor-v1/confirmation/analysis/paired_confirmation.csv`
