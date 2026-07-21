# VinDr-Mammo 锁定外部评估正式报告

日期：2026-07-21

## 结论

Repaired ASCR 在未参与训练、模型选择、阈值校准或后处理选择的 VinDr-Mammo 官方 test 子队列上达到最高 CPM，但同时产生最高的正常块误报。该结果提供新的 held-out 外部敏感度证据，也再次确认 ASCR 的跨域敏感度—误报权衡没有解决。

本实验是 supporting evidence，不替代 frozen CBIS canonical 主终点。VinDr 阳性 mask 来自官方 bounding box 弱标注，不能将结果解释成像素级分割性能或完整乳腺图临床敏感度。

## 锁定协议

- 阳性：115 个官方钙化框评估块，来自 105 张图、54 个 study。
- 正常：800 个纯 BI-RADS 1评估块，来自 200 个 study。
- 阳性与正常 study 重叠为 0。
- 评估单位是一个 `256×256 evaluation patch`。
- 每个方法/seed 的五个阈值只由 CBIS validation 正常块确定。
- VinDr 未用于训练、checkpoint 选择、阈值校准、后处理选择或协议修改。
- 所有方法使用 Small CNN、80×80 滑窗、stride 32、NMS IoU 0.3 和 light component filter。

## 六方法结果

| 方法 | VinDr CPM | 五工作点平均正常 FP/块 | CBIS target=4 时正常 FP/块 |
| --- | ---: | ---: | ---: |
| Repaired ASCR step=0.20 | **0.8278 ± 0.0238** | 9.1437 ± 0.1799 | 12.3530 ± 0.4299 |
| Original ASCR step=0.40 | 0.7993 ± 0.0173 | 8.3780 ± 0.5517 | 12.1535 ± 0.4729 |
| Global+Local, no gradient | 0.7913 ± 0.0124 | 8.4577 ± 0.6484 | 12.0360 ± 0.5939 |
| LeFusion 15k | 0.7457 ± 0.0651 | 6.4360 ± 1.1146 | 9.6702 ± 1.2000 |
| Real-only | 0.7443 ± 0.0186 | 7.6797 ± 1.1284 | 11.8112 ± 0.4282 |
| GCDM 5k | 0.5656 ± 0.0855 | 6.0264 ± 1.2380 | 10.3543 ± 1.6769 |

## Repaired ASCR 的 CPM 对比

| 对比 | ΔCPM | 95% CI | wins | p |
| --- | ---: | ---: | ---: | ---: |
| repaired − original ASCR | +0.0285 | [+0.0021,+0.0550] | 5/5 | 0.0401 |
| repaired − no-gradient | +0.0365 | [+0.0128,+0.0602] | 5/5 | 0.0129 |
| repaired − Real-only | +0.0835 | [+0.0629,+0.1040] | 5/5 | 0.00035 |
| repaired − GCDM 5k | +0.2623 | [+0.1655,+0.3590] | 5/5 | 0.00167 |
| repaired − LeFusion 15k | +0.0821 | [−0.0207,+0.1849] | 4/5 | 0.0910 |

前四项五 seed 配对区间不跨零；相对 LeFusion 的均值方向为正，但没有统计确认。以上是固定训练 seed 的配对 t 检验，没有对多项比较做校正，因此论文中应把 Real-only 和机制对照作为核心对比，其余方法作为 supporting comparisons。

## 外部误报

Repaired ASCR 的五工作点平均 VinDr 正常块 FP 为 `9.1437`，高于：

- original ASCR：`+0.7658`，95% CI `[+0.1923,+1.3392]`，5/5 seed，`p=0.0207`；
- no-gradient：`+0.6860`，95% CI `[+0.0998,+1.2722]`，5/5 seed，`p=0.0314`；
- Real-only：`+1.4640`，95% CI `[+0.1455,+2.7825]`，4/5 seed，`p=0.0368`；
- GCDM：`+3.1173`，`p=0.0074`；
- LeFusion：`+2.7077`，`p=0.0065`。

因此 VinDr 不支持“repaired ASCR 改善了跨域误报”。它支持的是在高外部误报代价下获得更高弱框定位敏感度。

## 工作点

Repaired ASCR 在 CBIS target `0.25、0.5、1、2、4 FP/块` 对应的 VinDr 敏感度分别为 `0.6852、0.7896、0.8643、0.8939、0.9061`；VinDr 正常块实际 FP 分别为 `2.8668、7.7382、10.9065、11.8540、12.3530`。阈值从 CBIS 转移后明显失配，特别是 target≥0.5 时实际 FP 远高于目标。

## 重复输出审计

原始统一命令还扫描到 augmentation-baselines 目录中的 5 个同名 `ascr` checkpoint，因此额外产生 75 行指标。正式分析按照预先指定的 run-directory 身份，只保留 confirmation 目录中的 original ASCR；额外 5 个 checkpoint 没有参与六方法统计，也没有用于选择结果。排除明细保存在 `analysis/excluded_extra_rows.csv`。

## 证据边界

- VinDr 提供 bounding box 弱标注。较大框会覆盖评估块的大部分区域，命中规则比像素级钙化 mask 更宽松。
- 一个 image 是一个 256×256 evaluation patch，不是完整乳腺摄影图。
- 结果不能证明 repaired ASCR 具有临床整图性能。
- 不得使用本结果回调 ASCR、重新选择 SOTA checkpoint、修改阈值或重建 VinDr manifest。
- canonical 模型仍是 `rect_step_020`；canonical 数据集主终点仍是 frozen CBIS。

机器可读统计、30 个正式 checkpoint 哈希和输入冻结锁见：

`/root/autodl-tmp/dmgr-data/reports/froc/vindr_external_frozen_v1/analysis/`
