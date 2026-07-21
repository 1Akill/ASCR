# 论文证据边界 v1

更新时间：2026-07-21

## 可以作为正文主张

1. 在 Small CNN、患者互斥和五 seed 的 256×256 evaluation-patch 协议下，repaired ASCR 显著提高 frozen CBIS CPM，相对 Real-only 为 `+0.0881`，95% CI `[+0.0633,+0.1128]`，`p=0.0006`。
2. 锁定 validation 消融支持修复后 gradient rectification 的独立贡献：相对 matched no-gradient trajectory 为 `+0.0200` CPM，95% CI `[+0.0017,+0.0383]`，5/5 wins，`p=0.0388`。
3. repaired ASCR 在 frozen CBIS 上显著超过本项目适配的 LeFusion 15k 和最后有限的 GCDM 5k checkpoint。
4. repaired ASCR 保持较低 mask spill，并严格保持 support 外像素不变；但其 FRD/FID 不优于全部内部机制对照。
5. INbreast 结果显示方向性的敏感度提高和更高误报，属于 sensitivity–false-positive trade-off。
6. 外部误报修复支线可作为受控负面证据：source balancing、fresh augmentation、component-filter 调整和 consistency training 均未同时通过敏感度与误报门控。
7. 在完全未参与选择的 VinDr test 子队列上，repaired ASCR 的弱框 patch CPM 高于 Real-only、original ASCR 和 no-gradient，但正常块误报也显著更高；该结果是 supporting 外部权衡证据。

## 必须限定后才能写

| 主题 | 允许表述 | 必须同时写出的限制 |
| --- | --- | --- |
| SOTA 比较 | repaired ASCR exceeded the evaluated LeFusion and GCDM adaptations | LeFusion 是 repeated-depth 2.5D 适配；GCDM 仅为数值发散前最后有限的 5k checkpoint |
| 冻结机制转移 | repaired ASCR exceeded original ASCR on frozen CBIS | repaired vs no-gradient 的 frozen CI 跨零；严格机制因果证据来自 validation |
| 生成真实性 | repaired ASCR had better FRD/FID than LeFusion and GCDM | Single Local RePaint 等内部对照的 FRD/FID 更低，不能写 overall best realism |
| 外部评估 | repaired ASCR reached the highest INbreast CPM among列出的内部方法 | CPM 差异未确认，并且相对 no-gradient 的 FP/评估块显著增加 |
| 患者 bootstrap | patient bootstrap intervals remained positive | 区间条件于五个固定 checkpoint，不包含重新训练 seed 方差 |
| 完整乳腺图 | the patch-trained pipeline failed to establish full-mammogram utility | 该实验使用 original ASCR，不是 repaired ASCR 的直接整图测试 |
| 跨骨干 | repaired ASCR was positive but unconfirmed on ResNet-18 and had zero mean gain on ConvNeXt-Tiny | 两个预设门控均失败，不能写 detector-independent |
| 外部误报修复 | controlled downstream repairs reduced selected false-positive measures | `w100` 损伤 INbreast CPM；balance-only 未通过 worst-case 五 seed 门控；不得写 the external FP problem was solved |
| VinDr 外部评估 | repaired ASCR had the highest weak-box patch CPM among the six evaluated methods | VinDr mask 是官方 bounding-box 弱标注；平均正常 FP/块最高；不是整图或像素级证据 |

## 禁止表述

- “ASCR 在整张乳腺摄影图上达到临床有效性能。”
- “FP/image”而不说明单位是 `FP per 256×256 evaluation patch`。
- “repaired ASCR 已证明跨所有检测器骨干有效。”
- “repaired ASCR 具有最佳真实感或已匹配真实病灶分布。”
- “GCDM 20k 被 ASCR 超越。”10k/15k/20k checkpoint 无效，正式比较对象只能写 `the last finite GCDM 5k checkpoint`。
- “LeFusion 原生 3D 乳腺摄影结果。”当前是 repeated-depth 2.5D CBIS 适配。
- “INbreast 证明无代价外部泛化提升。”
- “VinDr 证明 repaired ASCR 已解决跨域泛化或外部误报。”
- “VinDr CPM 是完整乳腺图敏感度或像素级钙化定位性能。”
- “source balancing 或 consistency training 已解决 repaired ASCR 的外部误报问题。”
- “`w100` 或 balance-only 是新的最终 ASCR。”正式模型仍为 `rect_step_020`。
- “患者 bootstrap 解决了训练 seed 不确定性。”
- “旧 fixed-threshold 敏感度 0.6485 是 repaired ASCR 的结果。”该数字来自 original ASCR 阈值实验。
- “repaired ASCR 固定阈值误报约为 0.9646。”最终 repaired ASCR 的对应结果是 sensitivity `0.6816`、normal FP/evaluation patch `0.9352`。

## 版本隔离

| 证据 | original ASCR | repaired ASCR |
| --- | :---: | :---: |
| 旧八方法 frozen 主表 | ✓ | — |
| repaired frozen transfer | 对照 | ✓ |
| repaired 机制消融 | 对照 | ✓ |
| locked repaired INbreast | 对照 | ✓ |
| 旧五骨干诊断 | ✓ | — |
| ResNet-18/ConvNeXt-Tiny validation-only 确认 | — | ✓（负面） |
| fixed-threshold 0.6485 / 0.9646 | ✓ | — |
| fixed-threshold 0.6816 / 0.9352 | — | ✓ |
| full-mammogram CBIS/INbreast | ✓ | — |
| LeFusion/GCDM SOTA 对比 | — | ✓ |

任何摘要、Results 或图注在引用跨骨干、固定阈值和完整乳腺图结果时，都必须明确这些结果属于 original ASCR 或旧 patch-trained pipeline。

## 证据优先级

1. repaired ASCR final lock 与 frozen report；
2. GCDM/LeFusion transfer lock 和 frozen report；
3. `registry.csv` 中 canonical/supporting 实验；
4. validation-only 机制消融；
5. negative 实验，仅用于边界；
6. exploratory 实验，不进入确认性主张；
7. invalid 实验，不作为论文证据。
