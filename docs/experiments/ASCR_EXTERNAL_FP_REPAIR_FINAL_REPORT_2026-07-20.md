# ASCR 外部误报修复支线正式终结报告

日期：2026-07-20  
状态：支线已关闭；未改变 canonical 模型  
正式模型：`rect_step_020`

## 1. 论文结论

修复版 ASCR 提高了 CBIS 病灶检测敏感度，并在 INbreast 保持正向敏感度，但外部评估同时显示误报增加。受控的下游采样、逐 draw 增强、候选过滤归因和一致性训练均未能同时满足五 seed 稳定性、外部敏感度非劣和误报改善门控。因此，本支线不能支持“ASCR 的跨域误报问题已解决”；正式模型仍为 `rect_step_020`。

可用于英文论文的保守表述：

> Repaired ASCR improves lesion-detection sensitivity on CBIS and preserves a positive sensitivity direction on INbreast, but external evaluation reveals a sensitivity–false-positive trade-off that could not be eliminated by controlled downstream sampling, augmentation, component-filter, or consistency-based repairs.

## 2. 未改变的正式主结果

| 方法 | Frozen CBIS CPM | INbreast CPM | INbreast FP/评估块 | 结论 |
| --- | ---: | ---: | ---: | --- |
| Repaired ASCR (`rect_step_020`) | **0.6243 ± 0.0154** | **0.6876 ± 0.0543** | 5.9724 ± 0.5763 | canonical |
| Original ASCR (`step=0.40`) | 0.6061 ± 0.0159 | 0.6534 ± 0.0801 | 5.1761 ± 0.6957 | 历史对照 |
| Global+Local, no gradient | 0.6087 ± 0.0119 | 0.6465 ± 0.0699 | 5.1324 ± 0.4799 | 机制对照 |
| Real-only | 0.5362 ± 0.0332 | 0.6558 ± 0.0895 | 4.3480 ± 1.2357 | 真实数据基线 |

`rect_step_020` 相对 Real-only 的 frozen CBIS CPM 差为 `+0.0881`，95% CI `[+0.0633,+0.1128]`，5/5 seed 获胜，`p=0.0006`。相对 original ASCR 的差为 `+0.0182`，95% CI `[+0.0015,+0.0348]`，5/5 seed 获胜，`p=0.0389`。相对 no-gradient 的 frozen 差异为正，但未达到统计确认：`+0.0156`，95% CI `[−0.0059,+0.0371]`，`p=0.1141`。

在 INbreast 上，`rect_step_020` 相对 no-gradient 的平均 FP/评估块增加 `+0.8400`，95% CI `[+0.0444,+1.6356]`，5/5 seed 增加，`p=0.0428`。这一结果定义了本支线要解决但最终未解决的问题。

## 3. 修复实验总表

| 实验 | 范围 | 关键结果 | 门控与正式状态 |
| --- | --- | --- | --- |
| `w100` source-balanced repair | validation 五 seed；随后一次锁定 frozen CBIS 与 INbreast | validation CPM `0.6622`；frozen CBIS `0.6312 ± 0.0090`；INbreast CPM `0.6013 ± 0.1144`；INbreast FP降至 `4.4082` | 外部敏感度下降，不接受；negative |
| Corrected 2×2 factorial | validation 五 seed | balance-only clean CPM差 `+0.0350`，`p=0.0206`；mean-stress CPM差 `+0.0295`，`p=0.0228`；worst-stress FP差 `+0.1522`；worst-stress CPM差 `−0.0182` | 联合门控失败；negative |
| Negative-fresh | validation 单 seed | 相对 legacy 改善，但被 balance-only 同时支配 | 不进入五 seed；negative |
| Component-filter attribution | validation 五 seed，关闭 component filter | balance-only 相对 legacy：clean CPM `−0.0022`、mean-stress CPM `−0.0032`、worst-stress CPM `−0.0073`、worst-stress FP `−0.0468` | 定位为分类器表征问题；supporting diagnostic |
| Bilateral consistency v1 | validation 单 seed | blur CPM `0.4504→0.6000`；noise FP `6.2923→0.5373`；noise-positive CPM `0.7991→0.4949`；mean-stress CPM差 `−0.0352` | 阳性证据坍缩；negative |
| Bilateral consistency v2 | validation 单 seed | clean CPM `0.5191`，相对 legacy `−0.1543`；mean-stress CPM差 `−0.1579`；worst-stress FP `1.0857` | moving-anchor collapse；negative |

`ascr_external_fp_factorial_v1` 由于 weighted sampler 没有传递 draw index，使 fresh-only 实际等同 legacy，属于实现无效结果，不能作为论文证据。修正后的 v2 才是有效因果消融。

## 4. 为什么没有修复成功

### 4.1 `w100` 改变了决策边界，而不是消除域偏移

source-balanced batch 显著降低外部误报，但 INbreast CPM 同步从 `0.6876` 降至 `0.6013`。这说明该方案主要使分类器更保守，并未获得对真实外部病灶和伪阳性可分的域不变表征。Frozen CBIS 的小幅正向变化不能覆盖外部敏感度损失。

### 4.2 平均收益不能代表最坏扫描扰动稳定性

balance-only 在 clean 和平均 stress CPM 上有稳定正收益，但 worst-stress FP 没有下降，worst-stress CPM反而下降。五个 seed 中存在明显异质性，尤其 seed 9204。预设门控要求同时保护敏感度并降低最坏误报，因此不能按平均 CPM 选择该候选。

### 4.3 component filter 不是主要瓶颈

关闭 component filter 后，balance-only 的 blur/noise 弱点仍然存在，且相对 legacy 的关键指标略降。失败发生在候选分数形成之前，主要来自 Small CNN 对扫描器相关背景和病灶高频证据的纠缠，而不是后处理误删或误留候选。

### 4.4 双侧一致性存在冲突目标和移动锚点

v1 能抑制噪声负样本分数，却同时压低噪声阳性病灶证据。v2 增大阳性权重后，clean anchor 本身仍参与更新，导致比较基准移动，最终 clean 与 mean-stress CPM整体坍缩。继续调 consistency weight 只会在同一冲突上移动工作点，不能提供可信的新机制证据。

## 5. 证据边界

### 可以写入论文

- `rect_step_020` 是唯一正式 repaired ASCR；本支线没有替换它。
- repaired ASCR 在 frozen CBIS 上显著超过 Real-only 和 original ASCR。
- repaired ASCR 的 INbreast 结果表现为更高敏感度方向与更高误报并存。
- source balancing 可改善 clean 和平均扰动检测效用，但没有通过 worst-case 五 seed 门控。
- component-filter 归因表明主要失败位于分类器表征，而非候选后处理。
- 一致性正则是有效负面结果：它降低部分误报，但损伤阳性证据。

### 不可以写入论文

- 不得声称 repaired ASCR 已降低或解决 INbreast 误报。
- 不得把 `w100`、balance-only 或 bilateral consistency 称为改进后的最终模型。
- 不得用单 seed 结果主张跨域鲁棒性。
- 不得用 frozen CBIS 或 INbreast 结果重新选择超参数。
- 不得把 `FP/评估块` 写成 `FP/完整乳腺摄影图`。

## 6. 终止决定

本支线在 2026-07-20 关闭。不再运行这些候选的额外 seed、frozen CBIS、INbreast、权重网格或增强网格。现有 checkpoint 和结果保留用于 provenance 与负面实验报告，不进入主表。

若未来重新研究外部误报，需要把问题定义为新的检测器架构课题，并预注册独立数据选择协议。可检验方向是冻结 clean teacher 或 EMA teacher，使 clean 阳性证据成为固定锚点；这不是当前 ASCR 生成主线的继续调参，也不属于本支线的未完成步骤。

## 7. 产物索引

- 正式 repaired ASCR 锁：`/root/code/DMGR/confs/ascr_repaired_final_lock_v1.yml`
- `w100` 锁定转移：`/root/code/DMGR/confs/ascr_external_fp_repair_v1_frozen.yml`
- 修正 2×2 factorial：`/root/code/DMGR/confs/ascr_external_fp_factorial_v2.yml`
- negative-fresh：`/root/code/DMGR/confs/ascr_external_fp_negative_fresh_v1.yml`
- consistency v1：`/root/code/DMGR/confs/ascr_external_fp_bilateral_consistency_v1.yml`
- consistency v2：`/root/code/DMGR/confs/ascr_external_fp_bilateral_consistency_v2.yml`
- 实验有效性注册表：`/root/code/DMGR/experiments/registry.csv`

