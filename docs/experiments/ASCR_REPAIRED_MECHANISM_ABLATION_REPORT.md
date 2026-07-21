# Repaired ASCR：干净机制消融统一正式报告

## One-sentence argument

Under a locked validation-only protocol, reducing the normalized ASCR rectification step from 0.40 to 0.20 converted a previously harmful update into a useful dual-prior coupling mechanism: the repaired model outperformed both a single-prior RePaint-style baseline and the same Global–Local trajectory without gradient rectification, while preserving anatomy and maintaining exact fidelity outside the support region.

## Manuscript-ready Results (English)

### Clean mechanism ablation

We isolated the contribution of dual-prior trajectory coupling and gradient rectification under a locked CBIS-DDSM validation protocol. All formal groups reused the same 66 backgrounds, Local sources, lesion masks, support regions and insertion coordinates. Downstream Small CNN classifiers were trained for 800 steps using model seeds 9201–9205, while sampler, augmentation and negative-crop seeds were fixed at 9101. Detection performance was measured by the mean sensitivity at 0.25, 0.5, 1, 2 and 4 false positives per 256×256 evaluation patch (CPM).

The repaired ASCR configuration, which reduced the normalized rectification step from 0.40 to 0.20 without changing the remaining generation parameters, achieved a validation CPM of 0.6519 ± 0.0151. It exceeded the single Local-DDPM RePaint-style baseline by 0.0296 (95% CI, 0.0028–0.0564; four of five seeds; paired *P*=0.0375) and the matched Global–Local trajectory without gradient rectification by 0.0200 (95% CI, 0.0017–0.0383; five of five seeds; paired *P*=0.0388). The repaired method also exceeded the original step-0.40 ASCR by 0.0222 (95% CI, 0.0075–0.0369; five of five seeds; paired *P*=0.0136). Its advantage over Local post-hoc insertion was positive but not statistically confirmed (difference, 0.0169; 95% CI, −0.0046 to 0.0383; four of five seeds; paired *P*=0.0942). Thus, the ablation supports contributions from both the dual-prior trajectory and the repaired gradient update, whereas superiority over post-hoc insertion remains supporting rather than decisive evidence.

### Anatomy preservation, lesion realism and regional fidelity

All groups preserved pixels outside the support region exactly, with both mean and maximum absolute errors equal to zero. Relative to the no-gradient Global–Local trajectory, repaired ASCR reduced support-background MAE from 0.01456 to 0.01407 and edge MAE from 0.04201 to 0.03844, while increasing masked SSIM from 0.8202 to 0.8287. Local post-hoc insertion provided the strongest anatomy preservation (MAE, 0.00973; edge MAE, 0.03404; SSIM, 0.8476), but did not match repaired ASCR in mean downstream CPM.

The Global-only RePaint control produced almost no calcification signal (mean component count, 0.045; total area, 0.061 pixels) and was therefore retained only as a generation-side negative control rather than treated as a synthetic-positive training group. Among lesion-producing methods, repaired ASCR reduced the standardized high-pass-p95 shift relative to real CBIS training lesions to 8.95 standard deviations, compared with 10.01 for the no-gradient trajectory, 11.69 for Local post-hoc insertion and 12.94 for single Local RePaint. However, the remaining shift was substantial, and generated lesions still showed lower component counts and total areas than real lesions. The audit therefore supports improved, but not fully matched, lesion realism.

### Locked frozen-test transfer

The repaired manifest and five downstream checkpoint hashes were frozen before one CBIS test transfer. Repaired ASCR achieved a frozen-test CPM of 0.6243 ± 0.0154, compared with 0.6061 ± 0.0159 for original ASCR and 0.6087 ± 0.0119 for the no-gradient trajectory. The gain over original ASCR was confirmed (difference, 0.0182; 95% CI, 0.0015–0.0348; five of five seeds; paired *P*=0.0389). The gain over the no-gradient trajectory remained positive but unconfirmed on frozen test (difference, 0.0156; 95% CI, −0.0059 to 0.0371; four of five seeds; paired *P*=0.1141). Frozen-test evidence therefore confirms repair relative to the original ASCR configuration, while the strict causal claim for rectification rests on the locked validation ablation.

## 中文正式报告

### 1. 研究问题

本实验检验两个相互独立的机制问题。第一，Global 解剖先验与 Local 病灶先验是否需要在扩散轨迹中联合采样，而不是使用单先验或采样后的病灶融合。第二，在相同的双先验轨迹下，gradient rectification 是否提供了独立的下游收益。实验同时量化解剖保持、病灶真实性和区域外保真，防止仅依据检测 CPM 解释生成机制。

### 2. 锁定协议

- 数据范围：仅使用 CBIS-DDSM train/validation 完成方法选择和机制消融。
- 配对锁：所有生成组共享前 66 个背景、Local 来源、病灶 mask、support、alpha、插入坐标和生成 seed。
- 下游模型：Small CNN，model seed 为 9201–9205。
- 固定随机源：sampler、augmentation 和 negative-crop seed 均为 9101。
- 训练预算：每组 800 steps，synthetic limit 为 66。
- 检测协议：80×80 滑窗、stride 32、NMS IoU 0.30、light component filter。
- 主指标：0.25、0.5、1、2、4 FP/256×256 评估块处敏感度的平均值，即五点 CPM。
- 统计分析：同 seed 配对差值、双侧配对 *t* 检验和 95% CI。

### 3. 比较组定义

1. **Single Local RePaint**：仅使用 Local-DDPM，在每个采样步骤恢复 support 外已知背景；它是最接近所提方法的单先验 RePaint-style 病灶插入基线。
2. **Local post-hoc**：生成 Local 病灶后再通过锁定 alpha 融合到背景，不进行联合轨迹采样。
3. **Global+Local, no gradient**：Global 和 Local 在每个扩散步骤进行 x0 融合，但关闭 gradient rectification。
4. **Repaired ASCR**：保留双先验联合轨迹和 gradient rectification，将归一化更新步长从 0.40 修复为 0.20。
5. **Global-only RePaint**：Global checkpoint 只学习无病灶背景，几乎不能生成钙化，因此仅作为生成侧负对照，不进入阳性下游训练。

### 4. 下游机制消融结果

| 方法 | Global prior | Local prior | 联合轨迹 | Gradient rectification | Validation CPM |
| --- | :---: | :---: | :---: | :---: | ---: |
| Single Local RePaint | — | ✓ | — | — | 0.6223 ± 0.0170 |
| Local post-hoc | — | ✓ | — | — | 0.6351 ± 0.0201 |
| Global+Local, no gradient | ✓ | ✓ | ✓ | — | 0.6320 ± 0.0132 |
| Original ASCR, step=0.40 | ✓ | ✓ | ✓ | ✓ | 0.6297 ± 0.0175 |
| **Repaired ASCR, step=0.20** | ✓ | ✓ | ✓ | ✓ | **0.6519 ± 0.0151** |

| 修复版 ASCR 的配对比较 | ΔCPM | 95% CI | 胜场 | 双侧 p 值 | 证据等级 |
| --- | ---: | ---: | ---: | ---: | --- |
| vs Single Local RePaint | +0.0296 | [+0.0028,+0.0564] | 4/5 | 0.0375 | supported |
| vs Local post-hoc | +0.0169 | [−0.0046,+0.0383] | 4/5 | 0.0942 | directional |
| vs Global+Local, no gradient | +0.0200 | [+0.0017,+0.0383] | 5/5 | 0.0388 | supported |
| vs Original ASCR, step=0.40 | +0.0222 | [+0.0075,+0.0369] | 5/5 | 0.0136 | supported |

修复版 ASCR 取得最高 validation CPM：0.6519 ± 0.0151。相对单 Local RePaint 的提升为 +0.0296，95% CI 为 [+0.0028,+0.0564]，四个 seed 获胜，*p*=0.0375。这一结果支持联合 Global–Local 轨迹相对单 Local 先验的贡献。

在相同的 Global–Local 联合轨迹下，修复版 ASCR 相对无梯度组提升 +0.0200，95% CI 为 [+0.0017,+0.0383]，5/5 seed 获胜，*p*=0.0388。这是 gradient rectification 独立贡献的主要证据。原 step=0.40 ASCR 比无梯度组平均低 0.0022；修复为 step=0.20 后，该差值转为 +0.0200，说明原倒退来自更新幅度而非双先验耦合本身。

修复版 ASCR 相对 Local post-hoc 提升 +0.0169，四个 seed 获胜，但 95% CI 跨零，*p*=0.0942。因此可以报告联合轨迹相对后处理的正向趋势，但不能声称统计学确认的优越性。

### 5. 三轴性质审计

| 方法 | 背景 MAE ↓ | 边缘 MAE ↓ | SSIM ↑ | 亮点数量 | 总面积 | 峰值对比度 | 高频 p95 实际偏移 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single Local RePaint | 0.01914 | 0.05296 | 0.6842 | 1.303 | 5.970 | 0.1651 | +12.94 SD |
| Local post-hoc | **0.00973** | **0.03404** | **0.8476** | 1.242 | 7.515 | 0.1647 | +11.69 SD |
| Global+Local, no gradient | 0.01456 | 0.04201 | 0.8202 | 1.424 | 6.197 | 0.1305 | +10.01 SD |
| **Repaired ASCR** | 0.01407 | 0.03844 | 0.8287 | 1.318 | 4.455 | 0.1113 | **+8.95 SD** |

所有表中方法的 support 外平均误差和最大绝对误差均为 0。

#### 5.1 解剖保持

Local post-hoc 的背景 MAE 和边缘 MAE最低，masked SSIM最高，说明最终融合对背景结构最温和。修复版 ASCR 的解剖指标优于无梯度双先验轨迹：背景 MAE 从 0.01456 降至 0.01407，边缘 MAE 从 0.04201 降至 0.03844，SSIM 从 0.8202 提高至 0.8287。该结果排除了修复版性能提升完全依赖更强背景污染的解释。

#### 5.2 病灶真实性

修复版 ASCR 的平均亮点数量为 1.318、总面积为 4.455 pixels、簇跨度为 6.321 pixels、峰值对比度为 0.111、高频 p95 为 0.060。其高频 p95 相对真实训练病灶的标准化偏移为 +8.95，低于无梯度组的 +10.01、Local post-hoc 的 +11.69 和单 Local RePaint 的 +12.94。修复降低了高频过强问题，但尚未消除生成病灶与真实病灶的分布差异。报告中应使用“improved lesion realism”，不能使用“matched real-lesion distribution”。

#### 5.3 区域外保真

所有方法的 support 外平均误差和最大绝对误差均严格为 0。修复版 ASCR 的 mask 外 MAE 为 9.18×10⁻⁵，mask 外最大绝对误差为 0.0557。由于 mask 外仍包含 support 内的过渡区域，该指标不等价于 support 外污染；support 外严格为零才是区域外无污染的直接证据。

### 5.4 FRD、FID 与病灶位置控制

为补充单项 radiomic 指标，使用固定随机种子从 CBIS train Local manifest 锁定 66 个真实 80×80 病灶块，并从每个配对生成样本中按锁定 `top/left/patch_size` 裁出对应的 80×80 Local 区域。FRD 使用官方 `frd-score 1.0.1` 的 FRDv1、D1-reference normalization；FID 使用 `clean-fid 0.1.35`，仅作为与 GCDM 等工作的兼容指标。

| 方法 | FRDv1 ↓ | CleanFID ↓ | Lesion IoU ↑ | Component recall ↑ | Mask spill ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single Local RePaint | **5.3008** | **66.75** | 0.3058 | 0.8409 | 0.4228 |
| Local post-hoc | 5.3448 | 67.32 | 0.7058 | 0.9003 | 0.1459 |
| Original ASCR, step=0.40 | 5.3997 | 70.95 | 0.8005 | **0.9444** | 0.0356 |
| Global+Local, no gradient | 5.4194 | 74.04 | **0.8142** | 0.9293 | **0.0064** |
| Repaired ASCR, step=0.20 | 5.4321 | 78.82 | 0.6358 | 0.8977 | 0.0110 |

位置指标使用与三轴审计相同的锁定高频亮点提取规则。修复版的 lesion IoU 为 0.6358，component recall 为 0.8977，mask spill 为 0.0110。它相对 Single Local RePaint 明显减少区域外病灶信号，但没有达到 original ASCR 或 no-gradient 的 mask 对齐水平。结合修复版更小的实际亮点总面积，这表明 step=0.20 的下游收益并非来自更完整地填满指定 mask。

FRDv1 和 FID 均未显示修复版具有更接近真实 Local 块的总体分布。由于每组只有 66 张生成图，CleanFID 计算出现协方差奇异警告，FID 只能作为描述性兼容指标，不能用于显著性主张。FRD 也未计算重复样本池置信区间，因此这些分布指标支持“没有观察到总体真实性改善”，但不足以证明方法间分布质量存在稳定排序。

### 5.5 冻结 CBIS 患者级 bootstrap

在不改变模型、阈值或候选的前提下，对冻结 CBIS test 的 151 名患者进行 10,000 次整患者有放回重采样。同一患者的所有病灶块、视图和五个 FP 工作点始终作为一个 cluster 保留。每次重采样先计算各 checkpoint 的五点 CPM，再对五个固定 checkpoint 取均值。

| 对比 | ΔCPM | 患者 bootstrap 95% CI | P(Δ>0) |
| --- | ---: | ---: | ---: |
| Repaired ASCR − Real-only | +0.0881 | [+0.0712,+0.1055] | 1.000 |
| Repaired ASCR − Original ASCR | +0.0182 | [+0.0112,+0.0247] | 1.000 |
| Repaired ASCR − no-gradient | +0.0156 | [+0.0101,+0.0210] | 1.000 |

这些区间量化的是“给定五个已训练 checkpoint 时”的患者抽样不确定性，不包含重新训练模型带来的 seed 方差。因此 repaired ASCR 相对 no-gradient 的患者 bootstrap CI 虽然不跨零，仍不能覆盖五 seed 配对检验 `p=0.1141` 的模型训练不确定性；论文必须同时报告两种结果。

### 6. 机制解释

梯度 trace 显示，原 step=0.40 配置在梯度归一化后将不同 timestep 的平均活跃像素更新固定为约 0.60。DC、contrast、x0-target 和 calibrated-x0 项共同决定约 93%–95% 的梯度方向。不同损失项大多同向，因此原倒退主要来自过强的固定更新，而不是普遍的梯度冲突。将步长降低为 0.20 后，动态耦合保留了病灶引导作用，同时减轻了后续 Global 去噪步骤向 support 内背景传播扰动的问题。

### 7. 证据边界

- 严格的 rectification 因果证据来自锁定 validation：修复版相对无梯度组 5/5 seed 获胜，CI 不跨零。
- 冻结测试上修复版相对无梯度组为 4/5 seed 获胜，但 CI 跨零，因此只能报告方向一致。
- 联合轨迹相对 Local post-hoc 的差异未达到统计确认。
- 病灶高频分布仍明显偏离真实病灶，不能声称生成真实性问题已经解决。
- 当前机制结论限于 Small CNN 和 256×256 评估块；跨骨干与完整乳腺图结果不能由本实验推断。

## Paper-ready captions

**Table 1 | Clean ablation of repaired ASCR under the locked CBIS validation protocol.** All groups used identical paired sources and downstream training seeds. CPM denotes mean sensitivity at 0.25, 0.5, 1, 2 and 4 false positives per 256×256 evaluation patch. Repaired ASCR used a normalized rectification step of 0.20; the original configuration used 0.40.

**Table 2 | Paired validation comparisons for repaired ASCR.** Confidence intervals and two-sided paired *t*-tests were computed from seed-matched CPM differences across model seeds 9201–9205. The Local post-hoc comparison remained directional because its confidence interval included zero.

**Table 3 | Three-axis audit of anatomy preservation, lesion properties and regional fidelity.** Values are means over 66 locked pairs. Lower MAE and edge MAE and higher SSIM indicate better anatomy preservation. All evaluated methods had exactly zero mean and maximum error outside the support region.

## Claim–evidence map

| Claim | Evidence | Status |
| --- | --- | --- |
| 双先验联合轨迹优于单 Local RePaint | +0.0296 CPM，95% CI 不跨零，*p*=0.0375 | supported on validation |
| 修复后的 gradient rectification 优于无梯度轨迹 | +0.0200 CPM，5/5 seed，*p*=0.0388 | supported on validation |
| 联合轨迹优于 Local post-hoc | +0.0169 CPM，但 CI 跨零 | directional/supporting |
| 修复版不依赖更强解剖污染 | MAE、边缘 MAE 和 SSIM 均优于无梯度组 | supported |
| support 外无污染 | 所有组 mean/max absolute error 均为 0 | supported |
| 修复版完全匹配真实病灶纹理 | 高频仍偏移 +8.95 SD | not supported |
| 修复版具有最佳总体病灶分布距离 | FRDv1 和描述性 FID 均未领先 | not supported |
| 修复版保持病灶位置且低 mask 外污染 | IoU 0.6358、component recall 0.8977、spill 0.0110 | mixed/supporting |
| 修复效果转移至 frozen CBIS | 相对原 ASCR +0.0182，5/5 seed，*p*=0.0389 | supported |
| frozen CPM 差异不依赖少数患者 | 三项患者 bootstrap CI 均不跨零 | supported conditional on fixed checkpoints |

## Terminology ledger

| Canonical term | Definition / usage |
| --- | --- |
| Repaired ASCR | `rect_step_020`，归一化 rectification step=0.20 |
| Original ASCR | 历史 step=0.40 配置 |
| No-gradient trajectory | `global_local_no_grad`，联合 x0 轨迹但无 gradient rectification |
| Single Local RePaint | 单 Local-DDPM，并逐步恢复 support 外已知背景 |
| Local post-hoc | Local 病灶生成后使用锁定 alpha 做最终融合 |
| CPM | 五个 FP/256×256 评估块工作点敏感度的平均值 |
| support | 允许合成过程修改的局部支持区域 |

## Assumptions or missing inputs

- 尚未指定目标期刊和版面宽度；LaTeX 表格采用通用 `booktabs` 格式。
- 本报告不加入外部文献引用；它只整理项目内部锁定证据。
- 跨骨干机制验证尚未完成，因此未写入主要机制主张。
