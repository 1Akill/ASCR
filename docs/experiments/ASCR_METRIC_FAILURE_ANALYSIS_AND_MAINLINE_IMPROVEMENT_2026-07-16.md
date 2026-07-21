# ASCR 指标短板、架构原因与主线内改进建议

更新时间：2026-07-16

## 1. 总结结论

当前主线不需要更换。已有实验已经支持以下核心结构：

> Global 解剖先验 + Local 病灶先验 + 采样轨迹中的动态 gradient rectification + support 外硬投影。

需要修的不是“双先验动态耦合是否存在”，而是三个更具体的问题：

1. **rectification 更新的幅度和时机仍较粗糙**：当前更新按活动区域平均梯度归一化，弱梯度和强梯度都可能得到近似固定的平均更新量。
2. **rectification 目标偏向检测可用的强病灶信号，而不是完整病灶分布和位置覆盖**：DC、contrast、x0 target 等强度项主导梯度，component count、形态和分布约束较弱。
3. **下游 Small CNN 缺少整图上下文，且容易学习 CBIS 特异的高频线索**：因此 patch CPM 提高，但 INbreast FP 和整图误报尾部没有同步改善。

最合理的改进顺序是：

1. 先在 validation-only 下加入 **置信度控制的 rectification trust region**；
2. 再加入 **面积自适应的病灶核心与形态校准**；
3. 最后通过 **synthetic loss weighting 和来源平衡训练**降低外部 FP；
4. 若论文要做整图临床主张，再单独升级下游检测器，生成主线保持不变。

## 2. 当前架构与实验结果之间的关系

当前生成过程有四个关键环节：

1. Global DDPM 在 256×256 空间提供背景解剖轨迹。
2. Local DDPM 在 80×80 空间提供微钙化纹理轨迹。
3. 每个扩散步骤将 Local 的 `pred_x0` 作为目标，对 Global crop 做梯度 rectification。
4. 每步采样后将 support 外像素重新投影回原始背景的同噪声轨迹，因此 support 外误差严格为零。

当前正式修复版只把 normalized step 从 0.40 降到 0.20，其余主要损失结构没有改变。它取得：

- validation CPM：`0.6519 ± 0.0151`；
- frozen CBIS CPM：`0.6243 ± 0.0154`；
- frozen 相对 Original ASCR：`+0.0182`，`p=0.0389`；
- frozen 相对 no-gradient：`+0.0156`，但 `p=0.1141`；
- INbreast CPM：`0.6876 ± 0.0543`，但相对 no-gradient 的 FP/块增加 `+0.8400`，`p=0.0428`。

这组结果说明 rectification 已经产生下游收益，但收益仍伴随分布、位置和误报代价。

## 3. 各项短板的原因分析

证据等级分为：

- **已确认**：代码机制和实验结果能直接支持；
- **较强支持**：多个结果方向一致，但尚未做专门因果消融；
- **待验证假设**：架构上合理，但需要新实验确认。

### 3.1 FRD 和 FID 没有改善

| 结果 | Repaired | Original | No-gradient | 最优组 |
| --- | ---: | ---: | ---: | ---: |
| FRDv1 ↓ | 5.4321 | 5.3997 | 5.4194 | Single Local RePaint 5.3008 |
| CleanFID ↓ | 78.82 | 70.95 | 74.04 | Single Local RePaint 66.75 |

#### 原因一：优化目标和分布指标不一致

**证据等级：已确认。**

当前 rectification 直接优化单样本内的高频响应、亮点数量、均值、对比度以及 Local x0 拟合。它没有优化真实病灶表征空间中的总体分布。因此 CPM 提高而 FRD/FID 不提高并不矛盾。

梯度 trace 中平均加权梯度为：

- DC：0.6359；
- contrast：0.6300；
- x0 target：0.4534；
- calibrated x0：0.3306；
- high-frequency：0.0732；
- count：0.0471。

强度和像素目标远强于纹理、数量目标。模型更容易生成 detector 可识别的亮信号，而不是覆盖真实病灶的形态分布。

#### 原因二：Local prior 本身仍有形态偏差

**证据等级：较强支持。**

Local final 的 Laplacian z 约为 `1.851`，而 Global final 仅为 `−0.044`。Local direct 还有 5 个 repetition 和 19 个 memorization；经过 rejection 后虽然风险降为零，但 components/image 从 `3.602` 降到 `2.293`。这说明 Local 分支的候选筛选改善了隐私和边界风险，同时可能收窄了形态分布。

ASCR 只能动态耦合已有 Local prior，不能凭空补回 Local prior 缺少的病灶模式。

#### 原因三：FID 小样本不稳定

**证据等级：已确认。**

每组只有 66 张图，CleanFID 已出现协方差奇异。FID 的当前排序不能作为稳定模型选择依据。FRD 可以继续作为主分布距离，但也应增加重采样区间后再用于细小差异判断。

### 3.2 Lesion IoU 和 component recall 下降

| 指标 | Repaired | Original | No-gradient |
| --- | ---: | ---: | ---: |
| Lesion IoU ↑ | 0.6358 | 0.8005 | 0.8142 |
| Component recall ↑ | 0.8977 | 0.9444 | 0.9293 |
| Mask spill ↓ | 0.0110 | 0.0356 | 0.0064 |
| 实际亮点总面积 | 4.455 | 6.076 | 6.197 |

#### 原因一：当前 top-k 目标过于稀疏

**证据等级：较强支持。**

正式配置固定使用：

- `topk_fraction=0.05`；
- `topk_min_pixels=8`；
- `topk_max_pixels=64`；
- `adaptive_topk=false`；
- count weight 仅为 `0.1`。

这会优先保留最强的少量亮点，而不是覆盖完整病灶 mask。Repaired 的亮点总面积比 Original 和 no-gradient 都小，与 IoU 和 component recall 下降方向一致。

#### 原因二：更新幅度降低后，信号覆盖缩小

**证据等级：较强支持。**

step 由 0.40 降至 0.20 后减少了过强更新，改善了解剖指标和 CPM，但也减少了病灶区域的填充面积。说明当前统一 step 同时控制“是否过度修改”和“病灶是否充分形成”，两个目标耦合在一个标量中。

#### 原因三：原始 ROI mask 不是精确钙化边界

**证据等级：已确认。**

历史数据审计发现 Local train/validation 的 mask 全部触碰 patch 边界，约一半接近 full-mask。它更像粗 ROI，而不是细粒度病灶轮廓。因此 IoU 既受到生成位置误差影响，也受到标注粒度影响。

不应为了提高粗 mask IoU 而强制填满 ROI。更合理的目标是同时提高 component recall、控制 spill，并让 component count/area 接近真实分布。

### 3.3 高频偏移仍有 +8.95 SD

Repaired 已将 high-pass p95 偏移从：

- Single Local RePaint：`+12.94 SD`；
- Local post-hoc：`+11.69 SD`；
- No-gradient：`+10.01 SD`；

降低至 `+8.95 SD`，但距离真实病灶仍很远。

#### 原因一：Local 模型本身偏高频和碎片化

**证据等级：已确认。**

Local 分支的 Laplacian z 约为 `1.85–1.93`，明显高于 Global。rectification 的目标来自 Local `pred_x0`，因此会继承 Local prior 的高频偏差。

#### 原因二：当前 high-pass 是固定 5×5 单尺度算子

**证据等级：待验证假设。**

微钙化的尺寸、簇跨度和成像分辨率并不固定。单个 5×5 high-pass 更容易奖励尖锐点响应，不能区分真实微钙化纹理、孤立噪声和边缘伪影。

#### 原因三：固定 contrast target 可能过于单一

**证据等级：较强支持。**

正式配置使用固定 `contrast_target=0.28`，contrast 梯度又是最强分量之一。真实病灶对比度是一个分布，固定目标会把不同背景和病灶类型推向相似强度，增加可识别但非自然的统一高频模式。

### 3.4 解剖保持不如 Local post-hoc

| 指标 | Repaired | No-gradient | Local post-hoc |
| --- | ---: | ---: | ---: |
| 背景 MAE ↓ | 0.01407 | 0.01456 | 0.00973 |
| 边缘 MAE ↓ | 0.03844 | 0.04201 | 0.03404 |
| SSIM ↑ | 0.8287 | 0.8202 | 0.8476 |

#### 原因

**证据等级：已确认。**

Local post-hoc 只在最终图像上做一次融合；ASCR 在多个采样步骤修改 support 内的 Global `pred_x0`，扰动会继续经过 Global posterior 更新。动态轨迹方法比最终融合更难获得最低的像素误差，这是机制代价，不代表动态耦合无效。

Repaired 已全面优于 no-gradient 的解剖指标，说明适度 rectification 实际上能够纠正一部分 Global–Local 融合扰动。真正需要控制的是 support 内的累计更新，而不是取消动态耦合。

### 3.5 INbreast FP 较高

Repaired 的 INbreast CPM 均值最高，但：

- 五工作点平均 FP/块为 `5.9724`；
- No-gradient 为 `5.1324`；
- Real-only 为 `4.3480`；
- Repaired 相对 no-gradient 增加 `+0.8400`，95% CI `[+0.0444,+1.6356]`。

#### 原因一：CBIS 特异的高频线索被强化

**证据等级：较强支持。**

生成病灶高频仍偏移 `+8.95 SD`，而 INbreast FP 同时增加。最合理的解释是 detector 学到了一部分“亮、高频、局部”的敏感模式。这提高了病灶召回，也把 INbreast 中的正常高密度结构、血管边缘或采集噪声推入高分尾部。

#### 原因二：Small CNN 缺少更大范围上下文

**证据等级：较强支持。**

Small CNN 使用四层 3×3 卷积，最后做全局平均池化。它只在 80×80 crop 上分类，无法判断一个亮点是否符合完整乳腺结构、血管走向或大尺度组织上下文。因此局部纹理增强更容易转化为误报。

#### 原因三：负样本随机源对外部结果影响很大

**证据等级：已确认。**

seed-instability 实验显示，negative-crop 随机源造成最大外部 CPM range `0.3613` 和 FP range `3.4701`。这说明正常组织尾部覆盖不足是外部 FP 的重要来源。

#### 已排除的简单方案

直接加入 hard negative 不是可靠修复：

- fixed multicrop 和 full replacement 都伤害 INbreast；
- hard25/hard50 不稳定；
- 19 个 AI artifact negatives 直接追加使 frozen CPM 下降；
- 每 batch 1 个 AI HN 也没有总体收益。

因此不能继续简单增加 hard-negative 比例。必须保持 batch 组成和 sampler 轨迹，做结构分层的普通负样本覆盖。

### 3.6 跨骨干优势不稳定

#### 原因一：ASCR 的收益可能与 Small CNN 的局部纹理偏置匹配

**证据等级：待验证假设。**

Small CNN 对局部高频模式敏感；ResNet18、DenseNet121 等具有不同下采样和表征偏置。ASCR 在 EfficientNet-B0 和 ConvNeXt-Tiny 的 CBIS CPM 略高，但在 ResNet18、DenseNet121 上不占优，说明 augmentation 收益不是架构无关的。

#### 原因二：同一 800-step 预算未必公平适配所有骨干

**证据等级：待验证假设。**

大骨干从零训练时，800 steps 可能不足，也可能在小数据上快速过拟合。现有跨骨干表更适合证明“结果不是普适的”，不能直接定位是生成方法还是训练预算导致差异。

### 3.7 完整乳腺图 CPM 极低

CBIS full-mammogram CPM 仅 `0.0193`，最高工作点敏感度仅 `0.0466`；INbreast CPM 仅 `0.0098`。

#### 原因

**证据等级：已确认。**

这是下游任务架构不匹配：

- 模型按 80×80 patch 分类训练；
- 整图滑窗产生大量相关正常候选；
- Small CNN 没有多尺度乳腺上下文；
- 极端高分尾部被非病灶窗口支配；
- patch CPM 的 FP/块不能直接转成 FP/full mammogram。

这个问题不能只靠改进合成图解决。如果论文要报告临床整图性能，需要单独建立检测型下游；这不会改变 ASCR 的生成主线。

### 3.8 Frozen test 相对 no-gradient 尚未显著

Repaired 相对 no-gradient：

- validation：`+0.0200`，5/5 seed，`p=0.0388`；
- frozen：`+0.0156`，4/5 seed，`p=0.1141`。

#### 原因

**证据等级：已确认到现象，原因较强支持。**

效应在 frozen test 中仍为正，但训练 seed 变异相对效应量较大。患者 bootstrap CI 不跨零，只说明固定 checkpoint 下结果不依赖少数患者，不能消除重新训练的不确定性。

增加 seed 可以提高估计精度，但不能提高模型本身。应先降低 rectification 和负样本采样对 seed 的敏感性，再增加 seed 做最终确认。

## 4. 不改变主线的模型改进

### 4.1 第一优先级：置信度控制的 rectification trust region

保留 Global、Local、逐步耦合和梯度 rectification，只修改更新规则。

当前更新近似为：

```text
update = step × guide_scale × gradient / mean(|gradient|)
```

由于除以活动区域的平均绝对梯度，原始梯度很小时仍可能得到固定量级的更新。旧 step=0.40 trace 中，不同 timestep 的平均更新几乎固定为 `0.60`，最大更新接近或超过 `1.0`。

建议改为：

```text
update = confidence_t
       × area_scale
       × step
       × gradient / robust_scale
```

并同时满足：

1. `robust_scale` 使用活动梯度的 p75 或 RMS，并设置上下限，避免极小梯度被放大；
2. 每步设置 mean-update 和 p99-update 双重上限；
3. `confidence_t` 随 `pred_x0` 可信度上升，在中后期逐渐增强；
4. 当 Global 与 Local 的高频方向不一致或 Local 响应超出真实 train 分位数时，降低更新；
5. support 外硬投影保持不变。

合理依据：

- step 0.40 降到 0.20 已证明缩小更新能够改善 CPM；
- 梯度项大多同向，主要问题是更新过强，不是普遍梯度冲突；
- 当前归一化会抹去梯度置信度，trust region 正好修复这一点；
- 该修改仍属于动态 score/gradient rectification，不改变论文主线。

注意：现有 `late_linear_decay` 实现按 `(t+1)/active_steps` 缩放，实际是早期较强、接近最终 x0 时减弱。它不等价于“随 x0 可信度增加的 late ramp-up”，不能用该候选的失败否定真正的置信度调度。

### 4.2 第二优先级：面积自适应 top-k 和 component-aware guide

保留 Local prior，但不要使用固定 5% top-k 处理所有病灶。

建议：

1. 启用已有的 `adaptive_topk`，阈值只用 CBIS train 真实病灶面积标定；
2. 将 coarse ROI 内的 Local high-pass component 提取为精细 guide；
3. 原始 ROI 只作为允许区域，精细 component mask 作为主要更新核心；
4. 增加轻量的 component-count/area quantile loss；
5. 保持 spill 和 outside-support 约束为硬门控。

合理依据：

- Repaired 的亮点面积只有 4.455，低于 Original 和 no-gradient；
- 固定稀疏 top-k 与 IoU/component recall 下降方向一致；
- 原始 ROI mask 粗，直接追求填满 mask 会制造伪影；
- 代码已经支持 area-adaptive top-k，属于小范围、可逆改动。

### 4.3 第三优先级：把固定 contrast target 改为 train-only 条件分布

当前所有病灶使用固定 `contrast_target=0.28`。建议根据背景密度、Local component area 和真实 train 病灶分位数生成条件目标：

```text
target_contrast =
    Q_real(lesion area bin, background density bin, sampled quantile)
```

并将目标裁剪到真实 train 的 p10–p90 或 p5–p95。

合理依据：

- contrast 是最强梯度分量之一；
- 固定目标容易形成统一的强亮度捷径；
- 条件分布能够保留不同背景中的病灶多样性；
- 只使用 CBIS train 标定，不泄漏 validation、frozen test 或 INbreast。

### 4.4 第四优先级：改善 Local prior，而不是继续强化 rectification

建议先改 Local 数据和采样，不立即更换 Local 网络：

1. 用真实 bright components 重新中心化 Local crop；
2. 按患者、component count、area 和 cluster span 分层采样；
3. rejection 保留 NN/memorization 门控，但避免只留下低 component-count 样本；
4. 每个形态分层设置最低 accepted yield；
5. 继续使用 DDPM1000，不回到已失败的 DDIM。

合理依据：

- Global 分支的频谱和 Laplacian 已较稳定；
- Local 分支仍有高频和形态偏差；
- rectification 的上限受 Local target 质量限制；
- 这仍然是在改进“局部病灶纹理流形”，没有偏离双流形主线。

### 4.5 第五优先级：降低 synthetic positive 对外部 FP 的影响

不直接追加 hard negatives，先做两个更干净的控制：

1. **Synthetic loss weight**：固定训练样本和 sampler，只比较 synthetic positive 权重 `0.25/0.5/1.0`；
2. **Source-balanced normalization/batching**：每个 positive half-batch 固定 real/synthetic 比例，避免不同 seed 下 synthetic exposure 和 BatchNorm 统计变化。

所有正负样本继续使用相同 photometric augmentation，禁止恢复 `gray_positive_strong_v1` 的类别依赖增强。

合理依据：

- 外部 FP 增加说明 synthetic cue 可能过强；
- 直接 HN 已多次失败；
- loss weighting 不改变生成模型，也不改变样本内容，能干净隔离 synthetic 强度；
- Small CNN 含四层 BatchNorm，来源组成变化可能影响统计量，固定来源比例能降低这一干扰。

### 4.6 整图任务单独升级下游，不改生成主线

若整图结果是论文必须项，建议将 ASCR 生成器冻结，单独构建：

1. 全卷积候选热图；
2. 80×80 局部纹理分支；
3. 256×256 或更大背景上下文分支；
4. 候选级 NMS/connected-component 聚合；
5. full-mammogram 正常尾部阈值校准。

ASCR 仍只负责合成增强。下游从 patch classifier 改成 context-aware detector，是任务适配，不是更换研究主线。

## 5. 推荐实验顺序

### 阶段 A：只修 rectification 更新

统一使用现有 66 个 locked pairs、CBIS validation-only、五个相同训练 seed。

比较四组：

1. No-gradient；
2. Repaired ASCR step=0.20；
3. Repaired + robust gradient scale + update cap；
4. Repaired + robust scale + confidence late ramp。

进入下一阶段的门槛：

- CPM 相对 no-gradient 的 95% CI 下界 > 0；
- CPM 不低于当前 repaired 超过 0.01；
- background MAE、edge MAE、SSIM 不劣于当前 repaired 预设容差；
- support 外 mean/max error 必须为 0；
- INbreast 不用于选择。

### 阶段 B：修位置和形态

只在阶段 A 胜者上比较：

1. 固定 top-k；
2. area-adaptive top-k；
3. adaptive top-k + component-aware guide；
4. 再加入 conditional contrast target。

联合门槛：

- CPM 不低于阶段 A 胜者超过 `−0.01`；
- component recall 不低于 0.92；
- spill 不高于 0.02；
- FRD 至少不劣于当前 repaired；
- high-pass p95 shift 明显低于 +8.95 SD；
- component count/area 向真实 train 分布移动。

### 阶段 C：降外部 FP

冻结生成样本，只比较 synthetic loss weight：

- 0.25；
- 0.50；
- 1.00。

先用 CBIS validation 的 sensitivity–FP 曲线选择，之后只做一次 frozen CBIS 和锁定 INbreast 转移。

门槛：

- frozen CBIS CPM 不低于当前 repaired 的非劣界值；
- INbreast CPM 不明显下降；
- INbreast mean FP/块相对当前 repaired 至少下降 0.5；
- 五 seed 中至少 4 个 FP 改善。

### 阶段 D：最终确认

只有 A–C 得到一个锁定候选后才运行：

1. 五 seed frozen CBIS；
2. 锁定 INbreast；
3. 患者级 bootstrap；
4. Repaired-current、no-gradient、Real-only 统一比较；
5. 如需提高统计功效，再增加训练 seed，而不是重新选择超参数。

## 6. 不建议继续的方向

1. 不再扩大普通 hard-negative 或 AI hard-negative 比例。
2. 不再继续 Paired-ASCR、NTIS 或 TSUS 作为当前主线替代。
3. 不以 FID 单独选择模型。
4. 不为了提高粗 ROI IoU 而强制填满整个 mask。
5. 不用 INbreast 或 frozen CBIS 调 rectification 超参数。
6. 不同时改 Local prior、rectification、downstream sampler 和 detector；否则无法判断增益来源。
7. 不把增加训练 seed 当成模型修复；它只能提高统计估计精度。

## 7. 最终建议

当前最值得做的新实验不是训练一个新生成架构，而是：

> 在现有 Repaired ASCR 上实现“置信度控制、带 trust region 的动态 rectification”，随后用 area-adaptive top-k 和 train-only conditional contrast 修复位置与分布偏差。

这条路线最符合现有证据：

- 保留已经被 validation 和 frozen test 支持的双先验动态耦合；
- 直接针对旧版倒退的已确认原因——固定归一化更新过强；
- 能同时解释并处理 FRD、IoU、高频偏移和外部 FP；
- 不依赖已经失败的 hard-negative、Paired-ASCR 或候选选择路线；
- 所有方法选择仍可限制在 CBIS train/validation，保持 frozen test 和 INbreast 的证据有效性。

