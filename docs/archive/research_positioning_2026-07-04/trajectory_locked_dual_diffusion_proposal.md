# 轨迹锁定双扩散病灶插入方法研究方案

> 归档说明：本 proposal 使用早期三方法结果和未执行的数据集计划，已被 canonical ASCR 实验、Paired-ASCR 协议和当前状态页取代。

## 一、研究目标与拟解决的关键问题

本研究面向乳腺钼靶病灶检测中的样本不足、病灶形态复杂以及假阳性控制困难等问题，拟构建一种基于双预训练扩散模型的病灶插入增强方法，在扩散采样过程中同时控制病灶核心形成、边界过渡与背景保持，从而生成更适合下游 lesion-level 检测训练的合成样本。与仅关注病灶区域视觉真实性的传统增强方法不同，本研究强调合成病灶在检测任务中的实际有效性，重点考察其对 lesion-level FROC、低假阳性区域 sensitivity 以及整体 CPM 的影响。

本研究拟解决的关键问题主要包括以下三个方面。第一，如何在保持乳腺整体解剖纹理和背景去噪轨迹稳定的前提下，将局部病灶目标有效插入到全局乳腺图像中，使生成结果既具有真实病灶形态，又不破坏正常组织结构。第二，如何在扩散采样过程中对病灶边界区域进行持续约束，避免仅在最终输出阶段进行简单边界平滑，从而减少病灶边界漂移及伪影传播。第三，如何评价和验证合成增强样本对下游检测任务的真实贡献，使方法优化目标从“生成看起来像病灶”进一步转向“生成对检测器有帮助、且不过度诱发假阳性”的病灶样本。

基于上述问题，本研究的总体目标是提出一种面向乳腺钼靶病灶增强的轨迹锁定双扩散病灶插入方法，系统分析病灶核心编辑、边界轨迹锁定和背景不变性之间的作用关系，并验证该机制是否能够为 lesion-level 检测提供更有效的增强数据支持。

## 二、方法概述与创新点

本文提出一种轨迹锁定双扩散病灶插入方法（Trajectory-Locked Dual Diffusion Lesion Insertion），其基本思想是在两个预训练扩散模型的基础上，将病灶增强建模为一个采样期受约束编辑过程。其中，Global DDPM 用于提供 `256 x 256` 乳腺 patch 的背景去噪轨迹，以保持正常乳腺解剖结构和整体纹理稳定；Local DDPM 用于提供 `80 x 80` 局部病灶 patch 的 `pred_x0` 目标，以刻画钙化或病灶核心的局部形态特征。在每个采样 timestep 下，首先由 Global DDPM 生成背景去噪轨迹，再由 Local DDPM 在相同 timestep 提供病灶局部目标，并将该目标对齐插入到全局 patch 的指定位置。随后，在病灶核心区域引入 ASCR（sampling-time rectification）机制，利用高频响应、亮点数量、均值强度、对比度以及 `x0` target 等联合约束，对 global `pred_x0` 进行局部梯度修正，以逐步形成符合病灶特征的核心结构。

在病灶核心生成之外，本文进一步对边界与背景区域施加显式约束。对于核心外侧的 boundary guard 区域，在每一步 posterior sample 之后执行 distance-weighted boundary trajectory lock，使边界区域按距离权重持续回拉至 background trajectory，从而抑制边界漂移和病灶外扩散。对于 support 外区域，则直接执行 hard restore，将其强制恢复到背景轨迹状态，确保非病灶区域保持不变。最终，该方法形成了“核心区可编辑、边界区受约束、背景区保持不变”的三区域病灶插入机制，并通过下游 lesion-level FROC 及假阳性行为评估合成增强效果。

本文的创新点主要体现在以下四个方面。

1. 提出一种 dual-DDPM 病灶插入框架，将全局乳腺背景轨迹建模与局部病灶目标建模解耦，并在统一采样过程中完成病灶插入。
2. 提出采样期 ASCR 核心校正机制，使病灶核心形成不再依赖简单覆盖或后处理拼接，而是在去噪轨迹中逐步完成。
3. 提出 distance-weighted boundary trajectory lock，在每一步 posterior sample 后持续约束边界区域，该设计比最终输出上的一次性边界平滑更强，也更符合扩散采样过程的动态特性。
4. 采用 lesion-level FROC 和 normal-region false positive 行为评价合成增强效果，使方法验证从单纯生成质量评估转向任务导向评估，更贴近乳腺病灶检测的实际目标。

## 三、技术路线图

本研究拟构建一种面向乳腺钼靶病灶增强的轨迹锁定双扩散病灶插入方法，通过双预训练扩散模型协同建模、采样期局部校正以及边界轨迹约束，实现病灶核心形成、边界平滑过渡与背景区域稳定保持的统一控制。整体技术路线如下。

### 1. 构建双扩散病灶插入框架

以预训练的 Global DDPM 作为全局乳腺背景建模器，在 `256 x 256` 全局 mammogram patch 上提供正常乳腺的去噪轨迹；以预训练的 Local DDPM 作为局部病灶先验提供器，在 `80 x 80` 局部 lesion patch 上提供病灶形态及亮点分布目标。两者在同一 diffusion timestep 下协同工作，从而将病灶增强问题转化为一个基于双扩散先验的采样期插入问题。

### 2. 设计采样期病灶核心校正机制

在每一步全局去噪采样过程中，利用 Local DDPM 预测得到局部病灶 `pred_x0`，并将其映射到 Global patch 的指定病灶位置。随后，在病灶核心区域对 Global `pred_x0` 执行 ASCR rectification，通过高频响应、亮点数量、核心均值、对比度以及 `x0` target 一致性等联合约束，对核心病灶进行局部梯度修正，使病灶结构在去噪轨迹中逐步形成，而非通过后处理覆盖或简单拼接获得。

### 3. 建立三区域受约束采样机制

根据病灶插入区域的空间属性，将目标区域划分为核心区、边界保护区和 support 外背景区。核心区允许执行病灶局部校正，用于形成病灶主体结构；边界保护区用于控制病灶与背景之间的过渡关系；support 外背景区则通过强约束保持背景不变。该三区域机制使病灶插入过程具备明确的结构分工，为后续机制分析和实验消融提供基础。

### 4. 提出轨迹级边界锁定策略

针对传统病灶合成方法容易在边界处产生漂移和伪影的问题，在每一步 posterior sample 后，对核心区周围的 boundary guard 区域施加 distance-weighted boundary trajectory lock，将其按照距离权重拉回到 background trajectory。该设计不是在最终输出上进行一次性平滑，而是在扩散采样全过程中持续约束边界演化，从而抑制病灶边缘异常扩散与局部纹理扭曲。

### 5. 实现背景区域硬恢复与不变性控制

对 support 外区域直接施加 hard restore，使该区域在每一步采样后强制恢复为背景轨迹状态，确保非病灶区域统计性质不被病灶插入过程破坏。该机制的目标不是作为主要创新点单独强调，而是作为方法设计中的必要约束，为下游检测任务中的假阳性控制提供稳定输入。

### 6. 面向下游检测任务进行有效性验证

将所生成的病灶插入样本用于乳腺病灶检测器训练，通过 lesion-level FROC、低假阳性区域 sensitivity、CPM 以及正常区域误检行为等指标，系统分析核心区校正、边界轨迹锁定和背景不变性对检测性能的影响，验证该方法在任务层面的有效性与局限性。

## 四、实验方案

为验证所提方法的有效性、稳定性及机制合理性，拟从数据设置、对比实验、消融实验和机制分析四个层面开展实验。

### 1. 数据集与任务设置

选用具有病灶级标注的乳腺钼靶数据集开展实验，优先考虑 FFDM 场景下带 lesion annotation 的公开数据集，如 `VinDr-Mammo` 及相似数据资源。实验任务定义为病灶检测，重点关注 lesion-level 检测性能，而非单纯图像生成质量。数据预处理采用与现有 Global / Local DDPM 训练和采样保持一致的 patch 方案，以保证生成模块和检测模块之间的数据接口一致。

### 2. 对比实验设置

对比组尽量贴近现有系统与已有结果，避免引入与当前模型结构无关的新 baseline。当前 proposal 需要区分“当前已稳定可复现主线”和“理想的机制消融线”。

当前已稳定可复现主线包括：

- `real_only`：仅使用真实训练集训练检测器，作为检测基线；
- `Non-diffusion insertion`：原 `simple_insert`，作为非扩散式病灶插入 baseline；
- `ASCR + trajectory-level boundary lock`：原 `v7a`，表示完整方法，即包含 ASCR 核心校正与 distance-weighted boundary trajectory lock 的轨迹锁定双扩散病灶插入方案。

理想的机制消融线仍然包括：

- `ASCR core-only`：原 `x0target_w5`，表示仅有核心 ASCR 校正、没有 trajectory-level boundary lock 的版本；
- `ASCR + final boundary blend`：原 `v3D`，表示具有最终边界处理但不包含距离加权轨迹级边界锁定的版本；

但由于 `ASCR core-only` 和 `ASCR + final boundary blend` 的历史 synthetic image assets 当前已缺失，本文现阶段的主结果表与主要结论将以三方法主线为准；这两条消融线只作为后续可补的机制验证目标保留。

### 2.1 当前已有结果

在继续做新实验之前，需要先把当前最关键的 downstream 结果明确写入 proposal，而不是只写“有改进”。当前已确认的小结如下：

| Method | Low-FP mean sensitivity | Overall CPM |
| --- | ---: | ---: |
| `real_only` | 0.3962 | 0.5457 |
| `Non-diffusion insertion` | 0.3748 | 0.5384 |
| `ASCR + trajectory-level boundary lock` | 0.3871 | 0.5429 |

这组结果说明：

- `real_only` 仍然是当前最强设置；
- `ASCR + trajectory-level boundary lock` 尚未超过 `real_only`；
- 但其已经优于 `Non-diffusion insertion`，因此值得继续做机制验证；
- 现阶段最合理的叙事不是“方法已经最优”，而是“ASCR + trajectory-level boundary lock 相对 non-diffusion baseline 在 low-FP 与 CPM 上有稳定增益，且没有明显恶化 normal-image false-positive 行为”。

### 3. 评价指标

主评价指标包括：

- lesion-level `FROC`
- `CPM`
- 低假阳性区域下的 sensitivity
- 每图假阳性数及正常区域误检行为

辅助指标包括：

- 病灶核心区域亮点响应与对比度统计
- 边界保护区纹理漂移或响应偏移
- support 外区域稳定性检查指标

其中，support 外区域误差为零主要用于验证实现符合设计，不作为主结论进行强调。

### 4. 消融实验设计

围绕现有模块开展与模型结构一致的消融分析，重点回答“性能变化来自哪里”而不是“是否堆了更多约束”。当前阶段不再继续改模型，优先做机制验证和论文叙事补强。需要明确的是：

- 当前已完整打通并可直接支撑主结论的是三方法主线：`real_only`、`Non-diffusion insertion`、`ASCR + trajectory-level boundary lock`。
- `ASCR core-only` 与 `ASCR + final boundary blend` 由于历史 synthetic images 缺失，暂时不再作为“当前同 protocol 可立即复现”的主结果行，而是保留为理想机制消融目标。

当前阶段的主要分析任务包括：

- 在三方法主线上比较 `Non-diffusion insertion` 与 `ASCR + trajectory-level boundary lock`，确认 low-FP 增益与 normal FP 行为是否可同时成立；
- 用现有辅助证据分析 `ASCR + trajectory-level boundary lock` 的 core、boundary 和 normal-region 行为；
- 将 `ASCR core-only` 与 `ASCR + final boundary blend` 的同 protocol 直接比较，明确降级为后续条件允许时再补的消融任务。
- 结合检测结果观察 core、boundary 和 outside 三个区域的行为差异，从而解释方法的性能变化来源。

### 4.1 机制验证主表

当前最关键的不是继续给 `ASCR + trajectory-level boundary lock` 调参，而是先汇总一张把“方法组件”和“检测收益”直接连起来的机制验证表。现阶段建议采用两层结构：

第一层为当前可直接支撑主结论的三方法主表：

| Method | Core contrast | Top-k response | Boundary MAE | Boundary Laplacian shift | Low-FP FROC | CPM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `real_only` | NA | NA | NA | NA | ... | ... |
| `Non-diffusion insertion` | ... | ... | ... | ... | ... | ... |
| `ASCR + trajectory-level boundary lock` | ... | ... | ... | ... | ... | ... |

第二层为条件允许时补齐的理想机制消融表：

| Method | Core contrast | Top-k response | Boundary MAE | Boundary Laplacian shift | Low-FP FROC | CPM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Non-diffusion insertion` | ... | ... | ... | ... | ... | ... |
| `ASCR core-only` | ... | ... | ... | ... | ... | ... |
| `ASCR + final boundary blend` | ... | ... | ... | ... | ... | ... |
| `ASCR + trajectory-level boundary lock` | ... | ... | ... | ... | ... | ... |

当前三方法主表的目标是回答：

1. `ASCR + trajectory-level boundary lock` 是否相对 `Non-diffusion insertion` 在 low-FP / CPM 上更优。
2. 这种增益是否在 normal-image false-positive rate 不明显变差的前提下成立。

而理想消融表的目标才是继续追问：

1. `ASCR + trajectory-level boundary lock` 相比 `ASCR + final boundary blend` 是否存在额外收益。
2. `ASCR core-only`、`ASCR + final boundary blend` 与完整方法之间的差异能否支撑更强的机制解释。

基于当前结果，需要明确的是：现有证据已经支持“`ASCR + trajectory-level boundary lock` 优于 non-diffusion baseline 且未明显恶化 normal FP”，但尚不足以支持“boundary drift 更低直接导致 low-FP 更好”这一更强机制链。

### 5. 机制验证与结果解释

机制验证重点不在于证明方法在所有设置下优于所有 baseline，而在于验证其关键设计是否有效。结合当前结果，预期可以重点分析以下问题：

- trajectory-level boundary lock 是否能够改善低假阳性区域的 sensitivity；
- 边界保护区的漂移抑制是否与 FROC 改善方向一致；
- 合成增强相比 `real_only` 仍存在何种差距，以及差距更可能来自样本筛选不足、分布漂移还是验证集规模限制。

### 5.1 Normal-region false positive 行为

proposal 中的 normal-region false positive 不应只停留在“outside_mae=0”，而应补成 detector 行为层面的分析。下一步建议固定统计以下指标：

- normal candidate count
- image-level false-positive rate
- detector score distribution on normal patches
- false-positive crop 的边界漂移和高频统计

该分析的目的不是证明背景外像素没有改动，而是证明：

> `ASCR + trajectory-level boundary lock` 没有明显增加正常乳腺区域误触发，或者至少其误触发行为比弱约束版本更可控。

### 5.2 Drift 分层实验

这是一个重要但需要保守解读的机制排查设置。对 `ASCR + trajectory-level boundary lock n128` 的每个合成样本计算一个 boundary drift score，例如：

```text
boundary_drift = boundary_mae + boundary_laplacian_abs_shift
```

然后将样本按 drift 分成三组：

- low-drift 64
- high-drift 64
- unfiltered 64

分别训练并评估 lesion-level FROC / CPM。

如果结果满足：

```text
low-drift trajectory-lock > unfiltered trajectory-lock > high-drift trajectory-lock
```

则可以建立较完整的机制链条：

```text
boundary/context drift 更低
→ normal FP 行为更稳定
→ low-FP FROC 更好
```

但基于当前已有实验，应当明确记录：现有 drift 分层结果并没有支持“boundary drift 更低 -> low-FP 更好”的单调链条。因此，drift 分层更适合作为反证性分析和机制排查，而不是当前主结论的直接支撑证据。

### 5.3 Held-out test 的冻结规则

held-out test 不应作为下一步立刻开始的大规模调参场。更合理的顺序是：

1. 先补齐 proposal 中的当前结果与机制验证设计；
2. 先完成机制验证主表、normal FP 行为统计、drift 分层实验；
3. 只有当上述证据链成立后，才冻结 protocol 跑 held-out test 一次。

最终 held-out test 需要固定：

- 方法：`ASCR + trajectory-level boundary lock`
- `synthetic_limit = 64`
- FP targets：`0.25, 0.5, 1.0, 2.0, 4.0`
- detector seeds：固定
- NMS / component filter：固定

test 上只做最终评估，不再继续调参数。

在结果表述上保持保守口径，即将方法定位为“机制成立、方向有效、但仍需进一步强化样本过滤与独立测试验证”的增强路线，而非直接宣称其已经超过纯真实数据训练方案。

## 五、预期结果与研究意义

### 1. 预期结果

本研究预期在以下几个方面取得结果。第一，在病灶合成层面，所提出方法能够在保持乳腺背景稳定的前提下，于目标区域内形成具有更合理高频亮点结构、更接近真实病灶对比度分布的病灶核心。第二，在边界控制层面，trajectory-level boundary lock 预期能够有效抑制病灶边缘区域的异常漂移与纹理扩散，使病灶与背景之间的过渡更加稳定，而不仅依赖最终输出阶段的边界平滑。第三，在任务层面，`ASCR + trajectory-level boundary lock` 预期相较于 `Non-diffusion insertion` 和弱约束版本，在低假阳性区域 sensitivity 及整体 `CPM` 上表现更优，从而说明轨迹级边界锁定与采样期核心校正对病灶增强具有实际价值。

同时，基于当前已有结果，本研究对实验结论的表述将保持谨慎。当前最合理的目标不是直接证明该方法已经超过 `real_only`，而是基于三方法主线明确证明：`ASCR + trajectory-level boundary lock` 相比 `Non-diffusion insertion` 在 low-FP 与 CPM 上具有稳定增益，且没有明显增加 normal-image false positives。这意味着本文的主要贡献不是证明“合成增强已经优于真实数据训练”，而是证明“在双扩散病灶插入框架下，trajectory-level boundary lock 可以作为一种有效的整体约束，使增强样本相对 non-diffusion baseline 更有利于低假阳性检测”。更细的 `core-only` / `final boundary blend` 消融则保留为后续可补的机制强化证据。

### 2. 研究意义

本研究的意义主要体现在方法学意义和应用意义两个层面。

在方法学层面，本文将乳腺病灶增强从静态插入、后处理拼接或最终阶段融合，转化为一个扩散采样过程中的受约束编辑问题，并在此基础上提出核心区、边界区和背景区三者协同控制的建模思路。这种“核心生成、边界锁定、背景保持”的分区约束框架，不仅有助于解释合成样本对检测器行为的影响，也为医学图像局部异常插入、病灶可控增强及类似的结构保真生成问题提供了一个可复用的技术范式。

在应用层面，乳腺钼靶检测中高质量病灶样本获取困难，且小病灶、高密度乳腺等场景对检测器训练尤为敏感。如果所提出方法能够在控制背景漂移和边界伪影的同时为检测器提供更有效的病灶增强样本，则有望缓解真实阳性样本不足带来的训练瓶颈，并为筛查场景中 lesion-level 检测性能的提升提供新的技术支撑。即使当前阶段方法尚未超过 `real_only`，只要其在合理 baseline 上表现出稳定的机制收益，就已经具备进一步扩展为更严格样本筛选和更大规模增强框架的价值。

## 六、可行性分析与研究基础

### 1. 模型基础已经具备

本研究不是从零开始设计一个新的端到端扩散模型，而是建立在现有双预训练扩散系统之上，具有明确且可复用的实现基础。当前系统已具备以下核心组件：

- 已训练完成的 Global DDPM，用于提供 `256 x 256` 全局乳腺背景去噪轨迹；
- 已训练完成的 Local DDPM，用于提供 `80 x 80` 局部病灶 `pred_x0` 目标；
- 已实现的 ASCR sampling-time rectification 入口与损失定义；
- 已实现的 boundary trajectory lock 与 support 外背景 hard restore 机制；
- 已完成三方法主线上的稳定结果，包括 `Non-diffusion insertion` 与 `ASCR + trajectory-level boundary lock` 的同 protocol downstream/FROC 对比。
- `ASCR core-only` 与 `ASCR + final boundary blend` 存在历史实验记录，但其对应的 synthetic image assets 当前不完整，因此暂不作为“当前同 protocol 可直接复现”的主结果行使用。

因此，本文研究重点不是“能否把系统搭起来”，而是“如何基于已有系统进行清晰建模、机制解释和任务验证”。这一点显著降低了研究的工程风险。

### 2. 方法结构清晰，便于消融和分析

当前方法具有天然清晰的模块划分，包括双扩散先验、核心区 ASCR 校正、边界轨迹锁定以及背景区域硬恢复。每个模块都有明确的功能定位，也对应着可操作的实验开关，因此非常适合开展系统性的消融实验和机制分析。例如，可以直接围绕是否引入 boundary trajectory lock、是否仅有核心区校正、是否采用非扩散病灶插入等设置进行分层比较。这种结构清晰、模块独立的特征，为研究结论的可解释性提供了基础。

### 3. 现有结果已提供初步可行性证据

根据当前验证结果，`ASCR + trajectory-level boundary lock` 相比 `Non-diffusion insertion` 在 low-FP mean sensitivity 和 overall `CPM` 上已有改进，而 `real_only` 仍保持最优设置。该结果虽然尚不足以支撑“合成增强优于真实数据训练”的强结论，但已经能够说明轨迹级边界锁定和采样期核心校正的组合具有实际效果，并非仅在生成层面带来外观变化。这一初步结果为后续围绕机制验证、drift filtering、样本筛选和独立测试验证继续推进研究提供了可行性支撑。

### 4. 数据与评估路径明确

本研究的输入形式、采样流程和检测评估指标均已明确，且与现有乳腺钼靶病灶检测任务相一致。病灶增强样本可以直接接入现有检测训练流程，评价指标采用 lesion-level `FROC`、低假阳性区域 sensitivity 和 `CPM`，不需要额外定义新的任务目标或复杂评价体系。这意味着研究能够以较低的额外工程成本持续推进，并形成较稳定的实验闭环。

### 5. 后续扩展方向明确

即使当前版本仍存在“合成增强弱于 `real_only`”这一现实限制，后续工作方向已经较为清楚，包括：

- 先完成三方法主表，明确 `trajectory-level boundary lock` 相对 `Non-diffusion insertion` 的 low-FP / CPM 增益与 normal FP 行为；
- 补齐 normal-region false positive 行为分析；
- 将 boundary-drift 分层结果作为机制排查而非主支撑证据；
- 在冻结 protocol 后，再进行一次 held-out 测试集验证；
- 针对小病灶和高密度乳腺场景开展更细粒度分析。

因此，本研究不仅具备当前阶段的实现可行性，也具备继续扩展和深化的研究空间。

## 七、小结

综上，本文拟研究的轨迹锁定双扩散病灶插入方法，建立在已有双预训练扩散模型和采样期约束编辑机制之上，能够较为系统地解决病灶核心形成、边界区域约束以及背景保持之间的协同问题。该方法的创新重点在于将乳腺病灶增强建模为扩散采样轨迹中的受约束局部编辑过程，并通过轨迹级边界锁定实现更强的边界控制。当前阶段的重点不是继续修改模型，而是基于三方法主线结果与 normal FP 行为分析，把 `ASCR + trajectory-level boundary lock` 收口为一条可辩护的主结论：它相对 non-diffusion insertion 在 low-FP 检测上更有效，且没有明显恶化正常区域误触发。尽管当前结果尚不足以证明合成增强超过纯真实数据训练，但已能够支持该研究路线具备明确的方法价值、实验基础和后续扩展潜力。
