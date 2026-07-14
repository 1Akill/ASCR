# Paired-ASCR canonical 协议 v1

状态：v1、验证网格、锁定候选、冻结 CBIS 和 INbreast 评估均已完成。冻结 CBIS 非劣主终点失败；本协议保留用于复现，不得据此重新调参或重复打开冻结测试。

机器可读的锁定参数位于 `confs/paired_ascr_v1.yml`。最终锁定配置为 `epsilon=2/255`、`delta=0.10`、`lambda_pair=0.50`；冻结测试已经完成并封存。

## 1. 数据与评估边界

- 沿用现有 patient-disjoint CBIS train/validation/frozen-test 清单，不重新做 70/10/20 划分。
- CBIS train 用于训练生成器、探针检测器和下游检测器。
- CBIS validation 只用于选择 `epsilon`、`lambda_pair`、`delta` 和 checkpoint。
- 冻结 CBIS test 只在配置锁定后评估一次。
- INbreast 只作外部评估，不参与训练、超参数选择或阈值标定。
- 主评估单位是一个 256×256 evaluation patch。所有误报指标写作 `FP per 256×256 evaluation patch`。
- canonical CPM 固定为 0.25、0.5、1、2、4 FP/评估块处敏感度的均值。

Small CNN 是主实验。ResNet-18、DenseNet-121、EfficientNet-B0 和 ConvNeXt-Tiny 只能作为现有骨干诊断，不能称为五个不同检测器家族。

## 2. 配对图像定义

对每个 ASCR 合成样本保存 `x_base`、病灶 mask `M`、源正常背景 `x_source`、生成 seed、checkpoint、采样器状态和 manifest key。令 `R = dilate(M, 8) - M` 为 8 像素环带。

第一版 `x_low` 定义为环带内的受限特征反事实：

`x_low = clip(x_base + R * Delta, 0, 1)`。

约束如下：

- 病灶区逐像素不变：`x_low[M] == x_base[M]`。
- 环带外逐像素不变：`x_low[not R] == x_base[not R]`。
- `||Delta||_inf <= epsilon`，第一阶段验证网格为 `epsilon in {2, 4, 8}/255`。
- 使用一个仅在 CBIS train 上训练并冻结的 Small CNN probe 计算最后一张空间特征图。
- 对 `Delta` 做 10 步 projected gradient descent，步长 `epsilon/5`，最小化病灶向量与环带向量的余弦相似度。
- 每步投影回 `[-epsilon, epsilon]`，并重新复制病灶区与环带外像素，确保只有 `R` 改变。

该定义使第一版干预只改变环带像素，不改变病灶像素、远端解剖结构或生成随机性。冻结 probe 避免在构造反事实时使用验证或测试标签。

## 3. 第一版训练范围

当前下游流程使用预生成的合成样本，因此 v1 只更新检测器，不宣称联合更新生成器。每个 minibatch 同时读取 provenance key 相同的 `x_base/x_low`，两者共享完全相同的几何和光度增强参数。

在预测头前最后一张空间特征图上计算病灶向量 `l` 和环带向量 `p`：

`A = cosine(l, p)_low - cosine(l, p)_base`

`L_pair = max(0, A + delta)`

总损失为 `L = L_detection + lambda_pair * L_pair`。验证网格固定为：

- `delta in {0.01, 0.05, 0.10}`
- `lambda_pair in {0.01, 0.05, 0.10, 0.50}`
- `epsilon in {2, 4, 8}/255`

配置选择必须满足相对普通 ASCR 的验证 CPM 非劣：差值 95% CI 下界大于 `-0.02`。在满足非劣的配置中，选择固定普通 ASCR 验证阈值下 FP/评估块最低者；若并列，依次选择 `|A|` 更大、`lambda_pair` 更小、`epsilon` 更小者。

## 4. 必做检查

生成每对图像后自动验证：

- provenance key、seed、checkpoint 和 mask 哈希一致；
- 病灶区最大绝对像素差为 0；
- 环带外最大绝对像素差为 0；
- 没有 train/validation/test 患者交叉；
- probe 只使用 CBIS train；
- 验证选型不读取 INbreast 或冻结 CBIS test。

负对照为：在相同密度、投照位和乳房侧别内跨患者置换环带，同时保持病灶像素和环带外像素不变。负对照只在主配置锁定后运行。

## 5. 实现门禁

实现测试覆盖环带 mask、像素不变式、PGD 幅度上限、配对增强同步、feature hook、`L_pair` 梯度和 runner 的冻结测试门禁。CPU smoke 使用 8 对样本、2 个训练 step，并确认 8/8 配对的 probe lesion-ring cosine 均下降。下一门禁是单 seed validation；不得直接启动五 seed 冻结测试。

实现入口：

- `scripts/generate_paired_ascr_counterfactuals.py`：生成 ring-only `x_base/x_low` 配对和 provenance manifest。
- `scripts/train_paired_ascr.py`：训练 `paired_lambda0` 受控基线与 `paired_ascr`。
- `scripts/run_paired_ascr_experiment.py`：运行 CPU smoke 或单 seed 训练。
- `scripts/evaluate_paired_ascr_gate.py`：以 canonical ASCR 为正式基线，在验证集执行 CPM 非劣检验，并把 canonical ASCR 的 1 FP/块阈值固定应用到三组模型。
- `scripts/run_paired_ascr_grid.py`：运行锁定的 36 配置、5 seed 验证网格；每个 epsilon 只生成一次配对数据，已完成的中心配置自动复用。
- `dmgr_medical/paired_ascr.py`：环带构造、特征吸引、PGD、不变式与 pair loss。
- `dmgr_medical/downstream/paired.py`：配对数据读取和同步增强。

## 6. 当前运行门禁

中心配置 `epsilon=4/255`、`delta=0.05`、`lambda_pair=0.05` 已完成 5 seed validation。相对 canonical 普通 ASCR，Paired-ASCR CPM 从 `0.629736 +/- 0.017515` 提高到 `0.673281 +/- 0.014459`；配对差为 `+0.043546`，seed 级 95% CI 为 `[+0.019016, +0.068076]`，5/5 seed 获胜，`p=0.007879`。因此中心配置通过 `-0.02` 非劣门槛。

`paired_lambda0` 不是普通 ASCR：反事实图虽不产生 pair-loss 梯度，但仍进入同批前向传播并影响 Small CNN BatchNorm。它只作为配对损失的内部因果对照。正式非劣基线固定为 `augmentation_baselines_v1/ascr`。

在 canonical ASCR 验证集 1 FP/块的 seed-specific 阈值下，Paired-ASCR 的正常 FP/块为 `1.092339`，canonical ASCR 为 `1.000000`，均值差 `+0.092339`；该差值跨 seed 不稳定，95% CI 为 `[-0.244898, +0.429575]`。中心配置证明 CPM 可提升，但尚未证明误报下降。

当前门禁允许启动锁定验证网格。网格只使用 CBIS train/validation；完成配置选择以前不得读取冻结测试或 INbreast。网格选择完成且规则唯一确定候选后，才可更新 `grid_selection_complete`。

### 锁定网格结果

36 个配置、每配置 5 个 seed 已全部完成。36/36 配置的 CPM 差值 95% CI 下界均高于 `-0.02`。按预注册顺序唯一选择：

- `epsilon=2/255`
- `delta=0.10`
- `lambda_pair=0.50`

该配置验证 CPM 为 `0.648523 +/- 0.035481`，相对 canonical ASCR 的配对差为 `+0.018787`，95% CI `[-0.015939, +0.053513]`，4/5 seed 获胜，`p=0.2075`。固定 canonical ASCR 的 1 FP/块验证阈值后，正常 FP/块为 `0.921169`，比 canonical ASCR 低 `-0.078831`；该差值跨 seed 95% CI 为 `[-0.498059, +0.340398]`，`p=0.6292`，不能在验证集上声称已确认降低误报。固定阈值敏感度从 canonical ASCR 的 `0.736236` 降至 `0.661586`，差值 `-0.074650`，95% CI `[-0.224621, +0.075320]`。

该选择是验证集上的操作点权衡：在重新校准的 0.25 和 0.5 FP/块处敏感度分别比 canonical ASCR 高 `+0.0765` 和 `+0.0616`，在 1、2、4 FP/块处分别低 `-0.0330`、`-0.0068`、`-0.0044`。它通过预注册 CPM 非劣门槛并取得最低固定阈值 FP，但验证集选择偏差意味着所有改善都必须由一次冻结测试确认。

五个候选 checkpoint、输入 manifest、canonical 参考指标和选择脚本的 SHA-256 已写入 `/root/autodl-tmp/dmgr-data/reports/froc/paired_ascr_v1_locked_grid_val/selection_lock.json`。`grid_selection_complete=true`，冻结候选已锁定；冻结测试尚未执行。

### 冻结 CBIS 测试结论

锁定候选已完成唯一一次冻结 CBIS 测试。Paired-ASCR CPM 为 `0.601350 +/- 0.043813`，canonical ASCR 为 `0.606135 +/- 0.015945`；配对差为 `-0.004785`，95% CI `[-0.055091, +0.045521]`，3/5 seed 获胜，`p=0.8047`。由于 CI 下界低于 `-0.02`，主 CPM 终点未通过冻结非劣检验。

固定 canonical ASCR 验证阈值下，Paired-ASCR 正常 FP/块为 `0.873239`，ASCR 为 `0.964613`，差值 `-0.091373`，95% CI `[-0.448071, +0.265325]`，`p=0.5162`；敏感度同时从 `0.648466` 降至 `0.576074`，差值 `-0.072393`。不能声称确认降低误报。

分工作点看，Paired-ASCR 在 0.25 FP/块提高 `+0.044172`，5/5 seed 获胜，`p=0.000323`；0.5 FP/块提高 `+0.028221`，但在 1、2、4 FP/块分别下降 `-0.031902`、`-0.034356`、`-0.030061`。低 FP 信号可作为探索性机制证据，但不能覆盖预注册主终点失败。Paired-ASCR v1 到此停止，不再调参或重复冻结测试。

### INbreast 外部评估

锁定候选随后按 `external_use=evaluation_only` 在 INbreast 上评估。阈值仍只由 CBIS 验证正常块确定。Paired-ASCR 外部 CPM 为 `0.794314 +/- 0.030494`，canonical ASCR 为 `0.653431 +/- 0.080059`；配对差 `+0.140882`，95% CI `[+0.006680, +0.275085]`，5/5 seed 获胜，`p=0.043476`。

该敏感度提升伴随显著误报代价。在 CBIS 4 FP/块操作点，INbreast 正常块 FP/块从 canonical ASCR 的 `7.936082 +/- 1.280934` 增至 `10.777320 +/- 0.913916`；差值 `+2.841237`，95% CI `[+0.117529, +5.564946]`，5/5 seed 增加，`p=0.044284`。因此外部结果应表述为敏感度--误报权衡，不能表述为外部泛化全面改善，也不能推翻冻结 CBIS 主终点失败。
