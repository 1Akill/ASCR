# Paired-ASCR BN-locked 机制诊断 v2

状态：五 seed validation 诊断完成并触发停止条件。v1 已封存，本协议没有重新评估冻结 CBIS test 或 INbreast。

## 1. 诊断问题

v1 将 `base` 与 `low` 合并前向。即使 `lambda_pair=0`，`low` 也会进入 Small CNN 的 BatchNorm batch statistics，因此 v1 的 lambda-zero 组不是普通 ASCR 的干净对照。

v2 分两次前向：

1. `base` 在训练模式下前向，更新 BatchNorm running mean/variance，并产生 detection loss。
2. `low` 单独前向，仅把 `_BatchNorm` 模块临时切到 evaluation mode，使用已存统计量且不更新 running statistics。
3. `low` 前向不使用 `torch.no_grad()`，pair loss 保留到检测器参数的梯度。
4. low 前向结束后恢复每个 BatchNorm 模块原来的 training 状态。

## 2. 锁定范围

- 只运行 Small CNN、`epsilon=4/255`、`delta=0.05`、`lambda=0.05`。
- 条件固定为 `paired_lambda0_bnlocked` 和 `paired_ascr_bnlocked`。
- seeds 固定为 9201--9205，每个模型 800 steps。
- 只使用 CBIS train/validation；不运行完整参数网格。
- v2 lambda-zero 与 canonical 数据加载和随机增强轨迹并非严格相同，因此只检查接近程度，不声明数值等价。

## 3. 继续条件

只有以下条件同时满足，才设计后续确认实验：

- lambda-zero BN-locked 与 canonical ASCR 的验证结果接近；
- Paired-ASCR 相对 canonical ASCR 的 seed 级 CPM 差值 95% CI 下界大于 `-0.02`；
- 固定 canonical ASCR validation 阈值后，FP/256×256 evaluation patch 没有明显增加。

v1 已经使用冻结 CBIS test 和 INbreast。二者不能再作为 v2 的独立最终确认集。若 v2 通过机制门禁，必须预锁定新的外部数据集或新的独立评估设计。

## 4. 诊断结果与停止决定

- canonical ASCR CPM：`0.629736`。
- lambda-zero BN-locked CPM：`0.670918`；相对 canonical 差值 `+0.041182`，95% CI `[+0.014084,+0.068279]`。
- Paired-ASCR BN-locked CPM：`0.666314`；相对 canonical 差值 `+0.036579`，95% CI `[+0.018535,+0.054622]`。
- Paired-ASCR 相对 lambda-zero 差值：`-0.004603`，95% CI `[-0.021103,+0.011896]`，pair loss 没有带来确认收益。
- 固定 canonical 阈值后，normal FP/patch 从 `1.000000` 增至 `2.181452`。该差异跨 seed 异质且不显著，但不能满足“没有明显 FP 增加”的继续条件。

因此 v2 作为负面机制诊断停止。不得启动完整网格、跨骨干实验、冻结 CBIS 重测或 INbreast 重测。

## 5. 实现入口

- `dmgr_medical/paired_ascr.py`：`freeze_batchnorm_stats` 上下文管理器。
- `scripts/train_paired_ascr.py`：分离 base/low 前向和 `--low-branch-bn-mode bn_locked`。
- `scripts/run_paired_ascr_bnlocked_diagnostic.py`：2-step CPU smoke 与中心配置五 seed 训练。
- `confs/paired_ascr_bnlocked_v2.yml`：机器可读协议和门禁状态。
