# 已关闭 ASCR 失败实验删除总账（2026-08-05）

日期：2026-08-05
状态：本日 7 个实验分支的产物已固化结论并按用户要求删除；
报告、源码、配置、Git 历史保留，删除的派生产物需要复现时从保留配置重新运行。

## 范围与保护边界

删除集合：

| 根 | 状态 | 内容 | 大小 |
|---|---|---|---|
| `experiments/ascr/ascr-spacr-v1` | closed | SPACR 强度课程训练+评估（A1/A2/A3） | 83 MiB |
| `experiments/ascr/ascr-morphoref-v1` | closed | MorphoRef 形态分层 bank 训练+评估（v1/v2b） | 55 MiB |
| `experiments/ascr/ascr-morph-rebalance-v1` | closed | 候选 B 形态频率重平衡训练+评估 | 28 MiB |
| `dmgr-data/morphoref-v1-bank` + `.csv` | closed | MorphoRef v1 筛选样本 | 540 KiB |
| `dmgr-data/morphoref-v2-bank.csv` | closed | MorphoRef v2 中间版本 manifest | 20 KiB |
| `dmgr-data/morphoref-v2b-bank` + `.csv` | closed | MorphoRef v2b 强度校准样本 | 540 KiB |
| `dmgr-data/samples/local-80-filtered-ddpm1000-candidate-n1024-seed-4701-step-0030000` | closed | 1024 候选生成 | 104 MiB |
| `dmgr-data/v3_bank_morph_weights.json` | closed | 候选 B 权重 | 1 KiB |
| `dmgr-data/samples/local_candidate_n1024_gen.log` | closed | 生成日志 | 1 KiB |

保留（不在删除集合）：

- 代码与配置：`/root/code/ascr`（spacr-v1 分支，6 个 commit）
- 报告：本文件 + 三份门控报告
- v3 基线一切产物（不在本次范围）

## 固化的主要结论

### SPACR（强度课程，seed-9201）

固定 v3 bank 按强度分量分 4 阶段呈现，A1 易→难 / A2 难→易 / A3 乱序。

| 分支 | CBIS CPM | INbreast FP | VinDr FP | 结论 |
|---|---:|---:|---:|---|
| v3 基线 | 0.8679 | 0.932 | 1.445 | 基准 |
| A1 easy→hard | 0.8660 | 4.930 | 2.845 | 外部 FP 恶化 5×，失败 |
| A2 hard→easy | 0.8756 | 2.631 | 1.499 | CBIS 最高但外部 CPM 崩（0.55/0.50） |
| A3 shuffled | 0.8660 | 3.969 | 2.291 | 外部 FP 恶化 4×，失败 |

机制：A3 复现 A1 的 FP 恶化 → 问题在"分阶段子池"机制而非排序；
固定 bank 呈现方式是 presentation-invariant，静态混合是极限。SPACR 轴关闭。

### MorphoRef（形态分层 bank，seed-9201）

从 1024 个 Local DDPM 候选按真实 calc_type 形态特征分层筛选 132 样本。

| 分支 | CBIS CPM | INbreast FP | VinDr FP | 结论 |
|---|---:|---:|---:|---|
| v1（raw 生成图） | 0.8000 | 0.605 | 0.887 | 外部 FP 降但 CPM 崩 |
| v2b（全局强度匹配） | 0.7732 | 0.565 | 0.676 | 更差 |

机制：纯生成图 vs v3 composite（真实背景+嵌入钙化）→ 检测器学到孤立亮斑
模板，在真实滑窗场景漏检背景中钙化。训练指标（val_auc 0.992）领先但检测
CPM 落后，训练指标 ≠ 检测性能。MorphoRef 路径 B 关闭。

### 候选 B（形态频率重平衡，seed-9201）

v3 composite bank 上按形态权重重采样合成阳性（PLEOMORPHIC 3.17× / AMORPHOUS 0.57×），
重平衡后形态分布精确匹配真实（PLEO 48.8% vs 48.1%）。

| 指标 | 候选 B | v3 基线 | 结论 |
|---|---:|---:|---|
| CBIS CPM | 0.8431 | 0.8679 | -2.5pp，接近但略超非劣下界 |
| INbreast CPM | 0.4167 | 0.7191 | 崩 |
| VinDr CPM | 0.4678 | 0.8452 | 崩 |
| INbreast FP | 0.757 | 0.932 | -19% |
| VinDr FP | 0.944 | 1.445 | -35% |

机制：外部 FP 降说明形态信号存在，但 v3 bank PLEOMORPHIC 仅 10 个样本，
重平衡后每个被采样 ~156 次/800 步 → 过拟合，外部 CPM 崩。候选 B 关闭。

### 总体结论

在 v3 固定 66 样本 bank 框架内，所有形态相关改动（分层生成/频率重平衡）
都能降低外部 FP 但都以敏感度为代价；样本数不足（PLEOMORPHIC 仅 10）是
根本限制。v3 静态混合仍是当前最优，且现为唯一有效结果线。

## 可复现入口

- 报告：`ASCR_SPACR_SEED9201_GATE_2026-08-05.md`、`ASCR_MORPHOREF_GATE_2026-08-05.md`、`ASCR_CANDIDATE_B_GATE_2026-08-05.md`
- 代码：`/root/code/ascr` spacr-v1 分支（ba885e5 / d0e2438 / b00aab0 / ecaad04 / fec7f81 / 6c44f73）
- 配置与原始 manifest：`/root/autodl-tmp/dmgr-data/ascr-real-reference-distribution-v3/manifest/`
