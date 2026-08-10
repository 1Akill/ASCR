# 候选 B 形态频率重平衡门控报告（seed-9201）

日期：2026-08-05
状态：**未通过门控，形态频率重平衡轴关闭**

## 设计

候选 B：在 v3 composite bank（66 样本）上不改生成，只改下游训练时合成阳性的采样权重，
使形态频率匹配真实分布（PLEOMORPHIC 权重 3.17 加权、AMORPHOUS 0.57 降权）。
零生成成本，仅训练期采样改动。

- 实现：MorphRebalanceBatchSampler（torch.multinomial 按形态权重有放回采样）
- 验证：重平衡后 PLEOMORPHIC 48.8% vs 真实 48.1%、AMORPHOUS 19.9% vs 20.0%（精确匹配）
- 代码：fec7f81

## 结果（histgb 五点 CPM）

| 分支 | CBIS | INbreast | VinDr | INbreast FP | VinDr FP |
|---|---:|---:|---:|---:|---:|
| v3 基线 | 0.8679 | 0.7191 | 0.8452 | 0.932 | 1.445 |
| 候选 B 重平衡 | 0.8431 | 0.4167 | 0.4678 | 0.757 | 0.944 |

检测器原始分（first_score）：CBIS 0.6440 vs 0.7187（降 7.5pp）。

## 机制结论

- 外部 FP 降（INbreast -19%、VinDr -35%）说明形态重平衡方向有信号，
  但以敏感度为代价。
- CBIS CPM 降 2.5pp（非劣下界 -0.005 略超），外部 CPM 崩（INbreast 0.42、VinDr 0.47）。
- PLEOMORPHIC 权重 3.17 导致这 10 个样本被高频重复采样（过拟合），
  而其他形态样本被降权（欠采样）。bank 里 PLEOMORPHIC 只有 10 个，
  重平衡后每个 PLEOMORPHIC 样本被采样 ~156 次/800 步，远超合理范围。
- **形态频率重平衡的根本限制**：v3 bank 各形态样本数太少
  （PLEOMORPHIC 10、COARSE 0、EGGSHELL 0），重平衡无法在不重复采样的前提下
  匹配真实分布。需要更大的形态覆盖 bank，但这又回到 MorphoRef 的生成质量问题。

## 决定

- 候选 B 关闭。形态频率重平衡在当前 66 样本 bank 上不可行
  （样本数不足以支撑无重复的重平衡采样）。
- 今日四个分支（SPACR A1/A2/A3、MorphoRef v1/v2b、候选 B）全部未通过 seed-9201 门控。
- 整体结论：在 v3 固定 bank 框架内，所有形态相关改动的边际收益都被
  样本数不足/生成质量限制/敏感度代价抵消。v3 静态混合仍是当前最优。

## 产物

- 权重：/root/autodl-tmp/dmgr-data/v3_bank_morph_weights.json
- 脚本：/root/code/ascr/scripts/morph_rebalance_train.sh
- 实验：/root/autodl-tmp/experiments/ascr/ascr-morph-rebalance-v1/
- 代码：spacr-v1 分支 fec7f81
