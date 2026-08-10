# 检测器骨干扫描报告（seed-9201）

日期：2026-08-06
状态：**首个正向信号——Small CNN 容量限制确认，骨干升级轴打开**

## 1. 背景

8/5-8/6 六组实验（SPACR/MorphoRef/候选B/路径A/A1/A2）全部失败后，发现
"训练指标与滑窗检测脱节"（Path A 训练 1%FPR sens 0.79 但滑窗 CBIS 0.575）。
本实验检验：**脱节是否由 Small CNN 容量限制导致**——换更强骨干。

## 2. 方法

v3 协议完全不变（66 合成阳性、seed-9201、HistGB α=4），仅替换检测器骨干：
- resnet18 / densenet121 / efficientnet_b0 / convnext_tiny
- 全部从零训练（weights=None），1 通道输入适配已内置

## 3. 结果（first_x_histgb 五点 CPM）

| 骨干 | CBIS | INbreast | VinDr | 训练 1%FPR sens |
|---|---:|---:|---:|---:|
| v3 Small CNN | 0.8335 | 0.8789 | 0.8852 | 0.632 |
| **resnet18** | 0.8354 | **0.9779** (+10pp) | **0.9200** (+3.5pp) | 0.991 |
| **densenet121** | **0.8967** (+6.3pp) | 0.8417 | 0.7896 | — |
| efficientnet_b0 | 0.7445 | 0.9804 (+10pp) | 0.8139 | 0.953 |
| convnext_tiny | —（欠拟合，跳过）| — | — | 0.396 |

原始检测器（first_score）：resnet18 INbreast 0.982 / VinDr 0.906；densenet121 CBIS 0.840。

## 4. 结论

1. **Small CNN 容量限制确认**：三个更强骨干都显著提升至少一个轴的检测 CPM
   （resnet18 外部 +10pp、densenet121 CBIS +6.3pp）。"训练-检测脱节"的根因
   主要是检测器容量，不是合成数据。
2. **v3 的 CBIS 0.8335 不是天花板**（densenet121 达 0.897）。
3. **无单一骨干同时赢两端**：resnet18/effnet 外部强、densenet121 CBIS 强
   ——错误互补，指向 ensemble。
4. **convnext_tiny 从零训 800 步欠拟合**（val_auc 0.88），需预训练或更多步数。

## 5. 下一步

- **Ensemble**：resnet18（外部）+ densenet121（CBIS）融合，利用互补性。
- 5-seed 确认（当前单 seed 9201）。
- 若 ensemble 同时赢两端，骨干升级成为 7 组失败后第一个可写进论文的正结果。

## 6. 产物

- 实验：/root/autodl-tmp/experiments/ascr/ascr-backbone-v1/
- 脚本：/root/code/ascr/scripts/run_backbone.sh
- 代码：morphoref-pathA 分支（a9e6024）
