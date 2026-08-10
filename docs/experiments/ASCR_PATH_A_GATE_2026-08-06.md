# 路径 A（形态条件化生成器）门控报告（seed-9201）

日期：2026-08-06
状态：**未通过门控，条件生成器轴关闭**

## 1. 设计与执行

给 Local DDPM（guided_diffusion）加 calc_type 类条件（class_cond=true, num_classes=5），
用带形态标注的 CBIS train local patch 重训 30000 步（val_loss 0.0139），
再按形态类别生成 200 个"真实背景 + mask 区域嵌入"的 composite 样本（5 类 × 40），
跑 seed-9201 下游门控。

- 条件生成器训练：30000 步，val_loss 0.0139，约 1h50m
- composite bank：200 样本（PLEO/AMORPHOUS/VASCULAR/PUNCTATE/OTHER 各 40）
- 背景池：CBIS 全局 train 正常 patch（3908 个）；mask 从 w_o_sparse_hf 取

## 2. 结果（五点 CPM）

| 指标 | v3 基线 | Path A | Δ |
|---|---:|---:|---:|
| CBIS CPM（histgb） | 0.8679 | 0.8526 | -1.53pp |
| INbreast CPM | 0.7191 | 0.6167 | -10.2pp |
| VinDr CPM | 0.8452 | 0.5322 | -31.3pp |
| INbreast FP | 0.932 | 2.656 | +2.8x |
| VinDr FP | 1.445 | 1.596 | +10% |

原始检测器分（first_score）：CBIS 0.5751 vs 0.7187（-14.4pp）。

训练集指标（patch 分类）：val_auc 0.9928、1%FPR sens 0.7925（v3 0.6321）、recall 0.972——**历史最佳**。

## 3. 机制结论

- **训练指标与检测指标彻底脱节**：patch 分类历史最佳，但滑窗 FROC 检测全面落后。
- **根因假设**：合成阳性的钙化严格居中（mask 区域在 patch 中心），而滑窗检测时
  钙化位置任意 → 检测器对"居中钙化"过拟合，位置偏移的钙化敏感度下降。
  这与 v3（composite 也居中但强度校准更接近真实分布）的差距来自
  Path A 的形态保真让"位置先验"学习得更强。
- 外部 FP 不降反升（INbreast 2.66 vs 0.93）进一步确认检测器判别边界偏移。

## 4. 决定

- 路径 A 关闭。至此 8/5-8/6 共 5 组实验（SPACR A1/A2/A3、MorphoRef v1/v2b、
  候选 B、路径 A）全部未通过 seed-9201 门控。
- **v3 静态混合仍是唯一有效结果线**（CBIS 87.64% ± LeFusion、外部敏感度最高、
  FP 高的净不赢状态不变）。

## 5. 产物

- 条件生成器：/root/autodl-tmp/dmgr-data/training/local-80-morph-cond-v1/checkpoints/step_0030000.pt
- composite bank：/root/autodl-tmp/dmgr-data/pathA-composite-bank-v2/（200 样本）
- 实验：/root/autodl-tmp/experiments/ascr/ascr-pathA-v2/
- 代码：morphoref-pathA 分支（331f1bb / 562ccd6 / a6c757a）
- 类映射：/root/autodl-tmp/dmgr-data/calc_type_class_map.json
