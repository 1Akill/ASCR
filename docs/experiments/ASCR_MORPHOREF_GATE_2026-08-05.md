# MorphoRef 路径 B 门控报告（seed-9201）

日期：2026-08-05
状态：**未通过门控，纯生成图 bank 方案关闭**

## 1. 设计回顾

FP 形态诊断确认：v3 合成 bank 形态标注与生成内容脱节（VASCULAR area 2 vs 真实 35、PLEOMORPHIC 1 vs 2 成分）。
MorphoRef 路径 B：不改生成器，从 1024 个 Local DDPM 候选按真实 calc_type 形态特征分层筛选 132 样本，
构造形态分布对齐真实的 MorphoRef bank。

- 生成：`sample_medical.py` local DDPM step_0030000，1024 候选（22:13 完成）
- 筛选：`morphoref_select.py` 贪心按特征距离分层（VASCULAR 14/FLB 14/PLEOMORPHIC 40/...）
- v1：直接生成图（max-intensity med 0.812）
- v2b：全局线性强度匹配 v3 分布（med 0.667，形态保持 54%，整体分布对齐）

## 2. 结果（五点 CPM，seed 9201）

| 分支 | CBIS CPM | INbreast CPM | VinDr CPM | INbreast FP | VinDr FP |
|---|---:|---:|---:|---:|---:|
| v3 基线 | 0.8679 | 0.7191 | 0.8452 | 0.932 | 1.445 |
| MorphoRef v1 (raw) | 0.8000 | 0.4157 | 0.4609 | 0.605 | 0.887 |
| MorphoRef v2b (calib) | 0.7732 | 0.2588 | 0.3287 | 0.565 | 0.676 |

检测器原始分（first_score，无 reducer）：

| 分支 | CBIS | INbreast | VinDr |
|---|---:|---:|---:|
| v3 | 0.7187 | 0.8123 | 0.8278 |
| MorphoRef v1 | 0.5809 | 0.7221 | 0.7565 |
| MorphoRef v2b | 0.5502 | 0.5980 | 0.6730 |

训练集指标对比：

| 训练指标 | v3 | MorphoRef v1 | v2b |
|---|---:|---:|---:|
| val_auc | 0.9900 | 0.9922 | 0.9923 |
| 1% FPR sens | 0.6321 | 0.7264 | 0.7075 |
| 负类均概率 | 0.0815 | 0.0405 | 0.0330 |

## 3. 机制结论

- **训练指标好 ≠ 检测 CPM 好**：MorphoRef 在 patch 分类 val 上全面领先
  （auc +0.002、1%FPR sens +9pp、负类概率更低），但在滑窗 FROC 检测下全面落后。
- **根本差异**：v3 bank 是"真实乳腺背景 + 嵌入校准钙化"的 **composite**；
  MorphoRef bank 是**纯生成图**（无背景）。检测器在纯生成图上训练，
  学到"孤立亮斑"模板，在真实滑窗场景（钙化嵌在乳腺纹理中）识别力下降。
  → 外部 FP 降低（对孤立亮斑保守）但漏检增加（对背景钙化不敏感）。
- 强度校准（v2b）进一步压低信号，加剧漏检（v1 → v2b CBIS 0.80 → 0.77）。
- **纯生成图形态分层方案不成立**。若继续 MorphoRef，必须把筛选后的形态样本
  嵌回真实背景（composite），但这等价于重做 v3 管线，成本高且与已关闭分支重叠。

## 4. 决定

- MorphoRef 路径 B（纯生成图分层）关闭，不再调参/重试。
- 按计划执行候选 B：**形态频率重平衡采样**（不改生成，只改下游从 v3 bank
  采样阳性的形态权重，PLEOMORPHIC 加权、AMORPHOUS 降权）。
- 候选 B 低风险：v3 bank 是已验证的 composite，仅改采样权重。

## 5. 产物

- 候选：/root/autodl-tmp/dmgr-data/samples/local-80-filtered-ddpm1000-candidate-n1024-seed-4701-step-0030000/
- bank：/root/autodl-tmp/dmgr-data/morphoref-v1-bank(.csv)、morphoref-v2b-bank(.csv)
- 脚本：/root/code/ascr/scripts/morphoref_select.py、morphoref_calibrate_v2b.py、morphoref_train.sh
- 实验：/root/autodl-tmp/experiments/ascr/ascr-morphoref-v1/
- 代码分支：spacr-v1（b00aab0 提交了筛选/校准/训练脚本）
