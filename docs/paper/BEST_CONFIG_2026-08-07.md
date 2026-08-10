# ASCR 项目 Best 配置存档（2026-08-07）

状态：**当前最优配置（seed-9201 为主参考，5-seed 已确认）**

---

## 1. 最终模型（论文配置）

**三层结构：ASCR v3 合成数据 + resnet18/densenet121 ensemble + HistGB reducer**

### 合成数据端（ASCR v3）
- **生成方法**：双 DDPM（global + local），多强度课程，norm_only 幅度校准
- **合成阳性**：66 个（real-reference conditional distribution v3）
- **manifest**：`/root/autodl-tmp/experiments/ascr/ascr-real-reference-distribution-v3/manifest/manifest.csv`
- **config**：`/root/code/ascr/confs/ascr_real_reference_distribution_v3.yml`

### 一阶段检测器（ensemble）
| 骨干 | 特点 | checkpoint 路径 |
|---|---|---|
| resnet18 | 外部敏感度强 | `<exp>/downstream/seed920X_backbone_resnet18/real_reference_distribution/model.pt` |
| densenet121 | CBIS 判别强 | `<exp>/downstream/seed920X_backbone_densenet121/real_reference_distribution/model.pt` |
| 融合 | first_score = 0.5×(sigmoid_rn + sigmoid_dn) | 同候选网格 |

`<exp> = /root/autodl-tmp/experiments/ascr/ascr-backbone-v1`

### 二阶段 reducer（HistGB）
- **特征**：13 个（appearance + line + first_logit）
- **alpha**：4（评分 = first_score × histgb⁴）
- **分区**：patient_id SHA256 mod 10 < 6 训练
- **实现**：`/root/code/ascr/scripts/screen_candidate_ensemble.py`

---

## 2. 训练协议（与 v3 一致）

| 参数 | 值 |
|---|---|
| model_seed | 9201-9205（变化）|
| sampler/augmentation_seed | 9101（固定）|
| image_size | 80 |
| steps | 800（SWA from 640）|
| batch_size | 64 |
| synthetic_limit | 66 |
| synthetic_positive_per_batch | 4 |
| source_balanced_batches | True |
| 从零训练 | weights=None（无预训练）|

---

## 3. 评估协议

- **数据集**：CBIS-DDSM（内部）、INbreast/VinDr（外部）
- **指标**：first_x_histgb 五点 CPM（0.25/0.5/1/2/4 FP/评估块）
- **阈值**：仅由 CBIS validation 正常块确定
- **评估产物**：`<exp>/candidate_screen/seed920X_ensemble_rn_dn/froc_metrics.csv`

---

## 4. 结果（5-seed）

| 指标 | v3（Small CNN）| Ensemble | Δ |
|---|---:|---:|---:|
| CBIS | 0.8239 ± 0.0078 | **0.8850 ± 0.0145** | +6.11pp |
| INbreast | 0.8465 ± 0.0539 | 0.8688 ± 0.0647 | +2.24pp |
| VinDr | 0.8880 ± 0.0234 | 0.8226 ± 0.0533 | −6.54pp |

**seed-9201 主参考**：CBIS 0.9139 / INbreast 0.9245 / VinDr 0.8783；FP（histgb）INbr 0.159 / VinDr 0.194

---

## 5. 关键脚本（清理后保留）

| 脚本 | 用途 |
|---|---|
| `scripts/train_downstream_patch_classifier.py` | 训练检测器（--model-arch resnet18/densenet121）|
| `scripts/screen_candidate_fp_reducer.py` | 单骨干评估 |
| `scripts/screen_candidate_ensemble.py` | **ensemble 评估（当前最佳）** |
| `scripts/run_backbone.sh` | 骨干训练入口 |
| `scripts/run_sota_seed9201.sh` | sota 对比（LeFusion/GCDM）|
| `scripts/recenter_v3.py` | A1 居中化（已关闭实验）|

---

## 6. 论文引用

- 对比表：`/root/code/docs/paper/model_comparison_tables_2026-08-07.md`
- 5-seed 报告：`/root/code/docs/experiments/ASCR_ENSEMBLE_5SEED_FINAL_2026-08-07.md`
- sota 对比：`/root/code/docs/experiments/ASCR_SOTA_5SEED_COMPARISON_2026-08-07.md`
- 论文表格/叙事：`/root/code/docs/paper/paper_final_tables_narrative.md`
