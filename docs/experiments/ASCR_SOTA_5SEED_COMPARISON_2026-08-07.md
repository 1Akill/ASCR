# 5-seed 三方对比最终报告（ASCR vs LeFusion vs GCDM，ensemble 检测器）

日期：2026-08-07 14:48
状态：✅ 全部完成

## 1. 协议

- 检测器：resnet18 + densenet121 ensemble（first_score = 0.5×(sig_rn+sig_dn)）
- 二阶段：HistGB reducer（13 特征，alpha=4），patient_id SHA256 mod 10 < 6 分区
- 5 seeds：9201-9205（model_seed 变，sampler/aug 9101）
- 每种方法用各自 66 合成阳性（同 synthetic_limit）
- 评分：first_x_histgb 五点 CPM（0.25/0.5/1/2/4 FP）

## 2. 结果（first_x_histgb 五点 CPM，mean ± std）

| 方法 | CBIS | INbreast | VinDr |
|---|---:|---:|---:|
| **ASCR** | **0.8850 ± 0.0145** | 0.8688 ± 0.0647 | 0.8226 ± 0.0533 |
| LeFusion | 0.8645 ± 0.0103 | 0.8409 ± 0.0460 | 0.7868 ± 0.0454 |
| GCDM | 0.8467 ± 0.0098 | **0.9315 ± 0.0340** | **0.8553 ± 0.0344** |

## 3. 逐 seed（CBIS）

| seed | ASCR | LeFusion | GCDM |
|---|---:|---:|---:|
| 9201 | 0.9139 | 0.8488 | 0.8565 |
| 9202 | 0.8775 | 0.8565 | 0.8507 |
| 9203 | 0.8775 | 0.8679 | 0.8402 |
| 9204 | 0.8804 | 0.8756 | 0.8416 |
| 9205 | 0.8756 | 0.8737 | 0.8445 |

## 4. 结论

1. **CBIS（主指标）**：ASCR 全面领先——vs LeFusion +2.05pp、vs GCDM +3.83pp。
   对比 Small CNN 时代（ASCR 87.64 vs LeFusion 87.71 持平），强检测器
   放大了合成数据质量差异，ASCR 数据（真实背景 + 强度校准）质量最高。
2. **外部 trade-off**：GCDM 外部最强（INbreast 0.93/VinDr 0.86）但 CBIS 最弱
   （0.847，-3.8pp）；ASCR 外部中等但 CBIS 最强；LeFusion 全面中等。
3. **ASCR 是唯一"CBIS 最优 + 外部不崩"的方法**——三项均 ≥ LeFusion，
   且 CBIS 大幅领先 GCDM。
4. 论文需说明：CBIS 是核心指标（真实标注），外部数据集（INbreast/VinDr
   弱标注）的敏感度 trade-off 需在 limitation 讨论。

## 5. 产物

- 评估结果：/root/autodl-tmp/experiments/ascr/ascr-backbone-v1/candidate_screen/
  - seed920X_ensemble_rn_dn/（ASCR）
  - sota_lefusion_seed920X_ensemble_rn_dn/
  - sota_gcdm_seed920X_ensemble_rn_dn/
- 汇总日志：/root/autodl-tmp/experiments/ascr/ascr-backbone-v1/5seed_sota_parallel.log
