# Ensemble（resnet18 + densenet121）门控报告（seed-9201）

日期：2026-08-07 凌晨
状态：**✅ 通过门控——8/5 以来第一个净正结果**

## 1. 背景

骨干扫描（8/6 晚）发现无单一骨干同时赢两端：
- resnet18：外部最强（INbreast 0.978 / VinDr 0.920）但 CBIS 平庸（0.835）
- densenet121：CBIS 最强（0.897）但外部弱（VinDr 0.790）
- efficientnet_b0：INbreast 最强（0.980）但 CBIS 更弱（0.745）

错误互补 → ensemble。

## 2. 方法

- 同一候选网格（stride=32、nms=0.3、light 组件过滤、appearance+line 特征）
- **first_score = 0.5 × (sigmoid(logit_rn) + sigmoid(logit_dn))**
- HistGB reducer 在当前 run 候选上重训（patient_id SHA256 mod 10 < 6 分区）
- 其余协议与 v3 完全一致（seed-9201）

## 3. 结果（五点 CPM）

### first_x_histgb（特征 + reducer）

| 模型 | CBIS | INbreast | VinDr |
|---|---:|---:|---:|
| v3 Small CNN | 0.8335 | 0.8789 | 0.8852 |
| resnet18 | 0.8354 | 0.9779 | 0.9200 |
| densenet121 | 0.8967 | 0.8417 | 0.7896 |
| **ENSEMBLE** | **0.9139** | **0.9245** | 0.8783 |

### first_score（原始检测器）

| 模型 | CBIS | INbreast | VinDr |
|---|---:|---:|---:|
| v3 Small CNN | 0.7187 | 0.8123 | 0.8278 |
| **ENSEMBLE** | 0.8536 | 0.9765 | 0.8783 |

## 4. 门控判定

| 指标 | v3 | Ensemble | Δ | 判定 |
|---|---:|---:|---:|---|
| CBIS CPM | 0.8335 | **0.9139** | **+8.0pp** | ✅ 显著提升 |
| INbreast CPM | 0.8789 | 0.9245 | +4.6pp | ✅ 提升 |
| VinDr CPM | 0.8852 | 0.8783 | −0.7pp | ≈ 持平（非劣）|

**通过**：CBIS 大幅提升且外部非劣，无任何一端崩。

## 5. 结论

1. **Ensemble 是 8/5 以来第一个净正结果**——7 组失败后骨干升级轴给出实质提升。
2. 互补性完美兑现：CBIS 超越最强单骨干（densenet121 0.897 → 0.914）、
   INbreast 接近最强（resnet18 0.978 → 0.925）。
3. 原始检测器（first_score）也全面提升（CBIS 0.719→0.854）——非 reducer 效应。

## 6. 后续

- **5-seed 确认**（当前单 seed 9201）——必须验证 ensemble 不是 seed 效应。
- 若 5-seed 稳定，ensemble 成为论文最终模型（CBIS +8pp 是实质贡献）。
- 可尝试权重融合（非 0.5/0.5）或三骨干 ensemble（+efficientnet）。

## 7. 产物

- 脚本：/root/code/ascr/scripts/screen_candidate_ensemble.py
- 实验：/root/autodl-tmp/experiments/ascr/ascr-backbone-v1/candidate_screen/seed9201_ensemble_rn_dn/
- 代码：morphoref-pathA 分支 9a39fd4
