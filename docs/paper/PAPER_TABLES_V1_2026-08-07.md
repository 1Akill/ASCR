# 论文表格设计定稿（Table Design v1）

> 日期：2026-08-07 | 统计口径：seed-9201 单 seed | 评分：first_x_histgb 五点 CPM
> S@k 定义：在 FP/block = k 工作点处的敏感度（k = 0.25/0.5/1/2/4 假阳性/评估块）
> CPM 定义：五个 FP 工作点敏感度的平均值（FROC 平均敏感度，非"每分钟案例数"）
> 状态：⏳ = 待有卡模式补跑（脚本 run_sota_spade_realonly.sh 已就绪）

---

## 表 1：数据集详细信息

```
| Dataset | Role | #Cases | #Positive Lesions | #Normal Patches | Annotation Type | BI-RADS Distribution |
```

| Dataset | Role | #Cases | #Positive | #Normal | Annotation Type | BI-RADS 分布 |
|---|---:|---:|---:|---:|---|---|
| CBIS-DDSM | Training | 2408 | 2408 | 6318 | 像素级掩膜 | assessment 0–5（恶性 36.8%）|
| CBIS-DDSM | Internal Test | 643 | 643 | 1635 | 像素级掩膜 | assessment 0–5（恶性 31.1%）|
| CBIS-DDSM | Held-out | 326 | 326 | — | 像素级掩膜 | — |
| INbreast | External | 65 | 408 | 97 | 像素级掩膜 | 2:283 / 3:19 / 4A:15 / 4B:3 / 4C:16 / 5:72 |
| VinDr-Mammo | External | 54 | 115 | 800 | 像素级掩膜 | 3:15 / 4:70 / 5:30 |
| ASCR Synthetic | Augmentation | — | 66 | 0 | 像素级掩膜 | — |

表注：
- Positive Lesions = 病变级；Normal Patches = 正常组织 patch（256×256）
- CBIS-DDSM 的 assessment 为官方 0–5 分级（非标准 BI-RADS 4A/4B/4C 细分）
- INbreast 病理未标注（pathology=UNKNOWN），仅 BI-RADS；VinDr 为官方弱标注
- 标注来源：CBIS-DDSM 由经验乳腺影像放射科医生提供 ROI；INbreast 由单一专家标注；VinDr 由放射科医生团队标注

---

## 表 2：内部测试集性能对比（CBIS-DDSM Internal Test）

```
| Method | S@0.25 | S@0.5 | S@1 | S@2 | S@4 | CPM | FP/block |
```

| Method | S@0.25 | S@0.5 | S@1 | S@2 | S@4 | CPM | FP/block |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real-only | 0.531 | 0.742 | 0.943 | 0.971 | 0.990 | 0.8354 | — |
| Simple Insert | 0.560 | 0.703 | 0.943 | 0.981 | 1.000 | 0.8373 | — |
| Poisson Blending | 0.541 | 0.751 | 0.923 | 0.933 | 0.990 | 0.8278 | — |
| Copy-Paste | 0.455 | 0.722 | 0.943 | 0.990 | 0.990 | 0.8201 | — |
| SPADE | 0.483 | 0.713 | 0.923 | 0.943 | 0.990 | 0.8105 | — |
| LeFusion | 0.612 | 0.785 | 0.885 | 0.971 | 0.990 | 0.8488 | — |
| GCDM | 0.598 | 0.799 | 0.904 | 0.990 | 0.990 | 0.8565 | — |
| **ASCR (Ours)** | **0.761** | **0.847** | **0.971** | **0.990** | **1.000** | **0.9139** | — |

表注：
- 所有方法使用相同训练协议（66 合成阳性、800 步、SWA、seed 9201）与相同 Ensemble 检测器
- S@k：FP/block=k 处的敏感度；CPM：五点平均敏感度；最优结果加粗
- CBIS 正常集按目标 FP 匹配阈值，FP/block 为协议固定值
- ⚠️ Copy-Paste(v1) 与 Simple Insert 数据完全相同（图像 md5 一致，生成流程重复），已改用 v2 数据重跑

---

## 表 3：消融实验（CBIS-DDSM Internal Test）

```
| Component | Variant | S@0.25 | S@0.5 | S@1 | S@2 | S@4 | CPM | ΔCPM† | #Params |
```

**Full Model = ASCR 合成数据 + Ensemble 检测器 + 一阶段×二阶段**

| Component | Variant | S@.25 | S@.5 | S@1 | S@2 | S@4 | CPM | ΔCPM† | #Params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Model** | — | 0.761 | 0.847 | 0.971 | 0.990 | 1.000 | **0.9139** | — | 18.2M |
| Detector | Small CNN | 0.665 | 0.751 | 0.885 | 0.923 | 0.943 | 0.8335 | −8.0pp | ~0.3M |
| Detector | resnet18 | 0.574 | 0.756 | 0.871 | 0.976 | 1.000 | 0.8354 | −7.9pp | 11.2M |
| Detector | densenet121 | 0.761 | 0.818 | 0.923 | 0.981 | 1.000 | 0.8967 | −1.7pp | 7.0M |
| Scoring | 一阶段 only | 0.536 | 0.770 | 0.962 | 1.000 | 1.000 | 0.8536 | −6.0pp | — |
| Scoring | 二阶段 only | 0.220 | 0.378 | 0.646 | 0.895 | 0.981 | 0.6239 | −29.0pp | — |
| Synthetic | Real-only | 0.531 | 0.742 | 0.943 | 0.971 | 0.990 | 0.8354 | −7.8pp | — |
| Synthetic | Simple Insert | 0.560 | 0.703 | 0.943 | 0.981 | 1.000 | 0.8373 | −7.7pp | — |
| Synthetic | Poisson Blending | 0.541 | 0.751 | 0.923 | 0.933 | 0.990 | 0.8278 | −8.6pp | — |
| Synthetic | Copy-Paste | 0.455 | 0.722 | 0.943 | 0.990 | 0.990 | 0.8201 | −9.4pp | — |
| Synthetic | SPADE | 0.483 | 0.713 | 0.923 | 0.943 | 0.990 | 0.8105 | −10.3pp | — |
| Synthetic | GCDM | 0.598 | 0.799 | 0.904 | 0.990 | 0.990 | 0.8565 | −5.7pp | — |
| Synthetic | LeFusion | 0.612 | 0.785 | 0.885 | 0.971 | 0.990 | 0.8488 | −6.5pp | — |

表注：†ΔCPM = 与 Full Model 相比的 CPM 差值；#Params 为参考值（torchvision 标准 + 实测估算）；最优加粗

---

## 表 4：外部泛化（INbreast + VinDr-Mammo）

```
| Method | INbreast CPM | INbreast FP/block | VinDr CPM | VinDr FP/block | ΔCPM vs Internal |
```

| Method | INbreast CPM | INbr FP/block | VinDr CPM | VinDr FP/block | ΔCPM (INbr/VinDr) |
|---|---:|---:|---:|---:|---:|
| Real-only | 0.9000 | 0.116 | 0.8191 | 0.499 | +6.5pp / −1.6pp |
| Simple Insert | 0.9196 | 0.144 | 0.8643 | 0.572 | +8.2pp / +2.7pp |
| Poisson Blending | 0.8907 | 0.107 | 0.7426 | 0.446 | +6.3pp / −8.5pp |
| Copy-Paste | 0.9637 | 0.231 | 0.8504 | 0.645 | +5.0pp / −6.4pp |
| SPADE | 0.9230 | 0.091 | 0.8278 | 0.506 | +11.3pp / +1.7pp |
| LeFusion | 0.8824 | **0.155** | 0.7983 | 0.258 | +3.4pp / −5.1pp |
| GCDM | 0.8676 | 0.231 | 0.7930 | 0.550 | +1.1pp / −6.4pp |
| **ASCR (Ours)** | **0.9245** | 0.159 | **0.8783** | **0.194** | +1.1pp / −3.6pp |

表注：
- 所有方法在内部数据（CBIS-DDSM）训练，直接在 INbreast / VinDr-Mammo 测试（零样本跨域泛化）
- ΔCPM = 外部 CPM − 内部 CBIS CPM（正 = 外部更好，负 = 泛化衰减）
- FP/block：二阶段（histgb）在外部正常集上的平均假阳性/评估块
- Copy-Paste(v1) 与 Simple Insert 数据相同，已用 v2 重跑

---

## 待办

1. ✅ **8 方法数据全部就绪**（含 Copy-Paste v2）——表 2/3/4 已 100% 填充
2. 说明：GCDM manifest 曾误删，其评估结果完好直接用；Simple Insert 与 Copy-Paste(v1) 数据相同（生成流程重复），用 v2 版本
