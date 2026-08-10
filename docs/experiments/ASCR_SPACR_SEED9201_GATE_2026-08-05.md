# SPACR 实验报告（seed-9201 门控）

日期：2026-08-05
状态：**全部未通过预注册门控，SPACR 轴关闭**（呈现方式不变的极限结论）

## 1. 实验设计

SPACR（Strength-Paced Augmentation Curriculum）：固定 v3 合成 bank（66 对，component 0-4 = 0.05/0.10/0.25/0.50/s*），
训练 800 步分 4 个 200 步 phase，每个 phase 只从指定强度分量的合成池采样。零生成成本，训练期动态对照。

| 分支 | 调度 | 含义 |
|---|---|---|
| A1 | `0,1|2|3|4` | easy-to-hard（0.05/0.10→0.25→0.50→s*）|
| A2 | `4|3|2|0,1` | hard-to-easy（反序）|
| A3 | `2,3|0|4|1` | shuffled（边际相同、顺序打乱）|

协议与 v3 基线完全一致：Small CNN, BCE, 800 steps, SWA@640, batch 64, synthetic 4/batch, seed 9201, HistGB α=4 二阶段。

## 2. 结果（histgb 五点 CPM + 平均正常 FP）

| 分支 | CBIS CPM | INbreast CPM | VinDr CPM | INbreast FP | VinDr FP |
|---|---:|---:|---:|---:|---:|
| v3 基线 | 0.8679 | 0.7191 | 0.8452 | 0.932 | 1.445 |
| A1 easy→hard | 0.8660 | 0.8299 | 0.6017 | 4.930 | 2.845 |
| A2 hard→easy | 0.8756 | 0.5466 | 0.5009 | 2.631 | 1.499 |
| A3 shuffled | 0.8660 | 0.7054 | 0.6974 | 3.969 | 2.291 |

CBIS 0.25/0.5 FP 敏感度：

| 分支 | 0.25 FP | 0.5 FP |
|---|---:|---:|
| v3 基线 | 0.7321 | 0.8086 |
| A1 | 0.7225 | 0.8373 |
| A2 | 0.7608 | 0.8278 |
| A3 | 0.7129 | 0.8182 |

## 3. 门控判定（预注册标准）

1. A1 vs A0：0.25/0.5 FP 敏感度 +0.02 且 CBIS CPM 非劣 → **失败**（0.25 FP −0.96pp，外部 FP 恶化 5 倍）
2. A3 复现 <50% 的 A1 收益 → **失败**（A3 外部 FP 同样恶化 4 倍 → 收益来自机制而非调度）
3. A2 外部 CPM 崩盘（INbreast 0.55 / VinDr 0.50）→ 失败

## 4. 机制结论

- **A3（乱序、边际相同）复现了 A1 的 FP 恶化** → 问题不在"强度排序"，而在"分阶段子池"本身：
  训练早期只暴露部分强度分量，检测器对低/中对比结构的判别边界失衡，导致外部血管/线状/高频正常结构被大量误报。
- A2（hard→easy）CBIS CPM 最高，但以外部 CPM 崩盘为代价（过拟合 CBIS 高对比钙化）。
- **固定 v3 bank 的呈现方式是 presentation-invariant：静态混合（A0）是该轴极限**。SPACR 轴关闭，不再调参/重试。

## 5. 产物

- 代码：spacr-v1 分支（ba885e5），`--spacr-phase-components` 参数
- 训练：`/root/autodl-tmp/experiments/ascr/ascr-spacr-v1/downstream/seed9201_a{1,2,3}/`
- 评估：`/root/autodl-tmp/experiments/ascr/ascr-spacr-v1/candidate_screen/seed9201_a{1,2,3}/`
- 脚本：`/root/code/ascr/scripts/spacr_train_a{1,2,3}.sh`、`spacr_eval.sh`

## 6. 下一步

SPACR 关闭后回到主方向：MorphoRef（形态条件化真实参考分布）——FP 形态诊断已确认
合成 bank 形态标注与生成内容脱节（VASCULAR area 2 vs 35、PLEOMORPHIC 1 vs 2 成分），
下一步核查 Local DDPM 是否真正支持形态条件输入。
