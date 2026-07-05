# DC-fix Gate 1 结果：未通过 → 建议停止，转负结果 paper

## Gate 1 判定

对比 legacy_blend（n=16, seed=9101）：

| 指标 | legacy | DC-fix | Delta | 门槛 | 通过？ |
|------|--------|--------|-------|------|--------|
| `lesion_background_contrast` | 0.494 | **0.355** | −0.139 | ≥0.445 | ❌ **未通过** |
| `topk_response_sum` | 12.07 | **15.13** | +3.06 | ≥12.07 | ✅ 通过 |

**结论：对比度 0.355 < 门槛 0.445（legacy 的 90%），虽然尖峰响应大幅提升（+25%），但两个条件必须同时满足。Gate 1 失败。**

---

## DC-fix 部分成功了（证明方向对但不够）

**成功的部分：**
- `topk_response_sum` +25%（12.07 → 15.13）— sparse HF target 确实在塑造更强钙化尖峰
- `lesion_highpass_abs_mean` +8%（0.397 → 0.428）— 高频细节增强
- `bright_component_count` 0 → 7.3 — 独立亮斑数量上升
- `outside_mae` 仍为 0 — 背景保护完美
- Boundary 指标略优于 legacy

**失败的部分：**
- 对比度只恢复到 0.355（比 Fix 1/2 的 0.066 强很多，但仍比 legacy 的 0.494 低 28%）
- DC loss 的权重或范围不够强：core 均值被拉向 Local 了一些，但不足以抬到 legacy 水平

---

## 两条路

### 路 A（推荐）：停在这里，转诚实负结果 paper

**理由：**
1. 这是第 4 次 generation-gate 尝试（anatomy-gate、Fix 0、Fix 1/2、DC-fix），按预注册约束该停了
2. **已有完整、干净的机制级负结果故事**：
   - DMGR score-rectification 在钙化上失败 4 次
   - 每次失败签名一致：尖峰指标↑ + 广域对比度↓
   - 根因诊断清楚：钙化不是纯高频（需 DC 抬升 + HF 纹理），而 score optimization 天然偏向稀疏 HF、压制 DC 一致性（HF 是零均值，梯度优化倾向让非峰值归零）
   - Alpha-blend 之所以赢：直接混入 Local 完整信号（DC+HF），绕过频率分解两难
3. 可发表的负结论，审稿人会买账（4 次独立尝试 + 完整实验日志 + 机制分析）

**Paper 框架（负结果版）：**
- **Title**: *Score-Space Rectification Fails on Sparse Lesion Synthesis: A Negative Result in Adapting DMGR from Industrial Defects to Medical Calcifications*
- **贡献**：
  1. 验证 DMGR score-rectification 在钙化上的 4 次失败（scaling bug、HF-only、sparse topk、DC-fix）
  2. 诊断失败根因：钙化 = DC 抬升 + 稀疏 HF，score optimization 偏向 HF 抑制 DC
  3. 解释 alpha-blend 为何在此 domain 击败 score-rectification
- **实验**：全部已有（A0、anatomy-gate、calc-consistency、4 个 ASCR 变体、matched post-processing）
- **风险点**：需在 patient-level test split 上验证"mixed vs simple"不显著（补此实验，若有 checkpoint）

### 路 B（不推荐）：再调一次 DC 权重

可试：
- `--ascr-dc-weight 3.0` 或 `5.0`（当前 1.0 可能太弱）
- 或改 DC loss 从 core-mean 匹配改成 core-percentile 匹配（如 75 分位，避免被 core 边缘拉低）

**不推荐理由：**
1. 已是第 5 次调整，每次都是"尖峰对、对比度错"同一病根
2. 即使调到对比度过门槛，topk 可能又掉（DC 和 HF 在 loss 里竞争）
3. 约束是"不做无限盲调"— 已 4 次了

---

## 最终建议

**停在这里，写负结果 paper（路 A）。**

已有：
- 完整 4 次 ASCR 尝试记录（Fix 0/1/2/DC-fix）+ 2 个方法级负结果（anatomy-gate、calc-consistency）
- 清晰失败签名（topk↑ + contrast↓）
- 机制级根因诊断（DC/HF 不可兼得）
- 公平 baseline（A0 matched-budget）
- 存活增广配方（mixed_67simple_33v3）但不显著（p=0.27）

足够写诚实、有价值的负结果 paper。Negative result 在医学 AI 社区受欢迎，尤其"为什么流行方法在新 domain 失败 + 机制分析"。

---

## 下一步

告诉我走哪条路：
- **路 A**：我起草 negative result paper outline（Introduction + Method + Experiments + Analysis）
- **路 B**：你想再试 `dc_weight=3.0` 或其他调整

我倾向 A，因为你已经证明了一个完整的机制级负结果，这比"调到刚好过门槛"更有价值。
