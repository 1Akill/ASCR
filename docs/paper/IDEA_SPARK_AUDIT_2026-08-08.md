# idea-spark Novelty Audit — ASCR（2026-08-08）

> 执行：idea-spark skill（服务器 /root/.codex/skills/idea_spark，真实 5 阶段工作流）
> 完成阶段：Phase 0 文献检索（4 连接器、47 篇）→ Phase 0+ 全文抓取（9 篇）→ Phase 1 瓶颈识别
> Run 目录：/root/code/docs/research_runs/idea_run_ascr_novelty_20260808/

---

## 一、Phase 0 文献检索结果（实证：47 篇）

**核心发现：检索窗口（2024-2026）内不存在以下三项的任何组合：**
1. 把生成病灶**注入真实解剖背景**（所有相邻工作都是全图生成）
2. 合成病灶**强度校准**到真实病变统计
3. **检测器容量**对合成数据价值的依赖研究

**最接近的相邻工作（closest_adjacent）：**
- **MedDiffuseMix（43, 2026）**：saliency-aware 扩散增强——保留诊断证据靠 latent mixing，**不是**真实背景嵌入 + 强度校准
- DiffBoost（19, 2024, TMI）：text-guided 扩散增强——全图生成，无注入协议
- MAISI-v2（27, 2025）：region control 3D 合成——区域控制 ≠ 病灶注入

## 二、Phase 1 瓶颈诊断（方法论输出）

**领域共享假设（subtractive gap）**：所有相邻方法（19/27/43 + LeFusion/GCDM/MAM-E）都继承同一个祖先节点——**"必须全图合成"**。没有任何论文检验"是否只需合成病灶、保留真实背景"这一前提。

**方法谱系**：cut-and-paste 经典增强（n0）→ 全图 GAN 合成（n1）→ 全图扩散合成（n2: LeFusion/GCDM/MAM-E）→ 扩散数据增强（n3: DiffBoost/MedDiffuseMix）→ **ASCR 组合（真实背景 + 校准 + 检测器容量）落在谱系外，不是回归，是多 gap 闭合**。

## 三、对三个创新点的审计结论

| 创新点 | 文献定位 | 对应 ideation 模式 | 判定 |
|---|---|---|---|
| 1. 真实背景嵌入 | 检索窗口 0 重叠 | `structural_prior_encoding` | ✅ **成立**（最硬，直接攻击共享假设）|
| 2. 强度校准 | 检索窗口 0 重叠 | `structural_prior_encoding` / `controlled_diagnostic_design` | ⚠️ 成立但需防"工程 tweak"定性 |
| 3. 检测器容量放大差异 | 检索窗口 0 重叠 | `controlled_diagnostic_design` | ✅ 成立（方法论贡献）|

**模式饱和度诊断（Phase 1 输出）**：`assumption_audit_and_pivot`（质疑全图合成前提）在本领域 **untested**（count=1）——这是最强的 novelty 载体，恰好对应创新点 1 的实质动作。

## 四、风险预警（Phase 3.2 反模式视角预判）

1. **反模式检查**：已知 3 个 reject-favored 组合均含 `heterogeneous_decomposition`——我们的创新点**不触发**（无 heterogeneous_decomposition）。✅
2. **堆叠启发式风险**：创新点 1+2 若分开写，可能被看作"两个 stacked heuristics"。**建议合并为单一核心机制**："背景-病灶解耦生成 + 临床统计校准"（一个主张）。
3. **审稿必问**：与 MedDiffuseMix 的区分（最接近相邻）——必须补对比。
4. **单 seed**：9201 是审计对象，正式论文需 5-seed mean±std。

## 五、重框架建议（供论文定位）

- **主叙事** = subtractive gap：*"全图合成是未被质疑的假设——我们证明只需合成病灶、保留真实背景，并校准到临床统计"*（`assumption_audit_and_pivot`，untested 模式，novelty 最硬）
- **辅助贡献** = 检测器容量依赖评估协议（`controlled_diagnostic_design`，方法论）
- **目标**：MedIA / IEEE TMI 级别（方法 + 协议双贡献）

## 六、产物清单

- `phase0/lit_results.json`（47 篇原始检索）
- `phase0/lit_table.md`（模式标注表 + gap 信号）
- `phase0/fulltext_cache.json`（9 篇全文）
- `phase1/bottleneck.json`（瓶颈诊断 + 方法谱系）
