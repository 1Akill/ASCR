# Research Positioning v1

本目录是 2026-07-04 形成的研究定位与论文规划快照，用于追踪当时的判断依据，不再作为当前实验状态的来源。

后续项目已经完成 INbreast 外部验证、五 seed 核心比较、八种增强/生成方法对比，以及五种检测器骨干诊断。因此正文中的“当前缺失”“必须补”“当前最佳”等表述只代表文档日期时的状态。

当前来源优先级：

1. `../../DMGR/experiments/registry.csv`：实验有效性与 canonical/supporting/exploratory/negative/invalid 状态；
2. `../../EXPERIMENT_LOG.md` 顶部摘要：最新科学结论；
3. `../../DMGR/docs/ARCHITECTURE.md`：当前代码结构；
4. 本目录正文：历史问题定义、审计逻辑与论文设计思路。

截至 2026-07-12，最稳妥的定位是：ASCR 在 Small CNN 的 CBIS CPM 上领先多种传统与生成式基线，并保持接近最佳的 INbreast CPM，但误报较高，且优势并非对所有检测器骨干都一致。
