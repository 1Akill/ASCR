# Step 1 — Decompose the Novelty

Timestamp: 2026-07-20 UTC

## Research problem

在乳腺摄影微钙化数据稀缺场景中，合成增强方法需要同时保持全局乳腺解剖结构、生成真实的局部病灶纹理、限制指定区域外污染，并证明这些性质能转化为患者互斥、冻结测试下的病灶检测收益。

## Claimed novelty

将病灶合成显式拆分为 Global 解剖拓扑先验与 Local 病灶纹理先验，在扩散采样轨迹中通过动态 gradient/score rectification 耦合两者，并对 support 外区域实施硬投影；用匹配的 no-gradient、single-prior 和 post-hoc 对照隔离动态耦合的贡献。

## Four axes

- **Problem framing**：输入为乳腺背景、目标病灶位置/掩膜和局部钙化先验；输出为保持背景解剖且在指定位置含微钙化簇的合成 patch；以生成性质和下游 FROC/CPM 联合评价。
- **Core mechanism**：独立 Global 与 Local 扩散先验在反向采样中联合运行，以多项可微目标产生归一化 rectification 更新，并在每步对 support 外像素硬投影回原背景。
- **Key insight**：解剖保持与病灶纹理真实位于不同但相关的生成流形；只做单模型条件生成或采样后粘贴无法显式控制两种轨迹之间的冲突，采样时的小步动态耦合可以改善任务效用。
- **Application domain**：乳腺摄影微钙化簇合成与 256×256 evaluation-patch 级检测；当前证据不扩展到完整乳腺摄影图临床检测或所有检测器骨干。
