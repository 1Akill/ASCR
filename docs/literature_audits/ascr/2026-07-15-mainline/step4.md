# 第 4 步——筛选高风险候选文献

时间：2026-07-15 UTC

共选出 6 篇候选文献。

1. **Blended Diffusion**——机制层面的最大威胁：在估计的干净图像上进行梯度引导，使用空间 mask，并在每个步骤恢复加噪后的源背景。
2. **Bi-Directional MS Lesion Filling and Synthesis**——具有相同的医学病灶插入设定，并显式采用 RePaint 式 mask 外保持。
3. **Test-time Generative Augmentation**——包含双去噪路径、医学图像、空间 mask，以及“保持与变化”之间的权衡目标。
4. **Lesion-Aware GenAI for Virtual CESM**——同属乳腺成像，并采用病灶局部目标与全局/背景一致性主张。
5. **Realistic Synthetic Microcalcification Clusters**——病灶类型和成像领域完全相同；机制看起来是模拟与插入，而非轨迹耦合，但领域重叠最大。
6. **RePaint**——mask 保持扩散修复的基础工作，后续医学病灶 repainting 直接采用了该方法。

其余文献要么只在应用领域重叠，要么只涉及通用扩散引导，要么属于检索产生的不相关假阳性结果。
