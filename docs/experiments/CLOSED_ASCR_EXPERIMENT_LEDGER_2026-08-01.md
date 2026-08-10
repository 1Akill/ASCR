# 已关闭 ASCR 实验删除总账

日期：2026-08-01
状态：43 个关闭实验根的内容与结论已固化；原始派生目录按用户要求删除

## 范围与保护边界

删除集合严格来自 `ascr/experiments/ascr_storage_roots.csv` 中状态为
`closed` 的 43 个根。删除前共计 2,329 个文件、226,640,282 字节
（216.141 MiB）。这些路径与 `final_provenance_v1` 和
`final_provenance_v2` 的逐文件清单交集均为 0。

以下七个根不在删除集合，并保持完整：

- 活动主线：`ascr-real-reference-distribution-v3`、
  `ascr-current-swa-matched-seeds-v1`、
  `ascr-candidate-fp-reducer-screen-v1`；
- 正式证据：`ascr-rectification-diagnosis-v1`、
  `ascr-mechanism-ablation-v1`、
  `ascr-constraint-leave-one-out-v1`、
  `ascr-no-sparse-hf-confirm-v1`。

逐根目的、终止结果、文件数和字节数见
`docs/tables/closed_ascr_deleted_roots_2026-08-01.csv`。源码、配置、Git
历史及本报告保留，但被删目录中的候选级表、内部 Markdown、派生图像和
checkpoint 不再保留。需要复现时必须从保留配置重新运行，不能从本地恢复。

## 固化的主要结论

### 分布、carrier 与样本扩展

- real-reference v3 仍是当前开发参考。v4--v9、随机 endpoint、blob
  isotropic、极端线投影及 128-pair 扩展均未形成稳定的跨数据集 Pareto
  替代。
- blob-isotropic v8 的五 seed CPM 为 CBIS `0.8802`、INbreast
  `0.8223`、VinDr `0.8831`；外部正常 FP 分别为 `2.0045` 和
  `5.7198`，没有优于 v3 的稳定误报--敏感度组合。
- real-reference adaptive v2 的 CPM 为 CBIS `0.8752`、INbreast
  `0.7431`、VinDr `0.8536`。虽然正常 FP 较低，但敏感度损失明显，随后
  被 v3 取代。
- 固定 carrier offset 的五 seed 结果存在数据集间方向变化，没有一个
  offset 同时稳定改善 CBIS、INbreast 和 VinDr。

### rectification 约束变体

- component-adaptive top-k 在单 seed 诊断中与 no-gradient 相同，低于
  `rect_step_020`。
- component coverage 相对 no-gradient 的五 seed CPM 差为 `+0.0161`，
  但相对 `rect_step_020` 为 `-0.00386`，95% CI
  `[-0.0170, 0.00929]`，不构成替代。
- component-wise guidance 低于 no-gradient；conditional contrast 与
  missing-component hinge 在诊断门控中均未超过 `rect_step_020`，后者还
  未通过位置控制门槛。
- mean-floor trust-region cap 相对 `rect_step_020` 的五 seed 差为
  `-0.00622`，95% CI `[-0.01725, 0.00481]`。第一版 trust-region 和
  mean-floor 版均作为有效负面机制诊断关闭。

### candidate reducer 与打分门控

- conservative gate 在 CBIS 上比 v3 高 `+0.00383` CPM，但 INbreast 和
  VinDr 正常 FP 比值分别为 `1.0456` 和 `1.0135`，未达到至少 15% 的
  外部 FP 降低要求，最终门控为 false。
- dual-scale gate 在 CBIS 上提高 `+0.00880` CPM，但 INbreast 和 VinDr
  CPM 分别下降 `-0.0271` 和 `-0.0104`，外部非劣门槛失败。
- image-relative gate 的变化很小，且 INbreast 正常 FP 上升；同样未达到
  15% 外部 FP 降低要求。
- candidate 标签审计显示严格的 core/center 规则会显著减少阳性候选。
  单 seed 中 any-overlap reducer CPM 为 `0.8794`，center-in-ROI 为
  `0.8775`，更严格规则约为 `0.826--0.832`；没有形成稳定的新标签协议。

### 外部误报修复

- source balancing `w100` 将 INbreast FP/评估块从 `5.9724` 降至
  `4.4082`，但 CPM 从 `0.6876` 降至 `0.6013`，属于不可接受的敏感度--
  误报交换。
- 第一版 factorial 因 sampler 没有真正应用 fresh augmentation 而无效。
  修正后的 factorial 中 balance-only 虽改善 clean 和 mean-stress CPM，
  但未通过 worst-stress FP 与 CPM 联合门控。
- negative-fresh 被 balance-only 支配；两版 bilateral consistency 分别
  出现 noise-positive/mean-stress 崩溃和 moving-anchor 崩溃。该方向关闭。

### 检测器与 FP-aware 分支

- 四代 FP-aware critic、hard-negative ranking、domain-invariant ranking 与
  prototype repulsion 均未通过质量和下游 Pareto 替代门控。
- mature-module screen 中确认的 sparse-HF-removed + SWA 已复制并固化到
  活动根 `ascr-current-swa-matched-seeds-v1`。原 screen 根不再是当前模型
  依赖，因此删除。
- spectral normalization 没有解决跨域 FP，保持关闭。

### 诊断性结果

- Utility-ASCR Gate A 的 mean utility Spearman 为 `-0.0545`，仅 1/3
  probe 方向为正，高 utility 组未降低正常尾部，结论为 STOP。
- ASCR--LeFusion 差距诊断显示 INbreast 上 LeFusion 在五个 FP 工作点的
  detection rate 高约 `4.36--5.59` 个百分点；VinDr 差距较小且随工作点
  变化。该分析只描述失败病例分布，没有产生可替换模型。

## 可复现入口

实验角色和终止结果由本总账、机器可读删除表、`CURRENT_STATUS.md`、
`registry.csv` 和 Git 历史共同保存。原先分散的负面支线报告已于
2026-08-04 在结论固化后退役，详见
`RETIRED_EXPERIMENT_DATA_LEDGER_2026-08-04.md`。

## 2026-08-04 源码与配置清退

在上述结果固化后，进一步删除了31个状态明确为 stopped/negative 的配置，
以及完整关闭的 NTIS、representation recovery、Utility-ASCR、Paired-ASCR
实现簇和只服务于已淘汰分布变体的独立脚本与测试。当前主线、冻结协议、
正式报告、机器可读实验结论和第三方SOTA适配均未删除。逐文件清单见
`docs/tables/closed_experiment_source_cleanup_2026-08-04.csv`。

## 2026-08-05 transition-state 分支关闭与产物清退

Residual transition v1--v5 均未形成对 real-reference distribution v3 的
可接受替代，整个分支关闭：

- v1 的五 seed CPM 为 `0.69673`，相对 parent 为 `+0.00276`，但差值
  95% CI `[-0.01011, 0.01564]` 未通过预设非劣门槛；
- v2 通过结构门控，但 seed 9201 CPM 为 `0.71073`，相对 parent
  `-0.00793`，单 seed 门控停止；
- 最近邻残差扩展 v3 的边界梯度 excess p95 为 `0.23311`，在检测器训练前
  停止；
- 离散调和延拓 v4 将该值降至 `0.17291`，仍高于 `0.10` 门槛，在检测器
  训练前停止；
- 调和--quintic v5 通过结构门控，边界梯度 excess p95 为 `0.07579`，但
  seed 9201 CPM 为 `0.70451`，相对 parent `-0.01415`，因此停止。

多个通过下游评估的 transition 版本均提高 `0.25--0.5 FP/image` 灵敏度，
同时降低 `1--2 FP/image` 灵敏度。v5 已排除边界不连续是主要原因；将病灶
相关残差扩展到原始 support 外本身会改变正样本空间分布。后续不再进行
transition 宽度、包络或延拓场变体。

在结论固化后，删除数据盘中的 `ascr-transition-state-v1` 至 `v5` 五个
实验根，包括生成图、下游 checkpoint、FROC 明细、结构审计行和中途失败的
调试生成目录。共删除3048个文件、41103409字节（精确逐目录数值见
`docs/tables/transition_state_cleanup_2026-08-05.csv`）。代码、测试、固定配置
以及 `ASCR_TRANSITION_STATE_V1_SCREEN.md` 至
`ASCR_TRANSITION_STATE_V5_SCREEN.md` 全部保留。删除的运行产物不能从本地
恢复，但可由保留配置重新生成。

## 2026-08-05 continuation 轨迹控制分支关闭与产物清退

完整切空间 continuation 控制线的全部子实验均未形成对 real-reference
distribution v3 的可接受替代，整个分支关闭：

- 12 对前提诊断 v1（随机切向探针）未通过稳定性门控：有效探针覆盖 83.3%
  （门槛 90%）、两组探针符号一致率 60%（门槛 80%）；失败主因是低维随机
  子空间估计方差过大，而非冲突不存在。
- 完整切空间诊断 v2 通过全部门槛：40/40 病例-时间点梯度有效，负余弦
  45%，Pareto 方向存在率 95%；证明冲突真实存在且随时间变化。
- 离散四锚点 joint-Pareto 修复 v1：38 个可修复点中接受 21 个（55.3%），
  均同时降低 Local/Global continuation loss，但 12/12 最终图像与 parent
  逐字节一致——单次小角度修正被后续扩散完全抹掉。
- 校准后持久传输 v2：解决终点抹除问题（8/12 病例产生 49 个 support 内
  像素变化、域外为 0），但连续双目标接受率 27.50%，低于预注册 50% 门槛。
- 可行性反馈相位 v3：接受率提升至 41.20%，仍低于 50%；分窗口显示
  t=150 在最小相位下仍只有 30.20%，说明锚点方向在长窗口内逐渐失效。
- 反向切向挽救审计：324 个拒绝行中负方向仅挽救 53 个（16.36%），低于
  20% 门槛；失败不是方向符号翻转，而是正确方向离开原锚点一维张成空间。
- 事件触发完整方向重估（最终审计）：4 个预锁定事件仅 1 个即时成功
  （25%），且该方向下一 timestep 即失效（寿命 0）；达到预定停止条件。

结论：某一时刻存在 Local/Global joint-Pareto 方向成立，但局部几何变化
过快，无法转化为稳定轨迹控制。离散修复、持久保持、积分相位、反馈相位、
正负切换、事件刷新六个子机制全部关闭，不再调整角度、拒绝次数、病例或
门槛，也不为该分支训练检测器。后续模型改进回到更直接的负载变量（最终
病灶分布、真实参考条件分布、假阳性形态），不再控制 continuation-loss
轨迹。

在结论固化后，删除数据盘中 `ascr-continuation-premise-v1`、
`ascr-continuation-full-tangent-v2`、`ascr-continuation-repair-v1`、
`ascr-continuation-persistent-v1/v2/v3`、`ascr-continuation-reverse-audit-v1`、
`ascr-continuation-event-refresh-audit-v1` 八个实验根，包括生成图、
continuation_diagnostic.csv 轨迹明细、探针/试算记录和中途调试产物。共删除
830 个文件、114477643 字节（精确逐目录数值见
`docs/tables/continuation_line_cleanup_2026-08-05.csv`）。代码、测试、固定
配置、8 份实验报告、6 份门控文档以及 13 份关键汇总文件
（`docs/tables/source_data/ascr_continuation_line_v1/`）全部保留。删除的
运行产物不能从本地恢复，但可由保留配置重新生成。
