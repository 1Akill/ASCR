# 已退役实验数据与文档总账 — 2026-08-04

## 目的

本总账记录第二阶段目录精简。删除对象均已被明确判定为 smoke、invalid、
negative、superseded 或已由当前锁定结果替代。删除前，实验结论已写入
`CURRENT_STATUS.md`、`ascr/experiments/registry.csv`、
`CLOSED_ASCR_EXPERIMENT_LEDGER_2026-08-01.md` 或本页。

本轮共退役 9,395 个文件，逻辑大小 492,636,082 bytes。逐路径记录见
`docs/tables/retired_experiment_data_cleanup_2026-08-04.csv`。

## 退役的数据根

| 数据根 | 状态与保留结论 |
| --- | --- |
| `archive/` | 旧验证、quicktest、smoke 和已替代 checkpoint；不属于当前证据，Git/source-lock 与既有清理报告保存其历史身份。 |
| `rectified/` | 旧 v3e 与 boundary-trajectory 可再生输出；已由当前 ASCR 结果替代。 |
| `locked-candidate-full-mammogram-v1-smoke/` | 仅为校准 smoke；正式压力测试仍保留在 `locked-candidate-full-mammogram-v1/`。 |
| `full-mammogram-evaluation-v1/` | 旧 patch-trained 整图边界实验。CBIS CPM：ASCR 0.0193、Real-only 0.0177，差值 0.0016，p=0.4542；INbreast 差值 0.0033，p=0.0949；最高工作点敏感度仍仅 0.0466/0.0324。已由新的 locked-candidate 压力测试替代。 |
| `paired-ascr-v1/` | 冻结 CBIS CPM 0.6014 对 ASCR 0.6061，非劣失败；INbreast 的敏感度增加伴随显著 FP 增加。该分支关闭。汇总结果仍在 `CURRENT_STATUS.md`、注册表和保留的 FROC 汇总中。 |
| `paired-ascr-bnlocked-v2/` | pair loss 未超过 lambda-zero 对照，机制门控失败。 |
| `ntis-v1/` | 分类器梯度 NTIS 对 66 个候选全部选择为零，结构性退化，未训练下游模型。 |
| `representation-sign-recovery-v1/` | 12 个候选中 3 个跨 fold Pareto-safe，但 normal-tail 排序跨 fold 反号，TSUS 门控停止。 |
| `repaired-ascr-backbone-confirmation-v1/` | ResNet-18 与 ConvNeXt-Tiny 两个预设确认门控均失败，不允许冻结或外部转移。 |

## 精简的文档

删除了 Paired-ASCR 旧文献审计、旧 research-positioning 草案、表格 archive、
已关闭协议、notebook 缓存、旧 archive 映射、三份重复的工作区清理审计，以及 13 份结论已进入
总账或当前状态页的旧支线报告。当前论文、图表、当前文献审计、正式结果报告、
机器可读表格和当前实验日志均保留。

## 明确保留边界

- 当前 real-reference v3、SWA、固定 reducer 与 STRC；
- 四个正式 ASCR 证据根；
- `locked-candidate-full-mammogram-v1` 正式压力测试；
- CBIS、INbreast、VinDr 数据与外部 checkpoint；
- LeFusion、GCDM 与固定二阶段比较；
- canonical augmentation/downstream 结果；
- 当前稿件、投稿图、当前表格、文献审计与 provenance v1/v2。

数据卷不受 Git 管理，因此本轮删除的数据文件不能通过普通 `git restore` 恢复；
可再生产物需重新运行保留的当前流程。仓库内被删除文档仍可由 Git 历史恢复。

## 追加退役：ASCR tail-gradient v1

`/root/autodl-tmp/experiments/ascr/ascr-tail-gradient-v1/` 已在完成 fit/calibration-only
证伪后退役。删除前共有 398 个文件、14,514,240 bytes。该单 seed 控制器在 12 个候选中
仅改善 5 个证书、降低 7 个证书，平均证书差为 -0.000044，并将正证书数由 1 降至 0。
完整结论保存在 `docs/experiments/ASCR_TAIL_GRADIENT_V1_SCREEN.md`，七个小型汇总与锁定元数据文件
保存在 `docs/tables/source_data/ascr_tail_gradient_v1/`。控制器权重、生成图、轨迹、候选张量、
real-batch 副本和逐任务响应均已删除，只能通过保留代码重新生成。
