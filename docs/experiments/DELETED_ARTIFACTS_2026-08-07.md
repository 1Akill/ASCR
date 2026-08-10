# 已删除产物清单（2026-08-07 16:53）

用户确认删除以下已关闭实验线的数据产物（代码/配置均在 git 可恢复，数据可重跑生成）：

| # | 路径 | 大小 | 理由 |
|---|---|---|---|
| 1 | /root/autodl-tmp/experiments/ascr/ascr-strc-v1 | 3.3G | STRc 线关闭 |
| 2 | /root/autodl-tmp/experiments/baselines/gcdm | 8.1G | GCDM 原始生成物（已打包 sota）|
| 3 | /root/autodl-tmp/experiments/ascr/ascr-current-swa-matched-seeds-v1 | 336M | v3 之前旧版 |
| 4 | /root/autodl-tmp/experiments/ascr/ascr-rectification-diagnosis-v1 | 97M | 旧叙事（repaired）|
| 5 | /root/autodl-tmp/experiments/ascr/ascr-mechanism-ablation-v1 | 76M | 旧叙事 |
| 6 | /root/autodl-tmp/experiments/ascr/ascr-constraint-leave-one-out-v1 | 121M | 旧叙事 |
| 7 | /root/autodl-tmp/experiments/ascr/ascr-rccp-v1 | 48M | RCCP 关闭 |
| 8 | /root/autodl-tmp/experiments/ascr/ascr-residual-transport-*（4个）| 49M | 关闭 |
| 9 | /root/autodl-tmp/dmgr-data/pathA-composite-bank | 97M | 路径 A 关闭 |
| 10 | /root/autodl-tmp/dmgr-data/sota-cbis-v1 | 空 | 空目录 |
| 11 | /root/autodl-tmp/experiments/ascr/ascr-no-sparse-hf-confirm-v1 | 66M | 旧验证线 |
| 12 | /root/autodl-tmp/experiments/ascr/locked-candidate-full-mammogram-v1 | 103M | 压力测试已锁定 |

合计 ≈ 12.5G。保留：v3、backbone-v1、datasets、checkpoints、comparisons、envs。

## 追加（17:27）code 目录清理
| 13 | /root/code/docs/research_ideas/ascr_deep_think_2026-08-05/fp_morphology_diagnosis.csv | 211M | FP 形态诊断原始数据（31万行），仅诊断工具引用，论文不需要，git 已跟踪可恢复 |

## 追加（18:02）research_ideas 全删
| 14 | /root/code/docs/research_ideas/（7 个 idea 目录）| 3.7M | 想法探索痕迹（8/3-8/6），对应实验线全部已关闭，0 活跃引用 |

## 追加（18:04）旧论文产物全删（用户将重新跑）
| 15 | /root/code/docs/manuscript/（6 文件）| 80K | 7/24-7/31 旧草稿（repaired 叙事），0 引用，用户重新跑 |
| 16 | /root/code/docs/figures/（13M）| 13M | 旧图表（repaired/constraint 叙事）|
| 17 | /root/code/docs/tables/（73 文件）| 456K | 旧数据表（含 current/，基于旧协议）|
