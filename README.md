# DMGR / ASCR 工作区

这是乳腺摄影微钙化合成增强与检测项目的工作区入口。

## 首先阅读

1. [`CURRENT_STATUS.md`](CURRENT_STATUS.md)：唯一当前状态页，记录有效结果、停止路线和正在执行的工作。
2. [`ascr/experiments/registry.csv`](ascr/experiments/registry.csv)：判断实验是 canonical、supporting、exploratory、negative 还是 invalid。
3. [`docs/experiments/EXPERIMENT_LOG.md`](docs/experiments/EXPERIMENT_LOG.md)：Global、Local、ASCR 和下游实验的完整历史时间线。
4. [`docs/README.md`](docs/README.md)：论文定位、实验报告、协议、工程文档、文献审计和论文表格的分类索引。

## 目录

- [`ascr/`](ascr/README.md)：ASCR、共享训练/评估、配置和测试主工程。
- [`lefusion/`](lefusion/)：LeFusion 上游源码与本地适配。
- [`gcdm/`](gcdm/)：GCDM 上游源码与本地适配。
- [`tools/frd-score/`](tools/frd-score/)：生成质量评估工具，不属于对比模型。
- [`model_registry.csv`](model_registry.csv)：模型源码规范路径、角色和兼容入口。
- [`docs/`](docs/README.md)：当前项目唯一的正式文档树。
- [`docs/archive/research_runs/`](docs/archive/research_runs/README.md)：IdeaSpark、Paper-Search 和 Scoop-Check 的原始运行记录。
- [`docs/archive/research_positioning_2026-07-04/`](docs/archive/research_positioning_2026-07-04/)：早期研究定位与架构候选快照。

## 路径约定

- `docs/` 是唯一文档树，历史材料统一放在 `docs/archive/`。
- `/root/autodl-tmp/` 保存 checkpoint、生成样本和正式评估等重型实验产物。
- `/root/autodl-tmp/datasets/` 是 CBIS-DDSM、INbreast 和 VinDr-Mammo 的物理统一根；旧路径通过反向软链接兼容，布局说明见 [`docs/engineering/DATA_LAYOUT.md`](docs/engineering/DATA_LAYOUT.md)。
- 仓库内旧 `autodl-tmp/` 快照已在 2026-07-31 完成逐文件审计后退休；现行重型产物只使用 `/root/autodl-tmp/`。退休记录见 [`docs/engineering/STORAGE_CLEANUP_2026-07-31.md`](docs/engineering/STORAGE_CLEANUP_2026-07-31.md)。
- `/root/autodl-tmp/literature-cache/ascr/` 是机器本地文献缓存；可引用的文献结论应写入 `docs/literature_audits/`。
- 密码、token 和机器配置不得写入项目文件；使用环境变量或 Git 忽略的本地 `.env` 文件。

不要根据输出目录名或历史文档中的“当前最佳”判断实验有效性。发生冲突时，优先级为 `CURRENT_STATUS.md`、`registry.csv`、正式实验报告、历史实验日志。ASCR 数据根的活动、正式证据和关闭状态见 [`ascr/experiments/ascr_storage_roots.csv`](ascr/experiments/ascr_storage_roots.csv)。
