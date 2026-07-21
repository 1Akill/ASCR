# DMGR / ASCR 工作区

这是乳腺摄影微钙化合成增强与检测项目的工作区入口。

## 首先阅读

1. [`CURRENT_STATUS.md`](CURRENT_STATUS.md)：唯一当前状态页，记录有效结果、停止路线和正在执行的工作。
2. [`DMGR/experiments/registry.csv`](DMGR/experiments/registry.csv)：判断实验是 canonical、supporting、exploratory、negative 还是 invalid。
3. [`docs/experiments/EXPERIMENT_LOG.md`](docs/experiments/EXPERIMENT_LOG.md)：Global、Local、ASCR 和下游实验的完整历史时间线。
4. [`docs/README.md`](docs/README.md)：论文定位、实验报告、协议、工程文档、文献审计和论文表格的分类索引。

## 目录

- [`DMGR/`](DMGR/README.md)：模型、训练、评估、配置、测试及第三方 SOTA 适配代码。
- [`docs/`](docs/README.md)：当前项目唯一的正式文档树。
- [`archive/research_runs/`](archive/research_runs/README.md)：IdeaSpark、Paper-Search 和 Scoop-Check 的原始运行记录。
- `archive/DMGR_legacy_20260705/`：已退出主线的早期 PCB/demo 资产。

## 路径约定

- `docs/` 是唯一正式文档树；`DMGR/docs/` 只保留迁移指针，不能作为第二套文档维护。
- `/root/autodl-tmp/` 保存 checkpoint、生成样本和正式评估等重型实验产物。
- `autodl-tmp/` 保存从正式产物中抽取的轻量 Git 快照，用于审计和复现；不要把它当作新的实验输出根。
- `DMGR/papers/` 是机器本地文献缓存，整目录不进入 Git；可引用的文献结论应写入 `docs/literature_audits/`。
- 密码、token 和机器配置不得写入项目文件；使用环境变量或 Git 忽略的本地 `.env` 文件。

不要根据输出目录名或历史文档中的“当前最佳”判断实验有效性。发生冲突时，优先级为 `CURRENT_STATUS.md`、`registry.csv`、正式实验报告、历史实验日志。
