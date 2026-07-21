# 最终计算成本与 provenance 审计（2026-07-20）

## 结论

三种方法已在同一批 66 个 locked pair、同一 Small CNN 五 seed × 800 steps 下完成成本与来源审计。ASCR 的原始训练和生成计时日志没有保留，因此相应字段不能从现有证据恢复；LeFusion 与 GCDM 的时间来自保留日志的文件系统起止时间。

## 计算成本

| 方法 | 推理参数 | 选定训练步数 | 选定模型 GPU-hours | 完整尝试 GPU-hours | 锁定推理 s/样本 | 峰值显存 | 下游额外成本 |
| --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| Repaired ASCR (step=0.20) | 59.4M | Global 50000 + Local 30000 | 不可恢复 | 不可恢复 | 不可恢复 | 不可恢复 | 5 models × 800 = 4000 steps |
| LeFusion 15k (RePaint 2×2) | 35.8M | 15000 | 3.96 | 3.97 | 64.56 | 不可恢复 | 5 models × 800 = 4000 steps |
| GCDM 5k (last finite) | 1286.5M | 5000 (planned 20000; nonfinite from step 5812) | 2.27 | 8.89 | 2.16 | 不可恢复 | 5 models × 800 = 4000 steps |

口径说明：

- 参数量是实际推理分支的 tensor element 数；GCDM 排除了重复 EMA shadow，LeFusion 排除了 diffusion/rotary buffers，ASCR 为 Global 与 Local 两个 UNet 之和。
- GPU-hours 等于单张 RTX 3090 的 wall-hours。GCDM 的完整尝试为发生数值发散的失败运行，不能解释为有效 20k 训练成本。
- 推理时间是 66 张锁定输出日志的端到端摊销时间，包含模型初始化和 I/O；ASCR 未保留同口径日志，不能公平补写。
- 三种方法的下游额外训练完全相同，均为五个 Small CNN、每个 800 optimizer steps；Small CNN 为 240,737 参数。
- 峰值显存没有同步采样日志，当前均标记为不可恢复。RTX 3090 容量 24 GiB 不是峰值显存。

## Provenance 审计

- 66/66 pair 顺序一致：`PASS`。
- 三种方法各 5 个 detector checkpoint：`PASS`。
- lock 中声明的 SHA256 全部匹配：`PASS`。
- 生成图像逐文件 SHA256 与各自 manifest 匹配：`PASS`。
- frozen CBIS、INbreast 配置和输入 manifest 已纳入索引：`PASS`。
- GCDM 与 LeFusion 上游 commit 均与锁文件匹配；本地适配源码已逐文件哈希：`PASS`。
- 当前 DMGR Git HEAD 为 `7a05cb2df8b4d3aadb879c0e1a0007aff6f438c2`；工作区 dirty=True，共 103 条状态记录。

完整机器可读产物见 `DMGR/experiments/final_provenance_v1/manifest.json`、`files.csv` 和 `environment.json`。工作区未提交状态是审计限制，但不会造成已锁定 checkpoint、manifest 和结果文件身份不明，因为这些文件均已单独哈希。

## 论文证据边界

本审计只证明输入、输出、checkpoint、配置和报告能够追溯，不改变实验有效性。Canonical 仍是 repaired ASCR `rect_step_020`；GCDM 5k 和 LeFusion 15k 仍是 supporting SOTA adaptation；GCDM 的 10k/15k/20k checkpoint 仍因非有限权重无效。
