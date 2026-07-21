# AI 伪影 hard-negative 后续协议

状态：冻结。现有 19 样本直接追加实验和 1/32 低比例实验均为 negative，不再扩展到其他骨干。

## 目标

只有在人工复核得到更大的训练集伪影池后，才重新评估 hard-negative。比例选择只使用 CBIS 训练和验证数据。冻结 CBIS 测试集在候选筛选、比例选择、早停和故障排查期间保持关闭。

## 1. 候选来源

1. 只扫描 `split=train` 的无病灶 256×256 块。
2. 使用冻结 ASCR seed 9201--9205 和各自已经锁定的验证阈值。
3. 候选按跨 seed 共识、分数和患者去重后排序。
4. 至少复核 250 个候选；目标是获得不少于 50 个高置信伪影 hard negatives，并覆盖不少于 25 位患者。
5. 禁止读取验证或测试图像来扩充训练 hard-negative 池。

现有 19 条 AI 预标记录只能作为待复核候选。它们不是人工临床确认标签。

## 2. 人工复核

每个候选由两位复核者独立标注。允许标签：

- `acquisition_or_foreign_object_artifact`
- `vessel_or_linear_anatomy`
- `overlapping_parenchyma`
- `possible_unlabeled_calcification`
- `other_benign_structure`
- `uncertain`

同时记录 `reviewer_id`、`review_timestamp`、`confidence` 和备注。只有两位复核者均标为 `acquisition_or_foreign_object_artifact` 且置信度不低于 `medium` 的候选才能进入训练池。任何 `possible_unlabeled_calcification`、分歧或 `uncertain` 记录都必须排除。患者级去重后保存最终 manifest，并记录源模板和 manifest 的 SHA-256。

## 3. 验证集选比

普通负样本池、正样本池、模型初始化、sampler seed、增强 seed、negative-crop seed、batch size 和训练步数全部固定。每批保持 32 个正样本和 32 个负样本，只改变负样本半批中的 hard-negative 数量：

| 条件 | 普通负样本 | hard negative | 占完整 batch |
| --- | ---: | ---: | ---: |
| hard0 | 32 | 0 | 0% |
| hard1 | 31 | 1 | 1.5625% |
| hard2 | 30 | 2 | 3.125% |
| hard4 | 28 | 4 | 6.25% |

使用 seed 9201--9205。所有条件只在 CBIS 验证集评估。主选择指标仍为五点 CPM；同时报告 0.25 与 0.5 FP/评估块的敏感度。

选择规则预先锁定为：

1. 相对 hard0 的 CPM 差值 95% CI 下界必须大于 `-0.02`。
2. 在满足非劣的条件中，选择 0.25 与 0.5 FP/块平均敏感度最高者。
3. 若差值小于 `0.005`，选择 hard-negative 比例更低者。
4. 若没有条件满足非劣，停止该路线，不打开冻结测试集。

## 4. 冻结测试门禁

只有在人工标签门槛和验证集选择规则均满足后，才能生成一个锁定配置。配置至少保存训练 manifest 哈希、五个 seed、hard-negative 比例、普通负样本 manifest 哈希、代码 commit、五个 FP 工作点和非劣界值。随后只允许一次冻结 CBIS 测试评估。

测试结果无论正负都必须登记。测试后不得根据结果改变比例、标签池或阈值。

## 5. 当前停止条件

在以下条件满足前，不运行新的比例实验：

- 两位人工复核者完成独立标注；
- 至少 50 个高置信伪影样本和 25 位患者；
- 复核 manifest 通过 train-only 和患者泄漏检查；
- 比例矩阵和选择规则写入锁定配置。

