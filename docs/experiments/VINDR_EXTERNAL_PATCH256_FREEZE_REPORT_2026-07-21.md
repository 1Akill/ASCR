# VinDr-Mammo 256×256 外部评估队列冻结报告

日期：2026-07-21

## 结论

VinDr-Mammo 外部评估输入已经在任何 VinDr 模型推理之前生成并冻结。该队列只来自官方 `test` split，包含 54 个钙化阳性 study 的 105 张图和 200 个纯 BI-RADS 1 study 的 800 张图。阳性与正常 study 无重叠。VinDr 不得用于 checkpoint、阈值或后处理选择。

冻结输出位于：

`/root/autodl-tmp/dmgr-data/external/vindr-mammo-v1/processed/patch256_frozen_v1/`

## 队列与评估单位

| 项目 | 数量 |
| --- | ---: |
| 源 DICOM | 905 |
| 源 study | 254 |
| 钙化阳性源图 | 105 |
| 钙化阳性 study | 54 |
| 官方钙化框 / 阳性评估块 | 115 |
| 纯 BI-RADS 1正常源图 / 正常评估块 | 800 |
| 正常 study | 200 |
| 阳性与正常 study 重叠 | 0 |
| DICOM 解码错误 | 0 |

评估单位是一个 `256×256 evaluation patch`。后续误报必须写成 `FP per 256×256 evaluation patch`，不能写成每张完整乳腺摄影图的 FP。

## 固定生成规则

- DICOM padding 不参与强度百分位估计。
- 应用 Rescale Slope/Intercept，再用非 padding 像素的 0.5%–99.5% 分位映射到 uint8。
- `MONOCHROME1` 在映射后反相；padding 输出固定为 0。
- 每条官方钙化 bounding box 生成一个以裁边后框中心定位的 `256×256` 阳性块。
- 同图多个官方钙化框作为不同官方病灶保留，不按模型响应合并或去重。
- 每张纯 BI-RADS 1图像在 stride 128 的固定网格上选择组织覆盖率最高的一个正常块；并列时选择最小 top、再选择最小 left。
- 正常块选择不使用模型分数、检测候选、特征或阈值。

## 标注限制

VinDr 提供 bounding box，而不是像素级钙化 mask。阳性 manifest 中的 mask 是裁到图像和评估块内的官方矩形框弱标注，字段 `mask_type=official_bounding_box_weak_label` 明确记录这一点。

115 个框中有 2 个官方 `xmax` 比 DICOM 图宽大约 6–9 像素。生成器按真实图像边界确定性裁切并保留病灶，没有静默丢弃。较大的官方框不能完整落入 256×256 块；可见框面积比例中位数为 1.0，最小值为 0.0419。因此后续 VinDr FROC 是弱框定位证据，不能解释成像素级分割或精确病灶范围评估。

## 冻结文件

| 产物 | 用途 |
| --- | --- |
| `positive_manifest.csv` | 115 个阳性评估块，供 `evaluate_froc.py --positive-manifest` 使用 |
| `normal_manifest.csv` | 800 个正常评估块，`kind=global`、`split=vindr_external_frozen` |
| `source_dicom_provenance.csv` | 905 个源 DICOM 的相对路径、字节数和 SHA256 |
| `source_table_provenance.csv` | 锁定队列及三份官方表的 SHA256 |
| `audit_report.json` | 数量、互斥、解码和单位审计 |
| `freeze_lock.json` | 配置、生成器、manifest、源 DICOM 索引及输出块索引的冻结哈希 |
| `protocol.yml` | 构建时使用的协议快照 |

关键冻结哈希：

- 源 DICOM 身份索引：`b91760b8b0e23b887887cec21100eac7e238524641ce75ce44bc299493bef573`
- 阳性 manifest：`d0d3588a6ddb52a8ed98b3079548aef63a49ebd198a38f2da903d7106d9869ba`
- 正常 manifest：`9a1b678785d34326a55767c5a446f327746159d3fdb5140c8b9309d386653e7a`

冻结完成后又独立遍历 905 个源 DICOM，重新计算实际文件大小和 SHA256；905/905 与 `source_dicom_provenance.csv` 一致，错误为 0。另逐行复核 915 个 manifest 记录的图像和 mask 哈希、尺寸及 mask 非空规则，全部通过。

## 证据边界与下一步

这一步只冻结外部输入，没有产生任何模型性能结果，也不改变 canonical ASCR。下一步只能使用已经由 CBIS validation/frozen 协议锁定的 checkpoint、阈值和后处理做一次 VinDr 外部转移。VinDr 结果无论好坏都不得用于回调 ASCR、重新选择 SOTA checkpoint 或修改正常块/弱框规则。
