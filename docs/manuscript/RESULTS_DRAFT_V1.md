# Results draft v1

Updated: 21 July 2026

## One-sentence argument

In patch-based mammographic microcalcification detection, reducing the normalized ASCR rectification step to 0.20 converted dual-prior trajectory rectification from a harmful update into a useful training-data augmentation mechanism, improving frozen CBIS-DDSM CPM over real-only training and two recent diffusion baselines, while external false positives and failed full-mammogram transfer bounded the scope of the gain.

## Terminology ledger

| Canonical term | Use |
| --- | --- |
| repaired ASCR | Final method, `rect_step_020`, normalized rectification step 0.20 |
| original ASCR | Historical step-0.40 configuration; mechanism comparator, not the final method |
| no-gradient trajectory | Matched Global–Local trajectory with gradient rectification disabled |
| five-point CPM | Mean sensitivity at 0.25, 0.5, 1, 2 and 4 FP per 256×256 evaluation patch |
| frozen CBIS test | Patient-disjoint CBIS-DDSM test partition accessed only after candidate locking |
| external evaluation | INbreast evaluation with thresholds calibrated only on CBIS validation normals |
| FP per evaluation patch | False positives per 256×256 evaluation patch; never abbreviate as clinical FP/image |

## Manuscript-ready Results

### A smaller rectification update recovered the contribution of dual-prior coupling

We first isolated the effect of dual-prior trajectory coupling and gradient rectification using CBIS-DDSM training and validation data only. All groups reused the same 66 backgrounds, local lesion sources, masks, support regions, insertion coordinates and generation seed. Small CNN detectors were trained for 800 steps with model seeds 9201–9205, while sampler, augmentation and negative-crop randomness remained fixed. Performance was quantified by the five-point CPM at 0.25, 0.5, 1, 2 and 4 false positives per 256×256 evaluation patch.

Reducing the normalized rectification step from 0.40 to 0.20 increased validation CPM from 0.6297 ± 0.0175 to 0.6519 ± 0.0151. Repaired ASCR exceeded the matched no-gradient trajectory by 0.0200 CPM (95% CI, 0.0017–0.0383; five of five seeds; paired *P*=0.0388) and the single Local RePaint baseline by 0.0296 (95% CI, 0.0028–0.0564; four of five seeds; paired *P*=0.0375). It also exceeded original ASCR by 0.0222 (95% CI, 0.0075–0.0369; five of five seeds; paired *P*=0.0136). The difference from Local post-hoc insertion was positive but unconfirmed (0.0169; 95% CI, −0.0046 to 0.0383; paired *P*=0.0942). These validation-only comparisons support the contribution of the repaired gradient update within the joint Global–Local trajectory, but do not establish superiority over every post-hoc insertion strategy.

### Repaired ASCR improved the frozen CBIS primary endpoint

The repaired synthetic manifest and five downstream checkpoints were hash-locked before a single transfer to the frozen CBIS test partition. Repaired ASCR achieved a CPM of 0.6243 ± 0.0154, compared with 0.5362 ± 0.0332 for Real-only training. The paired improvement was 0.0881 CPM (95% CI, 0.0633–0.1128), repaired ASCR won in all five seeds, and the paired test gave *P*=0.0006. A 10,000-replicate patient-level bootstrap over 151 frozen-test patients produced a conditional 95% interval of 0.0712–0.1055 for the same contrast. This bootstrap quantified patient sampling uncertainty for the five fixed checkpoints and did not replace the seed-level analysis of training variability.

Repaired ASCR also improved on the original step-0.40 ASCR configuration, reaching 0.6243 ± 0.0154 versus 0.6061 ± 0.0159 (difference, 0.0182; 95% CI, 0.0015–0.0348; five of five seeds; paired *P*=0.0389). Its frozen-test advantage over the no-gradient trajectory was directionally consistent but not statistically confirmed (difference, 0.0156; 95% CI, −0.0059 to 0.0371; four of five seeds; paired *P*=0.1141). Thus, the frozen test confirmed the repair relative to original ASCR and the main benefit over Real-only training, whereas the strict rectification-versus-no-gradient claim remained anchored to the locked validation ablation.

At each repaired-ASCR seed's validation threshold for 1 false positive per evaluation patch, frozen-test sensitivity was 0.6816 ± 0.0408 and the realized normal false-positive rate was 0.9352 ± 0.0295 per evaluation patch. The normal-patch image-level false-positive rate was 0.4039 ± 0.0033. These values provide the fixed-threshold deployment result for repaired ASCR; the previously reported sensitivity of 0.6485 and false-positive rate of 0.9646 apply only to original ASCR.

### Modern diffusion baselines did not match repaired ASCR after frozen transfer

We next compared repaired ASCR with two recent diffusion architectures adapted to the same 66 generation conditions and downstream protocol. LeFusion used its official three-dimensional core with a repeated-depth 2.5D CBIS adaptation; its 15k checkpoint was selected by training loss before downstream evaluation. GCDM used its official two-dimensional architecture. Its planned 20k run first became non-finite at step 5812, making 5k the last finite checkpoint; the 10k, 15k, 20k and final checkpoints were excluded before evaluation.

LeFusion reached a validation CPM of 0.6609 ± 0.0256 but decreased to 0.5957 ± 0.0263 on frozen CBIS. It was below repaired ASCR by 0.0286 CPM (95% CI, 0.0058–0.0514; paired *P*=0.0252). GCDM 5k reached 0.6384 ± 0.0214 on validation and 0.5806 ± 0.0234 on frozen CBIS, where it was below repaired ASCR by 0.0437 (95% CI, 0.0037–0.0836; paired *P*=0.0385). GCDM remained directionally above Real-only by 0.0444 CPM, but this difference was unconfirmed (95% CI, −0.0186 to 0.1074; paired *P*=0.1220). These comparisons establish repaired ASCR as the best frozen-test method among the evaluated adaptations, not as a universal advantage over all possible LeFusion or GCDM implementations.

### Detection gains did not require the best global distribution score

On 66 locked lesion crops, repaired ASCR obtained an FRDv1 of 5.4321 and a descriptive CleanFID of 78.82. These values were better than LeFusion (5.6068 and 103.40) and GCDM (5.8362 and 109.95), but not better than all internal mechanism controls: Single Local RePaint obtained an FRDv1 of 5.3008 and a CleanFID of 66.75. Repaired ASCR therefore did not derive its downstream advantage from leading every global distribution metric. CleanFID was treated as descriptive because each group contained only 66 images and covariance estimation was potentially singular.

Repaired ASCR achieved a lesion IoU of 0.6358, component recall of 0.8977 and mask spill ratio of 0.0110. The corresponding values were 0.0396, 0.1010 and 0.0850 for LeFusion, and 0.2981, 0.8674 and 0.6354 for GCDM. LeFusion rarely reproduced the requested lesion components, whereas GCDM generated components near the target but produced extensive out-of-mask high-frequency candidates. All ASCR mechanism-ablation groups preserved pixels outside the designated support exactly. Within the support, repaired ASCR improved background MAE, edge MAE and masked SSIM relative to the no-gradient trajectory, although Local post-hoc insertion retained the strongest anatomy-preservation scores.

### External sensitivity gains were accompanied by more false positives

With checkpoints fixed and thresholds calibrated only on CBIS validation normal patches, repaired ASCR reached an INbreast CPM of 0.6876 ± 0.0543. The corresponding values were 0.6534 ± 0.0801 for original ASCR, 0.6465 ± 0.0699 for the no-gradient trajectory and 0.6558 ± 0.0895 for Real-only training. None of the paired CPM contrasts reached *P*<0.05. Repaired ASCR produced 5.9724 ± 0.5763 false positives per INbreast evaluation patch when averaged over the five transferred operating points, compared with 5.1324 ± 0.4799 for the no-gradient trajectory. This increase was observed in all five seeds (difference, 0.8400; 95% CI, 0.0444–1.6356; paired *P*=0.0428). The external result therefore represents a sensitivity–false-positive trade-off rather than a confirmed improvement in domain generalization.

GCDM 5k produced an INbreast CPM of 0.5055 ± 0.1122 and 4.9748 ± 1.6462 false positives per evaluation patch. Its CPM was below repaired ASCR by 0.1822 (95% CI, 0.0502–0.3141; paired *P*=0.0186) and above LeFusion by 0.2175 (95% CI, 0.0961–0.3388; paired *P*=0.0076). LeFusion produced an INbreast CPM of 0.2880 ± 0.0658 and 2.0689 ± 0.6173 false positives per evaluation patch. Its low sensitivity and low false-positive rate indicated an over-conservative operating regime rather than successful external sensitivity transfer.

We additionally evaluated a VinDr-Mammo official-test subset that had not participated in method, checkpoint, threshold or post-processing selection. The frozen patch cohort contained 115 official calcification bounding-box annotations from 54 positive studies and 800 patches from 200 pure BI-RADS 1 studies. Repaired ASCR reached a weak-box patch CPM of 0.8278 ± 0.0238, compared with 0.7993 ± 0.0173 for original ASCR, 0.7913 ± 0.0124 for the no-gradient trajectory and 0.7443 ± 0.0186 for Real-only. The repaired-versus-Real-only difference was 0.0835 (95% CI, 0.0629–0.1040; five of five seeds; paired *P*=0.00035). However, repaired ASCR also produced 9.1437 ± 0.1799 false positives per VinDr normal evaluation patch averaged over the five CBIS-calibrated operating points, versus 7.6797 ± 1.1284 for Real-only (difference, 1.4640; 95% CI, 0.1455–2.7825; paired *P*=0.0368). VinDr therefore provided independent evidence for increased patch-level weak-box sensitivity, but reinforced rather than resolved the external false-positive limitation. Because VinDr provides bounding boxes rather than pixel-level calcification masks, this result was treated as supporting localization evidence and not as full-mammogram or segmentation performance.

### The rectification gain was not confirmed across detector backbones

We tested repaired ASCR on randomly initialized ResNet-18 and ConvNeXt-Tiny detectors using CBIS training and validation data only. On ResNet-18, repaired ASCR reached 0.7800 ± 0.0254 CPM, compared with 0.6564 ± 0.1428 for the no-gradient trajectory. Although repaired ASCR won in all five seeds, the paired difference of 0.1236 was highly heterogeneous and unconfirmed (95% CI, −0.0757 to 0.3229; *P*=0.1602). On ConvNeXt-Tiny, repaired ASCR and no-gradient both reached a mean CPM of 0.5915; the paired difference was zero to numerical precision (95% CI, −0.0547 to 0.0547; one of five wins; *P*=1.0000). Neither backbone passed the prespecified confirmation gate. The rectification benefit is therefore supported for Small CNN but not detector-independent.

### Patch-level gains did not establish full-mammogram detection

An earlier locked scale-transfer experiment applied the existing patch-trained original ASCR, Real-only and SPADE detectors to complete mammograms without retraining. On frozen CBIS, original ASCR achieved a full-mammogram CPM of 0.0193 ± 0.0036, compared with 0.0177 ± 0.0011 for Real-only (difference, 0.0016; 95% CI, −0.0038 to 0.0069; paired *P*=0.4542). At the highest operating point, ASCR sensitivity was only 0.0466. The corresponding INbreast CPMs were 0.0098 ± 0.0031 and 0.0065 ± 0.0019, with maximum ASCR sensitivity of 0.0324. These negative results show that the patch-level detection benefit cannot be translated into a claim of clinically useful full-mammogram performance. Because this experiment used original rather than repaired ASCR checkpoints, it defines a limitation of the current patch-trained pipeline and is not a direct test of repaired ASCR at full-mammogram scale.

## Section outline

1. Locked validation ablation establishes the repaired mechanism.
2. Frozen CBIS establishes the primary downstream benefit.
3. LeFusion and GCDM provide recent diffusion comparisons under the same downstream protocol.
4. Distribution and location metrics separate generation properties from detector utility.
5. INbreast reports the sensitivity–false-positive trade-off.
6. Validation-only backbone confirmation defines detector dependence.
7. Full-mammogram evaluation defines the scale-transfer boundary.

## Claim–evidence map

| Claim | Evidence | Status |
| --- | --- | --- |
| Repaired rectification contributes beyond the no-gradient trajectory | Validation ΔCPM +0.0200; 95% CI 0.0017–0.0383; 5/5 wins; *P*=0.0388 | Supported on locked validation |
| Repaired ASCR improves frozen CBIS detection over Real-only | Frozen ΔCPM +0.0881; 95% CI 0.0633–0.1128; 5/5 wins; *P*=0.0006 | Supported |
| The repair improves original ASCR | Frozen ΔCPM +0.0182; 95% CI 0.0015–0.0348; *P*=0.0389 | Supported |
| Repaired ASCR is better than no-gradient on frozen CBIS | Frozen ΔCPM +0.0156; CI crosses zero; *P*=0.1141 | Directional only |
| Repaired ASCR exceeds the evaluated LeFusion and finite GCDM adaptations | Paired frozen contrasts, *P*=0.0252 and 0.0385 | Supported for these adaptations |
| Repaired ASCR has the best overall generative distribution | Internal controls have lower FRD/FID | Not supported |
| Repaired ASCR improves INbreast generalization without cost | CPM differences unconfirmed; FP increased vs no-gradient | Not supported |
| Repaired ASCR improves held-out VinDr weak-box patch CPM over Real-only | ΔCPM +0.0835; 95% CI 0.0629–0.1040; FP also increased | Supported with external-FP and weak-label limitations |
| Repaired rectification is detector-independent | ResNet-18 and ConvNeXt-Tiny confirmation gates both failed | Not supported |
| Repaired ASCR works at full-mammogram scale | Repaired checkpoints were not evaluated; original pipeline scale transfer failed | Not tested and not supported |

## Assumptions or missing inputs

- No target journal or word limit has been specified; the draft uses a generic high-impact-journal Results structure.
- Literature citations are intentionally absent. The section reports only locally verified experimental evidence.
- Exact manuscript table and figure numbering remains provisional until the full paper outline is fixed.
- Repaired-ASCR cross-backbone confirmation is validation-only and cannot support any frozen-test claim on those backbones.

## 中文结构说明

- 先写 validation 机制证据，再写 frozen test，避免用测试集承担调参或因果消融职责。
- 将 LeFusion/GCDM 的“当前适配结果”与“模型理论上限”分开，避免把 GCDM 5k 数值发散限制写成对整个方法的否定。
- 将生成指标放在下游主结果之后，因为 FRD/FID 与检测 CPM 排序并不一致。
- 明确区分 repaired ASCR 与 original ASCR。旧版跨骨干和完整乳腺图实验只能限定当前 pipeline，不能直接证明修复版也失败。
