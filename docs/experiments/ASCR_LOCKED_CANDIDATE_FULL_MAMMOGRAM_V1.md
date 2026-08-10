# ASCR locked candidate: full-mammogram external evaluation

## Locked configuration

- First stage: sparse-HF completely removed, BCE, 800 training steps, SWA from step 640.
- Detector seeds: 9201–9205.
- Sampler, augmentation, and negative-crop seed: 9101.
- Second stage: one HistGradientBoosting model per detector seed.
- Features: the locked 13 candidate features in `screen_candidate_fp_reducer.py`.
- Final score: `first_stage_probability * histgb_probability^4`.
- Full-image inference: 80-pixel crops, stride 32, light component filter, NMS IoU 0.30, and 128 retained first-stage candidates.
- Model, reducer, feature-order, and protocol checksums are fixed in `confs/locked_candidate_full_mammogram_v1.yml`.

## Independence boundary

No unused third external mammography cohort was present locally. This run therefore used the alternative full-mammogram evaluation on all 410 INbreast DICOMs.

The HistGB reducer was trained on the SHA256-defined 60% CBIS validation patient partition. Full-mammogram operating thresholds were locked using only the complementary 40% partition: 48 patients, 100 mammograms, and 107 annotated lesions. The threshold-calibration patients had zero overlap with reducer-training patients.

INbreast was previously inspected during patch-level selection of alpha=4. This run is therefore a locked full-image stress test and a new evaluation unit, but not a new independent patient cohort.

## CBIS full-mammogram threshold lock

On the 100 held-out CBIS validation mammograms:

| Scoring method | CPM, mean ± SD |
|---|---:|
| Single stage | 0.0127 ± 0.0031 |
| Locked candidate | 0.2497 ± 0.0322 |

The paired CPM difference was +0.2370. The locked candidate improved in all five seeds (two-sided paired t-test, p=0.000066).

Threshold lock SHA256:

```text
1bd46fdfe859992810802a07653fff794f27cc0fad6cc2aeb321eb28f71ff5a7
```

## INbreast locked-threshold transfer

The 410 mammograms represented 108 patients, including 173 mammograms with at least one eligible calcification cluster and 237 without an eligible cluster. The fixed clustering protocol produced 408 lesions, matching the existing cluster3 cohort.

| Nominal CBIS FP target | Candidate sensitivity | Candidate realized FP/full image | Single-stage sensitivity | Single-stage realized FP/full image |
|---:|---:|---:|---:|---:|
| 0.25 | 0.0686 | 0.9156 | 0.0000 | 0.0195 |
| 0.50 | 0.1074 | 1.7249 | 0.0000 | 0.0590 |
| 1.00 | 0.1603 | 3.3029 | 0.0074 | 0.1512 |
| 2.00 | 0.2211 | 6.0146 | 0.0309 | 0.3410 |
| 4.00 | 0.2877 | 10.4346 | 0.0667 | 1.1229 |

The mean sensitivity over these transferred thresholds was 0.1690 ± 0.0529 for the locked candidate and 0.0210 ± 0.0042 for the single stage. The paired difference was +0.1480 (95% CI 0.0833–0.2128); the candidate improved in 5/5 seeds (p=0.00316).

These values are not standard INbreast CPM values because the realized external FP rates differ substantially from the nominal CBIS targets. They quantify threshold-transfer behavior and reveal severe cross-domain calibration shift.

## INbreast dataset-internal full-image FROC

For a standard FROC reading, thresholds were obtained from the frozen INbreast candidate table separately for each seed and scoring method. This does not change the model, reducer, features, alpha, candidate generation, or ranking. It only evaluates sensitivity at the actual requested FP/full-mammogram coordinates.

| FP/full mammogram | Candidate sensitivity, mean ± SD | Single-stage sensitivity, mean ± SD |
|---:|---:|---:|
| 0.25 | 0.0172 ± 0.0057 | 0.0230 ± 0.0141 |
| 0.50 | 0.0461 ± 0.0106 | 0.0363 ± 0.0119 |
| 1.00 | 0.0858 ± 0.0132 | 0.0618 ± 0.0181 |
| 2.00 | 0.1314 ± 0.0161 | 0.0966 ± 0.0203 |
| 4.00 | 0.1882 ± 0.0138 | 0.1387 ± 0.0193 |
| **CPM** | **0.0937 ± 0.0101** | **0.0713 ± 0.0162** |

The paired CPM difference was +0.0225 (95% CI 0.0107–0.0342). The candidate improved in all five seeds (two-sided paired t-test, p=0.00604).

At 0.25 FP/full mammogram, the candidate was slightly below the single stage. Its benefit appeared from 0.5 FP/full mammogram upward.

## Interpretation

The frozen HistGB candidate reducer retains a positive ranking effect at full-mammogram scale. The effect is consistent across seeds but much smaller than in patch-level evaluation.

Absolute full-image detection sensitivity remains inadequate. Even after dataset-internal FROC calibration, the candidate detects only 18.8% of eligible lesions at 4 FP/full mammogram. In addition, CBIS-locked thresholds transfer poorly to INbreast: the candidate produces substantially more external false positives than its nominal targets, while the single stage is overly conservative.

The main remaining problems are therefore:

1. low full-mammogram candidate recall at clinically relevant FP rates;
2. cross-domain score calibration failure;
3. first-stage candidate truncation, which reached the 128-candidate limit for every image and seed;
4. weak performance at the strictest 0.25 FP/full-mammogram operating point.

Further changes should target full-image proposal generation and calibration. Alpha, reducer features, and the current checkpoints should remain frozen if a truly new patient cohort is obtained for final independent evaluation.

## Artifacts

- Protocol: `confs/locked_candidate_full_mammogram_v1.yml`
- Runner: `scripts/run_locked_candidate_full_mammogram.py`
- Threshold lock: `/root/autodl-tmp/dmgr-data/locked-candidate-full-mammogram-v1/calibrate/threshold_lock.json`
- Locked-threshold metrics: `/root/autodl-tmp/dmgr-data/locked-candidate-full-mammogram-v1/inbreast/metrics.csv`
- Standard external FROC metrics: `/root/autodl-tmp/dmgr-data/locked-candidate-full-mammogram-v1/inbreast/dataset_internal_froc_metrics.csv`
- Candidate-level output: `/root/autodl-tmp/dmgr-data/locked-candidate-full-mammogram-v1/inbreast/candidates.csv`
