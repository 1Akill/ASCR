# ASCR transition-state v1 structural screen

Date: 2026-08-04

## Structural change

The candidate replaces the implicit carrier/lesion boundary with three explicit states:

1. the lesion-core residual, kept byte-identical inside the lesion mask;
2. the smallest support expansion that provides a three-pixel discrete transition domain;
3. a geometry-fixed quintic envelope that is one on the lesion and zero with zero endpoint slope at the repaired support boundary.

Added transition pixels inherit the nearest residual from the original support before tapering. The operator uses no detector, learned auxiliary model, external dataset, reward weight, or selected threshold.

## Detector-free kill test

The source was the 66-sample CBIS-only `ascr-real-reference-distribution-v3` manifest. Each residual was transported to three compatible real CBIS-train backgrounds selected by breast density, view, and local tissue statistics.

| Metric | Original residual | Transition-state v1 |
|---|---:|---:|
| Residual cosine, p05 | 1.0000 | 1.0000 |
| Clipping fraction, p95 | 0.0000 | 0.0000 |
| Lesion-SNR strict retention | 0.8687 | 0.8737 |
| Component-count stability | 0.9697 | 0.9949 |
| Boundary-gradient excess, p95 | 0.7419 | 0.0156 |
| Maximum outside-support change, uint8 | 0 | 0 |
| Verdict | inconclusive | pass |

Eight of 66 source masks originally had lesion pixels touching the support boundary. Minimal support repair handled all eight; no sample was skipped.

## Built candidate

- Manifest: `/root/autodl-tmp/experiments/ascr/ascr-transition-state-v1/manifest/manifest.csv`
- Manifest SHA256: `f3e152d2a3800b5a075121ddb1806c5493b5d2bfa03d7d58e1d75d347cbaf421`
- Count: 66
- Added support pixels: 3,483 total
- Maximum lesion-core change: 0 uint8
- Maximum change outside repaired support: 0 uint8
- External data used: no

## Decision

The structural feasibility gate passed. The candidate then entered the fixed CBIS-validation downstream gate, first at seed 9201 and then at seeds 9201-9205. INbreast, VinDr, and the consumed CBIS frozen test were excluded from model selection.

## CBIS-validation downstream gate

All detector and augmentation settings were matched to the parent real-reference v3 experiment: detector seeds 9201-9205, sampler/augmentation/negative-crop seed 9101, 800 training steps, BCE, and SWA from step 640.

| Seed | Transition-state CPM | Parent CPM | Delta CPM | Delta mean sensitivity at 0.25/0.5 FP/image |
|---:|---:|---:|---:|---:|
| 9201 | 0.71820 | 0.71866 | -0.00046 | +0.05448 |
| 9202 | 0.69705 | 0.70335 | -0.00630 | +0.04778 |
| 9203 | 0.68398 | 0.67847 | +0.00551 | +0.05639 |
| 9204 | 0.68740 | 0.66794 | +0.01946 | +0.07188 |
| 9205 | 0.69705 | 0.70144 | -0.00439 | +0.05890 |
| **Mean** | **0.69673** | **0.69397** | **+0.00276** | **+0.05789** |

The 95% t interval for paired delta CPM was `[-0.01011, +0.01564]`. The preregistered five-seed noninferiority rule required the lower bound to be at least `-0.005`; therefore the gate result is **STOP**. The low-FP signal was positive in all five seeds, but it was not used to override the failed primary gate.

No external evaluation is authorized for v1. The model remains a valid structural mechanism result, not a replacement for real-reference v3.
