# ASCR candidate-level false-positive reducer screen

## Scope

This development-only experiment leaves the fixed sparse-HF-removed plus SWA
detector unchanged. It mines NMS candidates from CBIS validation and trains a
second-stage classifier using only a deterministic 60% patient partition. The
remaining 40% of CBIS validation patients calibrate thresholds and provide the
internal comparison. The previously inspected CBIS frozen test is not used.

## Reducer

The candidate classifier is a histogram gradient-boosting model with first-stage
logit, intensity and texture descriptors, bright-component descriptors, and
Frangi linear-structure responses. Each detector seed has an independently
trained reducer under the same patient partition. The selected exploratory
blend is:

`final_score = first_stage_score * reducer_probability^4`

The exponent was explored on the current external validation datasets and is
not independently validated.

## Five-seed result

| Dataset and metric | First stage | Two stage | Paired delta | 95% CI | p value | Consistent direction |
|---|---:|---:|---:|---:|---:|---:|
| CBIS held-out CPM | 0.6831 | 0.8783 | +0.1952 | [0.1825, 0.2079] | 0.000002 | 5/5 higher |
| INbreast CPM | 0.7171 | 0.7581 | +0.0411 | [0.0061, 0.0760] | 0.0310 | 5/5 higher |
| INbreast normal FP | 6.1604 | 1.6115 | -4.5489 | [-5.6332, -3.4646] | 0.00031 | 5/5 lower |
| VinDr CPM | 0.8219 | 0.8581 | +0.0362 | [0.0177, 0.0546] | 0.00556 | 5/5 higher |
| VinDr normal FP | 9.5997 | 4.8674 | -4.7324 | [-6.5106, -2.9542] | 0.00179 | 5/5 lower |

External normal FP is the mean over the five transferred CBIS operating-point
thresholds.

## Operating points

| Dataset | Score | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---:|---:|---:|---:|---:|
| CBIS held-out sensitivity | First stage | 0.2354 | 0.4861 | 0.8010 | 0.9311 | 0.9617 |
| CBIS held-out sensitivity | Two stage | 0.7818 | 0.8469 | 0.8775 | 0.9234 | 0.9617 |
| INbreast sensitivity | First stage | 0.4348 | 0.6324 | 0.7946 | 0.8520 | 0.8716 |
| INbreast sensitivity | Two stage | 0.6672 | 0.7113 | 0.7554 | 0.8010 | 0.8559 |
| INbreast normal FP | First stage | 1.6474 | 4.5402 | 7.0866 | 8.3897 | 9.1381 |
| INbreast normal FP | Two stage | 0.9856 | 1.2351 | 1.4907 | 1.8660 | 2.4804 |
| VinDr sensitivity | First stage | 0.6939 | 0.7878 | 0.8504 | 0.8783 | 0.8991 |
| VinDr sensitivity | Two stage | 0.8087 | 0.8365 | 0.8470 | 0.8817 | 0.9165 |
| VinDr normal FP | First stage | 3.9852 | 8.6667 | 11.0857 | 11.8942 | 12.3669 |
| VinDr normal FP | Two stage | 3.1236 | 3.9231 | 4.6366 | 5.6619 | 6.9917 |

## Decision

The two-stage approach is the first tested repair to reduce external normal FP
in all five seeds while preserving or improving mean external CPM. It is a
promising next-version candidate, not a replacement for the current locked
model, because the blend exponent was selected after viewing INbreast and VinDr
validation results. Before adoption, the complete reducer and exponent must be
frozen and evaluated on a new untouched patient-level holdout or full-mammogram
external set.

## Artifacts

- Analysis metrics: `/root/autodl-tmp/dmgr-data/ascr-candidate-fp-reducer-screen-v1/analysis/blend_froc_metrics.csv`
- Paired comparisons: `/root/autodl-tmp/dmgr-data/ascr-candidate-fp-reducer-screen-v1/analysis/selected_alpha4_comparisons.csv`
- Per-seed candidate models: `/root/autodl-tmp/dmgr-data/ascr-candidate-fp-reducer-screen-v1/seed9201/reducers.joblib` (and seeds 9202--9205)
- Mining and training script: `/root/code/ascr/scripts/screen_candidate_fp_reducer.py`
- Aggregation script: `/root/code/ascr/scripts/analyze_candidate_fp_reducer.py`
