# ASCR v3D Downstream Closure Analysis

## Inputs

- ASCR generation: `/root/autodl-tmp/dmgr-data/synthetic/ascr_boundary_blend_v3d_n128`
- Composite report: `/root/autodl-tmp/dmgr-data/reports/ascr_boundary_blend_v3d_n128/composite_quality/report.md`
- Downstream runs: `ascr_v3d_n128_clean_limit{32,64,128}_patch_classifier`

## Downstream Summary

| synthetic_limit | group | val_auc | val_average_precision | val_recall_at_0_5 | val_normal_patch_fp_rate_at_0_5 | val_balanced_accuracy_at_0_5 | val_tp_at_0_5 | val_fp_at_0_5 | val_fn_at_0_5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | real_only | 0.993381 | 0.898716 | 0.90566 | 0.015121 | 0.94527 | 96 | 15 | 10 |
| 32 | copy_paste | 0.995112 | 0.923117 | 1 | 0.0201613 | 0.989919 | 106 | 20 | 0 |
| 32 | simple_insert | 0.995112 | 0.923117 | 1 | 0.0201613 | 0.989919 | 106 | 20 | 0 |
| 32 | ascr | 0.994227 | 0.907525 | 0.962264 | 0.0181452 | 0.972059 | 102 | 18 | 4 |
| 64 | real_only | 0.993381 | 0.898716 | 0.90566 | 0.015121 | 0.94527 | 96 | 15 | 10 |
| 64 | copy_paste | 0.994703 | 0.909877 | 1 | 0.0141129 | 0.992944 | 106 | 14 | 0 |
| 64 | simple_insert | 0.994703 | 0.909877 | 1 | 0.0141129 | 0.992944 | 106 | 14 | 0 |
| 64 | ascr | 0.994066 | 0.905294 | 0.962264 | 0.0171371 | 0.972564 | 102 | 17 | 4 |
| 128 | real_only | 0.993381 | 0.898716 | 0.90566 | 0.015121 | 0.94527 | 96 | 15 | 10 |
| 128 | copy_paste | 0.992925 | 0.899697 | 0.858491 | 0.0141129 | 0.922189 | 91 | 14 | 15 |
| 128 | simple_insert | 0.992925 | 0.899697 | 0.858491 | 0.0141129 | 0.922189 | 91 | 14 | 15 |
| 128 | ascr | 0.992934 | 0.901238 | 0.867925 | 0.016129 | 0.925898 | 92 | 16 | 14 |

## ASCR Delta Versus Simple-Insert

| synthetic_limit | delta_vs_simple_val_average_precision | delta_vs_simple_val_recall_at_0_5 | delta_vs_simple_val_normal_patch_fp_rate_at_0_5 | delta_vs_simple_val_balanced_accuracy_at_0_5 | delta_vs_simple_val_fp_at_0_5 | delta_vs_simple_val_fn_at_0_5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | -0.0155919 | -0.0377358 | -0.00201613 | -0.0178599 | -2 | 4 |
| 64 | -0.00458301 | -0.0377358 | 0.00302419 | -0.02038 | 3 | 4 |
| 128 | 0.00154077 | 0.00943396 | 0.00201613 | 0.00370892 | 2 | -1 |

## FP/FN Overlap

| synthetic_limit | real_only_fp | simple_insert_fp | ascr_fp | ascr_only_vs_simple_fp | simple_only_vs_ascr_fp | common_ascr_simple_fp | real_only_fn | simple_insert_fn | ascr_fn | ascr_only_vs_simple_fn | simple_only_vs_ascr_fn | common_ascr_simple_fn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 15 | 20 | 18 | 0 | 2 | 18 | 10 | 0 | 4 | 4 | 0 | 0 |
| 64 | 15 | 14 | 17 | 3 | 0 | 14 | 10 | 0 | 4 | 4 | 0 | 0 |
| 128 | 15 | 14 | 16 | 5 | 3 | 11 | 10 | 15 | 14 | 7 | 8 | 7 |

## Normal FP Image Feature Summary

| synthetic_limit | set | count | crop_std_mean | highpass_abs_mean_mean | highpass_abs_p95_mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 | all_normals | 992 | 0.0265289 | 0.00586367 | 0.0145395 |
| 32 | ascr_fp | 18 | 0.0303406 | 0.0073875 | 0.0181447 |
| 32 | simple_insert_fp | 20 | 0.0301689 | 0.00753997 | 0.018629 |
| 64 | all_normals | 992 | 0.0265289 | 0.00586367 | 0.0145395 |
| 64 | ascr_fp | 17 | 0.0307398 | 0.00751816 | 0.0184374 |
| 64 | simple_insert_fp | 14 | 0.0286346 | 0.00723245 | 0.0177042 |
| 64 | ascr_specific_fp | 3 | 0.0405643 | 0.00885146 | 0.0218588 |
| 128 | all_normals | 992 | 0.0265289 | 0.00586367 | 0.0145395 |
| 128 | ascr_fp | 16 | 0.0312241 | 0.00767812 | 0.019002 |
| 128 | simple_insert_fp | 14 | 0.0313159 | 0.0074016 | 0.0181076 |
| 128 | ascr_specific_fp | 5 | 0.0276332 | 0.00802579 | 0.0203326 |

## Readout

- ASCR v3D improves generation-side high-frequency metrics relative to older ASCR, but downstream patch classification does not show a stable gain over simple-insert.
- At synthetic limit 32 and 64, ASCR has lower recall and lower AP than simple-insert.
- At synthetic limit 128, ASCR is close to simple-insert and has one extra true positive, but also two extra normal false positives.
- The ASCR-specific FP count is small at each limit. The main downstream failure is not a large new FP population; it is weaker positive generalization at low synthetic ratios.
- Normal FP feature summaries do not show a decisive highpass-only explanation from the validation crop statistics alone. The synthetic artifact likely affects learned positive features more than it creates many new validation-normal FPs.

## Artifacts

- `/root/autodl-tmp/dmgr-data/reports/downstream/ascr_v3d_downstream_closure/downstream_summary_with_deltas.csv`
- `/root/autodl-tmp/dmgr-data/reports/downstream/ascr_v3d_downstream_closure/fp_fn_overlap_summary.csv`
- `/root/autodl-tmp/dmgr-data/reports/downstream/ascr_v3d_downstream_closure/ranked_normal_fp_cases.csv`
- `/root/autodl-tmp/dmgr-data/reports/downstream/ascr_v3d_downstream_closure/ranked_positive_fn_cases.csv`
- `/root/autodl-tmp/dmgr-data/reports/downstream/ascr_v3d_downstream_closure/normal_fp_image_feature_summary.csv`
- `/root/autodl-tmp/dmgr-data/reports/downstream/ascr_v3d_downstream_closure/ascr_specific_positive_fn_limit32.png`
- `/root/autodl-tmp/dmgr-data/reports/downstream/ascr_v3d_downstream_closure/ascr_specific_normal_fp_limit64.png`
- `/root/autodl-tmp/dmgr-data/reports/downstream/ascr_v3d_downstream_closure/ascr_specific_positive_fn_limit64.png`
- `/root/autodl-tmp/dmgr-data/reports/downstream/ascr_v3d_downstream_closure/ascr_specific_normal_fp_limit128.png`
- `/root/autodl-tmp/dmgr-data/reports/downstream/ascr_v3d_downstream_closure/ascr_specific_positive_fn_limit128.png`
