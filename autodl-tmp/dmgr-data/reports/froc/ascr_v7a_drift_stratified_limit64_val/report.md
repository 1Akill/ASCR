# FROC Fixed-FP v1

Sliding windows are converted to candidates with NMS IoU=0.3 and component_filter=light. Thresholds are chosen from real normal validation patches to meet the FP/image target.

## real_lesion_val Positives

| Group | FP target | Realized FP/image | Image FP rate | Sensitivity |
| --- | ---: | ---: | ---: | ---: |
| real_only | 0.2 | 0.2500 +/- 0.0000 | 0.1636 | 0.1846 +/- 0.0394 |
| real_only | 0.5 | 0.5000 +/- 0.0000 | 0.2644 | 0.3815 +/- 0.0574 |
| real_only | 1.0 | 1.0000 +/- 0.0000 | 0.4271 | 0.6226 +/- 0.0677 |
| real_only | 2.0 | 2.0000 +/- 0.0000 | 0.5729 | 0.7284 +/- 0.0468 |
| real_only | 4.0 | 4.0000 +/- 0.0000 | 0.7046 | 0.8113 +/- 0.0462 |
| simple_insert | 0.2 | 0.2500 +/- 0.0000 | 0.1647 | 0.1700 +/- 0.0177 |
| simple_insert | 0.5 | 0.5000 +/- 0.0000 | 0.2718 | 0.3463 +/- 0.0425 |
| simple_insert | 1.0 | 1.0000 +/- 0.0000 | 0.4301 | 0.6081 +/- 0.0462 |
| simple_insert | 2.0 | 2.0000 +/- 0.0000 | 0.5944 | 0.7356 +/- 0.0390 |
| simple_insert | 4.0 | 4.0000 +/- 0.0000 | 0.7235 | 0.8320 +/- 0.0566 |
| ascr | 0.2 | 0.2500 +/- 0.0000 | 0.1657 | 0.1752 +/- 0.0126 |
| ascr | 0.5 | 0.5000 +/- 0.0000 | 0.2725 | 0.3733 +/- 0.0452 |
| ascr | 1.0 | 1.0000 +/- 0.0000 | 0.4288 | 0.6128 +/- 0.0404 |
| ascr | 2.0 | 2.0000 +/- 0.0000 | 0.5726 | 0.7284 +/- 0.0354 |
| ascr | 4.0 | 4.0000 +/- 0.0000 | 0.6993 | 0.8248 +/- 0.0771 |
| ascr_low_drift | 0.2 | 0.2500 +/- 0.0000 | 0.1626 | 0.1597 +/- 0.0109 |
| ascr_low_drift | 0.5 | 0.5000 +/- 0.0000 | 0.2651 | 0.3494 +/- 0.0218 |
| ascr_low_drift | 1.0 | 1.0000 +/- 0.0000 | 0.4288 | 0.6107 +/- 0.0466 |
| ascr_low_drift | 2.0 | 2.0000 +/- 0.0000 | 0.5773 | 0.7211 +/- 0.0307 |
| ascr_low_drift | 4.0 | 4.0000 +/- 0.0000 | 0.6999 | 0.8123 +/- 0.0365 |
| ascr_high_drift | 0.2 | 0.2500 +/- 0.0000 | 0.1643 | 0.1763 +/- 0.0294 |
| ascr_high_drift | 0.5 | 0.5000 +/- 0.0000 | 0.2681 | 0.3867 +/- 0.0664 |
| ascr_high_drift | 1.0 | 1.0000 +/- 0.0000 | 0.4254 | 0.6179 +/- 0.0117 |
| ascr_high_drift | 2.0 | 2.0000 +/- 0.0000 | 0.5733 | 0.7242 +/- 0.0343 |
| ascr_high_drift | 4.0 | 4.0000 +/- 0.0000 | 0.6808 | 0.8123 +/- 0.0333 |

## Notes

- Sensitivity means at least one NMS candidate overlaps the lesion mask.
- Thresholds are calibrated only on real normal validation patches.
