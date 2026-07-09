# FROC Fixed-FP v1

Sliding windows are converted to candidates with NMS IoU=0.3 and component_filter=light. Thresholds are chosen from real normal validation patches to meet the FP/image target.

## real_lesion_val Positives

| Group | FP target | Realized FP/image | Image FP rate | Sensitivity |
| --- | ---: | ---: | ---: | ---: |
| simple_insert | 0.2 | 0.2500 +/- 0.0000 | 0.1647 | 0.1700 +/- 0.0177 |
| simple_insert | 0.5 | 0.5000 +/- 0.0000 | 0.2718 | 0.3463 +/- 0.0425 |
| simple_insert | 1.0 | 1.0000 +/- 0.0000 | 0.4301 | 0.6081 +/- 0.0462 |
| simple_insert | 2.0 | 2.0000 +/- 0.0000 | 0.5944 | 0.7356 +/- 0.0390 |
| simple_insert | 4.0 | 4.0000 +/- 0.0000 | 0.7235 | 0.8320 +/- 0.0566 |
| ascr | 0.2 | 0.2500 +/- 0.0000 | 0.1653 | 0.2053 +/- 0.0082 |
| ascr | 0.5 | 0.5000 +/- 0.0000 | 0.2675 | 0.4158 +/- 0.0365 |
| ascr | 1.0 | 1.0000 +/- 0.0000 | 0.4177 | 0.6257 +/- 0.0147 |
| ascr | 2.0 | 2.0000 +/- 0.0000 | 0.5649 | 0.7304 +/- 0.0265 |
| ascr | 4.0 | 4.0000 +/- 0.0000 | 0.6919 | 0.8269 +/- 0.0221 |

## Notes

- Sensitivity means at least one NMS candidate overlaps the lesion mask.
- Thresholds are calibrated only on real normal validation patches.
