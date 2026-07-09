# FROC Fixed-FP v1

Sliding windows are converted to candidates with NMS IoU=0.3 and component_filter=light. Thresholds are chosen from real normal validation patches to meet the FP/image target.

## real_lesion_quicktest Positives

| Group | FP target | Realized FP/image | Image FP rate | Sensitivity |
| --- | ---: | ---: | ---: | ---: |
| real_only | 0.2 | 0.2500 +/- 0.0000 | 0.1609 | 0.1351 +/- 0.0324 |
| real_only | 0.5 | 0.5000 +/- 0.0000 | 0.2600 | 0.3723 +/- 0.0735 |
| real_only | 1.0 | 1.0000 +/- 0.0000 | 0.4235 | 0.6052 +/- 0.0976 |
| real_only | 2.0 | 2.0000 +/- 0.0000 | 0.5702 | 0.7177 +/- 0.0624 |
| real_only | 4.0 | 4.0000 +/- 0.0000 | 0.6981 | 0.8061 +/- 0.0591 |
| simple_insert | 0.2 | 0.2500 +/- 0.0000 | 0.1593 | 0.1299 +/- 0.0052 |
| simple_insert | 0.5 | 0.5000 +/- 0.0000 | 0.2631 | 0.3377 +/- 0.0736 |
| simple_insert | 1.0 | 1.0000 +/- 0.0000 | 0.4324 | 0.5957 +/- 0.0629 |
| simple_insert | 2.0 | 2.0000 +/- 0.0000 | 0.5891 | 0.7264 +/- 0.0499 |
| simple_insert | 4.0 | 4.0000 +/- 0.0000 | 0.7238 | 0.8251 +/- 0.0690 |
| ascr | 0.2 | 0.2500 +/- 0.0000 | 0.1583 | 0.1541 +/- 0.0030 |
| ascr | 0.5 | 0.5000 +/- 0.0000 | 0.2657 | 0.3844 +/- 0.0450 |
| ascr | 1.0 | 1.0000 +/- 0.0000 | 0.4067 | 0.5983 +/- 0.0245 |
| ascr | 2.0 | 2.0000 +/- 0.0000 | 0.5571 | 0.7039 +/- 0.0324 |
| ascr | 4.0 | 4.0000 +/- 0.0000 | 0.6866 | 0.8251 +/- 0.0404 |

## Notes

- Sensitivity means at least one NMS candidate overlaps the lesion mask.
- Thresholds are calibrated only on real normal validation patches.
