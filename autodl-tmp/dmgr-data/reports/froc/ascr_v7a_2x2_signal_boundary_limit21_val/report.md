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
| simple_insert | 0.2 | 0.2500 +/- 0.0000 | 0.1643 | 0.1721 +/- 0.0253 |
| simple_insert | 0.5 | 0.5000 +/- 0.0000 | 0.2722 | 0.3722 +/- 0.0913 |
| simple_insert | 1.0 | 1.0000 +/- 0.0000 | 0.4197 | 0.5599 +/- 0.0911 |
| simple_insert | 2.0 | 2.0000 +/- 0.0000 | 0.5548 | 0.6522 +/- 0.0746 |
| simple_insert | 4.0 | 4.0000 +/- 0.0000 | 0.6717 | 0.7444 +/- 0.0980 |
| ascr | 0.2 | 0.2500 +/- 0.0000 | 0.1650 | 0.1773 +/- 0.0325 |
| ascr | 0.5 | 0.5000 +/- 0.0000 | 0.2705 | 0.3898 +/- 0.0882 |
| ascr | 1.0 | 1.0000 +/- 0.0000 | 0.4301 | 0.6267 +/- 0.0285 |
| ascr | 2.0 | 2.0000 +/- 0.0000 | 0.5749 | 0.7335 +/- 0.0229 |
| ascr | 4.0 | 4.0000 +/- 0.0000 | 0.6966 | 0.8383 +/- 0.0280 |
| high_signal_low_boundary | 0.2 | 0.2500 +/- 0.0000 | 0.1650 | 0.1908 +/- 0.0471 |
| high_signal_low_boundary | 0.5 | 0.5000 +/- 0.0000 | 0.2698 | 0.3919 +/- 0.1028 |
| high_signal_low_boundary | 1.0 | 1.0000 +/- 0.0000 | 0.4173 | 0.5713 +/- 0.1234 |
| high_signal_low_boundary | 2.0 | 2.0000 +/- 0.0000 | 0.5598 | 0.6677 +/- 0.1232 |
| high_signal_low_boundary | 4.0 | 4.0000 +/- 0.0000 | 0.6821 | 0.7776 +/- 0.0985 |
| high_signal_high_boundary | 0.2 | 0.2500 +/- 0.0000 | 0.1650 | 0.1783 +/- 0.0406 |
| high_signal_high_boundary | 0.5 | 0.5000 +/- 0.0000 | 0.2715 | 0.3836 +/- 0.0880 |
| high_signal_high_boundary | 1.0 | 1.0000 +/- 0.0000 | 0.4227 | 0.5542 +/- 0.1109 |
| high_signal_high_boundary | 2.0 | 2.0000 +/- 0.0000 | 0.5554 | 0.6656 +/- 0.1001 |
| high_signal_high_boundary | 4.0 | 4.0000 +/- 0.0000 | 0.6831 | 0.7719 +/- 0.0466 |
| low_signal_low_boundary | 0.2 | 0.2500 +/- 0.0000 | 0.1636 | 0.1721 +/- 0.0279 |
| low_signal_low_boundary | 0.5 | 0.5000 +/- 0.0000 | 0.2681 | 0.3878 +/- 0.0564 |
| low_signal_low_boundary | 1.0 | 1.0000 +/- 0.0000 | 0.4110 | 0.5708 +/- 0.0838 |
| low_signal_low_boundary | 2.0 | 2.0000 +/- 0.0000 | 0.5561 | 0.6739 +/- 0.1042 |
| low_signal_low_boundary | 4.0 | 4.0000 +/- 0.0000 | 0.6929 | 0.7843 +/- 0.0799 |
| low_signal_high_boundary | 0.2 | 0.2500 +/- 0.0000 | 0.1606 | 0.1980 +/- 0.0468 |
| low_signal_high_boundary | 0.5 | 0.5000 +/- 0.0000 | 0.2618 | 0.4023 +/- 0.0845 |
| low_signal_high_boundary | 1.0 | 1.0000 +/- 0.0000 | 0.4093 | 0.5832 +/- 0.0583 |
| low_signal_high_boundary | 2.0 | 2.0000 +/- 0.0000 | 0.5642 | 0.6770 +/- 0.0604 |
| low_signal_high_boundary | 4.0 | 4.0000 +/- 0.0000 | 0.6781 | 0.7460 +/- 0.0689 |

## Notes

- Sensitivity means at least one NMS candidate overlaps the lesion mask.
- Thresholds are calibrated only on real normal validation patches.
