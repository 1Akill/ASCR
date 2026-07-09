# Downstream Patch Classification v1

## Fixed Training Setting

- Task: 80x80 lesion patch classification.
- Seed: 9101
- Steps: 800
- Batch size: 64
- Optimizer: AdamW, lr=0.0003, weight_decay=0.0001
- Validation: real Local validation positives + real Global validation normal crops.
- All groups use the same model, validation set, seed, optimizer, steps, and evaluation script.

## Results

| Group | Train + | Train - | Synthetic + | AUC | AP | Recall@0.5 | Normal FP@0.5 | Sens@FPR<=5% | BalAcc@0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| real_only | 445 | 3908 | 0 | 0.9934 | 0.8987 | 0.9057 | 0.0151 | 1.0000 | 0.9453 |
| simple_insert | 466 | 3908 | 21 | 0.9915 | 0.8713 | 0.9906 | 0.0312 | 1.0000 | 0.9797 |
| ascr | 466 | 3908 | 21 | 0.9926 | 0.8820 | 0.9906 | 0.0242 | 1.0000 | 0.9832 |
| high_signal_low_boundary | 466 | 3908 | 21 | 0.9926 | 0.8843 | 0.9906 | 0.0302 | 1.0000 | 0.9802 |
| high_signal_high_boundary | 466 | 3908 | 21 | 0.9931 | 0.8871 | 1.0000 | 0.0312 | 1.0000 | 0.9844 |
| low_signal_low_boundary | 466 | 3908 | 21 | 0.9924 | 0.8848 | 0.9906 | 0.0262 | 1.0000 | 0.9822 |
| low_signal_high_boundary | 466 | 3908 | 21 | 0.9899 | 0.8642 | 0.9906 | 0.0423 | 0.9906 | 0.9741 |

## Interpretation Notes

- This is a small downstream sanity experiment, not the final detector.
- Real-only has no synthetic positives; augmented groups add exactly the same number of synthetic positives.
- The most important early signal is whether recall/sensitivity improves without raising normal patch FP.
