# Downstream Patch Classification v1

## Fixed Training Setting

- Task: 80x80 lesion patch classification.
- Seed: 9103
- Steps: 800
- Batch size: 64
- Optimizer: AdamW, lr=0.0003, weight_decay=0.0001
- Validation: real Local validation positives + real Global validation normal crops.
- All groups use the same model, validation set, seed, optimizer, steps, and evaluation script.

## Results

| Group | Train + | Train - | Synthetic + | AUC | AP | Recall@0.5 | Normal FP@0.5 | Sens@FPR<=5% | BalAcc@0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| real_only | 445 | 3908 | 0 | 0.9944 | 0.9273 | 0.9717 | 0.0171 | 1.0000 | 0.9773 |
| simple_insert | 466 | 3908 | 21 | 0.9938 | 0.9077 | 0.9717 | 0.0222 | 1.0000 | 0.9748 |
| ascr | 466 | 3908 | 21 | 0.9941 | 0.9127 | 0.9906 | 0.0242 | 1.0000 | 0.9832 |
| high_signal_low_boundary | 466 | 3908 | 21 | 0.9932 | 0.9043 | 0.9623 | 0.0252 | 1.0000 | 0.9685 |
| high_signal_high_boundary | 466 | 3908 | 21 | 0.9937 | 0.9036 | 0.9717 | 0.0222 | 1.0000 | 0.9748 |
| low_signal_low_boundary | 466 | 3908 | 21 | 0.9936 | 0.9088 | 0.9906 | 0.0232 | 1.0000 | 0.9837 |
| low_signal_high_boundary | 466 | 3908 | 21 | 0.9938 | 0.9102 | 0.9811 | 0.0222 | 1.0000 | 0.9795 |

## Interpretation Notes

- This is a small downstream sanity experiment, not the final detector.
- Real-only has no synthetic positives; augmented groups add exactly the same number of synthetic positives.
- The most important early signal is whether recall/sensitivity improves without raising normal patch FP.
