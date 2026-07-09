# Downstream Patch Classification v1

## Fixed Training Setting

- Task: 80x80 lesion patch classification.
- Seed: 9102
- Steps: 800
- Batch size: 64
- Optimizer: AdamW, lr=0.0003, weight_decay=0.0001
- Validation: real Local validation positives + real Global validation normal crops.
- All groups use the same model, validation set, seed, optimizer, steps, and evaluation script.

## Results

| Group | Train + | Train - | Synthetic + | AUC | AP | Recall@0.5 | Normal FP@0.5 | Sens@FPR<=5% | BalAcc@0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| real_only | 445 | 3908 | 0 | 0.9937 | 0.9037 | 0.9623 | 0.0272 | 1.0000 | 0.9675 |
| simple_insert | 466 | 3908 | 21 | 0.9940 | 0.9075 | 0.9434 | 0.0171 | 0.9906 | 0.9631 |
| ascr | 466 | 3908 | 21 | 0.9952 | 0.9162 | 0.9811 | 0.0222 | 1.0000 | 0.9795 |
| high_signal_low_boundary | 466 | 3908 | 21 | 0.9949 | 0.9142 | 0.9717 | 0.0242 | 1.0000 | 0.9738 |
| high_signal_high_boundary | 466 | 3908 | 21 | 0.9949 | 0.9185 | 0.9717 | 0.0151 | 1.0000 | 0.9783 |
| low_signal_low_boundary | 466 | 3908 | 21 | 0.9949 | 0.9136 | 1.0000 | 0.0282 | 1.0000 | 0.9859 |
| low_signal_high_boundary | 466 | 3908 | 21 | 0.9948 | 0.9116 | 0.9906 | 0.0272 | 1.0000 | 0.9817 |

## Interpretation Notes

- This is a small downstream sanity experiment, not the final detector.
- Real-only has no synthetic positives; augmented groups add exactly the same number of synthetic positives.
- The most important early signal is whether recall/sensitivity improves without raising normal patch FP.
