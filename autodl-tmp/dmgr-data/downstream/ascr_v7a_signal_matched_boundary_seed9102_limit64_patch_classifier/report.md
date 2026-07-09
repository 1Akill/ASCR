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
| simple_insert | 509 | 3908 | 64 | 0.9936 | 0.8936 | 0.9906 | 0.0232 | 1.0000 | 0.9837 |
| ascr | 509 | 3908 | 64 | 0.9943 | 0.9091 | 0.9906 | 0.0202 | 1.0000 | 0.9852 |
| signal_matched_low_boundary | 509 | 3908 | 64 | 0.9943 | 0.9112 | 0.9906 | 0.0222 | 1.0000 | 0.9842 |
| signal_matched_high_boundary | 509 | 3908 | 64 | 0.9940 | 0.9051 | 0.9906 | 0.0222 | 1.0000 | 0.9842 |

## Interpretation Notes

- This is a small downstream sanity experiment, not the final detector.
- Real-only has no synthetic positives; augmented groups add exactly the same number of synthetic positives.
- The most important early signal is whether recall/sensitivity improves without raising normal patch FP.
