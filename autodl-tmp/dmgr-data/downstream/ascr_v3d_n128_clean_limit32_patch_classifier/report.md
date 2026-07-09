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
| copy_paste | 477 | 3908 | 32 | 0.9951 | 0.9231 | 1.0000 | 0.0202 | 1.0000 | 0.9899 |
| simple_insert | 477 | 3908 | 32 | 0.9951 | 0.9231 | 1.0000 | 0.0202 | 1.0000 | 0.9899 |
| ascr | 477 | 3908 | 32 | 0.9942 | 0.9075 | 0.9623 | 0.0181 | 1.0000 | 0.9721 |

## Interpretation Notes

- This is a small downstream sanity experiment, not the final detector.
- Real-only has no synthetic positives; augmented groups add exactly the same number of synthetic positives.
- The most important early signal is whether recall/sensitivity improves without raising normal patch FP.
