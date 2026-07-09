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
| simple_insert | 509 | 3908 | 64 | 0.9947 | 0.9099 | 1.0000 | 0.0141 | 1.0000 | 0.9929 |
| ascr | 509 | 3908 | 64 | 0.9947 | 0.9201 | 0.9057 | 0.0111 | 1.0000 | 0.9473 |
| signal_matched_low_boundary | 509 | 3908 | 64 | 0.9937 | 0.9015 | 0.8302 | 0.0111 | 1.0000 | 0.9095 |
| signal_matched_high_boundary | 509 | 3908 | 64 | 0.9942 | 0.9110 | 0.9245 | 0.0141 | 1.0000 | 0.9552 |

## Interpretation Notes

- This is a small downstream sanity experiment, not the final detector.
- Real-only has no synthetic positives; augmented groups add exactly the same number of synthetic positives.
- The most important early signal is whether recall/sensitivity improves without raising normal patch FP.
