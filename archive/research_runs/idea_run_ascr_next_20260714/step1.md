# Step 1 — Decompose the Novelty

Timestamp: 2026-07-14T14:39:05.469756+00:00

- **Problem framing:** Synthetic microcalcification augmentation improves recalibrated lesion-level FROC sensitivity, but produces seed-unstable false positives at a locked canonical threshold; direct hard-negative addition and lesion-context pair losses did not solve the trade-off.
- **Core mechanism:** Cross-fitted sample-level influence on a low-FP positive surrogate and normal-score-tail CVaR, followed by Pareto-safe selection/weighting.
- **Key insight:** A synthetic positive is useful only if its training gradient helps lesion detection without pushing the locked-threshold normal tail upward; generic validation loss hides this two-sided effect.
- **Application domain:** Lesion-level microcalcification detection with FP per 256×256 evaluation patch and a new independent confirmation design.
