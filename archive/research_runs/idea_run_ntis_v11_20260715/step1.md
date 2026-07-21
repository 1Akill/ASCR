# Step 1 — Decompose the novelty

Timestamp: 2026-07-15T05:58:18.874184+00:00

- **Problem framing:** Select individual synthetic mammography lesion positives using only patient-disjoint training folds so that retraining improves low-FP lesion sensitivity without worsening the extreme normal-score tail.
- **Core mechanism:** Trajectory-Spectral Selection (TSS) propagates each candidate through a low-rank curvature subspace across training checkpoints, predicts a two-coordinate post-retraining response (low-FP lesion benefit and normal-tail CVaR harm), attaches train-computable ordering-error intervals, and retains only stable Pareto-safe candidates.
- **Key insight:** fixed-predictor and classifier-head scores cannot capture representation-mediated rank reversals; candidate value must be tied to the training trajectory and both clinical operating-point objectives.
- **Application domain:** synthetic augmentation for mammography lesion detection, with CBIS train-only selection and an untouched frozen test.
