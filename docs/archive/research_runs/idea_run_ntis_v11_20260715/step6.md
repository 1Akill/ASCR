# Step 6 — Comparison

Timestamp: 2026-07-15T05:58:18.874184+00:00

- **Proposed work**
  - Title: Trajectory-Spectral Selection for Low-False-Positive Synthetic Lesion Augmentation
  - Problem framing: candidate-level train-only selection under low-FP lesion and normal-tail objectives
  - Core mechanism: low-rank curvature propagation across checkpoints with ordering-error intervals
  - Key insight: fixed predictors miss representation-mediated rank reversals
  - Application domain: mammography detection

- **ALinFiK** — 3 axes match (problem framing, future-influence mechanism, key insight); application differs. **Level 2 — High Overlap.**
- **TracIn** — 2 axes match (trajectory influence and representation-training insight); framing and application differ. **Level 3 — Medium Overlap.**
- **Learning to Reweight Examples** — 2 axes match (sample weighting and differentiating through training); dual objective and application differ. **Level 3 — Medium Overlap.**
- **ScaleBiO** — 2 axes match (data reweighting and training-aware optimization); candidate mechanism and application differ. **Level 3 — Medium Overlap.**
- **LiBaGS** — 2 axes match (individual synthetic selection and boundary utility); retraining-aware mechanism and tail objective differ. **Level 3 — Medium Overlap.**
- **CCDM** — 2 axes match (synthetic detection utility and vision application); granularity and mechanism differ. **Level 3 — Medium Overlap.**
- **Downstream Task-Oriented Generative Model Selections** — 1 axis matches (downstream-oriented synthetic utility). **Level 4 — Low Overlap.**
