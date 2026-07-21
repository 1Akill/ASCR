# Step 5 — Full-Paper Deep Dive

Timestamp: 2026-07-14T14:39:05.480240+00:00

## Verified full-text findings

### Targeted False Positive Synthesis (MICCAI 2025)

- Problem: reduce false positives in polyp detection by generating challenging negative samples.
- Mechanism: a background-only DDPM plus DADA; detector gradients perturb each denoising step toward a user-defined illusory positive box, with local inpainting preserving context (Method §§2.1–2.3).
- Scope: Kvasir and an in-house polyp dataset; F1 improvements are reported. It generates negatives, not sample-level selection among synthetic positives, and does not optimize locked-FP FROC/CVaR.

### False Positive Sampling (IEEE Access 2024/arXiv)

- Problem: ground-truth sampling in 3D detection raises false positives.
- Mechanism: periodically collect predicted IoU-zero false-positive point-cloud crops into a database and insert them as negative training samples (Method §III-A).
- Scope: KITTI and Waymo. The paper explicitly reports that FP sampling alone is insufficient and works best combined with GT sampling. It does not estimate validation influence or a normal-tail functional.

### Learning to Reweight Examples (ICML 2018)

- Problem: robust learning under label noise and class imbalance.
- Mechanism: a one-step meta-gradient assigns non-negative example weights to minimize loss on a small clean validation set (Method §3.1, Eqs. 1–2).
- Scope: generic classification. It is the strongest mechanism overlap, but uses one aggregate validation loss rather than a two-coordinate operating-point influence vector with a Pareto constraint.

## Abstract/metadata-level fallbacks

- **Downstream Task-Oriented Generative Model Selections:** selects generator families for fraud detection under model-performance/interpretability constraints; PDF retrieval failed, so no sample-level mechanism claim is attributed.
- **Lung phantom synthetic CADe:** uses manufactured nodules plus augmentation and unlabeled clinical CT for false-positive reduction; full PDF endpoint returned HTML, so assessment is abstract-level.
- **Generative AI-Enhanced Microcalcification Detection:** exact mammography/microcalcification title, but Research Square PDF retrieval failed and no abstract was returned. It remains a novelty risk requiring manual retrieval before publication claims.
