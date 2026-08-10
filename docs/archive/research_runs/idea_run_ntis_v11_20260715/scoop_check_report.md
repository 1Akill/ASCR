# Scoop-Check: Trajectory-Spectral Selection

## Verdict

**Level 2 — High Overlap.** The broad mechanism is not new: ALinFiK already predicts future data influence using early gradients and Hessian-based stability; TracIn already aggregates checkpoint gradient influence; bilevel reweighting is established by Learning to Reweight and ScaleBiO. No paper found matches all four axes, but the delta rests on one narrow combined axis and is therefore fragile.

## Delta

> Unlike ALinFiK, which predicts single-loss future influence from early gradient alignment under LLM gradient-stability assumptions, TSS estimates a patient-cross-fitted two-coordinate post-retraining response in a low-rank curvature subspace and certifies when candidate ordering survives approximation, yielding explicit low-FP lesion-benefit versus normal-tail-risk selection.

## Decomposed claim

- **Problem framing:** Select individual synthetic mammography lesion positives using only patient-disjoint training folds so that retraining improves low-FP lesion sensitivity without worsening the extreme normal-score tail.
- **Core mechanism:** Trajectory-Spectral Selection (TSS) propagates each candidate through a low-rank curvature subspace across training checkpoints, predicts a two-coordinate post-retraining response (low-FP lesion benefit and normal-tail CVaR harm), attaches train-computable ordering-error intervals, and retains only stable Pareto-safe candidates.
- **Key insight:** fixed-predictor and classifier-head scores cannot capture representation-mediated rank reversals; candidate value must be tied to the training trajectory and both clinical operating-point objectives.
- **Application domain:** synthetic augmentation for mammography lesion detection, with CBIS train-only selection and an untouched frozen test.

## Structured papers

All 76 deduplicated API papers are rendered with the required fields in [step3.md](step3.md); complete per-source tables and connector errors are in [allinone.md](allinone.md). The seven full-paper candidates are recorded in [step5.md](step5.md).

## Comparison result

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

## Decision

Do not present “trajectory influence,” “future influence,” “unrolled selection,” or “low-rank curvature valuation” alone as novel. Continue only if a cheap diagnostic shows that the two-coordinate ordering interval predicts actual candidate-level retraining rank reversals better than ALinFiK/LinFiK, TracInCP, Ren-style meta-reweighting, LiBaGS, and CCDM.
