# Next experiment: representation-mediated sign recovery

## Decision

Do not implement the full Trajectory-Spectral Utility Selection (TSUS) pipeline yet. First test whether short representation updates produce any candidate-level Pareto-safe effects that the failed classifier-head NTIS v1 could not represent.

## Scope

- CBIS train cohort only.
- Two patient-disjoint folds.
- Twelve preregistered canonical ASCR candidates chosen before any response measurement, stratified by lesion size, density, and pathology metadata where possible.
- No CBIS validation, frozen CBIS test, or INbreast.
- Small CNN only.

## Controlled intervention

1. Train one real-only base checkpoint per fold for 200 steps.
2. Freeze a sequence of 20 real minibatches per fold.
3. For each candidate, clone the same base checkpoint and optimizer state.
4. In each of the 20 updates, replace one real positive with the candidate while preserving the positive/negative batch ratio.
5. Run a matched control that replaces the same slot with a real positive drawn from a preregistered sequence.
6. On the held-out train patients, compute candidate-minus-control changes in the lesion low-FP margin objective and normal-score CVaR_0.90. The CVaR level remains 0.90 in this diagnostic because each fold has too few independent normal patients for a stable 0.99 estimate.

## Estimators to compare

- Failed NTIS v1 classifier-head cosine.
- One-step last-convolution-block unrolled response.
- Five-step last-convolution-block unrolled response.
- TracInCP over the same saved checkpoints.

The full trajectory-spectral curvature estimator is deliberately excluded from this diagnostic. Its premise is not supported until a cheaper representation-aware estimator recovers the direction of actual short retraining.

## Primary validity checks

- At least two of twelve candidates have actual lesion benefit greater than zero and actual normal-tail change less than or equal to zero in both folds.
- A representation-aware estimator has Spearman correlation at least 0.50 with actual candidate utility for both coordinates and exceeds the classifier-head estimator by at least 0.20 on their mean correlation.
- Permuting candidate response vectors reduces mean rank correlation to at most 0.10.
- Candidate/control parameter displacement is nonzero in the last convolutional block; otherwise the intervention dose is too weak to test representation mediation.

## Stop conditions

- No candidate is Pareto-safe in both folds.
- One-step or five-step representation-aware estimates do not outperform classifier-head NTIS v1.
- The apparent signal survives response-vector permutation.
- Results depend on changing the positive/negative batch ratio or using CBIS validation.

If any stop condition fires, do not implement TSUS. If the diagnostic passes, implement only the smallest low-rank curvature prototype and compare it directly with TracInCP, ALinFiK/LinFiK, LiBaGS, CCDM, and Ren-style meta-reweighting before a full 66-candidate run.
