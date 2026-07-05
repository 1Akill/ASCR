# ASCR Smoke Design

Goal: Decide whether ASCR is worth further investment by comparing it only against the current alpha-blend sampler.

Scope:
- Implement the smallest ASCR path inside the existing trajectory sampler.
- Run a two-stage smoke experiment.
- Do not rebuild historical baselines.
- Do not make any paper-level claim.

Decision rule:
1. Generation-side gate:
   ASCR must directionally improve lesion signal metrics over alpha-blend on the same seed and same batch, without obvious background damage.
2. Downstream-side gate:
   If generation-side passes, run one fixed-seed downstream smoke. ASCR must directionally improve at least one primary downstream metric over alpha-blend.
3. Continue only if both gates pass.

Generation-side smoke:
- Compare `legacy_blend` vs new `ascr_score_rect`.
- Use the same background set, local set, insert locations, and seed.
- Start with `n=16`.
- Metrics:
  - lesion signal: top-k bright response, bright component count, lesion contrast/high-frequency response
  - background preservation: mask-outside shift, boundary ring contamination

Downstream-side smoke:
- Use one fixed seed only.
- Keep the current downstream training/evaluation code unchanged.
- Replace only the synthetic positive source manifest: alpha-blend vs ASCR.
- Judge by direction only, not significance.

Implementation boundary:
- Primary file: `scripts/sample_global_local_rectified.py`
- Optional support in `dmgr_medical/calc_metrics.py` if needed for differentiable sparse-response guidance.
- No retraining of Global or Local diffusion models.
- No changes to the final held-out test protocol at this stage.

Non-goals:
- No external baseline.
- No mass pipeline.
- No multi-seed statistics.
- No held-out test reporting.
