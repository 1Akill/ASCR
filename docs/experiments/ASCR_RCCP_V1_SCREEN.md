# ASCR RCCP v1 screen

## Status

Stopped after the prespecified seed-9201 CBIS-validation gate. The projected
real-reference direction was non-inferior to the parent and slightly better
than the equal-rank random basis, but worse than the matched-norm control.
Consequently, RCCP v1 does not establish a direction-specific benefit and is
not expanded to seeds 9202--9205 or external datasets.

## Structural change

RCCP projects the Local--Global predicted-x0 residual into a conditional
subspace fitted from real CBIS-train microcalcification residuals before the
unchanged ASCR score rectification. It does not use detector scores, external
data, a learned critic, or a new diffusion checkpoint.

The load-bearing diagnostic is standardized projection-out energy:

\[
\rho_\perp = \frac{\|z-U^\top U z\|_2^2}{\|z\|_2^2+\epsilon}.
\]

## Fixed variants

- `project`: real-reference conditional basis.
- `random_basis`: deterministic equal-rank Haar basis with matched output norm.
- `norm_only`: raw residual direction with the exact RCCP output norm.
- `parent`: matched real-reference-v3 ASCR without RCCP.

## Reference bank

- Source: CBIS local-80 clinical manifest, train split only.
- Valid real patches: 445.
- Conditions: breast density, detected microcalcification support area, and
  carrier-background standard deviation, with deterministic hierarchical
  fallback.
- Carrier estimate: TELEA inpainting over the same robust microcalcification
  support detector already used by the ASCR composition path.
- PCA target: 95% explained variance, capped at rank 32.
- External data used: no.
- Artifact: `/root/autodl-tmp/experiments/ascr/ascr-rccp-v1/reference_bank/rccp_reference_bank.npz`.

The rank cap reaches the 95% target in most specific groups but binds in the
global and some density-level fallback groups. This is recorded as a limitation
and must not be hidden when interpreting the gate.

## Verification

- Targeted tests: 57 passed.
- Real GPU smoke: project, random-basis, norm-only, and parent paths each
  generated a locked sample successfully.
- Four-sample project smoke covered carrier strengths 0.05, 0.10, 0.25, and
  0.50. Mean absolute change inside support versus stored v3 increased from
  0.019 to 1.439 gray levels across those strengths, showing that terminal
  carrier strength controls the observable intervention magnitude.
- Sample-00000 project trace: conditional group
  `density=2|area=1|std=0`, rank 13, 200 active steps, mean
  `rho_perp=0.519`, and mean projected output norm 0.674.

## Locked gate

The first selection surface is CBIS development with detector seed 9201.
INbreast and VinDr remain evaluation-only. All four arms use the same detector
initialization, sampler seed, augmentation seed, negative-crop seed, 66-image
synthetic budget, 800 optimization steps, BCE loss, and SWA start at step 640.

The FROC gate tests CPM and sensitivity preservation. It cannot test the
configured fixed-threshold normal-FP reduction, because FROC thresholds are
independently calibrated to the requested FP/image targets. That criterion
would require a separate threshold-transfer audit and is deliberately not
claimed here.

### Seed-9201 CBIS-validation results

| Arm | 0.25 FP | 0.5 FP | 1 FP | 2 FP | 4 FP | CPM | Mean 1--2 FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| parent | 34.21% | 59.10% | 76.98% | 87.25% | 95.02% | 70.51% | 82.12% |
| project | 32.97% | 58.16% | 76.36% | 87.25% | 93.78% | 69.70% | 81.80% |
| random_basis | 32.35% | 58.16% | 76.67% | 86.00% | 94.71% | 69.58% | 81.34% |
| norm_only | 33.90% | 60.96% | 78.23% | 87.56% | 94.40% | 71.01% | 82.89% |

Project deltas were:

| Contrast | Delta CPM | Delta mean 0.25--0.5 FP | Delta mean 1--2 FP |
|---|---:|---:|---:|
| project - parent | -0.81 pp | -1.09 pp | -0.31 pp |
| project - random_basis | +0.12 pp | +0.31 pp | +0.47 pp |
| project - norm_only | -1.31 pp | -1.87 pp | -1.09 pp |

The project arm passed the declared parent non-inferiority margins of 1.0 pp
for CPM and 1.5 pp for mean sensitivity at 1--2 FP/image. It failed the
load-bearing direction-specificity test because it did not outperform the
matched-norm control. The best arm at this seed was `norm_only`, not the real
reference projection.

### Decision

Stop RCCP v1. Do not run seeds 9202--9205, fixed-threshold normal-FP transfer,
INbreast, or VinDr. The result supports at most an amplitude-control effect;
it does not support the claim that the CBIS real-reference PCA direction is the
useful intervention.

Artifacts:

- Four-arm runner: `ascr/scripts/run_ascr_rccp_gate.py`.
- Per-arm FROC metrics: `/root/autodl-tmp/experiments/ascr/ascr-rccp-v1/cbis_validation/seed9201/`.
- Aggregate table: `/root/autodl-tmp/experiments/ascr/ascr-rccp-v1/analysis/cbis_validation_metrics.csv`.
- Direct contrasts: `/root/autodl-tmp/experiments/ascr/ascr-rccp-v1/analysis/cbis_validation_comparisons.csv`.
- Machine-readable decision: `/root/autodl-tmp/experiments/ascr/ascr-rccp-v1/analysis/cbis_validation_gate.json`.
