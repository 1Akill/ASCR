# ASCR complete-tangent continuation audit v2

Date: 2026-08-05  
Status: completed; all pre-registered premise gates passed  
Decision: advance to a new mechanism audit; do not yet change the sampler

## Structural change from v1

The v1 audit estimated Local and Global continuation gradients in two random
four-dimensional probe spans. Their conflict signs agreed only 60% of the
time. V2 did not increase the number of random probes. For every lesion with
`d` active support pixels, it constructed a deterministic Householder basis
spanning all `d-1` directions orthogonal to the native correction. The reported
cosine is the Local/Global gradient cosine in the complete available tangent
space.

One-pixel lesions have tangent dimension zero. They were retained in native
continuation statistics and explicitly marked tangent-ineligible.

## Protocol

- First 12 locked pairs from the unchanged manifest.
- Existing `norm_only` RCCP-ASCR parent.
- Existing 1000-step sampler and active correction schedule.
- Full tangent evaluation at timesteps 150, 100, 50, and 10.
- Identical `x_t`, posterior noise, background restoration, and boundary lock
  for all counterfactual transitions.
- No detector, external dataset, or sampler intervention.
- Central geodesic finite difference angle: 0.05 radians.

## Engineering validation

The one-pair diagnostic-disabled and diagnostic-enabled samples were exactly
uint8-identical. Their SHA-256 was:

`6ffec4db731dc9eee1b6da1d7dc8a619b32e21230e010799d417d70bd28e9d0d`

The formal trace contained 12 samples, 11,988 native rows, and 48 full-basis
rows. All values were finite. Correction energy outside the declared support
was exactly zero. P95 effective-norm relative error was `1.24e-7`.

## Pre-registered gate

| Criterion | Required | Observed | Result |
|---|---:|---:|---|
| Samples with active correction | >=90% | 100% | pass |
| Tangent-eligible samples | >=8 | 10 | pass |
| Valid eligible sample-timesteps | >=90% | 100% | pass |
| Native opposite-sign change | >=10% | 43.09% | pass |
| Negative full-space gradient cosine | >=10% | 45.00% | pass |
| Pareto direction | >=10% | 95.00% | pass |
| Supported probe timesteps | >=3/4 | 4/4 | pass |
| P95 effective-norm error | <=1% | 0.0000124% | pass |
| P95 correction outside support | <=0.0001% | 0% | pass |

Formal decision: `advance_to_new_idea_audit`.

## Timestep structure

| Timestep | Negative cosine | Pareto direction | Mean cosine |
|---:|---:|---:|---:|
| 150 | 20% | 100% | +0.312 |
| 100 | 50% | 90% | -0.109 |
| 50 | 70% | 90% | -0.134 |
| 10 | 40% | 100% | +0.059 |

The conflict is strongest around timesteps 50 and 100. It is not a fixed
per-lesion property: several samples change cosine sign over time. A static
global projection or one correction direction per lesion is therefore poorly
matched to the observed mechanism.

Two one-dimensional tangent cases at support dimension two produced cosine
values exactly `+1` or `-1`. At the two `-1` points no simultaneous first-order
descent direction exists, explaining the two non-Pareto rows. In all higher
dimensional eligible cases a Pareto direction existed.

## Interpretation

V2 changes the conclusion of the premise stage, not the status of the old
candidate. A measurable Local/Global continuation conflict exists in the full
available direction space, and the v1 random-span instability was an estimator
problem. However, the conflict changes with timestep and is asymmetric in
scale: Local gradient norms are roughly `1e-5` to `1e-3`, whereas Global norms
are roughly `1e-10` to `1e-8`. Any joint update must normalize objectives and
activate only where the continuation geometry warrants it.

The old rejected joint optimizer remains invalid because it changed Local and
Global preservation simultaneously without isolated arms and used an
arbitrary optimization budget. V2 does not authorize restoring that design.

## Required next mechanism audit

The next candidate should be a timestep-local analytic multi-objective
projection in the complete lesion tangent space, with no learned predictor and
no random basis. It must define Local-only, Global-only, and joint arms under
the same per-step norm. Before generation, its finite-difference gradient must
show angle convergence, for example agreement between 0.05 and 0.025 radians.
The joint arm may proceed only if it improves both continuation objectives over
the native direction and later beats both isolated arms.

## Artifacts

- Config: `/root/code/ascr/confs/ascr_continuation_full_tangent_v2.yml`
- Trace: `/root/autodl-tmp/experiments/ascr/ascr-continuation-full-tangent-v2/generation/continuation_diagnostic.csv`
- Summary: `/root/autodl-tmp/experiments/ascr/ascr-continuation-full-tangent-v2/generation/full_tangent_report/summary.json`
- Timestep table: `/root/autodl-tmp/experiments/ascr/ascr-continuation-full-tangent-v2/generation/full_tangent_report/by_timestep.csv`
- Sample table: `/root/autodl-tmp/experiments/ascr/ascr-continuation-full-tangent-v2/generation/full_tangent_report/by_sample.csv`
- Smoke identity: `/root/autodl-tmp/experiments/ascr/ascr-continuation-full-tangent-v2/smoke/identity.json`
