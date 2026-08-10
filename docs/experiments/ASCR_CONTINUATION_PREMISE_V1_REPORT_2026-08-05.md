# ASCR Local/Global continuation premise audit v1

Date: 2026-08-05  
Status: completed; pre-registered gate failed  
Decision: do not implement a joint Local/Global compatibility repair from this audit

## Question

The audit tested whether the native `norm_only` ASCR correction creates a
stable conflict between Local lesion continuation and Global carrier
continuation. It used no detector, no external dataset, and no sampler change.

For the first 12 locked pairs, every active ASCR correction was replayed with
the same `x_t`, posterior noise, background restoration, and boundary lock.
The counterfactuals were zero correction, native correction, and two
deterministic sets of four equal-norm tangent probes. Probe timesteps were
150, 100, 50, and 10 of the existing 1000-step sampler.

## Engineering validation

The diagnostic-enabled and diagnostic-disabled one-pair smoke outputs were
byte-identical:

`6ffec4db731dc9eee1b6da1d7dc8a619b32e21230e010799d417d70bd28e9d0d`

Thus the separate diagnostic generators and counterfactual replays did not
change the actual sampled image. All formal-run trace values were finite. The
formal output contained 12 samples, 11,988 native rows, and 96 probe-set rows,
with 24 probe rows at each pre-registered timestep.

## Pre-registered gate result

| Criterion | Required | Observed | Result |
|---|---:|---:|---|
| Samples with an active correction | >=90% | 100% | pass |
| Opposite-sign Local/Global change | >=10% | 43.09% | pass |
| Negative tangent-gradient cosine | >=10% | 55.00% | pass |
| Repeatable conflict plus Pareto direction | >=10% | 30.00% | pass |
| Complete two-set coverage | >=90% | 100% | pass |
| Valid probe coverage | >=90% | 83.33% | fail |
| Probe-set conflict-sign agreement | >=80% | 60.00% | fail |
| Probe-set Pareto agreement | >=80% | 100% | pass |
| P95 effective-norm relative error | <=1% | 5.12% | fail |

The formal decision is `kill_joint_compatibility_direction`. The conflict
signal exists, but its direction is not repeatable enough under independent
probe bases to justify a joint optimizer.

## Failure localization

The valid-coverage and norm-error failures came entirely from
`sample_00003` and `sample_00008`. Each lesion mask contains one pixel. A
fixed-norm sphere in a one-dimensional support has no nonzero tangent space,
so the proposed tangent diagnostic is undefined for those cases. After a
post-hoc eligibility analysis excluding only these two mathematically
degenerate cases, the P95 norm error was `1.58e-7`; however, the conflict-sign
agreement remained 60%. The official pre-registered result was not replaced
by this post-hoc analysis.

Among the 10 tangent-eligible samples, probe-set conflict-sign agreement was:

| Timestep | Agreement | Both sets negative and Pareto-improving |
|---:|---:|---:|
| 150 | 40% | 20% |
| 100 | 40% | 20% |
| 50 | 80% | 40% |
| 10 | 80% | 40% |

The direction conflict is therefore more repeatable late in denoising, but it
does not meet the global stability requirement. Pareto existence alone is not
sufficient: in a finite probe span it was present in 95% of valid rows even
when the sign of the Local/Global relationship changed between probe bases.

## Mechanistic interpretation

The native correction often improves the Local continuation objective, while
its effect on the Global objective is much smaller and changes sign across
directions. This supports a scale-asymmetric picture rather than a stable
two-objective opposition. A joint Pareto repair would consequently be driven
by the sampled tangent basis and could change behavior across otherwise
equivalent probe sets.

The Local continuation input in this audit is the crop of the modified Global
state at `t-1`. It is intentionally not the independently noised Local source
trajectory. The result concerns compatibility after embedding into the Global
carrier, not ordinary Local-model self-consistency.

## Decision and next action

Do not implement Local-only, Global-only, or joint Pareto repair from this
premise audit. Do not tune the probe thresholds on these 12 cases. If this
research direction is revisited, it requires a new diagnostic formulation
that handles one-pixel supports explicitly and defines a basis-invariant
carrier response, rather than another hyperparameter sweep of the current
tangent probe.

## Artifacts

- Configuration: `/root/code/ascr/confs/ascr_continuation_premise_v1.yml`
- Raw trace: `/root/autodl-tmp/experiments/ascr/ascr-continuation-premise-v1/generation/continuation_diagnostic.csv`
- Machine summary: `/root/autodl-tmp/experiments/ascr/ascr-continuation-premise-v1/generation/premise_report/summary.json`
- Native strata: `/root/autodl-tmp/experiments/ascr/ascr-continuation-premise-v1/generation/premise_report/native_stratified.csv`
- Probe strata: `/root/autodl-tmp/experiments/ascr/ascr-continuation-premise-v1/generation/premise_report/probe_stratified.csv`
- Smoke identity: `/root/autodl-tmp/experiments/ascr/ascr-continuation-premise-v1/smoke_v2/identity.json`
