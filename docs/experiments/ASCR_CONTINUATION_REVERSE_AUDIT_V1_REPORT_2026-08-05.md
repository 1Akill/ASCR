# ASCR rejected-row reverse tangent audit v1

Date: 2026-08-05  
Status: bidirectional sign controller killed at the 12-pair premise gate

## Question

V3 showed low acceptance in long anchor windows even when phase feedback kept
the state near its minimum angle. This read-only audit tested whether the
stored tangent had mainly reversed sign over time.

For every valid positive-direction rejection, the audit evaluated the negative
tangent at the identical phase and with the identical Local/Global tolerances.
The negative candidate was never applied and never updated phase.

## Smoke

The first locked pair contained 51 eligible rejections. Negative direction
rescued 15 (29.41%). The exported image was byte-identical to v3 and P95 norm
error was below 1e-7, so the audit advanced to 12 pairs.

## Formal result

| Metric | Result | Gate |
|---|---:|---:|
| Samples | 12 | fixed |
| Eligible positive rejections | 324 | >=100, pass |
| Negative-direction rescues | 53 | descriptive |
| Reverse rescue fraction | 16.36% | >=20%, **fail** |
| Source windows with rescue | 3 | >=2, pass |
| Exact v3 uint8 identity | 100% | required, pass |
| P95 reverse norm error | 8.84e-8 | <=1e-5, pass |
| Finite diagnostics | 100% | required, pass |

By source window:

| Source anchor | Eligible | Rescued | Rescue rate |
|---:|---:|---:|---:|
| 150 | 171 | 33 | 19.30% |
| 50 | 120 | 17 | 14.17% |
| 10 | 33 | 3 | 9.09% |

Formal decision: `kill_bidirectional_sign_controller`.

## Interpretation

Sign reversal is real but insufficient. Only one sixth of rejected rows become
jointly feasible under the exact negative direction, and no source window
individually reaches the registered 20% mechanism threshold. The trajectory
direction therefore drifts outside the one-dimensional span of the stored
anchor tangent rather than merely flipping sign.

The next mechanism test must ask whether event-triggered direction
re-estimation restores feasibility. Recomputing the complete tangent basis at
every timestep would be prohibitively expensive and unnecessary. A bounded
premise should recompute the full joint-Pareto direction only after a fixed
consecutive-rejection event, then measure immediate rescue and the lifetime of
the refreshed direction. No detector training is justified yet.

## Artifacts

- Config: `/root/code/ascr/confs/ascr_continuation_reverse_audit_v1.yml`
- Gate: `/root/code/docs/research_ideas/ascr_full_tangent_direction_2026-08-05/REVERSE_TANGENT_AUDIT_GATE_V1.md`
- Formal summary: `/root/autodl-tmp/experiments/ascr/ascr-continuation-reverse-audit-v1/generation/reverse_audit_report/summary.json`
- Identity table: `/root/autodl-tmp/experiments/ascr/ascr-continuation-reverse-audit-v1/generation/reverse_audit_report/by_sample.csv`

