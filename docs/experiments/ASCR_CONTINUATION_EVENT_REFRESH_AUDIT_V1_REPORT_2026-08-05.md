# ASCR event-triggered full-direction refresh audit v1

Date: 2026-08-05  
Status: terminal stop for the complete-tangent continuation-control line

## Purpose

This was the final bounded test requested after v3 feedback reached only 41.20%
continuous acceptance and simple sign reversal rescued only 16.36% of rejected
rows. It tested whether recomputing the complete joint-Pareto direction at a
fixed three-consecutive-rejection event could restore feasibility and remain
valid for at least several subsequent timesteps.

## Locked protocol

Four even-index target cases retained their original two-item batch, batch
shape, and batch seed. One additional full-basis anchor was inserted at each
target's first three-rejection event from the completed v3 trace.

| Target | Seed | Refresh timestep |
|---|---:|---:|
| sample_00002 | 9103 | 143 |
| sample_00004 | 9105 | 47 |
| sample_00006 | 9107 | 37 |
| sample_00010 | 9111 | 138 |

The gate required at least 3/4 immediate refresh successes and median refreshed
direction lifetime of at least five consecutive accepted timesteps.

## Results

| Target | Immediate success | Accepted angle | Lifetime |
|---|---:|---:|---:|
| sample_00002 @ 143 | no | 0 | 0 |
| sample_00004 @ 47 | no | 0 | 0 |
| sample_00006 @ 37 | yes | 0.05 | 0 |
| sample_00010 @ 138 | no | 0 | 0 |

Aggregate result:

| Metric | Result | Gate |
|---|---:|---:|
| Successful refresh cases | 1/4 | >=3/4, fail |
| Immediate success fraction | 25% | >=75%, fail |
| Median successful-direction lifetime | 0 steps | >=5, fail |
| Maximum norm relative error | 0 | <=1e-5, pass |
| Finite diagnostics | 100% | required, pass |

The only accepted refresh, sample_00006 at t=37, decreased both objectives at
the event. At t=36 its transported candidate already failed because Global
continuation loss increased, so its consecutive lifetime was zero.

Formal decision: `stop_complete_tangent_continuation_line`.

## Final interpretation

The earlier 95% anchor-level Pareto availability is real but not load-bearing
for persistent control. A direction that is feasible under one-step finite
differences is usually rejected at the event itself or becomes invalid by the
next step. The continuation objectives define a rapidly changing local
geometry whose control cost is disproportionate to the unverified downstream
benefit.

The following variants are now closed and should not be retried by changing
angles, rejection count, cases, or thresholds:

- sparse four-anchor repair;
- persistent target holding;
- one-way integrated tangent phase;
- feasibility-feedback phase;
- bidirectional sign switching;
- event-triggered complete-direction refresh.

No detector training should be run for this branch. Future model work should
return to a more direct load-bearing variable tied to the generated lesion or
false-positive distribution rather than continuation-loss trajectory control.

## Artifacts

- Config: `/root/code/ascr/confs/ascr_continuation_event_refresh_audit_v1.yml`
- Gate: `/root/code/docs/research_ideas/ascr_full_tangent_direction_2026-08-05/EVENT_REFRESH_AUDIT_GATE_V1.md`
- Summary: `/root/autodl-tmp/experiments/ascr/ascr-continuation-event-refresh-audit-v1/event_refresh_report/summary.json`
- Case table: `/root/autodl-tmp/experiments/ascr/ascr-continuation-event-refresh-audit-v1/event_refresh_report/by_case.csv`

