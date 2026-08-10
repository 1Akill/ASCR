# ASCR feasibility-feedback tangent transport v3

Date: 2026-08-05  
Status: killed at the pre-registered 12-pair mechanism gate

## Change from v2

V3 retains the post-calibration, fixed-norm tangent state from v2. A valid
passing step increases phase by one source-anchor angle. A rejected step is not
applied and decreases phase by one source-anchor angle, with the anchor angle
as the fixed lower bound.

The change was motivated before implementation by v2 acceptance falling from
46.34%–65.52% at one to two angle units to 17%–23% above five units.

## Smoke

Smoke passed. The feedback controller increased the first pair's t>0
acceptance from v2's 17.24% to 47.42%. Two terminal uint8 pixels changed, both
inside support, with P95 norm error below 1e-7.

## Formal 12-pair result

| Metric | Result | Gate |
|---|---:|---:|
| Endpoint-active samples | 8 | >=5, pass |
| Changed terminal samples | 7 | >=5, pass |
| Changed fraction among endpoint-active | 87.5% | >=80%, pass |
| Changed pixels inside support | 44 | descriptive |
| Changed pixels outside support | 0 | 0, pass |
| Active valid t>0 rows | 551 | descriptive |
| Accepted t>0 rows | 227 | descriptive |
| Active valid t>0 acceptance | 41.20% | >=50%, **fail** |
| Supported source windows | 3 | >=3, pass |
| P95 norm error | 8.84e-8 | <=1e-5, pass |
| Finite diagnostics | 100% | required, pass |

Formal decision: `kill_persistent_transport_v3`. Detector training was not
started.

## Window analysis

| Source anchor | Valid rows | Accepted | Acceptance | Median phase | Maximum phase |
|---:|---:|---:|---:|---:|---:|
| 150 | 245 | 74 | 30.20% | 0.05 | 0.30 |
| 50 | 234 | 114 | 48.72% | 0.10 | 0.40 |
| 10 | 72 | 39 | 54.17% | 0.15 | 0.30 |

No persistent state originated at t=100 in the formal v3 trajectory. The
controller materially improves v2 but does not reach the registered gate.

## Mechanistic conclusion

The residual rejection is time structured. The shortest late window passes
50%, the t=50 window nearly passes, and the long t=150 window remains poor even
though feedback keeps its median phase at the single-angle floor. The dominant
defect is therefore a stale tangent direction, not merely excessive phase.

A successor should update direction when local continuation evidence reverses,
instead of further modifying phase magnitude. A bounded two-sided audit is the
cheapest next premise test: at rejected rows, evaluate the negative of the
transported tangent using the same phase and measure how often it restores
joint Local/Global feasibility. This tests sign drift without recomputing the
full tangent basis at every step. Only if reversal rescue is frequent should a
two-sided controller be implemented.

## Artifacts

- Config: `/root/code/ascr/confs/ascr_continuation_persistent_v3.yml`
- Gate: `/root/code/docs/research_ideas/ascr_full_tangent_direction_2026-08-05/PERSISTENT_TRANSPORT_GATE_V3.md`
- Formal summary: `/root/autodl-tmp/experiments/ascr/ascr-continuation-persistent-v3/generation/persistent_transport_report/summary.json`
- Per-sample changes: `/root/autodl-tmp/experiments/ascr/ascr-continuation-persistent-v3/generation/persistent_transport_report/by_sample.csv`

