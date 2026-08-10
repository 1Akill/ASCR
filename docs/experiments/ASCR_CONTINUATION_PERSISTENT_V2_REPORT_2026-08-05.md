# ASCR post-calibration integrated tangent transport v2

Date: 2026-08-05  
Status: killed at the pre-registered 12-pair mechanism gate

## Structural change from v1

V2 stores the accepted complete-tangent direction as an angular velocity and
integrates the phase only on t>0 steps that pass both Local and Global
continuation checks. After the fixed real-reference carrier projection, the
integrated phase rotates the calibrated lesion residual while preserving its
post-calibration L2 norm and lesion support.

This moves the state after the v1 failure point without increasing the locked
real-reference residual amplitude.

## Smoke

The first locked pair passed smoke:

- two terminal uint8 pixels changed;
- both changes were inside support;
- maximum integer change was one gray level;
- calibrated residual norm error was zero;
- endpoint integrated phase was 0.30 rad.

## Formal 12-pair result

| Metric | Result | Gate |
|---|---:|---:|
| Endpoint-active samples | 8 | >=5, pass |
| Changed terminal samples | 8 | >=5, pass |
| Changed fraction among endpoint-active | 100% | >=80%, pass |
| Changed pixels inside support | 49 | descriptive |
| Changed pixels outside support | 0 | 0, pass |
| Active valid t>0 rows | 571 | descriptive |
| Accepted t>0 rows | 157 | descriptive |
| Active valid t>0 acceptance | 27.50% | >=50%, **fail** |
| Supported source windows | 4/4 | >=3, pass |
| P95 calibrated norm error | 8.84e-8 | <=1e-5, pass |
| Finite diagnostics | 100% | required, pass |

By source window:

| Source anchor | Valid rows | Accepted | Acceptance | Maximum phase |
|---:|---:|---:|---:|---:|
| 150 | 245 | 61 | 24.90% | 1.10 rad |
| 100 | 98 | 14 | 14.29% | 0.45 rad |
| 50 | 156 | 49 | 31.41% | 0.75 rad |
| 10 | 72 | 33 | 45.83% | 0.30 rad |

Formal decision: `kill_persistent_transport_v2`. Detector training was not
started.

## Interpretation

V2 resolves the terminal-survival defect: every sample with an active endpoint
state changes in the exported uint8 image, and no change leaks outside support.
However, the integrated phase is not continuously compatible with both
continuation objectives. As phase grows, the same state is repeatedly rejected;
only 27.50% of valid active trajectory rows accept it. The endpoint action is
therefore better described as a supported, fixed-norm terminal redistribution
than as stable continuous trajectory control.

The next structural candidate should not relax the 50% gate or enlarge the
angle. A defensible successor is a feasibility-controlled phase integrator:
increase phase by one accepted anchor angle after a passing step, decrease it
by one angle after a rejected step, and never apply a rejected state. This uses
the observed two-objective feasibility boundary as feedback instead of letting
phase grow until long rejection runs occur. It must be registered as a new
version and pass the same detector-free gate.

## Artifacts

- Config: `/root/code/ascr/confs/ascr_continuation_persistent_v2.yml`
- Gate: `/root/code/docs/research_ideas/ascr_full_tangent_direction_2026-08-05/PERSISTENT_TRANSPORT_GATE_V2.md`
- Smoke: `/root/autodl-tmp/experiments/ascr/ascr-continuation-persistent-v2/smoke`
- Formal generation: `/root/autodl-tmp/experiments/ascr/ascr-continuation-persistent-v2/generation`
- Summary: `/root/autodl-tmp/experiments/ascr/ascr-continuation-persistent-v2/generation/persistent_transport_report/summary.json`
- Per-sample changes: `/root/autodl-tmp/experiments/ascr/ascr-continuation-persistent-v2/generation/persistent_transport_report/by_sample.csv`

