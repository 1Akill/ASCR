# ASCR continuous persistent transport v1

Date: 2026-08-05  
Status: killed at the pre-registered one-pair smoke gate

## Intervention

An accepted joint-Pareto complete-tangent correction was converted to a
persistent unit target direction. Between fixed anchors `[150, 100, 50, 10]`,
the direction was reprojected into the tangent space of each current native
correction, rescaled to the current correction norm, and applied only when the
one-step Local and Global continuation losses were non-degrading within the
fixed tolerance. The state was also applied at t=0.

## Schedule diagnosis used before implementation

For the fixed 1000-step linear DDPM, `posterior_mean_coef1` at t=150, 100, 50,
and 10 is 0.0128, 0.0189, 0.0359, and 0.1363. The 21 previously accepted
repairs had median estimated x0 gray-domain L2 displacement 2.37. This explains
why isolated anchor updates normally entered the next state below one gray
level.

## Smoke result

| Metric | Result |
|---|---:|
| Active, geometrically valid t>0 transport rows | 58 |
| Accepted t>0 transport rows | 17 |
| Accepted fraction | 29.31% |
| Accepted source windows | 2 |
| Endpoint active and valid | yes |
| Endpoint applied angle | 0.047629 rad |
| Endpoint requested/effective delta L2 | 0.017864 / 0.017864 |
| Endpoint maximum float change | 1.824 gray levels |
| Endpoint pixels above one gray quantum | 1 |
| P95 correction-norm relative error | 8.02e-8 |
| Changed terminal uint8 pixels inside support | 0 |
| Changed terminal uint8 pixels outside support | 0 |

Decision: `kill_persistent_transport_v1`. The 12-pair mechanism run and all
detector training were not executed.

## Root cause

The t=0 angular intervention survived the posterior and clamping stages in
float space. It was then passed through the existing final real-reference
carrier projection:

`background + carrier_strength * (sample - background)`

The locked first case uses `carrier_strength = 0.05`. The largest 1.824-gray
float displacement was therefore reduced to about 0.091 gray before uint8
export and disappeared. The continuous state was attached to pre-calibration
`pred_x0`, while the load-bearing output state is the post-calibration carrier
residual.

## Consequence for a successor

A successor must not increase probe count, weaken the Local/Global gate, or
simply enlarge the old angle. It must define the persistent directional state
on the final calibrated carrier residual, after scalar carrier projection,
while preserving that residual's locked norm and the lesion support. This
tests directional redistribution without undoing the real-reference amplitude
calibration. It requires a new pre-registered mechanism version; v1 remains a
closed failure.

## Artifacts

- Config: `/root/code/ascr/confs/ascr_continuation_persistent_v1.yml`
- Gate: `/root/code/docs/research_ideas/ascr_full_tangent_direction_2026-08-05/PERSISTENT_TRANSPORT_GATE_V1.md`
- Smoke output: `/root/autodl-tmp/experiments/ascr/ascr-continuation-persistent-v1/smoke`
- Float diagnostic: `/root/autodl-tmp/experiments/ascr/ascr-continuation-persistent-v1/smoke-float-diagnostic`

