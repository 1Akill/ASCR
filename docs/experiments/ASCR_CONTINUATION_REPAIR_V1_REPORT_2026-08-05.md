# ASCR complete-tangent continuation repair v1

Date: 2026-08-05  
Status: stopped after joint-Pareto 12-pair basic gate  
Decision: reject the four-timestep small-angle repair

## Tested mechanism

At timesteps 150, 100, 50, and 10, the method reconstructed the complete
fixed-norm tangent space of the native ASCR correction. It formed a
scale-normalized joint descent direction from the Local and Global continuation
gradients and tested geodesic angles 0.05, 0.025, and 0.0125. The largest angle
that decreased both losses by at least `0.01%` and `1e-12` was accepted. If no
angle passed, the native correction was retained.

The experiment used the same 12 locked pairs and sampling noise as the
`norm_only` full-tangent parent. It used no detector or external data.

## Smoke calibration

The t=150 smoke correctly retained the native correction because no angle met
the original two-loss threshold. At t=50, all three angles decreased both
losses, but the initial `0.1%` threshold rejected changes of `0.0147%` Local and
`0.0366%` Global. Before the formal run, the threshold was fixed at `0.01%`,
well above float32 relative precision. The accepted t=50 correction preserved
its norm exactly and changed no support-external pixel.

## Formal joint result

| Metric | Result |
|---|---:|
| Candidate sample-timesteps | 48 |
| Repair eligible | 38 |
| Accepted | 21 |
| Acceptance among eligible | 55.26% |
| Accepted at t=10 / 50 / 100 / 150 | 7 / 5 / 4 / 5 |
| Accepted angle 0.05 / 0.025 / 0.0125 | 14 / 3 / 4 |
| Median Local loss change | -1.1e-5 |
| Median Global loss change | -1.81e-10 |
| P95 correction-norm relative error | 8.03e-8 |
| Final images differing from parent | 0 / 12 |
| Changed final pixels inside support | 0 |
| Changed final pixels outside support | 0 |

The mechanism passed its one-step objective and geometry checks but failed the
load-bearing outcome: no intervention survived to the final generated image.
Running Local-only and Global-only arms cannot establish a joint advantage when
the joint output is exactly the parent, so those arms were not executed.

## Mechanistic conclusion

The full-tangent audit established a real continuation conflict, but this
experiment shows that sparse-in-time angular correction is not a sufficient
control variable. The sampler contracts back to the same terminal uint8 image
after each isolated update. Increasing detector compute, running external
data, or weakening the acceptance criterion would not address this failure.

Any successor must test persistence explicitly. Two structurally different
options remain: transport a corrected state across a contiguous timestep
interval, or alter the trajectory state variable whose effect is preserved by
the posterior transition. Another four-timestep direction projection should
not be run.

## Artifacts

- Gate protocol: `/root/code/docs/research_ideas/ascr_full_tangent_direction_2026-08-05/MECHANISM_GATE_V1.md`
- Joint config: `/root/code/ascr/confs/ascr_continuation_repair_joint_v1.yml`
- Joint manifest: `/root/autodl-tmp/experiments/ascr/ascr-continuation-repair-v1/joint_pareto/manifest.csv`
- Joint trace: `/root/autodl-tmp/experiments/ascr/ascr-continuation-repair-v1/joint_pareto/continuation_diagnostic.csv`
- Parent manifest: `/root/autodl-tmp/experiments/ascr/ascr-continuation-full-tangent-v2/generation/manifest.csv`
