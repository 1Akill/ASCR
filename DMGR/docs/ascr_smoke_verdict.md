# ASCR Smoke Verdict

Date: 2026-07-05

## Scope

This was a generation-side smoke only.

- Compare target: `legacy_blend` vs `ascr_score_rect`
- Same checkpoints
- Same background sample directory
- Same local sample directory
- Same rectification seed: `9101`
- Same count: `16`

This run answers only one question:

> Relative to the current alpha-blend path, is ASCR worth continuing right now?

## Assets used

- Global smoke checkpoint: `/root/autodl-tmp/dmgr-data/training-smoke/global-256/checkpoints/step_0001000.pt`
- Local smoke checkpoint: `/root/autodl-tmp/dmgr-data/training-smoke/local-80-v3b/checkpoints/step_0001000.pt`
- Global sample dir: `/root/autodl-tmp/dmgr-data/samples-smoke/global-256-step1000-n16-seed4701`
- Local sample dir: `/root/autodl-tmp/dmgr-data/samples-smoke/local-80-v3b-step1000-n16-seed4801`

Legacy outputs:

- Legacy manifest: `/root/autodl-tmp/dmgr-data/rectified-smoke/legacy_blend/manifest.csv`
- Legacy eval: `/root/autodl-tmp/dmgr-data/rectified-smoke/legacy_blend_eval`

Fix 0 outputs:

- ASCR Fix 0 manifest: `/root/autodl-tmp/dmgr-data/rectified-smoke/ascr_score_rect_fix0/manifest.csv`
- ASCR Fix 0 eval: `/root/autodl-tmp/dmgr-data/rectified-smoke/ascr_score_rect_fix0_eval`

Fix 1/2 outputs:

- ASCR Fix 1/2 manifest: `/root/autodl-tmp/dmgr-data/rectified-smoke/ascr_score_rect_fix12/manifest.csv`
- ASCR Fix 1/2 eval: `/root/autodl-tmp/dmgr-data/rectified-smoke/ascr_score_rect_fix12_eval`

DC-fix outputs:

- ASCR DC-fix manifest: `/root/autodl-tmp/dmgr-data/rectified-smoke/ascr_score_rect_dcfix_gate/manifest.csv`
- ASCR DC-fix eval: `/root/autodl-tmp/dmgr-data/rectified-smoke/ascr_score_rect_dcfix_gate_eval`

## What changed

### Fix 0

Only the ASCR scaling bug was addressed.

- The active-mask losses were normalized over active weights instead of the full patch area.
- The ASCR update step was normalized so its strength no longer collapsed as patch area grew.

### Fix 1/2

The ASCR objective was then changed to test the intended mechanism.

- `Fix 1`: preserve Global low-frequency/DC content and only optimize the high-frequency residual.
- `Fix 2`: replace dense HF matching with a sparse soft-topk target plus a count-aware term.

### DC-fix

The DC path bug was then fixed and the smoke was rerun from sampling through evaluation.

- The early return no longer skips the DC term when the Local high-frequency response is near zero.
- The regression test for flat Local targets now enforces "lift core, do not lift ring".

## Gate 1 result

Gate 1 still does not pass on the fresh DC-fix rerun.

The original catastrophic collapse was mostly a scaling bug. Fix 0 removed that collapse. But the subsequent Fix 1/2 mechanism run still does not beat `legacy_blend` on the agreed directional rule.

## Legacy vs Fix 0

| Metric | legacy_blend | ascr_fix0 | Delta |
| --- | ---: | ---: | ---: |
| outside_mae | 0.000000 | 0.000000 | 0.000000 |
| boundary_mae | 0.201691 | 0.197828 | -0.003863 |
| boundary_laplacian_abs_shift | 0.943630 | 0.925396 | -0.018235 |
| lesion_background_contrast | 0.494032 | 0.461005 | -0.033027 |
| lesion_highpass_abs_mean | 0.397349 | 0.374814 | -0.022535 |
| topk_response_sum | 12.072337 | 12.122577 | +0.050240 |

Readout:

- Fix 0 rescued fairness.
- Fix 0 did not establish a clear win.

## Legacy vs Fix 1/2

| Metric | legacy_blend | ascr_fix12 | Delta |
| --- | ---: | ---: | ---: |
| outside_mae | 0.000000 | 0.000000 | 0.000000 |
| boundary_mae | 0.201691 | 0.201932 | +0.000241 |
| boundary_laplacian_abs_shift | 0.943630 | 0.949833 | +0.006202 |
| lesion_background_contrast | 0.494032 | 0.066079 | -0.427952 |
| lesion_peak_background_contrast | 0.496201 | 0.497059 | +0.000858 |
| lesion_highpass_abs_mean | 0.397349 | 0.352513 | -0.044837 |
| lesion_highpass_abs_p95 | 0.523342 | 0.554686 | +0.031345 |
| topk_mean_intensity | 0.997990 | 0.999419 | +0.001429 |
| topk_response_sum | 12.072337 | 12.611311 | +0.538973 |
| bright_component_count | 0.000000 | 12.062500 | +12.062500 |

Readout:

- Sparse peak metrics improved:
  - `topk_response_sum`
  - `topk_mean_intensity`
  - `lesion_highpass_abs_p95`
  - `bright_component_count`
- But the run paid for that with a major collapse in broad lesion-vs-background contrast:
  - `lesion_background_contrast` fell from `0.494032` to `0.066079`
- Boundary metrics also lost the gains seen in Fix 0.

This means Fix 1/2 changed the behavior in the intended direction for sparse peak emphasis, but not in a way that clears the overall generation-side gate.

## Legacy vs DC-fix rerun

| Metric | legacy_blend | ascr_dcfix | Delta |
| --- | ---: | ---: | ---: |
| outside_mae | 0.000000 | 0.000000 | 0.000000 |
| boundary_mae | 0.201691 | 0.199823 | -0.001868 |
| boundary_laplacian_abs_shift | 0.943630 | 0.920682 | -0.022948 |
| lesion_background_contrast | 0.494032 | 0.355335 | -0.138697 |
| lesion_highpass_abs_mean | 0.397349 | 0.428297 | +0.030948 |
| topk_mean_intensity | 0.997990 | 0.992007 | -0.005983 |
| topk_response_sum | 12.072337 | 15.129818 | +3.057481 |
| bright_component_count | 0.000000 | 7.312500 | +7.312500 |

Hard gate check:

- contrast floor: `0.9 * legacy = 0.444628`
- fresh DC-fix contrast: `0.355335`
- top-k floor: `legacy = 12.072337`
- fresh DC-fix top-k: `15.129818`

Readout:

- The DC-fix rerun clearly improves sparse response:
  - `topk_response_sum`
  - `lesion_highpass_abs_mean`
- Outside-mask preservation remains perfect:
  - `outside_mae = 0`
- Boundary metrics are slightly better than `legacy_blend`.
- But broad lesion-vs-background contrast still drops too far:
  - `0.494032 -> 0.355335`
  - this misses the hard contrast floor `0.444628`

This means the current ASCR variant still fails the pre-registered generation gate even after the DC-path bug fix.

## Recommendation

Current status:

1. The first ASCR collapse was not a fair mechanism-level negative result.
2. Fix 0 corrected the implementation bug.
3. Fix 1/2 still did not produce a clear win over `legacy_blend`.
4. The fresh DC-fix rerun still fails Gate 1 because contrast remains below the agreed floor.

So the recommendation remains:

- Do not move this variant to downstream smoke.
- Do not call ASCR validated yet.

If ASCR is continued, the next work item should be narrower than another full variant jump:

- diagnose why DC/HF split is still suppressing broad lesion contrast while improving sparse peak metrics
- if doing one more iteration, make it a single contrast-floor or recomposition constraint, then rerun the same gate before any downstream work
