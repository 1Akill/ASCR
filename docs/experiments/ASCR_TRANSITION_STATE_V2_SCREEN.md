# ASCR Transition-State v2 Screen

## Decision

Transition-state v2 is stopped after the prespecified seed-9201 CBIS-validation
gate. It must not be expanded to seeds 9202–9205 or external evaluation.

## Structural change

The fixed core–transition–background projection was moved from terminal image
rendering to every predicted x0 in the reverse diffusion trajectory. Geometry
was defined on the full 256×256 carrier canvas with a fixed 3-pixel minimum
support margin. The 66 per-sample carrier strengths were copied exactly from
the locked real-reference v3 manifest. STRC and tail-gradient control remained
disabled.

Two implementation defects were found by hard geometry checks before the
downstream run: OpenCV erosion required explicit zero-valued array borders, and
support repair had to occur in full-carrier rather than 80×80 Local-patch
coordinates. Both defects were fixed and covered by tests before regeneration.

## Detector-free structural gate

The final 66-sample generation passed all declared invariants:

| Check | Result |
|---|---:|
| Samples | 66 |
| Outside-support maximum change | 0 uint8 |
| Core envelope minimum | 255 uint8 |
| Outside-support envelope maximum | 0 uint8 |
| Support-boundary envelope maximum | 0 uint8 |
| Boundary-gradient excess, p95 | 0.0000 |
| Nonzero lesion residual | 66/66 |
| Locked strength maximum absolute error | 0 |
| Added support pixels | 3,483 |

Source: `/root/autodl-tmp/experiments/ascr/ascr-transition-state-v2/analysis/structural_gate.json`.

## Seed-9201 downstream gate

The detector protocol was unchanged from transition-state v1: 800 optimization
steps, BCE loss, SWA from step 640, and locked data/model/sampler seeds.

| FP/image | v2 sensitivity | Parent v3 | Difference |
|---:|---:|---:|---:|
| 0.25 | 0.345257 | 0.325359 | +0.019898 |
| 0.50 | 0.606532 | 0.545455 | +0.061077 |
| 1.00 | 0.772939 | 0.818182 | −0.045242 |
| 2.00 | 0.881804 | 0.942584 | −0.060780 |
| 4.00 | 0.947123 | 0.961722 | −0.014600 |
| CPM | 0.710731 | 0.718660 | −0.007929 |

The single-seed gate required delta CPM at least −0.005 and delta low-FP
sensitivity at least −0.02. Although mean low-FP sensitivity improved by
0.040488, delta CPM was −0.007929. The primary gate therefore returned `stop`.

## Mechanistic interpretation

Both terminal v1 and trajectory v2 improve the two lowest FP operating points,
but v2 loses sensitivity at 1 and 2 FP/image. The fixed envelope suppresses
peripheral residual evidence at every reverse step. This improves the top of
the detection ranking while reducing the number of moderate-score true lesion
responses. The next model change should therefore preserve the successful
background transition while allowing lesion evidence to remain spatially
complete; further tuning of envelope width or strength is not justified.
