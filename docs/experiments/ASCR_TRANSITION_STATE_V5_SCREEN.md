# ASCR Transition-State v5 Screen

## Decision

Harmonic–quintic transition-state v5 passed the detector-free structural gate
but failed the prespecified seed-9201 CBIS-validation gate. It is stopped. No
additional detector seeds or external datasets were evaluated.

## Method

The original ASCR support residual remained unchanged. A discrete harmonic
field extended that residual into a fixed three-pixel outer ring, and a fixed
quintic envelope imposed zero value and flat endpoint behaviour at the repaired
support boundary. Geometry-specific extension matrices were solved exactly
before sampling and applied to every predicted x0. No detector, learned
controller, loss weight, or external data entered the trajectory.

## Structural result

| Check | Result | Gate |
|---|---:|---:|
| Samples | 66 | 66 |
| Outside-support maximum residual | 0 uint8 | 0 |
| Outer-boundary maximum residual | 0 uint8 | 0 |
| Harmonic–quintic maximum equation error | 0.717 uint8 | ≤2 |
| Locked strength maximum error | 0 | 0 |
| Boundary-gradient excess, p95 | 0.07579 | ≤0.10 |

The structural gate passed.

## Seed-9201 result

| FP/image | v5 sensitivity | Parent v3 | Difference |
|---:|---:|---:|---:|
| 0.25 | 0.335925 | 0.325359 | +0.010566 |
| 0.50 | 0.590980 | 0.545455 | +0.045525 |
| 1.00 | 0.769829 | 0.818182 | −0.048353 |
| 2.00 | 0.869362 | 0.942584 | −0.073221 |
| 4.00 | 0.956454 | 0.961722 | −0.005268 |
| CPM | 0.704510 | 0.718660 | −0.014150 |

The single-seed gate required delta CPM at least −0.005 and delta low-FP at
least −0.02. Low-FP sensitivity improved by 0.028046, but delta CPM was
−0.014150. The primary decision is `stop`.

## Interpretation

The sequence v1, v2 and v5 consistently improved the two lowest FP operating
points while reducing sensitivity around 1–2 FP/image. v5 shows that removing
boundary discontinuity does not remove this crossing. The remaining failure is
therefore not principally a rendering seam. Extending lesion-related residual
beyond the locked original support changes the positive training distribution
and favours a subset of high-ranked easy detections at the expense of broader
lesion coverage. Further transition-width, envelope, or extension-field
variants are not justified. The residual-transition branch should be closed.
