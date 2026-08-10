# ASCR Transition-State v3 Structural Screen

## Decision

Residual-extension transition-state v3 is stopped at the detector-free
structural gate. No downstream detector or external evaluation was run.

## Structural change

For every predicted x0, the original ASCR support residual was preserved
without attenuation. A fixed three-pixel support ring was added on the full
256×256 carrier canvas. Each added pixel copied the residual of its nearest
original-support pixel and the copied residual was tapered to the real
background with the fixed quintic envelope. The locked 66 real-reference v3
carrier strengths were retained exactly. STRC and tail-gradient controls were
disabled.

## Structural gate

| Check | Result | Gate |
|---|---:|---:|
| Samples | 66 | 66 |
| Outside-support maximum change | 0 uint8 | 0 |
| Original-support envelope minimum | 255 uint8 | 255 |
| Outside-support envelope maximum | 0 uint8 | 0 |
| Support-boundary envelope maximum | 0 uint8 | 0 |
| Nearest-residual extension maximum error | 0.910 uint8 | ≤2 |
| Locked strength maximum absolute error | 0 | 0 |
| Boundary-gradient excess, p95 | 0.2331 | ≤0.10 |
| Added support pixels | 14,907 | descriptive |

All algebraic invariants passed, but the boundary-gradient criterion failed.
The result is `stop`.

## Failure mechanism

Nearest-neighbor extension partitions the added ring into discrete Voronoi
regions. Adjacent regions may inherit different residual amplitudes from the
original support, producing internal jumps. The quintic envelope guarantees a
zero continuous endpoint slope but does not remove these discrete source-field
discontinuities. Expanding the complete original support also required 14,907
added pixels, substantially more than the 3,483 pixels used by lesion-margin
repair in v2.

The next structural candidate, if pursued, should replace nearest-neighbor
copying with a smooth boundary-value extension such as a discrete harmonic
field while keeping the original support fixed. Increasing ring width or
tuning envelope strength is not supported by this result.
