# ASCR Transition-State v4 Structural Screen

Transition-state v4 used an exact four-neighbour discrete harmonic extension
from the unchanged original ASCR support residual to a zero-residual outer
boundary. All 66 geometry systems were finite and required only 2.44 MB of
precomputed matrices.

The generated images satisfied the algebraic invariants: outside-support and
outer-boundary residuals were exactly zero, the maximum uint8 harmonic-equation
error was 0.795, and all locked carrier strengths matched. Boundary-gradient
excess p95 improved from 0.2331 for nearest-neighbour v3 to 0.1729, but remained
above the fixed 0.10 gate. No detector or external evaluation was run.

A detector-free terminal feasibility check multiplied the harmonic field by
the fixed quintic endpoint-flat envelope. It preserved the original support
exactly and reduced boundary-gradient excess p95 to 0.09863. This justified a
separate trajectory-level v5 test; it did not retroactively advance v4.
