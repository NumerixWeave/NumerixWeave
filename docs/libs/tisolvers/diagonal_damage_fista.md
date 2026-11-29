# Diagonal majorization for bounded damage FISTA

`FISTASolver.solve(..., diagonal_majorizer=P, stop_units="gradient")` enables
an optional metric for scalar damage fields. The default remains unscaled.
The caller must supply a finite positive field, matching the damage layout,
whose diagonal matrix majorizes the **frozen** positive semidefinite operator:
`diag(P) - A` must be positive semidefinite. Positivity is validated at entry;
the matrix inequality is an operator-owner contract, not inferred by the solver.

The update is `clip(y - (A*y-b)/P, lower, upper)`. Diagonal projection preserves
the original box bounds. Adaptive restart uses the metric projected-gradient
criterion `<P*(y-d_next), d_next-d_current> > 0`. Both the update and the restart
vector are formed in one device kernel; the existing device reduction and
momentum update remain in use. No full-field host copy is introduced.

The physical gradient is rebuilt for stopping diagnostics. Scaled step lengths
are not used to loosen the convergence certificate. `stop_units="gradient"` is
required; application-level KKT and nonlinear Armijo acceptance remain separate.
The metric stays fixed through an inner solve, and momentum starts afresh on
its next invocation. With a metric supplied, reported `lipschitz=1` describes
the transformed problem; `diagonal_preconditioned=True` identifies that mode.

Optional paired arguments `certificate_scale` and `certificate_tol` make the
maximum normalized natural-map residual the authoritative stopping condition.
The projection uses the physical gradient with step `1/certificate_scale`;
RMS, iterate-delta, and active-fraction relief cannot bypass this certificate.
Nonfinite raw gradient norms also reject convergence. The tifft diagonal mode
passes its existing outer residual scale and KKT tolerance to this inner gate.
A frozen inner certificate still does not certify a subsequent relinearization.

## tifft integration

Set `PhiSolverConfig.diagonal_preconditioner=True` together with FISTA,
analytic Lipschitz mode, and gradient stopping.

For the current spectral-primary and compact-Neumann fiber operators,
`A = diag(m) + G`, where `G` is positive semidefinite and annihilates constants.
`DamageMajorizer` obtains the assembled mass from `A*1` once per relinearization.
Given the existing analytic bound `L = safety*(mass_bound + gradient_bound)`,
it uses `beta = L/safety - max(m)` and builds `P = safety*(m + beta + cushion)`.
The original mass bound must dominate the actual maximum mass, including any
viscous contribution. A small dtype-dependent cushion protects the subtraction
from roundoff. Consequently, beta bounds the gradient spectral radius.

Each independent damage field receives its own metric. Contributions sharing a
field are included through its existing operator assembly. The current fiber
metric uses a global bound within that family; a tighter local edge majorizer
is not yet implemented. Custom operators must satisfy the same constant-null
and analytic-bound contract before enabling this option.

Assembly uses one extra operator application per relinearization and a small
scalar transfer; all vector data remain on device. This avoids duplicating
constitutive logic at the cost of an extra FFT for the primary channel.

## Validation scope

Unit tests compare the solver with a NumPy reference in f32/f64, exercise active
bounds and invalid metrics, and verify majorization after coefficient changes
on disconnected anisotropic compact domains. A production replay of the real
64×64×66 frozen primary problem stopped automatically at normalized physical
KKT 7.098e-5 in 370 iterations with three restarts and full nonlinear Armijo
acceptance. The independent application certificate matched the inner value. This frozen-state
result does not establish convergence of the complete coupled simulation.

Lesson L252 in the failure registry (`.knowledge/lessons/`) records the
evidence and provenance.
