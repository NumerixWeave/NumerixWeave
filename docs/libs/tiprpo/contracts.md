# Phase-field contract surfaces

`tiprpo` supplies phase-field damage seeding without selecting a constitutive
library or a nonlinear solver.  Its contracts exchange normalized data,
NumPy callables, and injected protocol implementations.  Consequently,
`tiprpo` remains a dependency leaf: it has no runtime import of either
`ticonstit` or `tisolvers`.

An application owns the integration.  It may normalize a material with
`ticonstit`, place equivalent values in `PFCanonicalParams`, and inject a
constrained solver supplied by `tisolvers`.  Those application-level choices
are not imports or dependencies of `tiprpo`.

## Constitutive-data seam

`tiprpo.pre.damage_seeding.contracts.PFCanonicalParams` is an immutable,
validated representation of the normalized phase-field values:

| Canonical field | Seeder spelling or use |
|---|---|
| `Gc` | `Gf`, fracture energy |
| `ell` | `ell0`, regularization length |
| `kappa`, `xi`, `m`, `a1`, `a2`, `a3`, `eta_d` | normalized law coefficients |
| `c_alpha` | crack-density normalization |

It also provides `dalpha(d)` and `domega(d)` in the f64 NumPy convention used
by the FFT seeder.  A canonical object with `c_alpha == 0` is valid as an
auto-normalization sentinel for an external constitutive workflow, but damage
seeding requires a strictly positive `c_alpha`.

### Seed from canonical data

This application code creates a canonical law and passes it to the seeder.
It only imports `tiprpo`; an application that also uses `ticonstit` performs
that separate material setup on its own side of the boundary.

```python
from math import pi

from tiprpo.pre.damage_seeding.contracts import PFCanonicalParams
from tiprpo.pre.damage_seeding.pf_czm import PFCZMSeederFFT

law = PFCanonicalParams(
    Gc=100.0,
    ell=0.5e-3,
    xi=2.0,
    m=2.0,
    a1=12.0,
    a2=-0.5,
    a3=0.0,
    c_alpha=pi,
)
seeder = PFCZMSeederFFT(
    ell0=law.ell0,
    Gf=law.Gf,
    ft=3.0e6,
    E0=30.0e9,
    law=law,
)
```

For a non-canonical law, the `PFLawCallables` protocol accepts an object with
`c_alpha`, `dalpha(d)`, and `domega(d)`.  This is a data-and-callable seam; it
does not make a constitutive object part of `tiprpo`'s runtime dependency
graph.

## Constrained-solver seam

`ConstrainedRelaxationSolver` describes the matrix-free runtime shape used by
an application adapter:

1. call `set_operator(apply_A)` with an injected matrix-free operator;
2. call `set_rhs(rhs)` with the frozen right-hand side; and
3. call `solve(d, d_old, ub_scalar=1.0)` with the current and lower-bound
   coordinate fields.

`solve` writes its solution **in place** into the `d` field and returns a
diagnostics `dict`; callers read the solution back from their own `d` buffer.
A returning-style solver that hands back the solution array instead is also
supported (`ImplicitRelaxation` prefers a non-`None` returned array over the
in-place buffer).

The protocol does not identify a concrete solver.  `tiprpo` neither imports
nor reimplements a `tisolvers` algorithm; an application constructs the
solver and passes it across this boundary.

### Scalar-bound substitution

Seeding has a spatial irreversibility cap, `0 <= d <= d_seed`.  The solver
contract exposes a scalar upper bound, so application wiring uses

\[
d = d_{seed} s, \qquad 0 \leq s \leq 1.
\]

`damage_to_solver_coordinates` and `damage_from_solver_coordinates` preserve
this mapping.  A zero entry in `d_seed` maps to `s = 0`, its unique admissible
physical state.

```python
import numpy as np

from tiprpo.pre.damage_seeding.relaxation import (
    ConstrainedRelaxationSolver,
    damage_from_solver_coordinates,
    damage_to_solver_coordinates,
)


def solve_seed_in_application(
    solver: ConstrainedRelaxationSolver,
    *,
    damage: np.ndarray,
    damage_old: np.ndarray,
    d_seed: np.ndarray,
    apply_A,
    rhs,
) -> tuple[np.ndarray, dict[str, object]]:
    """Application-owned wiring for an injected matrix-free solver."""
    s = damage_to_solver_coordinates(damage, d_seed)
    s_old = damage_to_solver_coordinates(damage_old, d_seed)
    solver.set_operator(apply_A)
    solver.set_rhs(rhs)
    diagnostics = solver.solve(s, s_old, ub_scalar=1.0)
    return damage_from_solver_coordinates(s, d_seed), diagnostics
```

`ExplicitSpectralRelaxation.as_constrained_solver()` is a compatibility
facade for the built-in explicit FFT baseline.  It accepts the `solve` part of
the protocol and enforces `ub_scalar=1.0`, but deliberately rejects
`set_operator` and `set_rhs`: its intrinsic spectral operator and history
field cannot safely consume injected replacements.  Use the direct
`ExplicitSpectralRelaxation.solve(...)` API for that baseline, or use a real
injected constrained solver for configurable matrix-free assembly.

## Grid transfer seam

`NumpyGridAdapter` and `NumpyGridField` require only `from_numpy(array)` and
`to_numpy()`.  The adapter owns a finite, f64, C-contiguous host copy.  An
application may use it to transfer values to an external grid field, while
the contract remains independent of any particular field or solver package.

## Integration rules

- Keep `tiprpo` imports limited to its own modules and third-party packages.
- Perform constitutive normalization and solver construction in an
  application, then pass canonical data, callables, or protocol objects into
  `tiprpo`.
- Do not add a `tiprpo` dependency on `ticonstit` or `tisolvers`; the same
  leaf-library injection doctrine keeps `tisolvers` independent of
  `ticonstit`.
- Do not replace the scalar substitution with a field-valued solver bound
  until a separate solver-interface release explicitly supports it.
