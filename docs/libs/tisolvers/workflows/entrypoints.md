# tisolvers Entry Points

## Linear Solver Workflow

```python
from tisolvers.linear import CGPCGSolver, IdentityPreconditioner
from tisolvers.utils.layout import Layout

layout = Layout.scalar(ndim=1, dims=(128,))
solver = CGPCGSolver(layout)
solver.set_operator(apply_A)
solver.set_preconditioner(IdentityPreconditioner())
solver.finalize()
info = solver.solve(b, x)
```

For scalar f64 layouts with Kahan reductions, call
`solver.enable_device_diagonal_pcg()` before the first solve to allocate the
diagonal-PCG workspace eagerly. Pass a matching `DiagonalPreconditioner` through
`solve(..., precond=preconditioner)` and assemble it after updating its diagonal.
This opt-in path keeps recurrence scalars on-device and uses the same curvature
and Euclidean-residual observation slots as plain CG. It checks the recomputed
physical residual before accepting convergence and restarts the direction after
residual replacement. Other preconditioner types and reduction modes are not
supported by this path.

The result remains `(info, iterations, residual_norm)`: `info=0` denotes
convergence, `1` iteration exhaustion and `2` breakdown. A nonpositive or
nonfinite diagonal is rejected when first used; an already converged initial
residual returns without applying it. On failure, the caller owns restoration
of its accepted state. The bounded CPU tests do not establish GPU performance
or native synchronization behavior.

## Nonlinear Solver Workflow

```python
from tisolvers.nonlinear import LBFGSAdapter
from tisolvers.utils.layout import Layout

solver = LBFGSAdapter(Layout.scalar(ndim=1, dims=(128,)))
solver.set_objective(eval_objective, eval_gradient)
solver.finalize()
info = solver.solve(x, g, loss)  # iterate, gradient field, 0-d loss field
```

## Damage Solver Workflow

```python
from tisolvers.damage import FISTASolver
from tisolvers.utils.layout import Layout

solver = FISTASolver(Layout.scalar(ndim=3, dims=(32, 32, 32)))
solver.set_operator(apply_A)
solver.set_rhs(rhs)
solver.finalize()
info = solver.solve(d, d_old)
```

The caller must define fields and kernels that match the selected layout.

The bounded solvers' stopping tests are evaluated, by default, on the residual
of one FISTA step (`d - P(d - grad/L)`, i.e. the gradient divided by the
Lipschitz constant); pass `stop_units="gradient"` (`FISTASolver`,
`HybridDamageSolver`) or `atol_state=` (`PDASCGSolver`, `PDASVISolver`,
`HybridDamageSolver`) to certify the KKT residual `d - P(d - grad)` in the
operator's own units, so one `atol_state` means the same thing for every
solver. `inner_atol=` gives the active-set solvers' Krylov stage an absolute
floor `max(inner_atol, tol * r0)` instead of a `||b||`-relative stop.

`PDASCGSolver` tests the residual of its free unknowns against `tol_pdas`. By
default this tolerance is relative to the load, `max(tol_cg, 1e-6)` times the
larger of `||b||` and `||A d||`, so it does not depend on units; a given
`tol_pdas` is absolute, in the units of the right-hand side.
