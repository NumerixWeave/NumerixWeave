# tisolvers Data Types and Symbols

| Term | Code identifiers | Meaning |
|---|---|---|
| Layout | `Layout`, `LayoutSpec`, `NonlinLayout`, `DamageLayout` | Grid shape and unknown kind. |
| Unknown | `x`, `d` | Solver-updated Taichi field. |
| RHS | `b`, `rhs` | Caller-provided right-hand side. |
| Operator | `A_apply`, `_A_apply`, `_apply_A` | Matrix-free action `y = A x`. |
| Preconditioner | `PreconditionerBase`, `_precond` | Approximate inverse or metric object. |
| Residual | `r`, `residual_norm` | Linear/nonlinear mismatch measure. |
| Damage lower bound | `lb`, `d_old` | Irreversibility lower bound. |
| Damage upper bound | `ub` | Physical upper bound, source default `1.0`. |
| Diagnostics | `dict` | Solver status, iterations, residuals, convergence fields. |
