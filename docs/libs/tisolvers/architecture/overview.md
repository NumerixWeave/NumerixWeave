# tisolvers Architecture Overview

`tisolvers` is a callable-injection solver library. It owns solver state and
workspace allocation; callers own physics and operators.

```mermaid
flowchart TD
  Layout["Layout"] --> Base["Base solver"]
  Base --> Builder["ti.FieldsBuilder"]
  Caller["Caller kernels"] --> Base
  Precond["PreconditionerBase"] --> Linear["Linear solver"]
  Base --> Linear
  Base --> Nonlinear["Nonlinear solver"]
  Base --> Damage["Constrained damage solver"]
  Linear --> Result["diagnostics"]
  Nonlinear --> Result
  Damage --> Result
```

The shared architecture avoids application imports. `tifem`, `tifft` and
`tipf` connect their operators to `set_operator`, `set_rhs`, `set_objective`,
or (Newton-Krylov, arc length) `set_residual`.
