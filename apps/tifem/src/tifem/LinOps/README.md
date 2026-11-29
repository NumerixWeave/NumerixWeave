# LinOps Module

Matrix-free linear operator wrappers for iterative solvers.

## Status

**Under Development** - This module is a placeholder for future linear operator implementations. Currently, matrix-free operations are handled directly by `fe_operators` and `FE_integrators`.

## Purpose

Linear operators will enable matrix-free computation where the global stiffness matrix is never explicitly assembled. Instead, matrix-vector products are computed on-the-fly using element-level operations.

## Planned Features

1. **Memory efficiency** - No global matrix storage
2. **GPU parallelism** - Element-level operations parallelize naturally
3. **Solver integration** - Connect FE operators to iterative solvers

## Current Workaround

For matrix-free operations, use `fe_operators` directly:

```python
from tifem.fe_operators import FEOperatorBase, SwitchableFEOperator

# Create FE operator with matvec capability
fe_op = SwitchableFEOperator(mesh, element, material)

# Use matvec for iterative solving
result = fe_op.matvec(u, v)
```

## Integration (Planned)

Linear operators will connect FE assembly to iterative solvers:

```
fe_operators  →  LinOps  →  tisolvers
  (matvec)      (wrapper)   (CGPCGSolver, GMRESSolver, etc.)
```

## See Also

- `thirdparty/tisolvers` - Iterative linear solvers
- `tifem.fe_operators` - Current FE operator implementations
