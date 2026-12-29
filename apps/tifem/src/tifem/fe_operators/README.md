# fe_operators Module

Unified finite element operator pattern for matrix-free computations.

## Overview

This module provides a modern, composable FE operator interface:
- **base.py** - Abstract FE operator base class
- **bc.py** - Boundary condition operator with constraint handling
- **adapters.py** - Adapters for different solver interfaces
- **layouts.py** - Field layout definitions
- **switchable.py** - Operators that can switch formulations

## Key Concepts

### FE Operator Interface
All operators inherit from `FEOperatorBase`:
```python
class FEOperatorBase:
    def residual(self, u) -> Field:
        """Compute residual r(u) = f_int(u) - f_ext"""

    def matvec(self, u, v) -> Field:
        """Matrix-free tangent application K(u) @ v"""
```

### Systems of several fields
Displacement and damage solved together (`physics.coupling_mode: monolithic`) use
`tisolvers.nonlinear.BlockOperator`; `Sim_managers/factories/monolithic_factory.py` builds it.

## Usage

```python
from tifem.fe_operators import (
    FEOperatorBase,
    BCHandler,
    SwitchableFEOperator,
)

# Create switchable FE operator (can toggle partial-assembly/matrix-free modes)
fe_op = SwitchableFEOperator(mesh, element, material)

# Create BC handler for constraint management
bc_handler = BCHandler(constrained_dofs, n_dof)

# Use in Newton iteration
residual = fe_op.residual(u)
bc_handler.apply_constraints(residual)
delta_u = solver.solve(fe_op.matvec, -residual)
```

## Operator Types

| Operator | Purpose |
|----------|---------|
| `FEOperatorBase` | Abstract base class for FE operators |
| `BCHandler` | Manages BC constraint handling |
| `SwitchableFEOperator` | Runtime partial-assembly / matrix-free mode switching |

## Adapters

Adapters wrap `FE_integrators` kernels into the `FEOperatorBase` interface:

| Adapter | Wraps | Physics |
|---------|-------|---------|
| `MechanicalOperatorPartial` | `MechanicalPFIntegrator` | Mechanics (stiffness, force, matvec) |
| `PhaseFieldOperatorPartial` | `PFIntegratorBase` subclasses | Phase-field (AT1/AT2) |
| `ThermalOperatorPartial` | `ThermalIntegrator` | Heat transfer (partial assembly) |
| `ThermalOperatorMatrixFree` | `ThermalIntegrator` | Heat transfer (matrix-free) |

```python
from tifem.fe_operators import (
    MechanicalOperatorPartial,
    PhaseFieldOperatorPartial,
    ThermalOperatorPartial,
    create_thermal_operator,
)
```

## Benefits

1. **Matrix-free** - No global matrix assembly
2. **Composable** - Build complex operators from simple ones
3. **GPU-accelerated** - All operations via Taichi kernels
4. **Testable** - Clear interfaces enable unit testing

## See Also

- `tifem.FE_integrators` - GPU kernels wrapped by adapters in this module
- `tifem.bc_loads` - Boundary condition management
- `tifem.LinOps` - Linear operator wrappers
- `apps/tifem/tests/unit/fe_operators/` - Unit tests of the operators, layouts and BC handler
