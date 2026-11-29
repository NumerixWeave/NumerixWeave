# bc_loads Module

Modern boundary conditions and external loads API for TiFEM.

## Overview

This module provides the primary interface for boundary conditions and loads:
- **manager.py** - BC/load manager coordinating all conditions
- **constraints.py** - Dirichlet (displacement) constraint definitions
- **contact.py** - Unilateral rigid-wall contact (`after_ramp: contact`, explicit dynamics)
- **loads.py** - Neumann (force/traction) load definitions
- **providers.py** - Time-dependent BC/load value providers
- **radiation.py** - Thermal radiation boundary conditions
- **utils.py** - BC utility functions

## Key Concepts

### Constraints (Dirichlet BCs)
Prescribe field values at specific DOFs:
- Fixed (zero displacement)
- Prescribed displacement
- Periodic constraints

### Loads (Neumann BCs)
Apply external forces:
- Point forces
- Surface tractions
- Pressure loads
- Body forces

### Providers
Supply time-varying values:
- Constant
- Linear ramp
- Sinusoidal
- Tabular (from data)

## Usage

```python
from tifem.bc_loads import (
    BCContext,
    DirichletNodesVector,
    NodalLoadVector,
    SurfaceIntegralLoad,
)

# Create BC context
bc_context = BCContext()

# Add fixed BC (zero displacement on node set)
dirichlet = DirichletNodesVector(
    node_indices=left_nodes,
    values=ti.Vector([0.0, 0.0, 0.0]),
)

# Add nodal loads
nodal_load = NodalLoadVector(
    node_indices=loaded_nodes,
    load_vector=ti.Vector([1e6, 0.0, 0.0]),  # 1 MPa in x
)

# Add surface traction
surface_load = SurfaceIntegralLoad(
    face_set=right_faces,
    traction=ti.Vector([1e6, 0.0, 0.0]),
)
```

## Constraint Lifting

For iterative solvers, constraints are applied via:
1. **Lifting** - Modify RHS to account for prescribed values
2. **Zeroing** - Set constrained DOF residuals to zero
3. **Solution projection** - Ensure solution satisfies constraints

## Integration

```
Sim_managers  →  bc_loads  →  fe_operators
                    ↓
              constraints.py (Dirichlet)
              loads.py (Neumann)
```

## Migration from Legacy BCs

The `bc_loads` module replaces the older `BCs/` module:

| Legacy (BCs/) | Modern (bc_loads/) |
|--------------|-------------------|
| `BC_base` | `BCContext` |
| `BC_user` | `DirichletNodesVector`, `DirichletNodesScalar` |
| Manual loads | `NodalLoadVector`, `SurfaceIntegralLoad` |

## See Also

- `tifem.fe_operators` - FE operators with BC integration
- `tifem.Sim_managers` - Simulation orchestration
- `apps/tifem/tests/unit/bc_loads/` - Unit tests that show each constraint and load in use
