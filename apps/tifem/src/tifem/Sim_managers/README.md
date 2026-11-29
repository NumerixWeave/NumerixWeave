# tifem simulation managers

`Sim_managers` owns high-level FEM simulation orchestration.

## Main surfaces

- `unified_manager.py` — `UnifiedSimManager`, the supported runtime manager.
- `Sim_manager_base.py` — common manager base.
- `config/` — typed `SimConfig`, loading, validation, and migration.
- `strategies/` — quasi-static, explicit/implicit dynamic, staggered,
  phase-field, GTN, and orchestration logic.
- `factories/` — construction of mesh, element, material, BC, solver,
  operator, and output components.
- `allocation/` — field allocation and DOF/domain mappings.
- `legacy/` — compatibility wrappers around superseded manager APIs.

## Responsibilities

1. Load and validate configuration.
2. Load the mesh and build domain mappings.
3. Allocate Taichi fields.
4. Construct components through factories.
5. Select and run a solve strategy.
6. Coordinate time/load stepping and boundary conditions.
7. Route output through shared postprocessing surfaces.

## Usage

```python
from tifem.Sim_managers.config.loader import ConfigLoader
from tifem.Sim_managers.unified_manager import UnifiedSimManager

config = ConfigLoader.load("simulation.yaml")
manager = UnifiedSimManager(config=config)
manager.run()
```

## Integration boundaries

- Mesh and FEM assembly: `tifem`
- Constitutive models: `ticonstit`
- Linear/nonlinear/damage solvers: `tisolvers`
- Shared output and pre/post-processing: `tiprpo`
- Boundary conditions: `tifem.bc_loads`

`tifem.IOPost` contains compatibility import paths. New shared output code
belongs in `tiprpo.post`.
