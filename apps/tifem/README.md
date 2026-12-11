# tifem — Taichi finite-element application

`tifem` is NumerixWeave's FEM application package.

## Runtime entry point

```python
from tifem.Sim_managers.config.loader import ConfigLoader
from tifem.Sim_managers.unified_manager import UnifiedSimManager

config = ConfigLoader.load("simulation.yaml")
simulation = UnifiedSimManager(config=config)
simulation.run()
```

Passing a configuration path directly is also supported:

```python
UnifiedSimManager("simulation.yaml").run()
```

Exactly one of `config_path` or `config` must be supplied.

The canonical package manual is
[`docs/apps/tifem/document.md`](https://github.com/NumerixWeave/NumerixWeave/blob/main/docs/apps/tifem/document.md).

## Installation

```bash
uv sync --all-packages
```

Optional stacks are available through `mesh`, `viz`, `ml`,
`notebooks`, and `full` extras. The beta engine bundle supplies the backend.

## Tests

```bash
uv run pytest apps/tifem/tests -q
```

## Mechanics formulation

`physics.mechanics` accepts:

| Key | Values | Meaning |
|---|---|---|
| `formulation` | `small_strain`, `updated_lagrangian`, `total_lagrangian` | `updated_lagrangian` is schema-accepted but refused when the manager is built (`NotImplementedError`) |
| `geometric_stiffness` | boolean, default `true` | Total-Lagrangian initial-stress tangent; no assembled effect in explicit dynamics |

True total-Lagrangian kinematics are active for the documented wired routes.
The capability matrix and remaining caveats live in the
[FEM demo reference](https://github.com/NumerixWeave/NumerixWeave/blob/main/docs/apps/tifem/workflows/fem-demos.md).

## Output conversion

```bash
tifem-to-vtu results/quench       --out /tmp/quench_vtu       --gp-mode gp_points
```

The command converts a FastDump directory containing `manifest.json` into
VTU/PVD output. The implementation of shared VTU/VTI postprocessing lives in
`tiprpo.post`; `tifem.IOPost` retains compatibility paths.

## Examples

Discover the current demo set from source:

```bash
uv run python tools/run_all_demos.py --list
uv run python tools/run_all_demos.py --filter fem/
```

The demo meshes are generated, not committed; build the default set (listed in
`examples/meshes.json`) once, or let each demo's `run.py` build its own:

```bash
uv run --with gmsh python tools/gen_all_meshes.py
```

Regenerate a covered canonical mesh at another element size:

```bash
uv run --with gmsh python tools/gen_fem_meshes.py --list
uv run --with gmsh python tools/gen_fem_meshes.py       --demo 10 --element-size 2.0
```

Keep generated simulation output outside tracked source paths.
