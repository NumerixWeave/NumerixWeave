# tipf Entry Points

## Load a Config

```python
from tipf.Sim_managers.config.loader import load_sim_config

cfg = load_sim_config("examples/pf/demos/01a_three_phase_liquid_layer_gb_2d/config.yaml")
```

The loader accepts `.yaml`, `.yml`, and `.json`; unsupported extensions and
unsupported `version` values raise `ConfigError`.

## Build a Manager

```python
from tipf.Sim_managers.unified_manager import UnifiedSimManager

manager = UnifiedSimManager(cfg)
manager.run()
```

Each manager keeps its fields until `ti.reset()`, and Taichi holds at most 512
SNode trees per program. A small tipf manager takes about 2 trees, so the limit
matters only for long loops in one process; a build that would not fit raises
`tisolvers.utils.snode_trees.SNodeTreeLimitError` before allocating. Call
`gc.collect()`, `ti.reset()` and `ti.init(...)` between cases (earlier managers
and their fields become invalid), or run each case in its own process.

For mechanical one-way coupling, inject a provider object when
`physics.mechanical_coupling.enabled` is true:

```python
manager = UnifiedSimManager(cfg, mechanical_driving_force=provider)
```

## Debug CLI

```bash
python -m tipf.debug inspect results/handoff_continuous.npz
python -m tipf.debug invariants results/snapshot.npz
python -m tipf.debug compare actual.npz reference.npz --rtol 1e-6
```

See [Debug Toolkit](debug-toolkit.md) for the full command surface.
