# tifft Entry Points

## Unified Manager

```python
from tifft.Sim_managers.config import ConfigLoader
from tifft.Sim_managers.unified_manager import UnifiedSimManager

config = ConfigLoader.load("case.yaml")
manager = UnifiedSimManager(config=config)
results = manager.run()
```

A process that builds many managers (a sweep, a notebook) is bounded by Taichi's
512 SNode trees per program, because each manager keeps its fields until
`ti.reset()`; a small tifft manager takes about 11 trees. A build that would not
fit raises `tisolvers.utils.snode_trees.SNodeTreeLimitError` before allocating
instead of crashing later. Call `gc.collect()`, `ti.reset()` and `ti.init(...)`
between cases (earlier managers and their fields become invalid), or run each
case in its own process; see the tifem entry points page, "Several Simulations
in One Process".

## Override Hooks

`UnifiedSimManager` accepts eleven optional override callables:
`loading_fn`, `mech_step`, `mech_reequilibrate`, `pff_operator_builder`,
`pff_rhs_builder`, `pff_state_provider`, `pff_lipschitz_provider`,
`field_provider`, `begin_load_step_fn`, `rollback_load_step_fn`, and
`commit_load_step_fn`. If any one is provided, source logic skips
`SimDataBridge` construction and uses caller-owned hooks. With
`damage.enabled=True`, a PARTIAL override set raises `ValueError` before
any hook is used: nine hooks are mandatory (all of the above except
`loading_fn` and `pff_lipschitz_provider`), and `pff_lipschitz_provider`
joins them when `solver.damage.phi_solver` is `fista` with
`lipschitz_mode: analytic`. `loading_fn` stays optional.
`formulation: displacement_jfft` rejects override mode entirely.

See [providers.md](providers.md) for the full table and the worked example.

## Example Entry Points

- `examples/fft/demos/01_elastic_pff_random_spheres/run.py`
- `examples/fft/demos/02_constrained_damage/run.py`
- `examples/fft/demos/03_linear_elasticity_homogenization/run.py`
- `examples/fft/demos/04_linear_elasticity_spheres/run.py`
- `examples/fft/demos/05_hyperelasticity_homogenization/run.py`
- `examples/fft/demos/06_woven_fibre_orientation/run.py`
- `examples/fft/demos/07_anisotropic_plasticity/run.py`
- `examples/fft/demos/07_seeded_damage_npz/run.py`
- `examples/fft/composite_boxel_homogenization/run.py`
- `examples/fft/composite_boxel_4phase/run.py` — YAML four-phase
  composite-boxel six-load report
  ([workflow](four_phase_composite_boxels.md))
