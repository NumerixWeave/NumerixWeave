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

## Layers and the number of voxels

Give each layer of a laminate an even number of voxels, or use an odd number of voxels along the
stack. Otherwise the default Nyquist rule can make the stack too stiff across the layers: by 15 to
39 % for a one-voxel layer ten times softer than the rest, on 8 or 16 voxels. The run logs a
warning when it estimates more than 1 % for the elastic stiffness. It checks only layers that fill
the cell, not cells with layers in a part of them. `solver.fft.nyquist: native` with
`mechanical_scheme: rotated` or `fd` removes the error of layers on any grid; see the
[configuration reference](../api/config-reference.md#layers-with-an-odd-number-of-voxels).

## Several ranks (experimental)

```bash
python -m tidist.loopback -n 2 tifft.parallel config.yaml
python -m tifft.parallel.export <output.directory>
```

A config with `parallel.decomposition: x_slab` runs with one process per x slab, started by a
launcher. It covers small-strain isotropic elasticity, without damage or with staggered
fracture (AT1, AT2 and Wu), small-strain plasticity and finite strain; the [configuration reference](../api/config-reference.md) lists what is admitted, under `parallel`, and which `transport` to set on GPUs. The
run writes one file per rank, field and step, and the second command writes the files of a serial
run from them. From Python, pass the `tidist` context of the process:
`UnifiedSimManager(config, context=context).run()`.

## Checkpoint and restart (experimental)

With `restart.checkpoint_frequency: N` a run writes its state after every N load steps, serially or
with one file per rank. The same config with `restart.restart_from: <folder>` continues from the
latest checkpoint there and gives the bits of a run that was not stopped. The
[configuration reference](../api/config-reference.md) lists under `restart` what can be checkpointed
and what may change between the two runs.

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
