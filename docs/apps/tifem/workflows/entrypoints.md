# tifem Entry Points

Current public entry points are documented from source and refreshed for the
demo workflow docs on 2026-06-11.

## Simulation Run

```python
from tifem.Sim_managers.config.loader import ConfigLoader
from tifem.Sim_managers.unified_manager import UnifiedSimManager

config = ConfigLoader.load("simulation.yaml")
sim = UnifiedSimManager(config=config)
sim.run()
```

`UnifiedSimManager("simulation.yaml").run()` is also valid. Exactly one of
`config_path` or `config` must be provided.

## Several Simulations in One Process

A parameter sweep, a calibration loop or a notebook cell run again builds a new
manager each time, and every manager keeps its Taichi fields until the Taichi
program is reset. Taichi 1.7.4 holds at most 512 SNode trees per program and
crashes the process (segmentation fault) at the first kernel launch past that.
A small tifem manager takes about 23 trees (21 to build and 2 more on `run()`
for a three-element quasi-static HEX8 case); richer physics take more. The
count depends on the physics and solver options, not on the mesh size.

The manager checks the budget before it allocates anything. Each build and run
records how many trees it took; a later build that would not fit, counting the
trees the last build and run of a tifem manager took, raises
`tisolvers.utils.snode_trees.SNodeTreeLimitError` with the count in use. The
build that leaves no room for another of the same size warns with
`SNodeTreeBudgetWarning`. The check reads Taichi's host bookkeeping only and
launches no kernel. (See #1004.)

Two remedies work:

```python
import gc
import taichi as ti

for case in cases:
    sim = UnifiedSimManager(config=case)
    sim.run()
    results.append(collect(sim))  # copy what you need to NumPy first
    del sim
    gc.collect()
    ti.reset()  # frees every field of the program
    ti.init(arch=ti.cpu, default_fp=ti.f64)
```

`ti.reset()` invalidates every manager and field created before it: read
results out to NumPy first and do not use the old manager afterwards. The
`gc.collect()` before the reset lets the old objects go while their own program
is still current. Alternatively, run each case in its own process (for example
one `python run.py case.yaml` per case, or a `multiprocessing` pool with the
`spawn` start method).

## Legacy Conversion

```python
from tifem.Sim_managers.unified_manager import UnifiedSimManager

sim = UnifiedSimManager.from_legacy("Sim_QS_Mech", **legacy_kwargs)
```

This path delegates legacy argument conversion to
`tifem.Sim_managers.config.migration.config_from_legacy`. `Sim_Dyn_GTN` is
refused with a `ValueError`: its legacy arguments carry no GTN law, so write a
config whose material card has `Plastic` and `GTN` blocks instead.

## FastDump to VTU/PVD

```bash
uv run tifem-to-vtu results/quench --out /tmp/quench_vtu --gp-mode gp_points
```

The CLI requires a FastDump directory containing `manifest.json`. It can select
steps, include/exclude fields, toggle SPR recovery, choose the Taichi backend,
and write VTU/PVD files for ParaView-style post-processing.

## FEM Demos

The supported demo workflow reference is
[FEM Demo Reference](fem-demos.md). It covers demos 10–23, 25 and 26 with their
governing equations and the selected solver algorithms, plus a
"beyond the deck" table for the foundational and extra demos (00–05, 04b, 24).
Per-demo call traces are not published; `nw-flowtrace` generates them locally.

## Capability service and Studio

Install the workspace and verify that TiFEM is discovered through the neutral
service:

```bash
uv sync --all-packages --extra server
uv run python -m nw_capabilities probe --json
```

The independent Studio client selects this Python environment and launches
`nw_capabilities`; there is no TiFEM-specific GUI server or fallback. See the
[Studio setup guide](../../capabilities/studio-setup.md).
