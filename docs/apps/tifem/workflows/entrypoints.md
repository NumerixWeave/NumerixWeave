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

## Several GPUs

Experimental. `python -m tifem.parallel <config.yaml>` runs a config with a `parallel` block on
one process per GPU (a rank); the launcher starts the processes and gives each its rank. The
config needs:

```yaml
allow_experimental: true
parallel:
  decomposition: centroid_slab   # one piece per rank; element counts differ by at most one
  axis: x                        # or y, z, auto (longest extent)
```

`decomposition: recursive_bisection` cuts the mesh across its longest extent, then each half across
its own, until there is one piece per rank; it takes no `axis`. As with slabs, the element counts of
the ranks differ by at most one. On a compact body and many ranks the pieces share fewer nodes, so
less is exchanged, but a rank has more neighbours. On a long body, or on two or three ranks, slabs do
as well. The results agree to round-off.

Which models are admitted is in [API stability](../api/stability.md#experimental); the rest is
refused by name. Demo 26 has a config, `config_3d_ranks.yaml`.

| Where | Command |
|---|---|
| one node, 4 GPUs | `TI_BACKEND=cuda NW_TIDIST_TRANSPORT=nccl torchrun --standalone --nproc-per-node=4 -m tifem.parallel config.yaml` |
| Slurm, one node, 4 GPUs | `MASTER_ADDR=127.0.0.1 MASTER_PORT=29512 TI_BACKEND=cuda NW_TIDIST_TRANSPORT=nccl srun --nodes=1 --ntasks=4 --gpus-per-node=4 --kill-on-bad-exit=1 python -m tifem.parallel config.yaml` |
| without a GPU | `python -m tidist.loopback -n 2 tifem.parallel config.yaml` |
| native NCCL (Open MPI, mpi4py) | `TI_BACKEND=cuda NW_TIDIST_TRANSPORT=nccl_native mpiexec --bind-to none -n 4 python -m mpi4py -m tifem.parallel config.yaml` |

- `NW_TIDIST_TRANSPORT` names the transport of `parallel.transport: auto`. Without it a run
  outside `tidist.loopback` uses `host`, which also works on GPUs but copies every exchange
  through host memory. `nccl` and gloo need `nw-tidist[torch]`, MPI needs `nw-tidist[mpi]`; see
  [transport selection](../../tidist-documentation/index.md#transport-selection).
- Over `nccl` and `nccl_native` the shared rows of every step go from GPU to GPU. The host carries the
  status check and the time step bound, which are small and come with a step, and set-up and
  output. The sums of an implicit solve run on the GPUs too where the transport can sum there; the
  run records say under `reductions` which it is, `device` or `host`.
- `--bind-to none` matters: with `--oversubscribe` (one Slurm task, several ranks) Open MPI may
  bind every rank to the same core, where a rank that waits for its GPU holds up the others.
- With `srun` the ranks meet at `MASTER_ADDR:MASTER_PORT`; choose a free port. On several nodes
  `MASTER_ADDR` is the first node's name. Several nodes have not been tested.
- Taichi starts in f64 on the `TI_BACKEND` arch (`cpu`, the default, or `cuda`), and other
  settings come from its `TI_*` variables. Each rank keeps its own kernel cache.
- Relative paths in the config refer to the working directory, and every rank must see the
  output directory.

Output: rank `k` writes its piece to `output.directory/rank<k>/`, and `shards_index.json` maps
the pieces to the whole mesh ([API stability](../api/stability.md#experimental) lists the files).
Nothing joins the pieces into one VTU.

Exit status of a rank: 0 after a complete run; 2 when the run is refused before it starts, with a
one-line reason on stderr (no `parallel` block, a config that is not admitted, one rank only, more
ranks than GPUs on the node, a transport that is not available); 1 for any other failure.
`torchrun` and `tidist.loopback` report every failure as 1. An exception on one rank prints its
traceback and ends all ranks.

### What has run on several GPUs

"Matched" means that a run on several NVIDIA A100 of one node agreed with the run on one of them.

| GPUs | Explicit dynamics | Implicit runs |
|---|---|---|
| 2 | HEX8 matched: elastic; `PowerLawModel` with spall damage; `JohnsonCook` with coupled damage and element erosion in both modes | matched: the list below |
| 4 | HEX8, HEX20, TET4 and TET10 matched: elastic; `PowerLawModel` with spall damage. HEX8 with `JohnsonCook` and erosion: demo 26 | matched: the list below |

The implicit runs that matched on two and on four GPUs:

- over `nccl`: elastic, small strain or total Lagrangian, on HEX8, HEX20, TET4 and TET10,
  quasi-static and Newmark, with both forms of the tangent; quasi-static `HyperElastic` on HEX8
  (`hgo`) and TET4 (`stvenant_kirchhoff`, `neo_hookean`);
- over `nccl` and `nccl_native`: every `linear_solver` but `direct`; the preconditioners `none`,
  `diagonal` and `block_jacobi`; cut-back of a step that fails on one rank;
- over `nccl`: J2 plastic and GTN cards on HEX8, HEX20, TET4 and TET10 with both forms of the
  tangent, J2 also with Newmark and on one-point HEX8; staggered fracture on the same four elements
  with every damage solver; the preconditioner `block_jacobi_coarse`, also past the peak of a
  softening bar. Over `nccl_native` one case of plasticity, of fracture and of the coarse correction;
- restart from a checkpoint, elastic, plastic, GTN and fracture runs over `nccl`, elastic and GTN
  also over `nccl_native`: the fields within 1e-9 of the uninterrupted run (relative).

Restart of an explicit run on several ranks has run on CPU ranks.

Time of a load step of an elastic cube of HEX8 elements with `cg` and `block_jacobi`, over `nccl`:

| GPUs | 96³ elements, `quadrature` tangent | 160³, `quadrature` |
|---|---:|---:|
| 1 | 9.3 s | 67.2 s |
| 2 | 5.3 s | 34.4 s |
| 4 | 3.2 s | 18.2 s |

Through host memory (`host`) the 96³ step took 6.9 s on two GPUs and 5.7 s on four.

An elastic cube of 256³ HEX8 elements ran on four GPUs over `nccl` with about 22 GB in use on each: a
quasi-static step took 19.6 s, a Newmark step 7.0 s. It was not compared with one GPU.

### Implicit runs on several GPUs

`analysis_type: quasi_static` and `implicit_dynamic` run with either decomposition when the config
is of this form: f64; HEX8 (full rule, or the one-point rule with `mesh.hourglass_control`), HEX20,
TET4 or TET10; one card, `Elastic` with `model: isotropic` under small strain or total Lagrangian,
or `HyperElastic` with `neo_hookean`, `stvenant_kirchhoff` or `hgo` under total Lagrangian, or J2
plasticity (a card with a `Plastic` block, any hardening law and `tl_tangent`), or classical GTN
(`damage.model: gtn`) in a quasi-static run under total Lagrangian (with `mesh.hourglass_control` a
plastic card must be `PowerLawSimp` or `PowerLawModel` in a quasi-static small-strain run, and GTN is
not available, as in a serial run);
`newton_krylov` or `newton_raphson` with any `linear_solver` but `direct`; preconditioner `none`,
`diagonal`, `block_jacobi` or `block_jacobi_coarse` (`minres` takes `none`). Displacement and
velocity conditions, nodal loads, initial velocities, the load predictor, cut-back and both forms of
`physics.mechanics.element_tangent` work as in a serial run, and so do
[checkpoints](#checkpoints-and-restart-on-several-ranks). Quasi-static fracture is described below.
The rest is refused by name: `Behaviour`, `Criterion`, `Law` and log-strain cards, GTN parameters
per element, yield scatter, other damage, several cards, multigrid and additive Schwarz, and
arc-length path following.

- Every residual, tangent update and tangent product exchanges the shared rows twice, and every norm
  and inner product counts each node once, so all ranks take the same iterations, line-search steps
  and cut-backs. The results agree with one process to the tolerance of the solve.
- `block_jacobi` factors the 3x3 nodal blocks of the constrained matrix by Cholesky, in
  `implicit_dynamic` with the mass term `M / (beta dt^2)`. One process inverts the plain stiffness
  blocks, so the iteration counts differ; the converged state does not.
- `block_jacobi_coarse` (experimental) adds to these blocks a coarse correction: the six rigid-body
  modes of every rank's piece. It needs a decomposition and a symmetric tangent:
  `tl_tangent: consistent` is refused, and so is `exact` where it takes effect on a plastic card. Block Jacobi needs more iterations the larger the mesh, and this
  correction brings them down the more pieces there are
  ([measured counts](https://github.com/NumerixWeave/NumerixWeave/blob/main/docs/libs/tisolvers/reduction-provider.md#coarse-correction-with-the-rigid-body-modes-of-each-piece)).
  Each new tangent costs six more tangent products for every rank of the run (24 on four ranks): one
  tangent for the load predictor and one per Newton iteration, but a single one for a small-strain
  elastic run without a phase field, in `implicit_dynamic` one per value of `beta dt^2`. Each iteration costs three
  exchanges and one sum more; no time has been measured, so compare both on your
  deck. In dynamics with a small time step the mass term makes block Jacobi good already. A tangent
  that is not positive on these modes gets block Jacobi alone, with a warning in the log.
- A plastic or GTN card keeps its history on the elements, which one rank holds. With a plastic card a
  return map that fails on one rank fails the step on all of them, and the message counts the failed
  points of all ranks. A GTN card is judged once per step, on the state the solve ended on: a failed
  return there on any rank fails the step, without a count, and one at an earlier iterate does not.
  In both cases, as in one process, cut-back retries the step everywhere from the same state.
  Inverted elements are not checked with these cards, as in one process.
- With an `Elastic` or `HyperElastic` card under total Lagrangian and without a phase field a Newton iterate with an inverted
  element, or a point with a nonfinite response, fails the step at once and cut-back retries it with a smaller one. One process does not
  check a single card for this and leaves it to Newton. States that Newton only tries out do
  not fail the step while another one is valid: an inverted line-search trial is shortened by
  `armijo_rho`, and the start is taken from the valid one of the Newmark predictor and the last
  displacement, or from the load predictor when the new boundary values alone invert an element
  layer. In that last case the relative tolerance refers to the norm of the linearized residual at
  this plain start, because the start itself has no usable norm.
- An error on one rank inside a solve ends the whole job.
- What has run on GPUs, and how fast, is in [What has run on several GPUs](#what-has-run-on-several-gpus);
  the tests compare CPU ranks with the serial run.

### Fracture on several GPUs

A quasi-static run of the form above with the `Elastic` card also takes one phase field, staggered
with the mechanics: `physics.damage.model: phase_field` with `solver_approach: damage_solver` or
`history`, small strain or total Lagrangian, on HEX8 (full rule), HEX20, TET4 or TET10. Every
`PF_model` with one phase field runs (AT1, AT2, PF-CZM; `pf_type` `asb` or `spall`, and the
experimental splits `spectral` and `modal_amor`), with every `solver.damage.phi_solver.type`:
`cg`, `fista`, `pdas_cg`, `pdas_vi` and the experimental `hybrid`.

- The damage solvers count each node once in every sum, so all ranks take the same iterations,
  active sets and retries, and the stagger test compares the largest damage change of the whole mesh.
- Against one process, the iterations and active sets inside a damage solve can differ a little:
  `pdas_cg`, `fista` and `hybrid` estimate the scale of the operator from a vector that can depend
  on the partition, and round-off changes when a long `cg` solve ends. The converged damage agrees
  to the tolerance of the solve. The tests compare three ranks with the serial run: the Newton
  iterations of every pass, the stagger passes and the cut-backs are the same, and the fields agree
  to 1e-10 of their largest value.
- A failed Newton solve is cut back on all ranks: the damage, its lower bound and the drive history go
  back to the last step together with the displacement. A damage solve that fails twice, and a
  stagger that does not end under `on_stagger_failure: raise`, stop all ranks with the same error.
- Where these runs have been tested is in
  [What has run on several GPUs](#what-has-run-on-several-gpus).
- An inverted element does not fail a trial here: as in a serial run, the degraded St.
  Venant-Kirchhoff law gives a finite force there and Newton goes on.
- Refused by name: damage in cards with plasticity or other history and in `HyperElastic` cards,
  `pf_type: coupled`, `physics.coupling_mode: monolithic`, `damage.initial_damage`,
  `damage.erosion`, conditions on `phase_field`, a `PF_model` with a `drive` block or a spall
  closure, the one-point HEX8, the thermal PDE, `phi_solver.preconditioner: additive_schwarz` and
  `phi_solver.reduction_mode: pairwise`.

### Checkpoints and restart on several ranks

The `restart` block works on every route that runs with a decomposition, explicit and implicit,
except with element erosion, whose state no ungrouped checkpoint holds.

```yaml
allow_experimental: true
parallel: {decomposition: centroid_slab}
restart:
  checkpoint_frequency: 500         # steps between checkpoints
  checkpoint_directory: checkpoints # one folder for all ranks
  keep_last: 3
  # restart_from: checkpoints       # to continue; the latest, or restart_step
```

- A checkpoint is one file per rank and a manifest, `step_<step>.json`, which rank 0 writes last
  ([tidist format](../../tidist-documentation/checkpoint.md)). A run that is stopped while it writes
  leaves the earlier checkpoints usable. The checkpoints of a run without a decomposition are of
  another format: neither run restarts from those of the other.
- Each rank stores the state of the nodes it owns and of its elements, and the manifest the time,
  the step and the step controls. A restart takes the ghost nodes from their owners and assembles
  the tangent and the preconditioner again.
- The restarted run takes the steps of the uninterrupted one and ends with its bits on the same number of
  ranks. The tests show it for one thread per rank on the CPU with fast math off; for GPUs see
  [What has run on several GPUs](#what-has-run-on-several-gpus). On a GPU the order
  of the atomic sums changes from run to run, and so do the last digits of any two runs.
- Refused before any file or field changes: another number of ranks, mesh or partition, other
  materials, physics, boundary conditions or members of a node set, and a missing or damaged file.
  An output directory that holds another partition is refused after the state has been loaded and
  before any file changes. The message names what differs. Other
  `solver` settings are allowed with a warning and follow the rules of a serial restart: a smaller
  `dt` or `cfl_factor` lowers the step, a looser one does not raise it.
- A run that goes on writing in the folder it restarted from first renames the manifests of the
  later checkpoints to `step_<step>.abandoned_<token>.json`, and a new run does so with all that its
  folder holds. Checkpoints of a run without a decomposition there become `superseded_<step>`.
  Nothing is deleted; give a manifest or a folder its name back to use it again.

### From the capability service

A client of the capability service (NumerixWeave Studio) starts the same run with the run options
`backend` and `processes`. `GET /api/apps/tifem/run-options` says what the machine offers.

- On `cpu` the service starts `tidist.loopback`, on `cuda` `torch.distributed.run` with one GPU per
  process. `devices` picks the GPUs, counted among those the service sees.
- A GPU that another run of the same service uses is refused; other programs on a GPU are not seen.
- After a cancel the ranks have 10 s to end, then they are killed.
- The document decides the rest. It needs the decomposition, and several processes without one, or
  one process with one, are refused. `NW_TIDIST_TRANSPORT` is not read; under `cuda` set
  `parallel.transport: nccl`, because `auto` exchanges through host memory and the run warns.
- The run shows the log of rank 0 and the warnings and errors of every rank. The complete output
  is in `diagnostics/rank<k>.log` and `diagnostics/launcher.log` of the run directory.
- A start without run options is one process on the service's `TI_BACKEND`, as before.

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
steps, include/exclude fields, toggle SPR recovery and set the order of its fit
(`--spr-order`, `Linear` by default), choose the Taichi backend, and write VTU/PVD
files for ParaView-style post-processing.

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
uv sync --all-packages --extra server --extra mcp
uv run python -m nw_capabilities probe --json
```

The independent Studio client selects this Python environment and launches
`nw_capabilities`; there is no TiFEM-specific GUI server or fallback. See the
[Studio setup guide](../../capabilities/studio-setup.md).
