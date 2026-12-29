# tipf API Stability

| Surface | Status |
|---|---|
| `SimConfig` canonical YAML shape | Stable for the current graduation cycle. New keys should be typed and documented here. |
| `ConfigLoader.load` and `load_sim_config` | Stable entry points for YAML/JSON loading. |
| `UnifiedSimManager` | Public runtime entry point, but constructor-only coupling seams may still grow. |
| `tipf.Models.registry` | Stable model-registration seam. |
| `tipf.debug` CLI | User-facing diagnostic surface; subcommand names should stay stable once documented. |
| PF-to-FFT handoff consumer config | Example-level consumer config, not `tipf.SimConfig`. |

Breaking changes to config keys should include migration notes and updated
examples under `examples/pf/`.

## Experimental

Experimental options are reachable from a config and covered by
config-to-manager tests, but have no admission-rule reference test and sit
outside the release gate; they may change or be removed in any minor release
without a deprecation period (`INV-EXP-*` in `INVARIANTS.md`). `SimConfig` accepts
the top-level `allow_experimental: true` opt-in that they require; a run that
uses one warns once and writes `run_metadata.json` to the run's output folder.

| Config path | Experimental part |
|---|---|
| `physics.anisotropy.kind` | The value `cubic`, with its parameters `physics.anisotropy.zeta` and `physics.anisotropy.angle_deg`: fourfold interface-energy anisotropy of `multiphase_kks` in 2-D with `explicit_fd`. Its fields are checked against a NumPy form of the same law; growth shapes and orientation-dependent velocities have not been compared with a reference solution. |
| `parallel.decomposition` | The whole field: any value other than `none`. `x_slab` runs `binary_allen_cahn` and `multiphase_kks` with `explicit_fd` (`multiphase_kks` also with cubic anisotropy in 2-D) and with `implicit_fd` (f64, GMRES or FGMRES; `multiphase_kks` isotropic, with the frozen gate and the lagged prefactor, with any `concentration_update`), and `binary_allen_cahn` with `imex_fd` (MINRES, GMRES or FGMRES), cut along x into one slab per rank, on `tidist`; its knobs `parallel.transport` and `parallel.check_halos` are valid only with it and share its status. The `context=` argument of `UnifiedSimManager`, the `tipf.parallel` package and `python -m tipf.parallel` belong to the same tier, as do the sharded output layout, its manifests (`format_version` 1), `python -m tipf.parallel.export`, `tipf.parallel.imex` (`SlabHelmholtzOperator`, `SlabVariableHelmholtzOperator`, `SlabIMEXIntegrator`), `tipf.parallel.implicit` (`SlabImplicitOps`, `SlabConcentrationOps`) and the IMEX and implicit allocation records. |
| `parallel.transport` | The value `nccl`: ghost planes stay on the GPU and move over NCCL (`tidist`'s device transport), with the `stream` or `sync` ordering chosen by `NW_TIDIST_NCCL_FENCE`. Marked on its own so that it keeps this status until it has its own CUDA reference run, whatever becomes of `parallel.decomposition`. The rank record's `exchange_schedules` and, with `NW_TIDIST_PROFILE`, `exchange_profile` belong to the same tier. The value `nccl_native`: ghost planes stay in Taichi CUDA buffers and move over NCCL directly, with mpi4py for launch and control (tidist's `nccl_native` transport); marked on its own for the same reason. |
| `restart.checkpoint_frequency` | The whole field: any value above 0. Writes checkpoints of a serial or `x_slab` run in `tidist`'s sharded format. `restart.checkpoint_directory` and `restart.keep_last` share its status. |
| `restart.restart_from` | The whole field: continues a run from such a checkpoint on the same number of ranks, with `restart.restart_step`. Stop and restart is compared bit for bit with the uninterrupted run on CPU ranks; for GPUs see the table below. |
| `solver.implicit.concentration_update` | The value `linearly_implicit`: the KKS concentration advanced by one linearly implicit CG solve per `implicit_fd` step, without a `dt_c` check, and its option block `solver.implicit.concentration_linear`. Demoted from stable: the frozen-coefficient operator is not the Jacobian of the concentration rate in interface cells, so the scheme is only conditionally stable. On the 2-D test case it is reliable up to about 20 times the explicit limit `dt_c`; above that the concentration leaves `[0, 1]` (step 10 at `40·dt_c`, step 4 at `100·dt_c`) and the state check stops the run. `explicit` and `subcycled` stay stable. |
| `solver.implicit.fallback` | The whole field: the staggered fallback of tisolvers after a failed coupled solve. tipf has no coupled solve that can use it, so `kind: staggered` is refused at validation. |

What `parallel.decomposition: x_slab` has done on NVIDIA A100 of one node. "Matched" means that the
run agreed with the run on one GPU:

| GPUs | Runs | Restart |
|---|---|---|
| 2 | matched over `host` and `nccl`: both models with `explicit_fd` (KKS also with cubic anisotropy) and with `implicit_fd`, KKS with every `concentration_update`; `binary_allen_cahn` with `imex_fd` (MINRES, GMRES, FGMRES) | over `nccl` and `nccl_native`, the fields within 1e-9 of the uninterrupted run (relative): all runs of the column on the left |
| 4 | matched over `nccl` and `nccl_native`: both models with `explicit_fd`, `binary_allen_cahn` with `imex_fd` and MINRES | over `nccl` and `nccl_native`, the fields within 1e-9 of the uninterrupted run (relative): the same runs as on two GPUs |

Not under the opt-in, because the config does not choose them, but experimental with
`parallel.decomposition`: the rank count, device binding and rendezvous of a distributed
run, which come from the launcher (`srun`, `mpiexec`, `torchrun`) and the environment.

Not under the opt-in, because the config does not choose it:

- **Run timers** (`NW_TIPF_TIMING`): `UnifiedSimManager.timings()` and the `timings` key of
  the x-slab rank record, with the layout described under "Timers" in the
  [config reference](config-reference.md). An environment variable, so a timed run needs no
  `allow_experimental`.
- **Device record**: the `device=` argument of `UnifiedSimManager` and the `device` key of
  the x-slab rank record (the rank's GPU and the run's rank-to-GPU map from
  `tidist.device.verify_rank_devices`), experimental with `parallel.decomposition`.

- **Metal back end** (`TI_BACKEND=metal`): f32 only, `solver.kind` in
  `explicit_fd` / `imex_fd`. The back end comes from the environment, not from
  the config, so a Metal run needs no `allow_experimental`. The beta's macOS
  arm64 NW_Engine wheel is CPU only, so Metal is not available with it; see
  [`docs/backend_support.md`](../../backend_support.md).
