# tifft API Stability

## Public

- `tifft.Sim_managers.unified_manager.UnifiedSimManager`
- `tifft.Sim_managers.config.ConfigLoader`, `load_config`, and `SimConfig`
- `FFTBackendFactory` and `FFTBackend`
- `StepResult` returned by `UnifiedSimManager.run`

## Stable FFT routes

On FP64 CUDA, field FFTs are the default for eligible strain-Galerkin mechanics,
reference Green and variational energy projections, displacement J-FFT stencils
and homogeneous or damage-dependent Green preconditioners, and phase-field
operators. All 61 reference cases passed on NW Engine with GB10 (sm_121) and
A100 (sm_80), both fenced and unfenced. See the [configuration reference](config-reference.md)
for eligibility, explicit selection, and fallback.

## Contract-stable (versioned by `nw-capabilities`)

- `tifft_capability_descriptor:registration` — the discovery entry point
- `tifft.capabilities.provider.TifftCapabilityProvider`

These are consumed by the `nw-capabilities` service, not called directly.
Their stability is governed by the provider API version they declare
(`provider_api_version`) and by the document-schema version they publish, not
by this page's tiers. Breaking either requires a version bump the service can
see. See [capabilities-surface.md](capabilities-surface.md).

## Semi-public

- Factory classes under `tifft.Sim_managers.factories`
- Strategy classes under `tifft.Sim_managers.strategies`
- Math and operator modules used by tests/examples
- Output manager/finalizer surfaces

## Experimental

Reachable from a config and covered by config-to-manager tests, but without an
admission-rule reference test and outside the release gate: these may change or
be removed in any minor release without a deprecation period (`INV-EXP-*` in
`INVARIANTS.md`). Each one needs the top-level `allow_experimental: true`; a run
that uses one warns once and lists it under `experimental_options` in
`manifest.json`.

| Config path | Experimental part |
|---|---|
| `materials[].PF_model.pf_type` | value `modal_amor` |
| `materials[].PF_model.mechanical_degradation` | value `modal_amor` |
| `materials[].PF_model.allow_split_mismatch` | the field (any `true`) |
| `materials[].PF_model.params.model` | value `smeared_cohesive` (yarn transverse cohesive plane) |
| `materials[].PF_model.params.yarn_cohesive.fiber_rupture` | the block (second, fiber-rupture damage channel) |
| `composite_boxel.pf.model` | value `smeared_cohesive` (mixed-mode cohesive interface on pair boxels) |
| `materials[].PF_model.params.ell_axes` | the field (per-axis phase-field length) |
| `physics.damage.frozen` | the field (seeded damage held fixed, no phase-field solve) |
| `physics.damage.a1_latch` | value `monotone` (a different constitutive response) |
| `solver.damage.kkt_rms_tol` | the field (second, RMS KKT gate) |
| `solver.damage.phi_solver.preconditioner` | value `history_spectral` |
| `composite_boxel.bulk_pf` | the block (bulk phase field on pure and pair boxels beside the interface CZM), including `anderson`, `coupling: schur \| monolithic` and `fiber_modal` (the coupled Newton routes do not certify past the peak; see the config reference). `newton.fallback` accepts only `kind: none`. `drive` accepts only `amor` (with `modal_amor` mechanics, the matched pair); `vol_plus` is refused because it is not the energy the mechanics degrades. The cap may lower committed damage to `k_cap` on an anchor conflict (documented). |
| `composite_boxel.interface[].pair` | the per-pair list form of the interface card (one Chen card per phase pair, optional `default`); the single card stays stable |
| `composite_boxel.interface[].bodies` | reserved, not usable: tifem's body-pair key of a list card. tifft refuses it at validation, also with the opt-in, because its pairwise bundle has no body labels |
| `solver.route` | value `variational_energy` (the incremental-energy route on composite boxel lattices) |
| `solver.variational_energy` | the block (profile `V0` / `V1`, optimizer, scales, budgets). Needs `ti.init(fast_math=False)`, which the capability runner sets; no stress output; damage-active trajectories are not qualified (see the config reference) |
| `solver.fft.backend`, `mechanical_backend`, `phase_backend` | FP32 cuFFT and field routes |
| `solver.mechanical.nonlinear_mode` | value `anderson_fixed_point` (Anderson-accelerated reference-medium fixed point instead of the Krylov solve) |
| `solver.mechanical.fixed_point` | the block (tolerance and Anderson knobs of that route) |
| `optimization.cache_cohesive_jump_inverses` | the field (stored jump-solve inverses of the smeared-cohesive tangents). Not qualified as a default: measured slower than recomputation on a GB10 in f64 (see the config reference) |
| `parallel.decomposition` | the field (`x_slab`: one slab of the grid per rank, run by `python -m tifft.parallel`). In f64: small-strain isotropic elasticity, without damage or with staggered AT1, AT2 or Wu fracture and every `phi_solver.type`; yarns with crack planes and fiber-rupture channels solved by a bounded `phi_solver`; small-strain `PowerLawSimp` plasticity (J2 or Hill48); finite strain with `Elastic` and `J2FiniteStrain`. Its tests use CPU ranks; the table "Runs on several GPUs" below says what has run on GPUs. `transport` and `check_exchanges` inherit the status, and so do the shard layout and `python -m tifft.parallel.export` |
| `restart.checkpoint_frequency`, `restart.restart_from` | the fields (checkpoints and restart, serial and `x_slab`). The other `restart` keys inherit the status, and so does `dumps_manifest.json`. The tests compare a stopped and resumed run with the uninterrupted one bit for bit on CPU, serially and on 1 to 3 ranks; for two GPUs see "Runs on several GPUs" below |
| `solver.damage.coupled_correction` | the block (reduced cohesive / reduced fiber corrections). Known limitation: no test in this repository shows an *accepted* correction through the manager; the config-to-manager test records attempts on a state that certifies anyway. |

### Runs on several GPUs

What `parallel.decomposition: x_slab` has done on NVIDIA A100 of one node. "Matched" means that the
run agreed with the run on one GPU.

| GPUs | Runs | Restart |
|---|---|---|
| 2 | matched over `host`, `nccl` and `nccl_native`: elastic with and without `reference_green`, AT2 damage with `phi_solver.type: cg`, small-strain J2 and Hill48, J2 at finite strain | over `nccl` and `nccl_native`, the fields within 1e-9 of the uninterrupted run (relative): elastic with `reference_green`, AT2 damage, J2 at small and finite strain |
| 4 | matched over `nccl` and `nccl_native`: small-strain J2 | over `nccl` and `nccl_native`, the fields within 1e-9 of the uninterrupted run (relative): the same four runs as on two GPUs |

On two and on four GPUs these runs matched too: fracture with the bounded phase solvers (`fista`,
`pdas_cg`, `pdas_vi`, `hybrid`, `lbfgs_b`), yarns with crack planes, and fiber rupture, over `nccl`;
`pdas_cg` and `pdas_vi` and the fibers also over `nccl_native`.

Times are in the [configuration reference](config-reference.md), under `parallel`.

FP32 cuFFT is an exception to the published schema marker inventory. Config validation
uses precision-specific markers to require opt-in for explicit FP32 tensor and field cuFFT.

Knobs that validate only together with one of these inherit its status and are
not marked separately: `combo_scalar_fallback` and
`params.dev_degradation_beta` (need `modal_amor`), and the `yarn_cohesive`
block itself (needs `model: smeared_cohesive`), and an enabled `composite_boxel.cap` (needs
`composite_boxel.bulk_pf`).

Experimental code that no config reaches, or reaches in part (not under the opt-in, may change at
any time):

- `tifft.Sim_managers.config.variational_energy` — the route identity and guards of the
  variational-energy route (`resolve_variational_energy_route`); the deck block is
  `solver.variational_energy`, and its interface model class is shared with it.
- `tifft.Sim_managers.wiring.reduced_fiber_correction` — fixed-strain
  fiber-family damage correction.
- The parts below serve `parallel.decomposition: x_slab`, which reaches them for the materials and
  formulations listed there only.
- `tifft.Math.distributed_fft` — the real-to-complex transform of a grid cut into x slabs over
  several ranks (`DistributedFFT`, `SlabSpectrum`, `SlabTransforms`, `NumpySlabTransforms`), on
  `tidist`. The local transforms run in NumPy on the host, or with cuFFT on Taichi fields
  (`tifft.Math.cufft_slabs.CufftSlabTransforms`), which needs Taichi on CUDA and an engine with
  `runtime.device_buffer`. It has run between two A100 over
  `host`, `nccl` and `nccl_native`.
  `tifft.Math.host_slabs.HostFieldSlabTransforms` runs the NumPy transforms on Taichi fields.
- `tifft.domains.slab_state.SlabState`, with the `slab` argument of `SimData` and `x_range` of
  `MaterialDomainManager` — voxel fields, material domains and DOF maps of one x slab, with the
  material ids and facts of the whole grid, and symbols on the transposed half spectrum
  (`tifft.Operators.spectral_modes.SpectralModes`). It needs at least one x plane and one y mode
  per rank and refuses composite voxels and the per-axis phase length. Of the output it has the
  averages over the whole grid (`tifft.IOPost.slab_averages.SlabAverages`).
- `tifft.Math.slab_green.SlabGreenProjector` — the mechanical Green projection on that state, for
  small and finite strain; the reference Green operator
  (`tifft.Sim_managers.wiring.reference_green.SlabReferenceGreenPreconditioner`, which a config
  reaches with `preconditioner: reference_green`); and the symmetric compatible projection, which
  no config reaches on slabs.
- `tifft.Math.slab_phase.SlabPhaseOperator` — the spectral phase-field operators on that state:
  Laplacian, spectral inverse, gradient, `D* k D` and its diagonal, and the standard Fourier gradient
  of the energy diagnostics.
- `tifft.Operators.compact_fd_neumann` with `slab=` — the compact gradient operator of a set of voxels
  on x slabs. Its vectors hold the rank's own voxels; it fetches the neighbours' values itself through
  a `tidist` row schedule. The fiber-rupture channels use it (`tifft.domains.fiber_channel_state`,
  `tifft.Sim_managers.wiring.damage_channels`).
- `tifft.domains.fiber_modal_channel.FiberModalChannel` with `slab=` — the fiber-modal rupture field on
  x slabs, without its Chebyshev inverse. No config reaches it there, because its route needs
  composite voxels.
- `tifft.PreCond.SlabElasticGreenPreconditioner` and `SlabGreenJacobiPreconditioner` — the
  displacement Green preconditioners on slabs. The caller gives the stiffness and the diagonal;
  no config and no solver on several ranks reaches them.

## Internal

- Older `tifft.SimManager` stack except through `SimDataBridge`
- Leading-underscore helpers and unsupported strategy stubs

## Dependency Surface

`apps/tifft` may depend on workspace libraries (`ticonstit`, `tisolvers`,
`tiprpo`, `tidist`, `nw-capabilities`) but must not import from another app, including `tifem`.
