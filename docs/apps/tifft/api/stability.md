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
| `composite_boxel.bulk_pf` | the block (bulk phase field on pure and pair boxels beside the interface CZM), including `anderson`, `coupling: schur \| monolithic` and `fiber_modal` (the coupled Newton routes do not certify past the peak; see the config reference). `drive` accepts only `amor` (with `modal_amor` mechanics, the matched pair); `vol_plus` is refused because it is not the energy the mechanics degrades. The cap may lower committed damage to `k_cap` on an anchor conflict (documented). |
| `solver.route` | value `variational_energy` (the incremental-energy route on composite boxel lattices) |
| `solver.variational_energy` | the block (profile `V0` / `V1`, optimizer, scales, budgets). Needs `ti.init(fast_math=False)`; no stress output; damage-active trajectories are not qualified (see the config reference) |
| `solver.fft.backend`, `mechanical_backend`, `phase_backend` | FP32 cuFFT and field routes |
| `solver.mechanical.nonlinear_mode` | value `anderson_fixed_point` (Anderson-accelerated reference-medium fixed point instead of the Krylov solve) |
| `solver.mechanical.fixed_point` | the block (tolerance and Anderson knobs of that route) |
| `optimization.cache_cohesive_jump_inverses` | the field (stored jump-solve inverses of the smeared-cohesive tangents). Not qualified as a default: measured slower than recomputation on a GB10 in f64 (see the config reference) |
| `solver.damage.coupled_correction` | the block (reduced cohesive / reduced fiber corrections). Known limitation: no test in this repository shows an *accepted* correction through the manager; the config-to-manager test records attempts on a state that certifies anyway. |

FP32 cuFFT is an exception to the published schema marker inventory. Config validation
uses precision-specific markers to require opt-in for explicit FP32 tensor and field cuFFT.

Knobs that validate only together with one of these inherit its status and are
not marked separately: `combo_scalar_fallback` and
`params.dev_degradation_beta` (need `modal_amor`), and the `yarn_cohesive`
block itself (needs `model: smeared_cohesive`), and an enabled `composite_boxel.cap` (needs
`composite_boxel.bulk_pf`).

Experimental code that no config reaches (not under the opt-in, may change at
any time):

- `tifft.Sim_managers.config.variational_energy` — the route identity and guards of the
  variational-energy route (`resolve_variational_energy_route`); the deck block is
  `solver.variational_energy`, and its interface model class is shared with it.
- `tifft.Sim_managers.wiring.reduced_fiber_correction` — fixed-strain
  fiber-family damage correction.

## Internal

- Older `tifft.SimManager` stack except through `SimDataBridge`
- Leading-underscore helpers and unsupported strategy stubs

## Dependency Surface

`apps/tifft` may depend on workspace libraries (`ticonstit`, `tisolvers`,
`tiprpo`, `nw-capabilities`) but must not import from another app, including `tifem`.
