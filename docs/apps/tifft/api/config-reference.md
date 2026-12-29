# tifft Configuration Reference

Root schema: `tifft.Sim_managers.config.schema.SimConfig`.

This page is the field-level reference for the configuration surfaces listed
below. It complements the section-by-section overview in
[../document.md](../document.md) §5, which names the nested models but does not
enumerate their fields.

Every entry below is taken from `apps/tifft/src/tifft/Sim_managers/config/schema.py`.
Where a knob is accepted by the schema but refused by the runtime, that is
stated explicitly — the schema alphabet is deliberately wider than the set of
paths a YAML deck can run.

## `allow_experimental` and the experimental options

`allow_experimental` (top level, `bool`, default `false`) is the single opt-in
for options the schema marks experimental (`INV-EXP-*` in `INVARIANTS.md`).
Setting any of the options below without it fails validation, naming each
option's path. A run that uses them warns once (`ExperimentalOptionWarning`)
and lists them under `experimental_options` in `manifest.json`. They may change
or be removed in any minor release; see the Experimental tier of
[stability.md](stability.md).

| Field | Experimental part |
|---|---|
| `materials[].PF_model.pf_type` | **Experimental** value `modal_amor` |
| `materials[].PF_model.mechanical_degradation` | **Experimental** value `modal_amor` |
| `materials[].PF_model.allow_split_mismatch` | **Experimental** field |
| `materials[].PF_model.params.model` | **Experimental** value `smeared_cohesive` |
| `materials[].PF_model.params.yarn_cohesive.fiber_rupture` | **Experimental** block |
| `materials[].PF_model.params.ell_axes` | **Experimental** field |
| `composite_boxel.pf.model` | **Experimental** value `smeared_cohesive` |
| `composite_boxel.bulk_pf` | **Experimental** block |
| `composite_boxel.interface[].pair` | **Experimental** per-pair list form of the interface card |
| `composite_boxel.interface[].bodies` | Reserved body-pair key of a list card: tifft refuses it at validation, also with `allow_experimental: true`, because its bundle has no body labels |
| `solver.mechanical.nonlinear_mode` | **Experimental** value `anderson_fixed_point` |
| `solver.fft.backend`, `mechanical_backend`, `phase_backend` | **Experimental in FP32** when selecting `cufft` or `cufft_fields` |
| `solver.mechanical.fixed_point` | **Experimental** block |
| `solver.damage.coupled_correction` | **Experimental** block |
| `solver.damage.kkt_rms_tol` | **Experimental** field |
| `solver.damage.phi_solver.preconditioner` | **Experimental** value `history_spectral` |
| `physics.damage.frozen` | **Experimental** field |
| `physics.damage.a1_latch` | **Experimental** value `monotone` |
| `solver.route` | **Experimental** value `variational_energy` |
| `solver.variational_energy` | **Experimental** block |
| `parallel.decomposition` | **Experimental** field |
| `restart.checkpoint_frequency`, `restart.restart_from` | **Experimental** fields |

```yaml
allow_experimental: true
materials:
  - id: 1
    PF_model:
      pf_type: modal_amor
      mechanical_degradation: modal_amor
```

## `solver.fft.backend`

The default `auto` selects direct cuFFT for production runs with a supported
field route, FP64 Taichi CUDA, a CUDA tensor device, and loadable cuFFT and
CUDA driver libraries. The shipped FFT demos explicitly set `backend: pytorch`
and keep using Torch FFT. Explicit `cufft`
selects direct transforms on CUDA tensors. Both explicit tensor backends keep
legacy field storage unless a field backend is requested separately.

Automatic selection logs a single fallback reason and uses PyTorch when CUDA
or a required library is unavailable. Explicit cuFFT requests fail in that
case. `backend: cufft` with `optimization.torch_device: cpu` or `mps` is refused at validation.
The Taichi backend is chosen per run and is not in the config: the capability provider refuses
an explicit cuFFT request on another backend than `cuda` before it starts the run, and
`UnifiedSimManager` refuses it when the run is built. Set `NW_TIFFT_CUFFT_LIB` to select a cuFFT
shared library.
FP32 defaults to PyTorch. Explicit FP32 cuFFT options need
`allow_experimental: true`; finite-strain and variational field mechanics require FP64.

## `solver.fft.mechanical_backend`

With automatic FFT selection, eligible mechanics use `cufft_fields`. Set
`legacy` to retain tensor storage. On periodic 3D residual strain-Galerkin
decks this covers the mechanical RHS, Krylov action, and reference Green
application. Supported preconditioners are `none`, `diagonal`, and
`reference_green`. Small strain uses strain control. Finite strain requires
deformation-gradient control and damage-free mechanics. Field storage also
covers the variational energy projector and the residual displacement J-FFT
stencil with `none`, `green`, or `green_jacobi`, including the homogeneous
and damage-dependent Green preconditioners. The variational solver retains
its own experimental opt-in.

## `solver.fft.phase_backend`

Automatic FFT selection uses `cufft_fields` for periodic, damage-enabled
residual and variational decks. This includes homogeneous and heterogeneous
phase operators, their preconditioners, anisotropic-length refresh, and
homogeneous energy diagnostics. Set `legacy` to keep the tensor path.

`manifest.json` records `fft_backend`, `fft_backend_selection` (explicit,
default, or fallback), `fft_backend_reason`, `mechanical_backend`, and
`phase_backend`. When a field projector runs, `cufft_fields.fence_mode` and
`cufft_fields.fence_reason` record its stream ordering. With
`NW_TIFFT_CUFFT_FENCE` unset, a verified default engine stream allows
unfenced operation; other configurations use fences. Set it to `1` to
force fences, or `0` to force unfenced execution for measurement.

Across the qualified workloads, whole steps ran 1.7–2.8× faster than Torch.
At 128³ on A100, device memory above baseline was 3,580 MiB for cuFFT and
3,286 MiB for Torch (about 9% more).

## `solver.mechanical` — `MechanicalSolverConfig`

Mechanical equilibrium is certified against
`rtol * ||stress||_grid-L2` (or the initial projected residual when no
positive stress scale exists), combined with an explicitly configured `atol`
or the dtype roundoff floor. Diagnostics expose `residual_reference_scale`
and `residual_reference_source`; the same stored threshold is reused by the
fresh coupled-state certificate.

### `preconditioner`

`preconditioner` is `none` (default), `diagonal`, `green`, `green_jacobi` or
`reference_green`. The choice is tied to `formulation`:

| value | accepted with | notes |
|---|---|---|
| `diagonal` | `formulation: strain_galerkin` | the run refuses it unless the solve is linear and `linear_solver: cg` |
| `reference_green` | `formulation: strain_galerkin` | Green operator of an isotropic reference medium, derived once and then kept fixed; valid on the Standard, Rotated and FD frequency schemes. Each application costs one FFT triple |
| `green`, `green_jacobi` | `formulation: displacement_jfft` | refused with `strain_galerkin` |

### GMRES and flexible GMRES

Set `solver.mechanical.linear_solver: gmres` or `fgmres` (right-flexible GMRES)
on the `strain_galerkin` path. `solver.mechanical.krylov_restart` (the Arnoldi
cycle) defaults to `20`, accepts `2..100` and applies to both;
`krylov_max_restart` (`2..100`, `>= krylov_restart`) sets the Krylov-basis
allocation ceiling. Both keys are refused with a non-default value on any other
`linear_solver`. Both the linear mechanical path and Newton's inner
solve use the configured solver. Existing solver defaults are unchanged.
The `displacement_jfft` path remains CG-only, and damage/PDAS choices do not
inherit this option.

Restart escalation headroom: unless `krylov_max_restart` is set, the factory
allocates both GMRES routes with a Krylov-basis ceiling of
`min(2 * krylov_restart, 100)` (restart `20`, ceiling `40` by default). On the Newton route, `NewtonKrylov` widens the
effective restart toward that ceiling when the inner solve stagnates (see
"Newton-Krylov restart escalation" in `docs/libs/tisolvers/document.md`). The
basis is allocated at the ceiling, so its memory is about twice a
restart-sized basis; the per-iteration cost only grows after an escalation.

FGMRES retains each preconditioned basis vector and can therefore use a
preconditioner that changes between Krylov applications. Its launch schedule
performs device-side certification at restart boundaries and exports one
terminal diagnostic; by default it also reads one device flag between
restart blocks and stops launching further blocks once that flag clears, so
`krylov_maxiter` is a bound on the work rather than a fixed cost. It does not
automatically make application callbacks free of host transfers, and an
unmasked FFT call after convergence is not skipped — but by default it is
limited to the remainder of the current restart block, not the whole
schedule. See the [library contract](../../tisolvers-documentation/fgmres.md) for
memory costs, callback requirements, and the CPU/GPU qualification boundary.

### Composite-boxel Jacobian policy

A solver-only operator selection for small-strain composite-boxel (ComBo)
decks that use a scalar degradation `g`. It changes the operator the Krylov
solve sees; it never changes `Calc_Stress` or `Apply_C_deps`, so the stress
update is unaffected.

| Field | Type | Default | Notes |
|---|---|---|---|
| `composite_jacobian_policy` | `exact` \| `floor` \| `undamaged` | `exact` | `exact` keeps every existing deck byte-identical. |
| `composite_jacobian_floor` | `float` in `(0, 1]` | `None` | Required when the policy is `floor`; rejected with any other policy. |

`floor` and `undamaged` replace only the damage-induced contrast on composite
boxels inside the Krylov operator, and both force Newton. Because
`formulation: displacement_jfft` is a linear-only path, combining it with
either policy is rejected at validation time — use `exact`, or switch to
`strain_galerkin`.

### Newton-Krylov knobs

These configure the outer Newton-Krylov solve that tifft drives through
`tisolvers.NewtonKrylov` (INV-IMP-4 — tifft owns the assembly, not the solver).

| Field | Type | Default | Notes |
|---|---|---|---|
| `nk_line_search` | `bool` | `True` | Armijo backtracking on the Newton step. |
| `nk_armijo_c1` | `float` in `(0, 1)` | `1e-4` | Sufficient-decrease constant. |
| `nk_armijo_rho` | `float` in `(0, 1)` | `0.5` | Backtracking factor. |
| `nk_armijo_c1_adapt` | `bool` | `False` | May relax `c1` after rapid convergence; never tightens it above the configured value. |
| `nk_eta_choice` | `constant` \| `eisenstat_walker` | `constant` | See the note below. |
| `nk_eta_constant` | `float > 0` | `1e-8` | Krylov relative tolerance when `nk_eta_choice` is `constant`. |
| `nk_krylov_maxiter` | `int > 0` | `None` | Per-Newton-step Krylov cap; unset falls back to `krylov_maxiter`. |

!!! note "`constant` is a deliberate tifft override"
    The `tisolvers` library default for the forcing term is
    `eisenstat_walker`. tifft defaults to `constant` because the plastic
    operator stalls under a loose forcing term. Choosing
    `eisenstat_walker` restores the library behaviour.

### `type` and `nonlinear_mode`

`type: newton_krylov` forces the Newton outer loop: `nonlinear_mode: auto`
resolves to `newton`, and `nonlinear_mode: linear` or
`preconditioner: diagonal` (a linear-CG-only preconditioner) are refused.
`type: implicit_stag` (the default) leaves the choice to `nonlinear_mode`,
where `auto` takes the single linear solve when every domain is stateless
elastic small strain.

### `nonlinear_mode: anderson_fixed_point` and `fixed_point` (**experimental**)

Replaces the Krylov/Newton solve of every mechanical call by safeguarded Anderson
acceleration (tisolvers `SafeguardedAndersonFixedPoint`) on the reference-medium fixed
point `x <- x - omega Gamma0 G:sigma(x)`, where `x` is the strain field and `Gamma0` is the
isotropic reference Green operator, re-derived from the volume-mean tangent at the start of
each solve. A solve converges when `||G:sigma|| <= tolerance * max(||sigma||, scale_floor)`
(lattice L2 norms) and every local constitutive solve succeeded; on failure the pre-step
strain is restored, as for the Krylov route. Mechanical diagnostics report
`mechanical_mode: anderson_reference_fixed_point` and carry the Anderson record under
`fixed_point`; `manifest.json` records the map and its cumulative work under
`mechanical_fixed_point`.

| key | type | default | meaning |
|---|---|---|---|
| `fixed_point.tolerance` | float > 0 | `1e-6` | normalized true-residual gate |
| `fixed_point.scale_floor` | float >= 0 | `0.0` | lower bound on the stress normalization; on composite decks with a cohesive interface, `t0n * sqrt(n_voxels)` (interface normal strength times the root of the voxel count) keeps the gate meaningful while the stress is still near zero |
| `fixed_point.reference_poisson` | float \| `null` | `null` | pin the reference Poisson ratio |
| `fixed_point.anderson.depth` / `omega` / `beta` | int / float / float | `5` / `1.0` / `1.0` | Anderson window, base step, mixing |
| `fixed_point.anderson.max_iterations` / `max_evaluations` / `max_damping_reductions` | int | `200` / `600` / `6` | budgets |
| `fixed_point.anderson.safeguard_ratio` / `safeguard_window` | float / int | `1.0` / `5` | accept a trial only if its residual is at most `ratio` times the largest of the last `window` accepted ones |
| `fixed_point.anderson.rank_tol` / `regularizer` | float \| `null` / float | `null` / `0.0` | least-squares conditioning |

Requires `type: implicit_stag`, `formulation: strain_galerkin`, `preconditioner: none`,
`composite_jacobian_policy: exact` and `physics.mechanics.formulation: small_strain`; bulk
plasticity is refused when the run is built, and `solver.damage.coupled_correction` is
refused (it linearizes the Krylov mechanics). `fixed_point` is refused with any other
`nonlinear_mode`; leaving it out under `anderson_fixed_point` takes the defaults above. The
phase-field solve is unchanged.

Known limitation: the reference-medium iteration slows down as the stiffness contrast grows.
A fully broken voxel (damage 1) makes the contrast unbounded, and the solve then exhausts its
budget where the Krylov route still converges. On an 8³ two-phase cell an AT1 deck that sends
one voxel to damage 1 during a stagger fails this way at tolerance 1e-9. The AT2 deck in the
manager test (peak damage 0.24) matches the Krylov run to about 3e-9 in damage and stress.

## `grid.spacing` and `solver.fft` — voxel spacing and frequency schemes

`grid.spacing` is a scalar (cubic voxels) or a triple `(dx, dy, dz)`, positive and finite.

| key | values | default | meaning |
|---|---|---|---|
| `solver.fft.backend` | `auto` \| `pytorch` \| `taichi_f64` \| `cufft` | `auto` | Qualified FP64 CUDA routes use cuFFT, with PyTorch fallback. |
| `solver.fft.mechanical_scheme` (alias `scheme`) | `standard` \| `rotated` \| `fd` \| `central` | `standard` | derivative symbol of the mechanical Green operator |
| `solver.fft.phase_field_scheme` (alias `laplacian_scheme`) | `standard` | `standard` | derivative symbol of the phase-field Helmholtz operator |
| `solver.fft.nyquist` | `component` \| `plane` \| `native` | `component` | treatment of the Nyquist bins on even grids; `native` needs `rotated` or `fd` |

All four mechanical schemes accept per-axis spacing. `rotated` evaluates the
Willot symbol of a rectangular voxel,
`D_i = (2i/h_i) sin(theta_i/2) prod_{j != i} cos(theta_j/2) exp(i(theta_x + theta_y + theta_z)/2)`
with `theta_i = q_i h_i`, which is finite at the Nyquist modes. The phase-field
operator always differentiates with the standard symbol `D_i = i q_i`, whatever
the mechanical scheme. On a grid with unequal spacing, choose the phase-field
length so that it spans two to three voxels along the coarsest axis, or declare
`ell_axes` (below).

### Layers with an odd number of voxels

With `nyquist: component` or `plane`, a strain that alternates from voxel to voxel along an even
axis is left out. Layers with an odd number of voxels can need it, and the stiffness across the
layers then comes out too high. For a soft layer in a material ten times stiffer in shear, on 8 or
16 voxels, the error is 15 to 39 % when the layer is one voxel thick and 2.2 to 7.1 % for 3 and 5
voxels. It is zero when every layer has an even number of voxels, on an odd grid, and with
`nyquist: native`. Not every stack with odd layers is affected, because the contributions of the
layers can cancel: a 0/45/90/-45 laminate with one voxel per ply has no error, 0/90 has one.

A run estimates this error from the phase map and the elastic constants, and logs one warning when
it is above 1 % on an axis. The number is the error of the elastic stiffness at the start across
the layers, the largest over tension and shear. Damage, plastic flow and large strains are not in
it. For a voxel file of at most 256³ voxels, the case check shows the same warning at
`/solver/fft/nyquist`. Three changes help: an even number of voxels in each layer, an odd number of
voxels along that axis, or `nyquist: native` with `mechanical_scheme: rotated` or `fd`.

The check covers only layers that fill the cell: in every plane normal to the axis, one phase holds
at least 90 % of the voxels. Phases that differ only in their orientation count as different. Other
cells are not checked, for example cells with layers in only a part of them, although their result
can be affected too: for half a soft layer in 8³ voxels, ten times softer than the rest, the
`component` and `native` rules differ by about 9 %. So no warning does not mean that such a cell is resolved; compare with
`nyquist: native`. There is also no warning for composite boxels, for layers of `HyperElasticHGO`,
for `formulation: displacement_jfft` (which keeps this strain) or when override callables are
passed.

## `loading.components[].value` — `TimeVaryingValue`

A component value is a constant or a time-varying value evaluated at the end
time `t_k = (k + 1) dt` of each step; the manager applies the difference
between consecutive steps as the macro increment.

| `type` | keys it reads | value |
|---|---|---|
| `ramp` | `start`, `end`, `t_start`, `t_end` | linear from `start` to `end` over `[t_start, t_end]`, held outside |
| `cosine_ramp` | `start`, `end`, `t_start`, `t_end` | `start + (end − start)(1 − cos πs)/2`, `s` the ramp fraction |
| `cyclic` | `frequency` (`> 0`), `amplitude` (both required) | `amplitude · sin(2π · frequency · t)` |
| `tabular` | `table: [[t0, v0], [t1, v1], …]` (times strictly increasing) | piecewise linear, held at the first/last value outside the table |

A non-default key that the chosen type does not read is refused. Each
component is independent, so tables on several components give a
non-proportional path. The semantics match tifem's loading values.

## Keys refused because nothing reads them

| key | behavior |
|---|---|
| `physics.mechanics.analysis_type: dynamic` | refused (tifft has no inertia) |
| top-level `damage_solver` | refused; use `solver.damage` |
| `physics.damage.enabled: true` with `model: phase_field` and no `solver.damage` | refused (no phase field would be solved), unless `physics.damage.frozen: true` |
| `composite_boxel.cap` with `enabled: true` without `composite_boxel.bulk_pf` | refused: the cap needs bulk damage and the interface CZM in one deck, which only the bulk route provides |
| `grid.dim` | only `3` (or omitted) |
| `solver.fft.rtol`, `solver.fft.maxiter` | only their defaults; use `solver.mechanical.rtol` / `krylov_maxiter` |
| `physics.damage.pf_viscosity` | only `0`; use `solver.damage.viscosity` |
| `optimization.field_allocation`, `optimization.compact_threshold` | removed |

## Values the schema lists but the runtime does not implement

These values are members of the schema's alphabets, but no solver route exists
behind them. Each raises `NotImplementedError`; none is rerouted to an
implemented mode.

| key and value | where it is refused |
|---|---|
| `loading.control: stress`, `mixed`, `displacement` | at `UnifiedSimManager` construction (the config itself validates). The implemented modes are `strain` (six `eps_*` components) and `deformation_gradient` (nine `F_ij` components, finite strain) |
| `physics.damage.model: GTN` | at config validation. Use `phase_field` or `none` |
| `physics.damage.coupling: monolithic` | at config validation. Use `staggered` |

## `physics.damage` — frozen damage and the a1 latch

| key | type | default | meaning |
|---|---|---|---|
| `frozen` (**experimental**) | bool | `false` | install `initial_damage` and never solve the phase field: one mechanical solve per step on the fixed, stiffness-degrading damage. Requires `enabled: true`, `model: phase_field` and `initial_damage`; `solver.damage` is refused. The manifest records `damage_frozen: true` Demo `fft/01` uses it (with `allow_experimental: true`). |
| `a1_latch` (`monotone` **experimental**) | `live` \| `monotone` | `live` | un-initiated branch of the smeared-cohesive Wu coefficient `a1`. `monotone` latches it so it never decreases — a different constitutive response, recorded in the manifest under `a1_latch`. Needs a smeared-cohesive carrier (`composite_boxel.pf.model: smeared_cohesive` or a material `yarn_cohesive` block) |

## `optimization` and `debug`

| key | type | default | meaning |
|---|---|---|---|
| `optimization.stub_dead_staging_fields` | bool | `false` | shrink the staging fields the FFT strategies never read (`Dstrain`, `Ddamage`, `Stag_strain`) to one-element stubs |
| `optimization.cache_cohesive_jump_inverses` (**experimental**) | bool | `false` | store the jump-solve inverses of the smeared-cohesive tangents (composite pair boxels, yarn planes with or without a cohesive fiber plane) and reuse them in every Krylov application instead of inverting a 3 by 3 system per voxel each time. Storage: six values per symmetric inverse, 48 bytes per cohesive voxel in f64 and 96 with a fiber plane, allocated at the first tangent application. The values are rebuilt at the first application after each residual evaluation or cohesive history update, and when the Jacobian policy or floor changes. Same results to rounding. Status: off by default and not qualified as a default. A nine-value layout was measured on a GB10 in f64 at 4,096 and 262,144 points; cached over recomputed time at 1, 10 and 50 applications per build was 1.20 to 1.76, 0.97 to 1.25 and 0.91 to 1.01 on one plane, and 1.22 to 2.20, 1.04 to 1.71 and 1.01 to 1.65 on two planes. The six-value layout has not been timed. It needs a cheaper layout or a case with a costlier inverse, and a measured gain. The penalty-free axial fiber route, the direct-field tangent and finite strain recompute as before |
| `debug.print_solver_diagnostics` | bool | `false` | print one line per mechanical solve (per stagger pass on damage runs) and per step |
| `debug.solver_iteration_csv` | path \| `null` | `null` | one row per mechanical solve: step, stagger pass, Newton and Krylov counts, residuals, phase-field iterations and increments |
| `debug.step_diagnostics_csv` | path \| `null` | `null` | one row per accepted step: time, convergence, iteration counts, stagger outcome |
| `debug.check_nan_inf` | bool | `false` | count non-finite entries of strain, stress and damage on the device at the end of every step (one host read per step) |
| `debug.nan_inf_raise` | bool | `true` | raise `FloatingPointError` on detection; `false` warns (`RuntimeWarning`) |

Relative CSV paths resolve against the working directory, like
`output.directory`.

## `materials[].Elastic` and `materials[].Anisotropic` — anisotropic elasticity

An anisotropic elastic phase has `type: Elastic` and this block:

```yaml
- id: 0
  type: Elastic
  Elastic:
    model: anisotropic
    C_voigt: [[...6 rows of 6...]]
  orientation:          # optional
    palette: [{input_form: axis_angle, axis: [0, 0, 1], angle: 0.5}]
```

| key | meaning |
|---|---|
| `C_voigt` | 6×6 stiffness in the frame of the material, in the order 11 22 33 12 13 23. The shear diagonal holds the shear moduli. Symmetric and positive definite |
| `E`, `nu` | optional; they calibrate the PF-CZM strength (`model: wu_pfczm`) and have no effect on the elastic stress |

The card works with both formulations. With `formulation: small_strain` the stress is `C : eps`. With
`finite_strain` it is the Saint Venant-Kirchhoff law `S = C : E_GL` with the Green-Lagrange strain
`E_GL`. At finite strain there is a second way to write the same law: `type: ElasticAnisotropic` with the
block under `Anisotropic`. Both ways are equal: they give the same stress and tangent, and a
mechanical feature that refuses one refuses the other. `ElasticAnisotropic` does not run at small strain.

Plastic materials take isotropic elasticity only. A card with a `Plastic` block, or of type
`LogStrainHill` or `J2FiniteStrain`, is refused when its `Elastic` block is anisotropic. So are
`HyperElasticHGO`, `HyperElasticNeoHookeanLogJ` and `ElasticAnisotropic` cards, whose constants are in
their own blocks. An x slab
run and finite-strain composite boxels refuse anisotropic elastic phases too.

## `materials[].PF_model` — `PFModelParams`

### Crack drive and mechanical degradation

| Field | Type | Default |
|---|---|---|
| `pf_type` | `asb` \| `spall` \| `spectral` \| `modal_amor` \| `coupled` | `asb` |
| `mechanical_degradation` | `isotropic` \| `spectral` \| `modal_amor` | `isotropic` |
| `allow_split_mismatch` | `bool` | `False` |
| `combo_scalar_fallback` | `bool` | `False` |

`mechanical_degradation: spectral` and `modal_amor` need
`physics.mechanics.formulation: small_strain` (refused at validation otherwise).

`physics.damage.pf_type` is deprecated: it is accepted with a
`DeprecationWarning`, never read, and will be removed in the next minor
release. The model is always this per-material field.

### `modal_amor` is a matched pair

`modal_amor` selects an experimental stiffness-eigenmode split whose isotropic
limit is the Amor split. Unlike `spectral`, it must be selected on **both**
fields:

```yaml
materials:
  - id: 0
    PF_model:
      pf_type: modal_amor
      mechanical_degradation: modal_amor
```

Because `mechanical_degradation` defaults to `isotropic`, setting
`pf_type: modal_amor` on its own **raises**. This is the first thing a user
hits and it is intended, not a surprise: the modal-Amor drive and mechanics
must read one stiffness decomposition, or the identity
`sigma = d psi / d eps` is silently violated.

`allow_split_mismatch: true` waives that rejection on purpose so a researcher
can knowingly break the identity; the run manifest records the flag. It is not
a supported production path, and it does **not** lift two other rules:

- `mechanical_degradation: modal_amor` combined with `pf_type: coupled` is
  always rejected.
- `modal_amor` on an oriented (anisotropic-carrier) material still requires
  the matched pair.

### `combo_scalar_fallback`

A `modal_amor` phase that is also referenced by a composite-boxel pair or
mixture descriptor is **fail-closed** by default: the composite `C_eff` modal
split does not exist yet, so `MaterialFactory` rejects the pairing rather than
silently degrading it.

Setting `combo_scalar_fallback: true` discloses that the composite boxels this
phase feeds fall back to the homogenized scalar `g(phi) * C_eff` path — the
same path the Miehe/spectral split already takes on composite media. The
phase's own pure voxels still take the full modal-Amor split. The flag is
settable only when `mechanical_degradation` is `modal_amor`.

### `params.dev_degradation_beta`

An opt-in second degradation function on the traceless (deviatoric) modes of
the modal-Amor split, driven by the *same* single damage variable:

```
omega_dev(phi) = omega(phi) ** beta
g_dev(phi)     = kappa + (1 - kappa) * omega(phi) ** beta
```

| Field | Type | Default | Constraint |
|---|---|---|---|
| `dev_degradation_beta` | `float` | `1.0` | finite, `> 0`; requires the matched `modal_amor` pair |

`beta > 1` degrades the deviatoric branch faster than the traceful one,
`beta < 1` slower, and `beta = 1.0` switches the second function off entirely —
a bit-identical single-`g` run. Values outside `[0.25, 4.0]` are accepted but
emit a `UserWarning`. `allow_split_mismatch` does **not** lift the matched-pair
requirement for this field.

## `materials[].PF_model.params` — `PFParams`

### `model: canonical` states its coefficients

`canonical` (also the default when `model` is absent) passes the `UniPF_Frac` coefficients
through and selects no law, so a `canonical` card must state `xi`, `a1` and `a2`; `m` defaults
to 2, `a3` to 0 and `c_alpha: 0` is computed from `xi`. A card that leaves one out fails
validation with a message that names the quadratic set and the presets. The rule covers each
driver of a coupled material and `composite_boxel.pf`.

| `model` | law | `xi` | `m`, `a1`, `a2`, `a3` | `c_alpha` |
|---|---|---|---|---|
| `canonical` | none: the stated coefficients | required | `m` (2), `a1` required, `a2` required, `a3` (0) | given, or computed from `xi` |
| `canonical`, AT1 | `alpha = d`, `omega = (1-d)^2` | 1 | 2, 2, -0.5, 0 | 8/3 |
| `at2_miehe` | AT2, `alpha = d^2`, `omega = (1-d)^2` | 0 | 2, 2, -0.5, 0 | 2 |
| `wu_pfczm` | Wu PF-CZM | 2 | `softening`: `linear` 2, `a1`, -0.5, 0; `exponential` 2.5, `a1`, `2^(5/3) - 3`, 0; `cornelissen` 2, `a1`, 1.3868, 0.6567; `a1 = 4 E Gc/(pi ell ft^2)` | `pi` |
| `smeared_cohesive` (experimental) | mixed-mode cohesive interface | 2 | Wu `linear`, `a1` from `sigma_n` | `pi` |

`eta_d` (default `1e-6`) is accepted on every `canonical` card but no tifft solver reads it, so it
has no effect on a run and is not a viscous regularisation. Damage viscosity is
`solver.damage.viscosity`.

There is no AT1 preset: AT1 is the `canonical` row with `xi: 1, m: 2, a1: 2, a2: -0.5, a3: 0`.

### Onset-convexity floor — every model, `canonical` included

Every phase-field block (each driver of a coupled material, and `composite_boxel.pf`) is checked
on its own law. With `c = Gc/(c_α ell)`, damage starts at `H_c = xi c/a1`, and the local energy
`c alpha(d) + H omega(d)` is convex there only for `a1` at or above the floor of the crack
function:

| `xi` | crack function | floor on `a1` | quadratic set `m = 2, a1 = 2, a2 = -0.5, a3 = 0` |
|---|---|---|---|
| 0 | AT2, `alpha = d^2` | none (damage starts at `H = 0+`); a homogeneous path that jumps warns | admissible |
| 1 | AT1, `alpha = d` | `m + a2` | admissible |
| 2 | PF-CZM, `alpha = 2d - d^2` | `m + a2 + 1/2` | admissible (on the floor) |

Below the floor validation fails, naming the material, the driver, the law (`xi`, `m`,
`a1`-`a3`, and which of them are defaults), `H_c` and the floor. A `canonical` card with
`m = 2`, `a1 = 1`, `a2 = 0` is below the AT1 floor 2; the remedy is coefficients that meet the
floor (for example the quadratic set) or the override. The top-level `allow_pfczm_nonconvex_onset` (`bool`, default `false`; not an
experimental-option opt-in) turns the error into a warning for every law, despite the PF-CZM
name, and the run records `"allow_pfczm_nonconvex_onset": true` in `manifest.json`. The
derivation (`f''(0; H_c) = 2c (1 - xi + xi (a1 - m - a2))`) is in tifem's
`workflows/phase-field-families.md`. `smeared_cohesive` is not checked.

What the override costs on the staggered route. Below the floor `omega''(0) < 0` (for
`m = 2, a1 = 1, a2 = 0`, `omega''(0) = -2`), so the phase tangent mass at an undamaged voxel is
negative and is clipped to the positive floor `1e-10`. In the first stagger pass that reaches
`H_c` the bounded phase problem is then almost singular, and FISTA stops at `maxiter` far from
a solution. Under the default `solver.damage.on_stagger_failure: raise` that pass fails the
step and the run stops with "Phase-field solve did not converge at step ..." (see
[a failed stagger pass](#solverdamageon_stagger_failure-a-failed-stagger-pass)).

With `on_stagger_failure: accept_last` the unconverged iterate is kept. It leaves a large patch
at the upper bound `d = 1`, where the degraded stiffness is `kappa` times the intact one. The
next mechanical solve then faces a stiffness contrast of `1/kappa` (`1e8` with the default
`kappa`), and its CG iteration count depends on the shape of that patch rather than on the
load. On an `8^3` two-phase deck (`ell = 2` voxels, `krylov_maxiter: 4000`, `rtol: 1e-11`)
that re-equilibration took 1970 iterations at macro strain `1e-2`, 2777 at `9e-3`, about 16000
at `8.5e-3`, and more than 4000 at `8e-3`. The runs that reach the cap fail with "mechanical
step ... did not converge during stagger 2". When the solve completes, the following passes
shrink the patch again: the accepted step ends with peak damage 0.003 at `8.5e-3`, 0.006 at
`9e-3` and 0.037 at `1e-2`. A larger `kappa` (`1e-4` converged in 1848 iterations on the
same deck) or a larger `krylov_maxiter` gets past that pass; the `diagonal` and
`reference_green` preconditioners, MINRES and `ti_type: f32` did not help there. Prefer
coefficients that meet the floor.

### `model: wu_pfczm` — length-scale rules

`wu_pfczm` calibrates `a1 = 4 l_ch/(pi ell)` with `l_ch = E Gc/ft^2` (`E` from the material's
`Elastic` block, `9KG/(3K+G)` for a `{K, G}` block, the calibration `E` of an anisotropic block;
`composite_boxel.pf.E` for the composite interface). Validation applies three rules:

| rule | limit | outcome |
|---|---|---|
| onset-convexity floor | `a1 >= m + a2 + 1/2`: 2 `linear` (`ell <= 0.637 l_ch`), 3.175 `exponential` (`0.401 l_ch`), 3.887 `cornelissen` (`0.328 l_ch`) | error, unless `allow_pfczm_nonconvex_onset: true` |
| advisory | `ell <= l_ch/4` (`a1 >= 16/pi`) | warning |
| resolution | largest voxel spacing `<= ell/5` | warning |

Below the floor the pointwise energy `Gc/(pi ell) alpha(d) + H omega(d)` is concave at damage
onset, so damage jumps from 0 instead of following the calibrated softening curve; the error
names the material, `a1` with `l_ch` and `ell`, and the largest admissible `ell`, and
`allow_pfczm_nonconvex_onset` applies as above. The advisory says that published PF-CZM results use `ell` between about 0.1
and 0.38 of `l_ch` and that length-scale insensitivity is not established above that; the
PF-CZM papers resolve `ell` with `h` between `ell/5` and `ell/10`. Warnings are
`ticonstit.PFF.normalize_pf_params.PFCZMLengthScaleWarning` (a `UserWarning`, used for every
law despite its name), one per material (and one for `composite_boxel.pf`). Wu and Nguyen (J. Mech. Phys. Solids 119, 2018, eq. 2.39)
give the weaker `a1 >= 3/2` for the linear law; the derivation of the floor is in tifem's
`workflows/phase-field-families.md`. `smeared_cohesive` (pair boxels compute their own `a1`) is
not checked.

### `yarn_cohesive` — a fixed fiber-parallel crack plane inside the material

`model: smeared_cohesive` on a **material** `PF_model` (not on
`composite_boxel.pf`) requires the `yarn_cohesive` block and turns the
material into a yarn that keeps its exact (anisotropic) stiffness and fails
only across one crack plane through the ticonstit mixed-mode cohesive law. `xi` defaults to `2`;
`ft`, `m`, `a1`–`a3`, `c_alpha` and `ell_axes` are rejected.

| Field | Type | Default | Constraint |
|---|---|---|---|
| `normal` | `(float, float, float)` | required | finite, non-zero; lattice frame (WARP fibers along x → `(0, 1, 0)`, WEFT → `(1, 0, 0)`), unitized downstream |
| `crack_density` | `voxel_band` \| `single_surface` | `voxel_band` | how `eta_Gamma` is set when `crack_spacing` is absent: `voxel_band` = one plane per voxel across the voxel extent along the normal (mesh-dependent, the original default); `single_surface` = `1/(c_alpha·ell)`, one macroscopic rupture surface, `Gc_pf = Gc` by construction (mesh-objective) |
| `crack_spacing` | `float` \| `None` | `None` | `> 0`; distributed fragmentation with a physical spacing, `eta_Gamma = 1/crack_spacing`; mutually exclusive with `crack_density: single_surface` |
| `sigma_n` | `float` | required | `> 0`, transverse tensile strength (MPa) |
| `sigma_s` | `float` \| `None` | `sigma_n` | `> 0`, shear strength |
| `G_IIc` | `float` \| `None` | `Gc` | `> 0`, absolute shear toughness (`Gc` is `G_Ic`) |
| `bk_eta` | `float` | `1.0` | `> 0`, Benzeggagh–Kenane exponent |
| `beta` | `float` | `100.0` | `> 0`, dimensionless penalty |

Fences: `pf_type: spall` and `mechanical_degradation: isotropic` on the
`PF_model`; `type: Elastic` with an `Elastic` block (isotropic or
`model: anisotropic`), no `Plastic`, no `orientation` palette (bake the frame
into `C_voigt`); `formulation: green` (rejected by `displacement_jfft`). The
yarns may be the only phase-field materials, in an elastic matrix, and may share
`(Gc, ell)` with each other or with the matrix. The crack normal reaches the kernels
through a per-voxel provider (`YarnCohesiveDomainData.normal_at`), fixed per
material today. Capability catalog: `tifft.pf.material-families`.

### `yarn_cohesive.fiber_rupture` — a second plane with its own damage channel

Optional block on `yarn_cohesive`. It adds the tensile fiber-rupture plane, normal = fiber axis, as an
**independent damage field** `phi_F` that lives only on this yarn's voxels.
The two planes are condensed together (coupled 6×6 system with the cross
acoustic tensor, four-state contact enumeration); `phi_F` is solved by the
same bounded solver as the primary field after it, each stagger, on a compact
layout with the restricted compact finite-difference gradient (natural
no-flux walls on the yarn boundary, `tifft.Operators.compact_fd_neumann`).

| Field | Type | Default | Constraint |
|---|---|---|---|
| `formulation` | `cohesive_plane` \| `wu_nguyen_axial` | `cohesive_plane` | `cohesive_plane`: the penalty/opening plane described here. `wu_nguyen_axial`: opt-in penalty-free Wu–Nguyen PF-CZM on the tensile axial energy only; needs `crack_density: single_surface`, no `crack_spacing`, and refuses an explicit `beta` |
| `softening` | `linear` | `linear` | traction–separation shape of `wu_nguyen_axial`; only the linear law is implemented |
| `fiber_axis` | `(float, float, float)` | required | finite, non-zero, orthogonal to `normal`; unitized |
| `X_t` | `float` | required | `> 0`, fiber-direction tensile strength (MPa); initiation by the normal traction only, `f_t(B) = X_t/sqrt(1−B)` |
| `G_Ic` | `float` | required | `> 0`, rupture toughness per unit surface (N/mm); `G_c(B) = G_Ic` (BK inert) |
| `ell` | `float` \| `None` | yarn `ell` | `> 0` |
| `kappa` | `float` \| `None` | yarn `kappa` | `> 0`; `kappa_Gamma,F = kappa/beta` |
| `beta` | `float` | `100.0` | `> 0` |
| `crack_density` | `voxel_band` \| `single_surface` | `single_surface` | mutually exclusive with `crack_spacing` |
| `crack_spacing` | `float` \| `None` | `None` | `> 0` |
| `isolated_voxels` | `reject` \| `local_only` | `reject` | an active voxel with no active compact stencil rejects the deck unless `local_only` |
| `drive_envelope` | `live` \| `step` | `live` | drive seen by the `phi_F` solve: the current `eta_F psi_F^0` of every stagger, or its running maximum over the current load step's staggers (reset at step start; diagnostic for the rupture/heal stagger cycle) |

Output: one carrier per channel, `damage_fiber_m<id>_full` (full lattice,
inactive voxels pinned to 0), requested by name in `output.fields`. The
transaction, rollback and commit cover the fiber fields together with the
transverse plane's. Pure longitudinal shear never initiates the fiber
plane; after initiation it degrades under the full drive, shear included.

**Composite pair boxels (E4).** The channel of a fiber family is defined on
the union of the pure yarn voxels and every linear composite pair boxel whose
`+` or `-` constituent is that yarn; no extra configuration. Inside such a
boxel the constituent stiffness is condensed with its fiber plane before the
laminate condensation, so the boxel's stored effective stiffness, its
homogenized bulk modulus and (for `smeared_cohesive` composite decks) the
interface plane's acoustic tensor are rebuilt after every fiber-channel solve;
the interface plane's penalties stay at their attach values. A WARP–WEFT pair
boxel carries two fiber slices. Rollback restores the rebuilt operators with
the fiber damage. The one visible change for an intact deck is the fiber
plane's penalty compliance on the yarn constituents (`~1/beta` of the
constituent's axial stiffness), the same as on pure yarn voxels.

### `ell_axes` — per-axis regularization length

`ell_axes` declares per-axis regularization lengths `(ell_x, ell_y, ell_z)` for
grids whose voxel spacing is anisotropic enough that the scalar `ell` spans
fewer than roughly two cells on the coarse axis. The effective `Gc` stays
orientation-independent by construction.

| Field | Type | Default | Constraint |
|---|---|---|---|
| `ell_axes` (**experimental**) | `(float, float, float)` \| `None` | `None` | each entry finite and `> 0`; requires `model: canonical` and `xi: 1.0` (AT1) |

`UnifiedSimManager` calls `SimData.enable_anisotropic_pf_ell` once after the
bridge is built. The per-axis ratio `ell_axes / ell` is one grid-wide setting,
so:

- every phase-field material must set `ell_axes`, all with the same ratio
  (refused at validation otherwise);
- the phase-field materials need distinct `(Gc, ell)` so they use the
  heterogeneous assembly (`SimData` raises at construction otherwise);
- `composite_boxel.pf.ell_axes` is refused.

An all-equal triplet is the scalar `ell` path. The capability manifest
declares `phase_field.anisotropic_ell` available, maturity experimental.

## `solver.damage.phi_solver` — `PhiSolverConfig`

The inner phase-field solve of every stagger. `fista`, `pdas_cg`, `pdas_vi`,
`hybrid` and `lbfgs_b` are the box-constrained routes (`phi in [phi_prev, 1]`,
irreversibility carried by the bounds) and accept every phase-field family;
`pdas_cg` is the default. `type: cg` is the unconstrained linear route: one solve
of the linearised phase equation per stagger, with irreversibility from the
retained history. YAML path: `solver.damage.phi_solver.<key>`; the same block
drives channel 0 and every fiber-rupture channel.

`cg` is valid only when the local energy `Gc/(c_α ell)·alpha(d) + H·omega(d)` is
quadratic and convex in `d`, i.e. AT2 with `omega = (1-d)^2`: `model: at2_miehe`,
or canonical coefficients `xi: 0, m: 2, a1: 2, a2: -0.5, a3: 0`. `SimConfig`
refuses `cg` when any phase-field family of the deck (every material, both
branches of a coupled material, `composite_boxel.pf`) is anything else. For AT1
and Wu (`alpha'(0) > 0`) the elastic stage needs the lower bound: the unbounded
minimiser is negative wherever `2H < Gc/(c_α ell)` and grows like `1/H` as the
tangent mass reaches its floor (demo 01's former evolving AT1 deck reached `d ≈ -87` in the first
step). A canonical `xi: 0` card with `a1: 1`, `a2: 0` (rational `omega`) has negative
curvature, so the floored tangent is not the Hessian and one unbounded step
overshoots past 1. On AT2 the history operator is symmetric positive definite and
the `cg` result matches `pdas_cg` while the box is inactive
(`apps/tifft/tests/integration/pff/test_cg_phase_solver_reference.py`).

| key | type | default | meaning |
|---|---|---|---|
| `type` | `cg` \| `fista` \| `pdas_cg` \| `pdas_vi` \| `hybrid` \| `lbfgs_b` | `pdas_cg` | inner solver; `cg` only for AT2 (`model: at2_miehe`), see above |
| `rtol` | `float > 0` | `1e-8` | relative stop of the first-order method (`fista`) / the outer active-set test (`pdas_*`, `hybrid`) / `cg` |
| `maxiter` | `int > 0` | `500` | FISTA iterations; outer active-set iterations for `pdas_cg` / `pdas_vi` / `hybrid` |
| `atol_state` | `float > 0` \| `None` | `None` | state-aware threshold `min(‖r‖_inf, ‖r‖_2/√N_active) < atol_state`; with a FISTA natural-map certificate it is an early **uncertified** work-limit exit, otherwise a legacy convergence stop; also used by `pdas_vi` and (gradient units) `pdas_cg`, `hybrid` |
| `dtol` | `float > 0` \| `None` | `None` | stopped-moving threshold `max|Δphi| < dtol` (`fista` only, phi units); with a natural-map certificate it exits explicitly unconverged |
| `active_frac_cap` | `0 < x ≤ 1` \| `None` | `None` | FISTA relief valve: exit unconverged once the moving set exceeds this fraction |
| `stop_units` | `step` \| `gradient` | `step` | units of the residual the stopping tests see — see below |
| `atol_state_units` | `absolute` \| `a0` | `absolute` | `a0`: `atol_state` and `inner_atol` are fractions of the PF residual scale `a0 = max gc_scale·Gc/(c_α·ell)` (dimensionless) — see below |
| `inner_maxiter` | `int > 0` \| `None` | `None` (= `maxiter`) | Krylov iterations per active-set step (`pdas_cg`, `pdas_vi`, `hybrid`) |
| `inner_rtol` | `float > 0` \| `None` | `None` (= `rtol`) | relative tolerance of that Krylov solve |
| `inner_atol` | `float > 0` \| `None` | `None` | absolute floor of that Krylov solve: stop at `max(inner_atol, inner_rtol·r0)` instead of relative to `‖b‖` |
| `warmup_iters` | `int > 0` \| `None` | `None` (= `maxiter`) | `hybrid` only: FISTA warm-up iterations before the PDAS stage |
| `lipschitz_mode` / `lipschitz_value` / `lipschitz_safety` | see schema | `power` / `None` / `1.05` | FISTA step-size policy (`fista` only; `analytic` needs the `pff_lipschitz_provider` override, [providers.md](../workflows/providers.md)) |
| `preconditioner` | `none` \| `diagonal` \| `history_spectral` | `diagonal` | `cg` route only (the bounded solvers ignore it). `none` runs plain CG. `diagonal` (default) is Jacobi PCG with the exact diagonal of the phase operator (the unbounded `cg` route is exact only for quadratic AT2, so in practice this runs on AT2 decks), re-assembled at every operator build: `A·1` for the local mass (history, degradation, viscosity, cohesive terms) plus the gradient part's diagonal from the same `Mult_Q`/spectral-derivative kernels the operator uses. `history_spectral` (**experimental**) installs the frozen homogeneous spectral inverse `1/(mean(A·1) + G_L |q|²)` of the AT2 history operator (refrozen on every operator build); needs `type: cg`, history irreversibility and `reduction_mode: kahan` |
| `diagonal_preconditioner` | `bool` | `false` | opt-in FISTA mass-plus-gradient majorizer for constant-null gradient operators; requires `type: fista`, `lipschitz_mode: analytic` and `stop_units: gradient` |
| `inner_method` | `cg` \| `minres` \| `gmres` | `cg` | `pdas_vi` inner Krylov method |
| `reduction_mode` | `kahan` \| `pairwise` | `kahan` | dot-product reduction forwarded to the bounded solvers |

### `stop_units` — the same tolerance for every bounded solver

With the default `step` the bounded solvers do not measure convergence in the same
units. FISTA tests the residual of ONE step, `d − P(d − grad/L)`: the gradient
divided by the Lipschitz constant wherever the box is not clipping, so a tolerance
of `1e-6` is a gradient tolerance of `L·1e-6` — on a stiff channel (`L ≈ 3e4` on a
fiber-rupture plane with the `1e-10` curvature floor) it fires at a gradient of
`0.03` and returns iterates `5e-2` away in `phi` as converged. PDAS-CG compares the
absolute free-set CG residual with `rtol` while its CG stops relative to `‖b‖`, so
on a large right-hand side the outer test is unreachable and a stable active set is
re-solved for the whole `maxiter`. Hybrid takes its "skip PDAS" decision on FISTA's
step-scaled residual.

`stop_units: gradient` makes all four routes certify the KKT residual `d − P(d − grad)`
in the operator's own units with the state-aware rule, so ONE `atol_state` means the
same thing for `fista`, `hybrid`, `pdas_cg` and `pdas_vi`. What each solver then
receives:

| solver | outer stop | inner Krylov |
|---|---|---|
| `fista` | natural-map `L_inf` certificate when `kkt_tol` is configured; `atol_state` / `dtol` can end work early but remain uncertified | — |
| `pdas_cg` | `atol_state` (required with `gradient`), `maxiter` outer iterations | `inner_maxiter`, `inner_rtol`, `inner_atol` |
| `hybrid` | `atol_state` for both stages, `warmup_iters` FISTA warm-up, `maxiter` PDAS iterations | `inner_maxiter`, `inner_rtol`, `inner_atol` |
| `pdas_vi` | `atol_state` (already gradient units), `maxiter` outer iterations | `inner_maxiter`, `inner_rtol`, `inner_atol` |

`atol_state_units: a0` makes the knob dimensionless. For active-set solvers,
`atol_state` (and `inner_atol`) are multiplied, before every solve, by the operator owner's PF
residual scale `a0 = max over PFF domains of gc_scale·Gc/(c_α·ell)` — the
coefficient of the crack-surface residual, energy/volume like `K_mass`. Channel 0
takes it from `SimDataBridge.pff_residual_scale_provider`
(`SimData.compute_pf_residual_scale`, the same per-material `Params` the tangent
uses plus the per-voxel `gc_scale` maximum of the cohesive families); every
fiber-rupture channel takes its own family's `G_Ic/(c_α·ell_F)·max gc_scale`. A
mode-mixed cohesive family's `gc_scale` changes when `G_IIc != G_Ic`. The bridge
therefore caches `a0` only within one history state and invalidates it after a
mode-mix refresh or transaction restore; repeated certificate reads between
refreshes reuse the same reduction. Composite and yarn `gc_scale` contributions
are reduced on the device into one common maximum; a refresh transfers only the
resulting scalar maximum and a scalar invalid-value flag to the host. A
certificate-enabled FISTA natural map already uses the step `1/a0`; its
`atol_state` therefore stays dimensionless and is not multiplied by `a0` again. The
sub-solver fails closed without a provider, so override mode (no bridge) must use
`absolute`. `atol_state: 1e-5` in `a0` units gives a `phi` error of ~`1e-5`, inside
the `1e-4` stagger tolerance; pair `inner_atol` with about `0.1·atol_state`. The
run manifest records `phi_atol_state_units` and the resolved `phi_residual_scale`. Measured on the fiber channel's real operator
with a fixed mapping: FISTA converges in ~600
iterations, PDAS-CG / hybrid in 4–5 outer iterations, and every solver's own
verdict agrees with an independent `phi` error. The defaults (`step`, `absolute`, no inner
knobs) reproduce the previous behaviour bit for bit. A bounded-damage setting that
has worked well on the fiber channel is `stop_units: gradient`, `atol_state_units: a0`,
`atol_state: 1e-5`, `maxiter: 1500`; the defaults stay `step` / `absolute` / `None` /
`500`.

Round-trip note: a canonically rendered document carries every key with its
default. The `stop_units` / `inner_*` / `warmup_iters` validators are value-based
and round-trip for every `type`. The Lipschitz validator is presence-based
(explicit `lipschitz_mode` on a non-`fista` solver is refused even at its default),
so a rendered non-`fista` block leaves out the `lipschitz_*` keys; a rendered
`pdas_cg` document therefore re-validates.

## `solver.damage.on_stagger_failure` — a failed stagger pass

A stagger pass fails when a phase-field solve of the primary field or of a fiber channel
stops without meeting its own tolerance. That covers stopping at its iteration cap, a
breakdown, an infeasible or non-finite state, and (with `pff_lhs_mode: newton` and
`newton_inner_maxiter > 1`) using every re-linearisation build without the iterate settling
below `newton_inner_tol`. Each solver is judged by its own measure:

| `phi_solver.type` | converged when | failed (reported `stop_reason`) |
|---|---|---|
| `fista` | the projected-gradient residual meets `max(atol, rtol r0, tol)`, or `atol_state`, or the natural-map certificate under `kkt_tol`; tested at the last iteration too | `maxiter` |
| `pdas_cg` | stable active set, no box violation and the outer residual below `rtol` (`atol_state` when set); tested after every iteration | `maxiter` |
| `pdas_vi` | stable active set, no KKT violation and the projected-gradient metric below its threshold; the iterate left by the last solve is tested as well | `max_iters`, `inner_failed`, `infeasible` |
| `hybrid` | the FISTA warm-up's own stop or the PDAS stage converged | `maxiter` |
| `cg` | the linear CG converged (`info = 0`) | `maxiter`, `breakdown` |
| `lbfgs_b` | the KKT residual is below `kkt_tol`, and its RMS below `kkt_rms_tol` where set | `budget`, `nonfinite`, `line_search_failed`, `stalled` without `dtol` |

A solver that meets its tolerance on its last allowed iteration has converged. The relief
exits a deck opts into do not fail a pass: FISTA's `active_frac_cap`, and the `dtol` /
`atol_state` exits that stay uncertified under `kkt_tol` (`dtol_uncertified`,
`atol_state_uncertified`).

| key | type | default | meaning |
|---|---|---|---|
| `on_stagger_failure` | `raise` \| `accept_last` | `raise` | `raise`: stop the run at the failed pass. The load step is rolled back inside its transaction, so nothing of it is committed or written; earlier steps stay written. The error names the step, the macro strain the step reaches, the pass, the field (phase field or fiber channel), the solver, its iterations against `maxiter`, its tested residual against its tolerance, and the remedies: a smaller load step (more `solver.time.n_steps`), a larger `phi_solver.maxiter`, coefficients that meet the onset-convexity floor for a law below it, or `accept_last`. `accept_last`: keep the unconverged iterate and continue the stagger as before; each failed pass warns (`RuntimeWarning`) and is listed in the step's `pff` diagnostics as `phase_solve_failures` (stagger pass, field, solver, stop reason, iterations, `maxiter`, residual, tolerance; the key is present only when a pass failed). |

Reaching `max_stagger` without meeting the stagger tolerances is not a failed pass: that step
is kept and reported with `max_stagger_exhausted`, as before. The sub-solver payload of every
pass carries `phase_solve_converged` and `phase_solve_failure` (`null` when it converged).

The composite-boxel bulk route (`composite_boxel.bulk_pf`) does not read this key: it accepts
a pass only on its own natural-map certificate and raises when `max_outer` runs out, so an
inner FISTA solve that stops at its cap is never committed there.

## `solver.damage` — KKT certificate, inner nonlinear loop, line search

The stagger used to decide
convergence on increments between iterates and on the inner solver's flags
for the linearised QP; these knobs add an independently evaluated residual of
the problem actually being solved. All default to off (payload, CSV and
goldens byte-identical).

| key | type | default | meaning |
|---|---|---|---|
| `snapback_fence` | `reject` \| `warn` \| `off` | `reject` | attach-time admissibility policy for composite-pair, yarn-transverse, and cohesive fiber-rupture planes. The check uses each boxel's condensed laminate series acoustic tensor `A_L`, in both mode I and mode II where applicable. Rejection reports the violating boxel count plus the maximum admissible strength and minimum required toughness; `beta` cannot repair a violation because it cancels from the fence. `warn` is the explicit override for a known-nonadmissible card; `off` suppresses the check. |
| `cohesive_phase_mass` | `reduced` \| `frozen` | `reduced` | local phase curvature for smeared-cohesive pair, yarn-transverse, and cohesive fiber-rupture channels. `reduced` adds the condensed-opening feedback `omega'(phi) dH/dphi` to the existing `alpha'' + omega'' H` mass in FISTA/PDAS and to L-BFGS-B's local quadratic model; `frozen` restores the lagged Picard mass. Both use the configured positive tangent floor and the same analytic Lipschitz bound. `ReducedCohesiveCorrection` is refused with `reduced` to prevent double counting. |
| `kkt_tol` | float `> 0` \| `null` | `null` | tolerance, in `a0` units, on the fresh natural-map residual `N(d) = d − proj_[d_n,1](d − R(d)/a0)` of every channel's freshly built operator/RHS at the current iterate (`R = A d − b`: the rate-independent residual without viscosity or under `viscosity.anchor = previous_iterate`; the viscous one under `step_start`, with the unregularised value reported as `kkt_unreg_*`). Evaluated before every bounded solve: an iterate below it is not solved (`stop_reason = kkt_converged`, 0 iterations), the `pff_lhs_mode = newton` inner loop stops on it, and the outer stagger converges only when every channel certifies the state reached after the pass's mechanics AND the pass's History update changed no contact switch and no mechanics-facing cohesive coefficient (`a1`, `gc_scale`) — the coupled-state consistency clause, so the converged mechanics equilibrated under the inputs about to be committed (`stagger_criterion = kkt`, `damage_kkt_over_a0`, `damage_kkt_converged`, `coupled_state_consistent`, `coupled_state_changes`; the increment tests are reported, not decisive). With the knob the sub-solver's small-increment exits never imply success: `stop_reason` is `kkt_stalled` (stopped moving without certifying), `kkt_budget` (build budget out) or `kkt_unverified` (Picard: one QP, nothing re-certified). Must not be tighter than `phi_solver.atol_state` in `a0` units (the certificate is bounded below by the QP inexactness). Not with `phi_solver.type = cg` |
| `kkt_rms_tol` (**experimental**) | float `> 0` \| `null` | `null` | second KKT gate on the RMS of the natural map, `‖N‖₂ / √n_dof` in `a0` units: a channel certifies only when the max is below `kkt_tol` **and** the RMS is below `kkt_rms_tol`. Requires `kkt_tol` |
| `phi_inner_gate_ratio` | float in `(0, 1)` | `0.025` | FISTA's natural-map stopping tolerance divided by `kkt_tol`. Thus the bounded subproblem stops at `0.025 * kkt_tol`, while the fresh channel and coupled entry certificates retain the outer `kkt_tol` gate. The strict margin prevents an inner error floor `epsilon/(1-rho)` from making the outer gate unreachable; `0.025` corresponds to `1-rho` for `rho = 0.975`. A driver that needs an explicit inner tolerance `x` sets this ratio to `x / maximum`. |
| `pff_lhs_mode` | `picard` \| `newton` | `picard` | `newton`: ONE bounded loop of at most `newton_inner_maxiter` re-linearisations per channel call at frozen mechanics/history — the nonlinear channel subproblem instead of one Picard step of it (`max_stagger` caps the mechanical passes only and does not multiply this budget); stops on `kkt_tol` when set, else on `newton_inner_tol` (max\|Δφ\|) |
| `line_search` | `none` \| `armijo` | `none` | `armijo`: the solved QP iterate is a trial direction `s`; `θ s` (θ = 1, ½, …) is accepted on the channel energy `Σ[gc Gc/(c_α ℓ) α(d) + H ω(d; a1)] + ½⟨d, K_grad d⟩` (+ `½ μ‖d − d_n‖²` under the `step_start` anchor) once `E(d + θ s) ≤ E(d) + c1 θ ⟨R, s⟩`; a trial whose directional derivative `⟨R, s⟩` is not negative (or not finite) is reverted outright — Armijo's threshold would admit an increase there — and a descent direction with no accepted θ is reverted too; both count in `line_search_failures` with `reason` (`not_descent`, `nonfinite`, `budget`) in `line_search_history` |
| `line_search_c1` | float in `(0, 1)` | `1e-4` | Armijo sufficient-decrease constant |
| `line_search_max_halvings` | int `≥ 0` | `8` | backtracking budget (`θ` down to `2^-n`) |
| `phi_solver.type = lbfgs_b` | — | — | the true-energy bounded minimiser: every channel minimises its physical energy on `[d_n, 1]` at frozen mechanics/History with box-constrained L-BFGS — no linearised QP, no curvature floor; ONE bounded minimisation per channel per stagger. `phi_solver.maxiter` is its iteration budget, `phi_solver.dtol` its stall detector; requires `kkt_tol`, its success test, together with `kkt_rms_tol` where that is set; `line_search`, `pff_lhs_mode = newton`, `tangent_floor_over_a0` and `viscosity` are refused on this path. Stop reasons `converged` / `kkt_converged` (certified at entry, zero iterations) / `stalled` / `budget` / `line_search_failed` |
| `tangent_floor_over_a0` | float `> 0` \| `null` | `null` | positive floor of every channel's Picard/Newton tangent mass, `K_mass = max(K_raw [+ mu], f · a0_c)` with each channel's own residual scale (`null` = the legacy `1e-10`, byte-identical). On the softening range the raw tangent is negative (down to `−3600 a0` on the campaign deck's fiber channel) and the `1e-10`-floored dofs make a QP no first-order solver resolves within budget (k1: fiber m2 stopping on `dtol` / `maxiter` at a residual of ~0.9 a0). `O(1)` is the modified-Newton remedy: same fixed points, a well-conditioned model, damping only the negative-curvature dofs (unlike viscosity). Set before any tangent kernel is compiled (the manager does). |

Diagnostics (payload keys only when the knobs are set): `kkt_start_over_a0`,
`kkt_end_over_a0`, `kkt_unreg_start_over_a0`, `kkt_converged_at_start`,
`kkt_converged`, `kkt_history`, `relinearisations`, `bounded_solves`,
`line_search_history`, `line_search_failures`, `line_search_theta_min` on the
sub-solver payload of every channel; `stagger_criterion`, `damage_kkt_over_a0`,
`damage_kkt_converged` on the strategy payload / acceptance diagnostics; CSV `damage_kkt_*`, `phase_<key>`,
`secondary_<key>_<channel>`.

## `composite_boxel.interface` — one Chen card per phase pair (**experimental** list form)

`composite_boxel.interface` is one Chen (2021) card for every pair boxel, or a list of cards that
each add `pair`: an unordered pair of phase ids (`[0, 2]` and `[2, 0]` are the same pair) or
`default` for the pairs the list does not name. Each pair record solves with its pair's card. The
list form needs `allow_experimental: true`; the
cards are tifem's, key for key, but tifft refuses a card keyed by `bodies` (a pair of body ids) at
validation: its pairwise bundle holds phase labels 0-3 and no body labels. A same-phase `[p, p]` card and a pair with a
phase id above 3 can validate but are refused when the pair records are built (see below).

```yaml
composite_boxel:
  interface:
    - {pair: [0, 1], t0n: 53.0, t0t: 105.0, GIc: 0.5, GIIc: 0.9}
    - {pair: default, t0n: 80.0, t0t: 120.0, GIc: 0.8, GIIc: 1.2}
```

Refused at validation: a pair or `default` listed twice, a card with both or neither of `pair` and
`bodies`, any `bodies` card, a phase id outside `0..32766` (tiprpo's `MAX_PHASES`), an empty list,
and cards that disagree on `residual` or `bulk_coupling` (the run couples bulk damage and the
pairs one way). Refused when the pair records are built, with the pair named: a pair boxel whose
pair has no card and no `default`, and a listed pair that no pair boxel joins (same-phase pairs
and phase ids above 3 are named as not possible in tifft yet).

## `composite_boxel.bulk_pf` — bulk phase field beside the interface CZM (**experimental**)

One damage `d` per voxel on pure and pair boxels, governed by the constituent-mixture
closure: each voxel's fracture density is the fraction-weighted sum of its constituents' AT1
densities (from each physical material's `PF_model.params`), and each constituent's drive is
its `psi^+` at its recovered strain (pair boxels read the strains the local CZM solve
exported). Pure voxels feel the damage through the `SimData` damage field; pair boxels feel
it as `g_a(d)` on each constituent inside the local surface-jump solve.

Each load step: mechanics at the increment, then passes of (recover the drive, solve the
bounded bulk problem at that frozen drive with FISTA, install the damage, re-equilibrate)
until the bulk natural map, the fresh mechanical certificate and every local interface
solve pass. Irreversibility is `d >= d_n`; the upper bound is 1. A failed step rolls back
and stops the schedule. Step diagnostics carry the passes under `pff`; `manifest.json`
records the closure, the drive per phase and the work under `composite_bulk_pf`.

| key | type | default | meaning |
|---|---|---|---|
| `drive` | `amor` | `amor` | classical Amor on isotropic constituents, modal-Amor split on anisotropic ones; `vol_plus` is refused (below) |
| `natural_map_max` / `natural_map_rms` | float | `1e-5` / `1e-6` | bulk natural-map gates (residual scaled by `max_a Gc_a / (c_alpha_a ell_a)`) |
| `max_outer` | int | `40` | coupled passes per load step |
| `max_relinearizations` / `fista_maxiter` | int | `40` / `4000` | frozen-drive relinearizations per phase solve, FISTA iterations per relinearization |
| `anderson` | block \| `null` | `null` | safeguarded Anderson trials on the outer passes (below) |
| `coupling` | `picard` \| `schur` \| `monolithic` | `picard` | how a pass updates `d` (below) |
| `newton` | block | defaults | Newton knobs of `schur` / `monolithic` (below); with `picard` only the defaults are accepted |
| `fiber_modal` | block \| `null` | `null` | fiber-modal rupture fields on pure tow voxels (below) |

Requires `composite_boxel.interface` with `bulk_coupling: constituent_degradation` (hence
`residual: nonlinear`), enabled staggered phase-field damage, f64, `Elastic` materials that
are canonical AT1 (`model: canonical`, `xi: 1`, `a1: 2`, `a2: -0.5`, no `ell_axes` / `yarn_cohesive`) with
`mechanical_degradation: modal_amor` (the mechanics matched with the `amor` drive), and
`phi_solver.type: fista` (its other settings are not read; the route runs its own FISTA).
Refused: `composite_boxel.pf`, multiphase boxels in the lattice (at build), `kkt_tol`,
`line_search`, `viscosity`, `coupled_correction`, enabled `anderson`, frozen damage and
`nonlinear_mode: anderson_fixed_point`. `solver.damage` stagger settings (`max_stagger`,
`stagger_tol`, ...) do not apply; the pass budget is `max_outer`.

`drive: vol_plus` is refused at validation: its drive `1/2 K <tr eps>_+^2` is not the energy
the mechanics degrades. Pure voxels with scalar degradation compute `sigma = g(d) C : eps`
(any `pf_type`, `spall` included), so compressive volumetric and deviatoric energy would be
degraded with no drive behind it (uniaxial tension: drive 3.3e-3 against 6.0e-3 degraded;
hydrostatic compression and pure shear: drive 0 against degraded energy > 0), and no tifft
mechanics option degrades only the tensile volumetric part.

**`composite_boxel.bulk_pf.anderson`** (`enabled` true, `depth` 3, `beta` 1.0, `warmup` 1,
`regularizer` 0.0, `reduce_rank_window` true). After a pass that does not certify, tisolvers
`AndersonMixer` proposes `d_AA` from the window of `(d_k, d_P)` pairs, boxed by the pass's
bounds. The trial is installed and re-equilibrated from the state before the pass (a device
checkpoint) and kept only if it passes the step's gate or improves both merits strictly:
`E_b = max(N_max / natural_map_max, N_rms / natural_map_rms)` and
`Psi = sqrt((N_rms / natural_map_rms)^2 + (r_mech / solver.mechanical.rtol)^2)`. Otherwise the
ordinary candidate is restored exactly and only the newest observation is dropped. A change of
contact / loading / closed-mode branch on any pair voxel, or of the cap active set, resets the
window; each load step starts with an empty window. Each pass records the decision under
`anderson`, and the manifest counts trials, retained and committed trials.
`solver.damage.anderson` (the standard stagger's mixer) stays refused with `bulk_pf`.
No trust-region projection is applied to the proposal: the route has no damage step cap, so the
trial is limited only by the pass's bounds.

**`composite_boxel.bulk_pf.coupling: schur | monolithic`** replaces the frozen-drive phase
solve by one globalized Newton step on the coupled pair per pass. `A` is the mechanical tangent
at the base, `B` / `C` the damage-stress and strain-drive couplings (`BulkSchurCoupling`), `D`
the unfloored fixed-mechanics damage Jacobian; rows of voxels held at an active bound are
masked. `schur` solves `S dd = -R_d + C A^-1 R_m`, `S = D - C A^-1 B`, by GMRES (or FGMRES)
with an inner mechanical solve; `monolithic` runs GMRES on the packed pair. The step is capped
at `|dd|_inf <= newton.trust_radius` and halved down to `newton.alpha_min`; each trial
(`d + alpha dd` clipped to the bounds, `x + alpha dx` only as the mechanical predictor) is
evaluated from one base checkpoint and accepted when its gate measure (worst of natural-map
max / RMS and mechanical residual over their tolerances) drops below the base's. A pass whose
every trial is refused fails the step. These routes install `dg_a/dd` on the pair records, so
the pair solves export the drive derivative that `B` and `D` read; the Picard coupling does not
(its phase mass stays the frozen-drive one).
`newton`: `linear_solver` (`gmres`, `fgmres` for `schur` only), `krylov_rtol` 1e-6,
`krylov_maxiter` 240, `krylov_restart` 30, `inner_atol` 1e-10, `trust_radius` 0.05,
`alpha_min` 1/64, `alpha_min_unconverged` 0.25, `fallback`. No preconditioner is wired, and
`anderson` is refused with these couplings.

`newton.fallback` (`kind`, `max_passes`, `tol`, `order`, `resume`) is the block of the staggered
fallback of tisolvers (`docs/libs/tisolvers/block_newton.md`), with the same keys and defaults as
in tifem. Only `kind: none` runs here; `staggered` is refused at validation. A trial of these
routes restores a checkpoint, sets the damage and equilibrates the mechanics again with the
history of the interface, so there is no residual of both fields that could be solved for one with
the other held. `coupling: picard` is the staggered solve of the same pair. The other coupled
solves of tifft do not have the key: `solver.damage.coupled_correction` corrects the damage at
fixed strain inside a stagger, `solver.route: variational_energy` minimises an energy, and
`composite_boxel.local_solver` solves for the unknowns of one boxel.

Known limitation: both routes converge in a few passes before the peak (on the `planar_x` test
deck, a step from gate 1.9e5 certifies in three Newton steps) but not past it. Once the cell
softens, the Newton step grows (`|dd|_inf` 3 to 49), the trust region shrinks it to
`alpha ~ 1e-3`, the gate drops by about 1 % per pass, and the line search finally refuses
every trial (`schur_globalization_failure` / `block_globalization_failure`); the same deck
certifies there with `coupling: picard`.

**`composite_boxel.bulk_pf.fiber_modal`** (`families`: list of `{material_id, axis: x|y|z,
X_t, G_F, isolated_voxels: reject|local_only}`, `kappa` 1e-4, `k_cap` 0.999; needs
`coupling: monolithic` and `drive: amor`). Each family attaches the fiber-modal tow law to the
pure voxels of one physical material with `mechanical_degradation: modal_amor`: the fiber
mode of the C-orthogonal axial split (fiber along the lattice `axis`) is degraded by a
quadratic-AT1 field `phi_F` on those voxels, length `ell_F = 3 G_F E_axial / (8 (1 - kappa)
X_t^2)` (refused below two voxels), bounds `[min(phi_n, k_cap), k_cap]`; the rest of the
split is degraded by the bulk `d`, whose drive there becomes the open complement energy. The
`phi_F` fields enter the monolithic Newton as extra damage blocks (B, C, D from
`FiberModalSchurBlocks`, unpreconditioned) and their natural maps are held to the bulk gates.
Step diagnostics carry `fiber` (`phi_max`, `max_s_over_X_t` per family). Refused with an
orientation palette and with `yarn_cohesive` planes.
Known limitation: like the bulk Newton couplings it is pre-peak only. On the `planar_x` test
deck a family below its strength (max `s / X_t` 0.83) certifies every step with `phi_F = 0`;
with `X_t = 0.6`, `G_F = 0.04` the step where the fiber initiates is refused
(`block_globalization_failure`), so no fiber rupture has been certified through this route.

**`composite_boxel.cap`** (`enabled`, `k_cap` in (0, 1), default 0.999; only with `bulk_pf`).
Chen et al. (2021) simultaneous-failure cap: on pair boxels whose interface damage `z`
exceeds `k_cap`, the bulk upper bound is `k_cap` and the lower bound `min(d_n, k_cap)` (an
accepted `d_n` above `k_cap` is pulled down to it, by the paper's rule rather than
irreversibility). The bounds are rebuilt from the live `z` before every phase solve and
after the mechanics; a pass certifies only if they did not change (`bounds_stable`). Each
pass records the cap's audit (`cap`: active voxels, anchor conflicts) in the `pff`
diagnostics.

## `solver.route: variational_energy` and `solver.variational_energy` (**experimental**)

`solver.route` selects the solve: `residual` (default; the staggered and coupled residual
routes) or `variational_energy`, which needs the `solver.variational_energy` block (and the
block needs the route). Each load step then minimizes one reduced incremental energy over the
compatible strain fluctuation and the bulk damage `d` in `[d_n, 1]` with a tisolvers
bound-constrained optimizer, and commits the state only after the optimizer's fresh common
certificate passes and the curvature probe finds no negative curvature. A refused step stops
the run; nothing is retried with a smaller step or another model. The target of step `k` is
the absolute macro strain of the loading at `(k + 1) dt`.

| Key | Values | Default | Meaning |
|---|---|---|---|
| `profile` | `V0_bulk_variational` \| `V1_equal_gc_interface` | required | `V0`: pair constituents perfectly bonded; `V1`: variational equal-toughness cohesive interface on pair boxels |
| `method` | `plbfgs` \| `trust_region` | `plbfgs` | tisolvers `MixedProjectedLBFGS` or `BoundTrustRegion` |
| `interface` | `{t0n_MPa, t0t_MPa, GIc_N_per_mm, GIIc_N_per_mm, eta_shape 0.99}` | `null` | required for `V1` and refused for `V0`; `GIc` must equal `GIIc`, frictionless |
| `strain_scale` | > 0 | 0.03 | the fluctuation unknown is `eps_tilde / strain_scale` |
| `energy_density_scale` | > 0 | 0.5 | the objective is divided by it |
| `max_iterations`, `max_objective_evaluations` | ≥ 1 | 120, 400 | optimizer budget per step |
| `mechanical_tolerance`, `damage_tolerance`, `rms_tolerance` | > 0 | 1e-9, 1e-10, 1e-9 | optimizer stopping tolerances (the acceptance certificate has its own fixed tolerances) |

The energy per boxel is the laminate energy with the local unknowns condensed: pure boxels one
constituent, pair boxels the two physical constituents of the pair with the ComBo fraction
`c_plus` and normal. Every constituent degrades its whole energy by `g(d)` (the `full_scalar`
split: this route is variational, so drive and mechanics are one energy). The fracture energy
is the constituent-mixture AT1 closure of the materials' `PF_model.params`.

Requires a composite-boxel lattice of pure and pair boxels (multiphase boxels are refused at
build), small strain, f64, `loading.control: strain`, enabled phase-field damage, `Elastic`
materials with canonical AT1 `PF_model.params` (`xi: 1`, `a1: 2`, `a2: -0.5`; no `ell_axes` / `yarn_cohesive`) and one
shared `kappa` / `m`, and **`ti.init(fast_math=False)`** (refused at build otherwise: the
certificate compares objective and gradient repeats at 1e-12). Runs of the capability provider
start Taichi that way for this route. Refused: any `composite_boxel`
block (the route owns the pair mechanics), frozen damage, `coupled_correction`, `viscosity`,
enabled `anderson` and `nonlinear_mode: anderson_fixed_point`. `solver.mechanical` and
`solver.damage` solver settings are not read. Step diagnostics carry `energy` (solver status,
certificate status, iterations, work, curvature, `damage_max`, history generation); the step
fields are `damage` and `strain` (no stress); `manifest.json` carries `variational_energy`.

Evidence and limitation: below the AT1 onset a V0 step reproduces the residual route's
linear-elastic strain field on the same lattice to 1.1e-12 (`planar_x`, `eps_xx` 1e-3). Past
the onset (`eps_xx` 1e-2, 2e-2; damage 0.81, 0.96) both optimizers certify and agree to 8e-10,
and damage never decreases; no independent reference checks damage-active states, and no run
longer than two steps or larger than 3x2x2 has been made through the manager.

## `solver.damage.coupled_correction` — fixed-strain corrections (**experimental**)

After every outer stagger pass that is not converged and leaves budget for another, the
strategy tries the configured corrections inside the load-step transaction: first the
reduced cohesive correction, then one reduced fiber correction per selected channel. Each is
a candidate checkpoint, kept only when the joint KKT/mechanics merit drops and restored
exactly otherwise; a later pass still has to certify the state.

| key | type | default | meaning |
|---|---|---|---|
| `reduced_cohesive.yarn_material_ids` | list of int | `[]` | materials whose `yarn_cohesive` plane damage moves |
| `reduced_cohesive.include_composites` | bool | `false` | also move composite pair boxels (needs `composite_boxel.pf.model: smeared_cohesive`) |
| `reduced_cohesive.every` / `max_evaluations` / `krylov` | int / int / `gmres_fused_v2` \| `bicgstab` | `1` / `30` / `gmres_fused_v2` | pass cadence, residual-evaluation budget, Krylov method (analytic JVP) |
| `reduced_cohesive.support_enter` / `support_exit` | float \| `null` | `null` | hysteretic support band, set together |
| `reduced_cohesive.mechanics_only` | bool | `false` | skip the damage update, re-equilibrate only |
| `reduced_fiber.channels` | list of str \| `null` | `null` (all) | fiber channels to correct |
| `reduced_fiber.every` / `max_evaluations` / `fd_epsilon` / `rms_tolerance` | int / int / float / float \| `null` | `1` / `90` / `1e-5` / `null` | cadence, residual-evaluation budget (one per finite-difference JVP), finite-difference JVP step, optional RMS gate |

Requires `kkt_tol`, `phi_solver.type: fista`, irreversibility `bounds`, no `viscosity`, no
enabled `anderson` (both need the single candidate checkpoint), `cohesive_phase_mass: frozen`
for the cohesive correction, small-strain f64 `Elastic` materials, and the populations it
moves. Each step's `pff` diagnostics carry `coupled_corrections` (one record per pass:
scope, accepted, merit before/after, evaluations); `manifest.json` carries
`coupled_corrections`, attempts and acceptances per correction.

## `solver.damage.viscosity` — `ViscosityConfig`

Duvaut–Lions viscous regularisation of every damage channel (channel 0 and the
fiber-rupture channels). Absent by default; when the block is present the
phase-field residual of each channel gains the term `mu · (phi − phi_n)`, with
`phi_n` the damage at the start of the load step (the same field the bounded
solvers already use as their lower bound) and

```
mu = tau · a0 · dt_ref / dt,      a0 = max gc_scale · Gc / (c_alpha · ell)   (the channel's PF residual scale)
```

`tau` is `mu / a0` at the *reference* step: `dt` is the pseudo-time of the load
(sub)step and `dt_ref` that of the reference step, which is the load step's own
nominal increment unless `reference_increment` names one — so without
substepping `mu = tau · a0` on every load step, whatever the path's increment
sizes, and a substep at fraction `h` gets `mu / h`. (An earlier revision computed
`tau · a0 / dt` with `dt` the arc-length *fraction* of the step, which inflated
`mu` by `1/dt` — 111–160× on the 10-step campaign deck — and suppressed damage
instead of regularising it; lesson L238.)

The Picard tangent mass becomes `max(K_raw + mu, 1e-10)`: the proximal
coefficient is added *before* the positivity floor, so for `tau` above the
negative geometric curvature (`tau >= 2` on the ξ=2 PF-CZM family, where
`alpha'' = −2`) the floor never fires and the bounded solve is a descent step of
the regularised incremental energy. The outer stagger becomes a proximal
alternating minimisation. The fixed point is the viscous state, not the
rate-independent one — the bias is delayed damage; remove it by sweeping
`tau → 0` or with `relax_to_stationary`.

| key | type | default | meaning |
|---|---|---|---|
| `tau` | float `> 0` \| `auto` | — | dimensionless viscosity in units of `a0`; `auto` sets every channel's `tau` each stagger to the minimal convexifying value `max(2(ξ−1), −min K_raw/a0) + tau_auto_margin`, with `min K_raw` from the previous stagger's coefficient build (the geometric part is exact, the `ω''H` part lags one stagger) |
| `tau_auto_margin` | float `≥ 0` | `0.5` | `auto` only: margin above the measured threshold, in `a0` units |
| `anchor` | `step_start` \| `previous_iterate` | `step_start` | state the proximal term is anchored on: `step_start` is the Duvaut–Lions incremental form `mu (d − d_n)` (rate-biased); `previous_iterate` is `mu (d − d^k)` on the stagger iterate, the proximal (Levenberg–Marquardt) Picard step whose fixed point is the rate-independent stationary point — no bias, no relaxation cycles, the same convexified inner solve; the box lower bound stays `d_n` either way |
| `time_scale` | `path_arclength` \| `unit_step` | `path_arclength` | pseudo-time of a load (sub)step, entering `mu` only through the ratio `dt_ref / dt`: `dt = ‖ΔE‖_F / Σ_i ‖ΔE_i‖_F` over the whole load path with `dt_ref` the same fraction of the step's nominal increment (or of `reference_increment`), or `dt = h`, `dt_ref = 1` (a per-step penalty; `mu = tau·a0/h` is the invariant under refinement). Without `reference_increment` the two coincide |
| `reference_increment` | float `> 0` \| `null` | `null` | `path_arclength` only: Frobenius norm of the macro-strain increment at which `tau = mu / a0`, so `mu = tau · a0 · ‖ΔE_ref‖ / ‖ΔE‖` on every (sub)step; `null` = each load step's own nominal increment. Pass the coarse path's increment on every arm of a 10/30/100-step refinement study to keep the viscosity `eta = tau·a0·dt_ref` fixed (the refined paths then integrate the same viscous evolution) instead of `mu` |
| `relax_to_stationary` | bool | `false` | after the viscous stagger converges, re-anchor `phi_n` at the converged state and solve again at the same load (the unilateral gradient flow in pseudo-time) until the stationarity certificate below passes; the limit is a stationary point of the rate-independent problem; requires `anchor: step_start` (with the iterate anchor the fixed point is already stationary) |
| `relax_kkt_tol` | float `> 0` \| `null` | `null` | `relax_to_stationary` only: tolerance on the stationarity certificate `mu · max|phi − phi_n| / a0` at a converged viscous stagger — the rate-independent KKT residual on the free dofs, in `a0` units (the units the inner `atol_state` certifies the regularised problem in). `null` = `stagger_phi_tol`. The increment `|phi − phi_n|` alone only certifies that the damped map stopped moving, a residual of `mu · tol` that scales with `tau` and `1/dt`. The per-cycle trace is reported as `relax_history` |
| `max_relax_cycles` | int `> 0` | `5` | bound on the relaxation cycles per load step; exhaustion is reported like stagger exhaustion |

`path_arclength` needs the path's arc length. `UnifiedSimManager` integrates it
from the configured loading schedule; a caller that replaces `loading_fn` must
call `SimDataBridge.set_viscosity_path_arclength` itself. With stagger
diagnostics collected, every stagger row carries
`visc_dt`, `visc_dt_ref`, `relax_cycle` and per
channel `visc_mu_*`, `visc_tau_*` (the effective `tau`, informative under
`auto`), `visc_kraw_min_over_a0_*` (the negative of the convexification
threshold) and `visc_floor_hits_*` (must be 0 for the tangent to be the true
proximal Hessian). Without the block no viscous kernel is bound
and every deck, golden and manifest is byte-identical.

## `solver.damage.anderson` — `AndersonAccelerationConfig`

Opt-in safeguarded Type-II Anderson on the concatenated damage vector.
Absent / `enabled=false` is the existing Picard stagger
— no extra evaluations, allocations, or altered stopping. Only damage is
extrapolated; strain, stress, history, contact, and stiffness stay with their
owners. The mixer is `tisolvers.nonlinear.AndersonMixer`; tifft owns evaluation
and candidate checkpoints.

| key | type | default | meaning |
|---|---|---|---|
| `enabled` | bool | `false` | turn the enabled route on |
| `depth` | int `≥ 0` | `3` | window depth `m`; `0` is an undamped Picard reference even if enabled |
| `beta` | float in `(0, 1]` | `1` | Type-II damping |
| `warmup` | int `≥ 0` | `1` | completed ordinary Picard passes before mixing |
| `rank_tol` | float `> 0` \| `null` | `null` | mixer dtype-aware default (`1e-12` f64, `1e-5` f32) |
| `regularizer` | float `≥ 0` | `0` | Gram-system `λ`; a relative regularizer alone never rescues a zero window |
| `max_evaluations` | int `> 0` \| `null` | `null` | cap on S_0 + Picard + AA evaluations; `null` = `1 + 2 max_stagger`. Ordinary pass cap remains `max_stagger` |

Weights `W_c = 1/n_c` and the trial gate use a fixed-scale weighted-L2 norm:
each channel contributes its squared natural-map RMS and mechanics contributes
its squared normalized certificate. A rejected trial drops only the newest
Picard pair, while older eligible secants survive; an ineligible Picard pass
skips observation without clearing that history unless contact or initiation
changes the physical branch. There is no configurable `kappa`. Enabled Anderson
requires `kkt_tol`, a bounded damage solver
(`phi_solver.type != cg`), `physics.mechanics.formulation = small_strain`,
strain-Galerkin mechanics, and Elastic materials. `viscosity.relax_to_stationary`
is refused at execute time. Candidate rejection does not shrink the load
increment. Payload keys `anderson`, `anderson_depth`, …
appear only when the flag is on.

## `output` — `OutputConfig`

| Field | Type | Default |
|---|---|---|
| `format` | `vtu` \| `npz` \| `vti` \| `fastdump` | `vti` |

`fastdump` is an opt-in streaming format. It writes one raw binary file per
field per step through `tiprpo.post.fast_dump.VoxelFieldDumper`, plus a small
self-describing `meta.json` sidecar. The writer runs on its own thread behind a
bounded queue, so the hot loop never blocks on serialisation, and a single
field can be fetched later without reading a whole snapshot. Fields keep their
native dtypes and there is no post-convert step — unlike `vti`, which stages
binary chunks during the run and converts to `.vti` plus a `.pvd` time series
at the end.

## `parallel` — one x slab per rank (**experimental**)

`parallel.decomposition: x_slab` cuts the grid along x into one slab per process. The rank count
and the GPUs come from the launcher:

```bash
python -m tidist.loopback -n 2 tifft.parallel config.yaml       # CPU, for a check
TI_BACKEND=cuda torchrun --standalone --nproc-per-node=2 -m tifft.parallel config.yaml
python -m tifft.parallel.export results/my_run                  # the files of a serial run
```

`python -m tifft.parallel --help` lists the launchers. Started without it, a config with a
decomposition is refused.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `decomposition` | `none` \| `x_slab` | `none` | `x_slab`: planes of x are shared out, the first ranks take one more where the count does not divide. Needs `allow_experimental: true`. |
| `transport` | `auto` \| `host` \| `nccl` \| `nccl_native` | `auto` | How the blocks of the transform travel. `host`: mpi4py or gloo through host memory. `nccl`: Torch tensors on the GPUs over NCCL. `nccl_native`: Taichi arrays on the GPUs over NCCL without Torch, started by `mpiexec`. `auto`: the connection of `tidist.loopback` there, else the transport that `NW_TIDIST_TRANSPORT` names, else `host`. |
| `check_exchanges` | bool | `false` | Debug mode: a sequence word in every message, and NaN in every storage whose contents are undefined. |

`transport` and `check_exchanges` are valid only with `x_slab`.

**Which transport.** On GPUs set `nccl`. `auto` does not choose it, and `host` copies every block
through host memory: one round trip of a 192³ grid with three channels between two A100 took 84 ms
over `host`, 2.2 ms over `nccl` and 2.8 ms over `nccl_native`, and a Krylov iteration makes at least
three of them. These are times of the transform alone. Which runs have matched one GPU is in
[API stability](stability.md#runs-on-several-gpus). Times of a load step on A100 with 40 GB, over
`nccl`:

| Run | 1 GPU | 2 GPUs | 4 GPUs |
|---|---:|---:|---:|
| elastic, 128³, 30 CG iterations | 164 ms | 183 ms | — |
| elastic, 256³, 30 CG iterations | 1267 ms | 878 ms | — |
| elastic, 384³, 30 CG iterations | does not fit | 3163 ms | — |
| J2, 320³, 42 GMRES iterations | does not fit | — | 2.07 s |

In the J2 run every voxel was plastic; one GPU took 1.81 s for a quarter of its voxels.

```bash
TI_BACKEND=cuda mpiexec --bind-to none -n 2 python -m mpi4py -m tifft.parallel config.yaml   # nccl_native
```

**What still uses the host.** Data that the GPUs exchange in an iteration goes from GPU to GPU: the
blocks of the transform, and the sums in the inner products and norms of the solvers. What a decision
on the host needs is read after the sum, for CG one number per iteration, `r.r` for the stopping test;
MINRES, BiCGSTAB and GMRES read more, because the host computes their coefficients. A host connection
beside NCCL, gloo with `nccl` and MPI with `nccl_native`, carries what comes once per step, stagger
pass or solve: the check that the ranks agree, the status of a step, the averages and the measures of
the stagger loop, set-up and the manifest. Each rank writes its own output. The manifest says under
`parallel.reductions` whether the sums ran on the `device` or on the `host`. They run on the host over
`transport: host`, and over `nccl_native` with an engine that cannot fold the values of the ranks in
order, which the log reports once. Results have the same bits either way.

Before anything is allocated, a run
over NCCL is refused, with the reason, without `TI_BACKEND=cuda`, when two ranks have the same
GPU, when NCCL cannot be loaded, or when the engine does not report field addresses
(`runtime.device_buffer`) or launches its kernels on a CUDA stream that the transport cannot follow.

**What runs.** A periodic grid in f64, `small_strain`, `loading.control: strain`, isotropic
`Elastic` materials (`E`, `nu` or `K`, `G`; yarns with crack planes may be anisotropic),
`random_spheres` or `voxel_file`, every `mechanical_scheme` with every `nyquist` rule, one linear
solve per step (`nonlinear_mode: auto` or `linear`; one per stagger pass with damage) with
`linear_solver` `cg`, `minres`, `bicgstab`, `gmres` or `fgmres`. The `preconditioner` is `none` or,
except with `minres`, `reference_green`; its reference medium is the mean tangent of the whole grid,
as in a serial run, and it adds 24 values per spectral mode of the slab. `nonlinear_mode: newton`
and `type: newton_krylov` run too, under the rules of the next paragraph. Output in `npz` or `vti`
of `stress`, `strain`, `damage` (zero without fracture) and `phase_indicator`; the default
`output.fields` is `[stress, strain]`, and `[P, F]` at finite strain.

**Plasticity and finite strain** take Newton steps, with `linear_solver` `gmres` or `fgmres` and
`preconditioner: none` only, and with every `nk_*` knob except `nk_armijo_c1_adapt`:

- `small_strain` with `type: PowerLawSimp` materials, with the J2 criterion or with
  `Criterion.model: hill48`, which may have an `orientation`;
- `finite_strain` with `loading.control: deformation_gradient` (both schedules), and with isotropic
  `Elastic` (Saint Venant-Kirchhoff) and `J2FiniteStrain` materials. The output fields are `F`, `P` and
  `phase_indicator`.

Isotropic `Elastic` materials may be mixed in, and a slab may have no plastic voxel. A plastic
material in the config is enough for Newton steps, also when no voxel has it. The increments, the
residual norms and the line search use norms of the whole grid. When the line search rejects a
direction, the linear system is solved again with a wider restart and the tangent of the last
accepted iterate; a serial run takes the tangent of the last trial there, so the Newton counts of
the two can differ after such a retry. A return map that fails on one rank
rejects the increment on every rank; the plastic history then stays that of the last accepted step.
A finite-strain plastic run holds 81 tangent values per voxel, and the Krylov basis
`krylov_max_restart` + 1 tensors per voxel (twice that with `fgmres`), so choose the restart for the
memory of a rank.

**Fracture** runs in the staggered loop: `physics.damage` enabled with `model: phase_field`, and
materials with `pf_type: spall` and `mechanical_degradation: isotropic`. Materials without a
`PF_model` may be mixed in, and a slab may have no voxel that can break. Two families of phase solvers
keep the damage from healing:

- `solver.damage.phi_solver.type: cg` through the retained history, for AT2 (`model: at2_miehe` or its
  coefficients). `phi_solver.preconditioner` is `none`, `diagonal` or `history_spectral`; the last one
  needs a `PF_model` on every material;
- `fista`, `pdas_cg`, `pdas_vi`, `hybrid` and `lbfgs_b` through the bounds from the damage of the last
  accepted step to one, for AT1, AT2 and Wu's law (`model: canonical`, `at2_miehe`, `wu_pfczm`). Their
  own options act as in a serial run, and so do `kkt_tol`, `kkt_rms_tol`, `phi_inner_gate_ratio`,
  `line_search` and `pff_lhs_mode: newton`.

`tangent_floor_over_a0` acts with both. The stagger tolerances, `stagger_norm`, `max_stagger` and
`require_inner_convergence` act as in a serial run, on norms of the whole grid. So do the KKT certificate
(maximum, RMS over all voxels), the energies of the line search and `enable_energy_diagnostics`. A run
takes the passes and iterations of the serial run up to round-off; the long solves of `lbfgs_b` react
to that round-off and can take a few iterations more or less. A phase solve that does not converge, or a step
that misses `kkt_tol` within `max_stagger` passes, rolls the step back and ends the run on every
rank. Before a step is committed the ranks compare their verdict on it.

**Yarns with crack planes** (`model: smeared_cohesive` with `yarn_cohesive`, with or without
`fiber_rupture` in either `formulation`) run next to any other materials with a `spall` phase field or
without one. The five solvers with bounds and all their options above serve them; the same solver takes
the phase field and every fiber channel, whose certificate and RMS cover the voxels of the yarn. The
yarns may have an anisotropic stiffness (`C_voigt`), and `output.fields` may name
`damage_fiber_m<id>_full`. A channel couples the voxels of its yarn across the cuts and across the
periodic wrap. Per matvec a rank fetches one value for each voxel of a neighbour slab that touches a
yarn voxel of its own, from GPU to GPU over `nccl` and `nccl_native`. A rank without a voxel of a
yarn takes part in the solve of its channel. The coverage, the check for isolated voxels and all
measures of a channel are those of the whole grid. With `kkt_tol` a step also needs the crack planes to
keep their open or closed state, on every slab. Where yarns have been
tested is in [API stability](stability.md#runs-on-several-gpus).

Refused are `reduction_mode: pairwise`, `anderson`, `coupled_correction`, `viscosity`,
`relinearise_coefficients`, `hybrid_history`, `on_stagger_failure: accept_last`, `initial_damage`,
`frozen` and `ell_axes`. `ell_axes` averages over the neighbouring voxels, which a slab does not hold.

**What is refused**, by name, on every rank and before anything is allocated: every other damage
route, damage together with plasticity, finite strain or Newton steps, every other plastic,
hyperelastic or anisotropic law, a `Behaviour` block, `peeq` in `output.fields`, composite voxels, f32, the `diagonal`
preconditioner, `reference_green` with `minres` or with Newton steps, the
fixed-point, displacement and energy routes, explicit FFT backends, an
`optimization.torch_device` other than `auto`, `fastdump`, `check_nan_inf` with
`nan_inf_raise: false`, callables passed to `UnifiedSimManager`, more ranks than x planes or y planes, and an
`output.directory` that holds the shards of another run.

**The transform** follows from Taichi's backend: cuFFT on CUDA, which needs an engine with
`runtime.device_buffer`, and NumPy on the CPU. There is no fallback, and Torch is not used,
so `optimization.torch_device` has nothing to choose.
Norms, tolerances and averages are sums over all ranks with the same bits on each, so every rank
takes the same decisions. A rank that fails between two exchanges is reported on every rank; one
that fails inside an exchange ends the job.

**Output.** Each rank writes its own planes to
`shards/step_<step>/<field>.rank<rank>.bin` (raw, C order; x is the first axis, so the shards one
after the other are the array). Rank 0 writes `shards_index.json` with the grid, the planes of
each rank and, per step, the time, the shapes and the average of `stress`, `strain` and `damage`
over the whole grid; `manifest.json` has a `parallel` entry. The export command writes the `npz` or
`vti` files of a serial run next to the shards. For `vti` it holds one step of all written fields in
host memory. No rank holds a field of the whole grid in the load steps; the phase array is built
whole on each rank at the start and cut.

`shards_index.json` also says whose shards the directory holds. A run whose `name` differs is
refused, and so is any run when this version cannot read the index: give it another
`output.directory`, or move the shards and the index away. The default is `results/`, which
all configs share, so set it for every run. A run with the same `name` replaces the index at its
first dump and removes the shards that the old index names. Until then the old results stay. A run
that ends without a dump, for example because no step meets `output.time_interval`, does the same at
its end and leaves an index without steps, from which the export writes nothing. No other file is removed: exported and serial files and `_chunks` stay until this run, or its export,
writes a file of the same name. Files of steps that the new run does not write are therefore still
those of the old one.

## `restart` — `RestartConfig` (**experimental**)

| Field | Type | Default | Meaning |
|---|---|---|---|
| `checkpoint_frequency` | int `≥ 0` | `0` | Write a checkpoint after every N completed load steps; `0` writes none. Needs `allow_experimental: true`. |
| `checkpoint_directory` | path \| `null` | `null` | Folder of the checkpoint files, reachable by every rank. `null`: a folder beside `output.directory`, named after it with `_checkpoints`. |
| `keep_last` | int `≥ 1` | `3` | Number of recent checkpoints to keep; older ones are deleted. |
| `restart_from` | path \| `null` | `null` | The checkpoint folder to continue from. Needs `allow_experimental: true`. |
| `restart_step` | int `≥ 1` \| `null` | `null` | The completed steps of the checkpoint to use; `null` takes the latest. Valid only with `restart_from`. |

```yaml
allow_experimental: true
output:
  directory: results/my_run
restart:
  checkpoint_frequency: 10
  restart_from: results/my_run_checkpoints   # add this line to continue
```

A checkpoint holds the state after an accepted load step: the strain (at finite strain the
deformation gradient), the stress, the damage with its history field, the plastic history, and the
reference medium of `preconditioner: reference_green`, which a run fixes at its first solve. The
solvers keep nothing else between load steps. The restarted run gives the bits of the uninterrupted
one on the same machine and number of ranks: fields, dumps, averages and iteration counts. A serial
run and a one-rank `x_slab` run can continue each other's checkpoints, and a run may continue on
another device or with another transform. These differ in round-off, so the result then agrees to the
solver tolerances only. The checkpoint records its device and transform, and a restart on others logs
a warning that names them.

**What can be checkpointed**, serially and on slabs: everything that runs with
`parallel.decomposition: x_slab` except fracture with a bounded phase solver, `tangent_floor_over_a0`
or `enable_energy_diagnostics`, and serially also anisotropic `Elastic` materials. Refused by name
when the config is validated: composite voxels, `solver.route: variational_energy`, displacement
formulations, `anderson_fixed_point`, every other law (a `Behaviour`, `Hill`, `HGO` or
`NeoHookeanLogJ` block, or another `type`), stress control, damage with plasticity, finite strain or
Newton steps, the bounded phase solvers and what needs them, `modal_amor`, `viscosity`,
`tangent_floor_over_a0`, `coupled_correction`, `relinearise_coefficients`, `hybrid_history`,
`enable_energy_diagnostics`, `frozen`, `a1_latch: monotone`, and `output.format: fastdump`. Of
`initial_damage`, a serial run may use seeds of `type: pattern` with `family: at2`; the others are
refused. Callables passed to `UnifiedSimManager` are refused too, on every rank if one rank has them.

**What may change.** `solver.time.n_steps` and `total`, `name`, `output`, `debug`,
`parallel.transport` and the `restart` block. The grid, the phase map, the materials, `physics`,
`loading`, the other `solver` settings, the precision and the number of ranks must be the same. The
restart stops with an error that names what differs. It also stops for a missing or damaged file, and
when no step is left to run. All this is checked before a field or an output file changes, and the files
of the earlier run change only after every rank has loaded its fields. The run does not go back to an
older checkpoint by itself; `restart_step` does that. `loading` is compared as a whole, so a load table
made longer counts as a change: write the whole load history in the first run and stop it early with
`n_steps`.

**Folders.** A serial run empties `output.directory` when it starts, except when it restarts. Both
checkpoint folders must therefore lie outside `output.directory`; one inside is refused. A run that
writes checkpoints into the folder it restarted from sets the later ones there aside: they are renamed
to `step_<step>.abandoned_<token>.json` and logged, not deleted. The next restart does not take one of
them as the latest, and `keep_last` does not count them. A new run that writes checkpoints sets all that
it finds in its folder aside in the same way, before its first step. A restart that writes to another
folder, or writes no checkpoints, leaves all of them as they are; give it a folder without checkpoints
of another run, because the latest one there may be of that run.

**Output.** In the same output folder the restarted run continues the dumps. The ones from before the
checkpoint stay in the `.pvd` series or the shard index, also when `output.frequency` is another one,
and later ones are written again. `manifest.json` lists all steps; `UnifiedSimManager.run` returns the
new ones. While `restart` is in use, the folder records which run its dumps are of: `x_slab` in
`shards_index.json`, a serial run in `dumps_manifest.json` (`format: tifft.fields`,
`format_version: 1`, `sim_name`, `output_format`, `identity`, and the step, time and file of each dump).
The restart is refused, with nothing changed, when the dumps are of a run with other settings or
another `name`, when they were written without `restart` in use, when one of them is missing, when a
shard or a staged `vti` field has the wrong size, or when `output.format`, or for `x_slab` also
`output.fields`, differs: set another `output.directory` then. The content of the dumps is not read. A
folder without dumps is taken as a new one. The `debug` CSV files keep the rows from before the
checkpoint. They do not record their run, so give each run its own paths.

A case started through the capability service may name a checkpoint folder in the allowed folders. The
checkpoints of such a run always go into `checkpoints` in its run folder.

The files are described under "Sharded checkpoints" in the tidist documentation. The checkpoints of
`solver.route: variational_energy` are other files, which a config does not reach.

## `materials[]` values and compiled kernels

On the small-strain anisotropic route (`Behaviour.model:
AssociativeAnisotropicPlasticity`), the finite-strain Hencky route
(`HenckyAssociativePlasticity`) and `LogStrainHill`, the material values are read from fields at run time: the
Hill48 or Yld coefficients, the Yld exponent, the elastic constants, the
hardening values of `JohnsonCook`, `PowerLawModel`, `PowerLawSimp` and
`VoceHardening`, and the `orientation` matrices. A rerun with changed values
reuses the compiled kernels. The criterion or hardening law class, adding or
removing `orientation`, `grid.dims`, the number of materials and the dtype
compile new kernels. The small-strain J2 routes (for example `Behaviour.model: J2RadialReturn`) and
the other hardening laws still compile their values in. See [first run and the kernel
cache](../../performance/kernel_cache.md).

## Related

- [../document.md](../document.md) §5 — section-level configuration overview.
- [capabilities-surface.md](capabilities-surface.md) — how these fields reach
  the Studio GUI.
- `apps/tifft/tests/unit/config/test_modal_amor_pf_schema.py` — pins the
  modal-Amor matched-pair rules described above.
- `apps/tifft/tests/integration/wiring/test_pf_aniso_ell_operator.py` — pins
  the per-axis `ell` operator, including its isotropic limit.
