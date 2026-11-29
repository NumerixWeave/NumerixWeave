# Strategy and Integrator Selection

`solver.kind` selects the time-integration strategy. The manager delegates this
choice to `StrategyFactory`; adding a strategy means adding a factory branch and
strategy class, not editing the manager loop.

| `solver.kind` | Strategy | Options block | Notes |
|---|---|---|---|
| `explicit_fd` | `ExplicitFDStrategy` | None | Forward-Euler finite differences. This is the default and works for the shipped KKS and binary Allen-Cahn demos, in 2-D and 3-D. |
| `imex_fd` | `ImexFDStrategy` | `solver.imex` | Scalar IMEX path. Requires a model exposing `imex_split()`. The multiphase KKS model does NOT expose `imex_split()` (its φ is a vector field with a monolithic reaction/diffusion coupling) and its `StrategyFactory` branch raises an actionable `NotImplementedError` — **vector KKS IMEX is explicitly out of scope**, not a scheduling gap. |
| `implicit_fd` | `ImplicitFDStrategy` | `solver.implicit` | Backward-Euler outer Newton-Krylov path using `tisolvers` for φ. The KKS concentration update is selected by `solver.implicit.concentration_update`: `explicit` (default; keeps the explicit limit `dt_c`, `dt > dt_c` is refused, issue #977) or `subcycled` (the explicit update sub-cycled at `dt / n_sub ≤ dt_c`, the model's `dt` clamps lifted; see below). Works in 2-D and 3-D for both models. The KKS φ residual uses the activity gate frozen at step start and the pair prefactor read from φⁿ (see below). |

### Supported strategy matrix (field-topology aware)

The schema-v2 config validator and `StrategyFactory` implement the following
field-keyed `bc` matrix:

| `solver.kind` | Binary (`phis` only), 2-D / 3-D | KKS (`phis` + `c`), 2-D / 3-D |
|---|:---:|:---:|
| `explicit_fd` | Supported | Supported |
| `implicit_fd` | Supported | Supported (phase-implicit / concentration-explicit) |
| `imex_fd` | Supported (2-D); 3-D mixed-BC IMEX is not supported | **NOT SUPPORTED** (vector KKS IMEX explicitly out of scope) |

Field-keyed boundary policies (`bc.fields.phis`, `bc.fields.c`), per-field
Dirichlet lifting, and the conservative total-species-flux Neumann semantics
that make this matrix hold are documented in
[Boundary Conditions](./boundary-conditions.md).

### KKS time-step limit (concentration-explicit)

KKS `compute_c` is forward-Euler diffusion under every strategy, so
`implicit_fd` does not lift its limit `dt_c = dx² / (2·dims·D_max)`
(`KKSModel.dt_c`). Config runs clamp `dt` to it at init, which means
`implicit_fd` never steps a KKS run further than `explicit_fd` does.
`ExplicitFDStrategy` and `ImplicitFDStrategy` raise a `ValueError` when
`model.dt > dt_c` (a hand-set `dt`), and after every step they check `c_i`,
`antitrapping_current` and `c` for inf/NaN, raising a `FloatingPointError`
that names the step and the first non-finite field. A larger KKS step needs a
sub-stepped or implicit concentration update (issue #977).

The per-cell partition Newton keeps every phase concentration inside
`[b, 1 - b]` (`b = 1e-12` in f64, `1e-6` in f32) by halving a step that would
leave it, and counts unconverged calls
(`KKSModel.partition_nonconverged_count()`).

## Per-Kind Option Validation

`solver.imex` is only valid with `solver.kind: imex_fd`.
`solver.implicit` is only valid with `solver.kind: implicit_fd`.
Supplying either block under another kind is a validation error, not a silent
no-op.

## KKS φ Residual Options (`solver.implicit.phi_gate`, `solver.implicit.lagged_prefactor`)

`KKSModel.compute_phi_rate` zeroes the rate of a *pure bulk* cell through an activity
gate (every phase exactly 0 or 1 and every Laplacian exactly 0). The multi-obstacle
derivative at a pure phase is not zero, so if the backward-Euler residual re-evaluated
that gate on each Newton trial, any perturbation opened it in every pure bulk cell, the
residual jumped by `dt·M·Ω/(N·ε)` there, and the finite-difference Jacobian action was
wrong by O(1/ε): once such cells existed, every step failed at Newton iteration 1 (issue
#977 item 6). `phi_gate: frozen` (default) evaluates the gate once per step on φⁿ
(`KKSModel.freeze_phi_gate`) and the residual reuses it (`compute_phi_rate_implicit`).
`lagged_prefactor: true` (default) reads the pair weight `sqrt(φ_α φ_β)` from φⁿ: its
derivative is unbounded where a phase vanishes, which made the Jacobian singular inside a
large step. Both options are first-order consistent; `phi_gate: live` with
`lagged_prefactor: false` is the legacy residual, bit for bit. The explicit strategy is
unaffected. Measured on the 12x6 fixture with the concentration sub-cycled (60 steps):
converged steps 12 → 60 at `dt = 20·dt_c`, 24 → 60 at `10·dt_c`.

## KKS Concentration Update (`solver.implicit.concentration_update`)

`KKSModel.compute_c` is forward-Euler diffusion of the phase concentrations, stable only
for `dt ≤ dt_c = dx²/(2·dims·D_max)`. Under `implicit_fd` the treatment of that update is
an option:

| value | what runs after the φ solve | `dt` limit |
|---|---|---|
| `explicit` (default) | `compute_c` once at `dt` | the model clamps `dt` to `dt_c` at init; a hand-set `dt > dt_c` raises |
| `subcycled` | `SubcycledConcentrationStage`: `compute_c` `n_sub` times at `dt / n_sub`, the per-cell partition re-solved and `D_α φ_α` refreshed (`KKSModel.repartition`) before every sub-step but the first, antitrapping current frozen at its macro-step value | the model's `dt` clamps are lifted (`clamp_dt=()`); `dt / n_sub ≤ dt_c` is enforced instead |
| `linearly_implicit` | `LinearlyImplicitConcentrationStage`: `(I − Δt ∇·(D_eff ∇)) δc = Δt · rate(cⁿ)`, `cⁿ⁺¹ = cⁿ + δc`, with `rate` the explicit species rate (`KKSModel.compute_c_rate`) and `D_eff = Σ_α φ_α D_α k_α` the partition-slope-weighted diffusivity (`compute_effective_diffusivity`, `k_α` from `ticonstit` `partition_slope`, `Σ φ_α k_α = 1`), solved by tisolvers CG on the matrix-free `VariableCoefficientHelmholtzOperator` (`INV-IMP-4`) | none: the model's `dt` clamps are lifted and no `dt_c` check runs; the finiteness check stays |

`n_sub = ceil(dt / (safety · dt_c))` (`solver.implicit.subcycle.substeps: auto`) or a fixed
integer. A sub-cycle that leaves a non-finite `c`, `c_i` or antitrapping current is rolled
back to the step-start `c`/`c_i` and retried with `cut_factor` times more sub-steps up to
`max_substeps`, then raises; `retry_on_partition_nonconvergence: true` also retries when the
bounded partition Newton reported an unconverged cell (off by default: it flags a small
fraction of calls at tight tolerances on a finite state). With `n_sub = 1` the stage runs
exactly `compute_c`, so a step at or below `dt_c` is bitwise the explicit one. Species mass
is conserved to round-off by every sub-step (the same conservative face-flux kernel).
`StepResult.c_substeps` reports `n_sub`. For `linearly_implicit`, the operator is the same
conservative face-flux stencil as the explicit update, so `Σ δc = Δt Σ rate = 0` to round-off
whatever the CG tolerance; the diffusion part is unconditionally stable, the dropped terms
(`δc ∇k_α`, the partition nonlinearity) are explicit and first order, one species only (the
built-in dilute thermodynamics behind `partition_slope`). `StepResult.c_linear_iters` /
`c_linear_residual` / `c_linear_converged` carry the CG diagnostics; a non-converged solve
raises. The sub-cycle follows the pattern of the
material-point ladder in `ticonstit.bricks.substepping` (equal sub-increments with `dt`
split, snapshot-restart, bounded growth, loud failure) but not its code: a field sub-step
needs a kernel boundary between sub-steps, so the ladder lives on the host.

## Local KKS Newton Knobs

The top-level solver keys `solver.newton_max_iter`, `solver.newton_norm_tol`,
and `solver.newton_res_tol` are KKS per-cell concentration-partition controls.
They are separate from the outer backward-Euler Newton controls in
`solver.implicit.*`.

## The `tipf.integrators` Public Surface

The strategies above are thin wrappers over the time integrators exported from
`tipf.integrators`. The integrator drives the per-step time advance; the
operator adapters below are the `tisolvers` seam the IMEX and implicit paths use
to run matrix-free field solves (`INV-IMP-4` — no hand-rolled loop).

| Symbol | Kind | Role |
|---|---|---|
| `TimeIntegrator` | ABC | Base class; `.step(state, rhs_callback, dt) -> state`. |
| `ForwardEulerIntegrator` | Integrator | Trivial first-order explicit concretion; wrapped by `ExplicitFDStrategy`. |
| `IMEXIntegrator` | Integrator | Implicit-explicit splitting: stiff diffusion implicit (tisolvers MINRES/GMRES), reaction/anisotropy explicit; wrapped by `ImexFDStrategy`. |
| `IMEXStepResult` | Result | Per-step linear-solve diagnostics from `IMEXIntegrator` (folds into a strategy `StepResult`). |

### tisolvers Operator-Adapter Seam

These adapters translate grid fields into the matrix-free operators and layouts
the tisolvers Krylov solvers consume.

| Symbol | Kind | Role |
|---|---|---|
| `StencilLaplacianOperator` | Operator | Matrix-free 3-D `A = sign·∇²_h` for MINRES/GMRES. |
| `StencilLaplacianOperator2D` | Operator | 2-D scalar sibling of `StencilLaplacianOperator` (the 01a demo is 2-D). |
| `HelmholtzOperator` | Operator | SPD stiff IMEX operator `H = I + coeff·A`. |
| `FieldAdapter` | Adapter | Bit-exact grid-field ↔ solver-field round-trip. |
| `scalar_layout` | Helper | Builds the tisolvers scalar `Layout` for a grid. |
