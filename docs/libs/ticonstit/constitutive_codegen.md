# Constitutive bricks, law codegen, and the MechDSL seam

`ticonstit` builds constitutive behaviour from small, composable
**material-point bricks**; a **registry** that discovers laws by name; and a
**committed code-generation seam** that lets *hardening laws authored in a
separate DSL* (MechDSL) ship as plain, dependency-free Taichi modules. This
page is the narrative map of those parts: why they exist, which modules hold
them, and how the MechDSL-generated laws are consumed.

The authoritative per-symbol reference stays [`document.md`](document.md); this
page is the orientation layer above it. Runnable, single-material-point demos
live in `examples/constit/` (summarised at the
bottom).

> **Scope.** These are *point-model* / library building blocks. None of them
> replace the shipping app physics; they are the pieces FEM/FFT assemblers call
> (or will call). The crystal-plasticity model in particular is deliberately
> **not** wired into `tifem`/`tifft` yet (see [below](#material-point-harness-hardening-catalog-crystal-plasticity)).

## Prior art

The design was informed by the standard constitutive-integration literature
(elastic predictor / radial-return kernels, name-keyed behaviour registries,
single-point driver harnesses). What `ticonstit` provides on its own terms:

- **Material-point bricks** (`ticonstit/bricks/`) — reusable `@ti.func`
  integration kernels (elastic predictor, scalar radial-return Newton,
  consistent tangent, substepping) composed into a behaviour.
- **A name-keyed law registry** (`ticonstit/registry.py`) —
  `register_plasticity` / `get` / `list_laws`, so laws are discovered by name
  at `import ticonstit`.
- **A committed generated-law seam** (`ticonstit/generated/`) — MechDSL
  `lawgen` emits committed law modules; nothing else in the tree needs editing
  for a new law to appear.
- **A material-point harness** (`tests/constitutive_harness/`) — a test-suite
  utility that drives one material point along a strain path.

The constraint that shapes everything: `ticonstit` is a **pure leaf library**
(`INV-DG-1`) and must not take the law-authoring toolchain (the DSL and its
SymPy lowering) as a runtime or workspace dependency. So codegen happens
*offline, in another repo*, and only its **output** — plain Taichi files — is
committed here. (`ticonstit` does list `sympy` as a runtime dependency for other
modules, such as the dilute thermodynamics generator; the generated carriers do
not use it.) That committed
seam is the heart of the design ([below](#the-mechdsl-consumption-seam)).

## Modules at a glance

| Theme | Modules |
|---|---|
| Registry, core bricks and builder wiring | `registry.py`; `bricks/{j2_small_strain,implicit_local,substepping}.py`; the `generated/` seam with `swift_voce.py` |
| RK integrator, multi-flow assembler, config-gated local solvers | `bricks/{rk,multi_flow,local_solvers}.py` |
| Material-point harness, hardening-law catalog, crystal-plasticity point model | `tests/constitutive_harness/`; five more `generated/plasticity/*.py`; `bricks/crystal_plasticity.py` |

### The seam and the core J2 bricks

- **`ticonstit.registry`** — a Taichi/SymPy-free registry. `LawSpec(name, kind,
  cls, required, optional, generated, source_hash, contract)` over six kind
  buckets (`plasticity`, `finite_strain`, `hyperelastic`, `damage`, `eos`,
  `brick`). Public API `register` / `register_plasticity` / `get` /
  `list_kinds` / `list_laws` / `table`. The hand-written plasticity laws
  auto-register at `import ticonstit`, and `Mat_Obj_builder.MODEL_TABLE` is a
  live read-only view over `registry.table('plasticity')`, so it also lists
  generated laws.
- **Core J2 bricks** — the small-strain isotropic-J2 return map as a chain of
  pure `@ti.func` bricks:
  `elastic_predictor` → `j2_newton_return` (scalar radial-return Newton +
  Armijo, returns a `converged` flag, never raises) → `j2_consistent_tangent`
  (Simo–Hughes algorithmic tangent). The hardening `law` is a *duck-typed*
  argument, so the same return map runs against any registered carrier. `Dt` is
  the physical time step (`edot = dlambda / Dt`); the Newton slope and the
  tangent both carry the rate term `R H'(edot) Q / Dt`, which dominates `3 mu`
  at explicit steps.
- **`bricks/implicit_local`** — reusable local Newton primitives (`newton_scalar`,
  `newton_system` for N ≤ 4, `condensed_tangent`) for multi-unknown local solves.
- **`bricks/substepping`** — `SubstepPolicy` + `apply_substepped` + `j2_substepped`:
  attempt the whole strain increment, and on non-convergence split `Δε` **and**
  `Δt` into `n_sub` equal sub-increments (rate-consistent).
- **The `generated/` seam** with its first carrier `swift_voce.py` (hand-authored
  transitional, matching the MechDSL lawgen carrier contract).

### RK, multiple flows, local solvers

- **`bricks/rk`** — an RK4 material-point integration brick for explicit
  rate-form updates.
- **`bricks/multi_flow`** — `MultiSurfJ2IsoFlow`, a coupled assembler for
  several competing Mises flow mechanisms at one point, with active-set handling
  (deactivate/reactivate flows as they load/unload).
- **`bricks/local_solvers`** — config-gated local solvers (`newton_numerical`,
  `powell_dogleg`) sharing a unified singular-Jacobian guard and a single Newton
  core (`jacobian_is_singular`, `_newton_core`).

### Material-point harness, hardening catalog, crystal plasticity

- **Material-point harness** (`tests/constitutive_harness/`, a
  test-suite utility): `MaterialPointDriver.run(strain_path, …)` drives one
  point along a Voigt strain-increment path; `uniaxial_cyclic` builds
  triangular-wave paths; `check_tangent` finite-differences the consistent
  tangent; `assert_monotonic_iv` / `assert_bounded` guard internal-variable
  evolution.
- **Hardening-law catalog.** Five more generated plasticity carriers
  alongside Swift–Voce:
    - *Isotropic:* `johnson_cook` (`JohnsonCookGenerated`, the owner of the Johnson–Cook
      formulas; the hand-written `JohnsonCook` is its deprecated key-renaming alias),
      `tabulated_isotropic`
      (piecewise-linear `R(p)`), `zerilli_armstrong` (coupled thermal-rate flow
      stress, contract `IsotropicHardeningCoupled_v1`).
    - *Kinematic (net-new backstress surface, contract `KinematicHardening_v1`):*
      `armstrong_frederick` (single-backstress), `chaboche` (superposed
      `n_back ≥ 2` backstresses + Voce radius).
  These are **hand-authored** (MechDSL's carrier specification has no
  kinematic role yet); the YAML-to-emitter backfill is tracked as issue **#641**.
- **Crystal-plasticity point model** (`bricks/crystal_plasticity.py`):
  12 FCC {111}⟨110⟩ slip systems, resolved shear `τ_s = σ:(mₛ⊗nₛ)`, a
  rate-dependent power-law slip rate, an **implicit Newton solve for the 12 slip
  increments** per step (mirroring `implicit_local`'s Newton/condensation lifted
  past its N ≤ 4 `ti.Matrix.inverse` ceiling), interaction-matrix hardening, and
  an algorithmic consistent tangent. It is **pure host NumPy**, small-strain,
  symmetric-Schmid, and backstress-free (`x_s ≡ 0`). It is deliberately isolated
  from FEM/FFT by an AST import-guard test; the device port + pre-integration
  certification checklist is issue **#642**.

## The MechDSL consumption seam

`ticonstit.generated` is the **committed build-artifacts** boundary. The rule
(`generated/GENERATED.md`) is: *do not hand-edit generated files* — change the
law's YAML source and regenerate it. The law generator (`mechdsl-lawgen`) is
not yet published; the committed generated laws are what ships with
`ticonstit`. MechDSL itself is at <https://github.com/CEmM2/MechDSL>.

```
        MechDSL law generator (not yet published)        NumerixWeave (this repo)
   ┌─────────────────────────────────────┐        ┌────────────────────────────────┐
   │ laws/plasticity/swift_voce.yaml      │        │ ticonstit/generated/            │
   │        │  (SymPy expressions)        │        │   plasticity/swift_voce.py  ◀── committed
   │        ▼                             │  emit  │   _manifest.json  (source_hash)│
   │ mechdsl-lawgen compile  ───────────────────▶  │        │                       │
   │  (SymPy → Taichi @ti.func lowering)  │  files │        ▼                       │
   └─────────────────────────────────────┘        │ import ticonstit               │
                                                   │   → _register_from_manifest()  │
     never a runtime / workspace dep of ────────▶  │   → register_plasticity(...)   │
     ticonstit (no mechdsl; carriers no sympy)     │   → registry.get('plasticity', │
                                                   │        'SwiftVoce').cls(params) │
                                                   └────────────────────────────────┘
```

Why a *committed* seam rather than a build step:

- **Leaf purity (`INV-DG-1`).** `ticonstit` never imports `mechdsl`, and the
  `ticonstit.generated` carriers never import `sympy`.
  Generated runtime code imports **only Taichi + the standard library** (and,
  for `johnson_cook.py`, the Taichi-only row helpers in `ticonstit.param_rows`) — verified
  both by `rg` and by `tools/check_dependency_graph.py`. The dep-graph checker
  cannot see a cross-repo CLI call, so the contract is enforced by the committed
  files plus a per-law **`source_hash`** in `generated/_manifest.json`.
- **Auto-registration.** `import ticonstit` eagerly loads the generated module and
  runs `generated/__init__._register_from_manifest()`, which reads the manifest,
  imports each carrier, and calls `register_plasticity(...)` (idempotent by
  name-guard). Nothing else in the tree needs editing for a new law to appear.
- **Release order.** Compile in the generator's own environment → commit the
  artifacts here → verify in NumerixWeave CI. The generator is not yet
  published, so the committed laws are the only form in which they are
  distributed.

**Transitional reality.** Swift–Voce and the five other carriers are
currently *hand-authored to match the emitter output* — each stamped
`# HAND-AUTHORED TRANSITIONAL CARRIER — not machine-generated.` with a matching
manifest entry, and each law's authoritative expression source kept in-tree at
`laws/plasticity/*.yaml`. The MechDSL M0 emitter fully superseding these
hand-authored files (and gaining a kinematic-hardening carrier role) is the
tracked backfill (#641).

## Using a generated law from a material card

A `tifem` material card names a generated law by its registry name in `type` and
writes the law's parameters flat in its `Plastic` block, under the names the law
declares in `generated/_manifest.json`:

```yaml
materials:
  - id: 0
    regions: [0]
    type: SwiftVoce            # registry name of the generated law
    Physical: {rho: 7800.0, cp: 460.0, taylor_quinney: 0.0}
    Elastic: {E: 200.0e9, nu: 0.3}
    Plastic:                   # SwiftVoce's manifest names
      sigma0: 300.0e6          # required
      Q_inf: 150.0e6           # required
      b: 12.0                  # required
      K: 400.0e6               # optional (default 0: pure Voce)
      n: 0.4
      p0: 2.0e-3
```

No per-law schema class is involved. The card is checked against the law's
registry entry through `ticonstit.registry.check_plasticity_parameters`:

- an unknown `type` fails with the list of generated and typed laws;
- a missing required name, an undeclared name, a bool or non-number, and a NaN or
  infinite value each fail with the law's declared `required` / `optional` names;
- value ranges are not checked here, because the manifest declares no bounds.
  A law whose spec in `laws/plasticity/*.yaml` lists `constraints` checks them
  when it is built: `JohnsonCookGenerated` rejects `edot_ref <= 0`, `m_JC <= 0`,
  negative `B`, `n_JC` or `C_JC`, and `T_melt <= T_ref`, and refuses non-finite values; its
  deprecated alias `JohnsonCook` (keys `n`, `C`, `m`, `edot0`) inherits the same checks.

The law is then built through the registry like any other: the card route reads
nothing from it except `__init__(params, ti_type)` and `eval_components`. The four
hand-written laws (`JohnsonCook`, `PowerLawModel`, `PowerLawSimp`,
`VoceHardening`) keep their typed `Plastic` blocks unchanged.

What a card can name today, and why:

| Law | From a card | Reason |
|---|---|---|
| `SwiftVoce`, `JohnsonCookGenerated`, `ZerilliArmstrong` | yes | isotropic, scalar parameters |
| `ZerilliArmstrong` with `C4 ≠ 0` | no | rate-coupled `R` with `dR = ∂R/∂p` only: the Newton slope misses `∂R/∂ε̇` |
| `ZerilliArmstrong` with `variant: FCC` | no (BCC only) | a card takes scalar parameters only; `variant` is a string |
| `TabulatedIsotropic` | no | its `table` is not a scalar; the manifest has no parameter types to validate one |
| `ArmstrongFrederick`, `Chaboche` | no | `KinematicHardening_v1` needs per-point backstress state; no `tifem` route stores one |

The card rules live in `ticonstit.plasticity_cards.check_generated_isotropic_card`
(Taichi-free), so `tifem` and `tifft` refuse the same laws with the same reasons.

A `tifem` card that names a generated law runs where a generated-law test covers
it, always in f64 with an isotropic `Elastic` block:

| Route | Admitted | Reference test |
|---|---|---|
| one card, `small_strain`, `quasi_static` / `explicit_dynamic` / `implicit_dynamic` | yes | NumPy J2 radial return on the cube strain (2e-6, the return map's tolerance) |
| one card, `total_lagrangian`, the same three analyses | yes | equivalent typed card (`VoceHardening`, `PowerLawSimp`) to 1e-10 |
| Taylor–Quinney heating (adiabatic `El_Temp` rise, thermal softening) | yes | NumPy radial return at the start-of-step temperature, then `T += QT dp q / (rho cp)` |
| staggered thermal PDE, one card, quasi-static or explicit | yes | typed `JohnsonCook` / `VoceHardening` card with the same formula to 1e-10 |
| several J2 plastic cards (generated and typed), grouped quasi-static and explicit rate-form, small strain and TL | yes | each element against the one-card run of its owner (1e-10), owner-swap margin > 1e-3 |
| thermal PDE with implicit dynamics; several cards with implicit dynamics or the thermal PDE; a non-plastic card beside a generated one | no | no generated-law test (the grouped checked Fourier coupling is verified for `PowerLawModel` only) |
| damage, GTN, EOS, `Behaviour`/`Criterion`, orientation, yield scatter, eigenstrains, `updated_lagrangian`, f32 | no | no generated-law test |

In `tifft` a card's `Plastic` mapping for a generated law is checked the same way.
`SwiftVoce` and `JohnsonCookGenerated` run on the small-strain J2 return map, the
Criterion/Behaviour bricks and finite-strain Hencky (they provide separate
`get_R(p, yield_scale)` and `get_Q(T)` factors); `ZerilliArmstrong`, whose
`R(p, ε̇, T)` is one non-separable function, runs on the small-strain J2 return map
only and is refused elsewhere.

`ZerilliArmstrong` folds its rate and temperature coupling into `R` and returns
`dR = ∂R/∂p` only, so with `C4 ≠ 0` the return map's Newton slope would miss the
`∂R/∂ε̇` term. A card with `C4 ≠ 0` is therefore refused; with `C4 = 0` the flow
stress is rate independent (it still depends on temperature) and the slope is exact.

`JohnsonCookGenerated` carries the parameter-row interface of the hand-written
laws (`PARAM_NAMES`, `make_params`, `default_param_row`, `default_params`,
`eval_components_params`, from `ticonstit.param_rows`); the other generated
carriers do not yet. The card route above does not need it: `tifem` builds
one constitutive object per material. The palettes that pack several parameter
rows into one compiled block (`FullConstitutiveParamPalette`, the GTN palettes,
the generalized GTN hardening wrapper) and the anisotropic blocks do need it, so
they accept the hand-written laws and `JohnsonCookGenerated` only. Adding the
interface to the other carriers belongs to the MechDSL emitter, followed by
regeneration of the committed carriers.

## Demos

Single-point demos in `examples/constit/`
(see its `README.md`):

1. **`01_mechdsl_law_catalog.py`** — discover every generated law through the
   registry (name, `generated` flag, `contract`, `source_hash`) and evaluate the
   Swift–Voce and Johnson–Cook flow curves `R(p)`. Shows the consumption seam end
   to end with no MechDSL/SymPy import.
2. **`02_j2_uniaxial_generated_law.py`** — drive the J2 bricks
   (`elastic_predictor → j2_newton_return → j2_consistent_tangent`) and the
   substepping wrapper with the generated Swift–Voce law along a uniaxial-strain
   ramp; prints the stress / accumulated-plastic-strain history.
3. **`03_single_crystal_orientation.py`** — the FCC crystal-plasticity point
   model on three crystal orientations under one isochoric strain path; reports a
   ~36% flow-stress contrast that a pure isotropic-J2 material could never show.

Run them with `uv run python examples/constit/<name>.py`.

## Related open issues

- **#641** — MechDSL YAML backfill for the five hand-authored carriers (+ a
  kinematic-carrier contract).
- **#642** — crystal-plasticity device port + FEM/FFT pre-integration checklist
  (rotated/cyclic-reversal tangent check, anisotropic `H`, Schmid yield-onset,
  rate/`dt`) before any app wiring.
- **#567** — shared-lib collection for the cross-brick reusable primitives (the
  singular-guard / Newton-core de-duplication).
