# Boundary Conditions (Schema v2)

The config schema and `tipf.bcs` runtime use a **field-keyed** boundary schema:
every model state field owns its own per-face policy and, where the model has
more than one transported field (KKS's `phis` and `c`), its own compiled neighbor-map
topology. This page documents the schema-v2 config shape, per-field runtime
semantics, Dirichlet lifting, total-species conservation, the supported
strategy matrix, and rollback.

## Schema v2 config shape

```yaml
version: "2.0"
bc:
  fields:
    phis:
      x_min: {kind: neumann}
      x_max: {kind: neumann}
      y_min: {kind: dirichlet, value: [1.0]}
      y_max: {kind: dirichlet, value: [0.0]}
      z_min: {kind: periodic}
      z_max: {kind: periodic}
    c:
      x_min: {kind: neumann}
      x_max: {kind: neumann}
      y_min: {kind: neumann}
      y_max: {kind: neumann}
      z_min: {kind: periodic}
      z_max: {kind: periodic}
```

Validated by `tipf.bcs.schema.BCConfig` / `FieldBCConfig` / `FaceBCConfig`
(`apps/tipf/src/tipf/bcs/schema.py`):

- `bc.fields` maps a **model state-field name** (`phis` for both models, plus
  `c` for KKS) to a `FieldBCConfig`.
- Each `FieldBCConfig` names a policy per active face (`x_min`/`x_max`,
  `y_min`/`y_max`, and `z_min`/`z_max` in 3-D only).
- `kind` is one of `periodic`, `neumann` (homogeneous, zero normal
  gradient/flux), or `dirichlet`.
- Dirichlet faces require a non-empty, all-finite `value` vector (one
  component per field component: length 1 for scalars); periodic and Neumann
  faces must **not** carry `value`.
- Periodic faces must occur in matched axis pairs (`x_min` periodic requires
  `x_max` periodic, and vice versa).
- All models use Pydantic's `extra="forbid"`, so a legacy flat `bc.x_min:
  <kind>` document (schema v1) is rejected at validation, never silently
  coerced. `tipf.Sim_managers.config.schema.SimConfig.version` gates on the
  literal `"2.0"`.

`tipf.Sim_managers.config.schema.SimConfig` performs the model- and
dimension-aware completeness checks once the resolved model and grid
dimensionality are known: required field names (per `physics.model`
capabilities), the active face set (2-D configs reject `z_min`/`z_max`), and
any simplex/corner-compatibility constraints. `bcs/schema.py` itself stays
model-agnostic.

## Per-field semantics and the single-map ownership rule

Binary Allen-Cahn has exactly one boundary field, `phis`. KKS has two,
**strictly separated**:

- `phis` — the vector order-parameter field. Its compiled neighbor map backs
  every phase-derived term: gradients, Laplacians, anisotropy, and the
  antitrapping **current** assembly.
- `c` — the concentration field. Its **own, independently compiled** neighbor
  map backs species transport in `compute_c` (both the diffusion divergence
  and the antitrapping current's divergence).

`KKSModel.__init__` (`apps/tipf/src/tipf/Models/kks.py`) binds
`self._phis_map` and `self._c_map` from the compiled `BoundaryPlan` at the
**top** of construction, each guarded by a `try/except KeyError -> raise
ValueError` **before any `ti.field` allocation** — a missing per-field
compiled map is a loud construction-time failure, never a field silently
reading the wrong map's topology (a real regression class; see
[Failure lessons](#failure-lessons-l080-l083) below). `BinaryAllenCahn`
follows the same top-of-`__init__`, pre-allocation-guard pattern for its
single `phis` map (`apps/tipf/src/tipf/Models/binary_ac.py`).

Using the `c` map for phase-derived (`phis`) inputs, or the `phis` map for
species transport, would silently change the physics at a face where the two
fields carry different policies (e.g. `phis: dirichlet` / `c: neumann`) — the
two maps are never interchanged.

## Dirichlet lifting

Nonzero Dirichlet faces are handled by **exact linear lifting**, not a
penalty method or ghost-cell approximation:

- `tipf.bcs.runtime.BoundaryPlan.compile(...)` resolves the per-field
  neighbor maps and face policies from a validated `BCConfig` plus grid
  dimensionality, without allocating any lifting state.
- `BoundaryPlan.bind(fields)` creates one applicator
  (`tipf.bcs.apply.DirichletApplicator`) per field with a Dirichlet face,
  holding only that field's per-face values on the device, and returns a
  `BoundBoundaryPlan`. `.writeback` writes the Dirichlet faces from those
  face values, so an explicit run holds no lifting state at the grid size.
- The full-size lifting state of a field (the prescribed field `g`, zero off
  the Dirichlet faces; the integer free mask; the lift scratch, together
  20 bytes per storage point for a scalar f64 field) is allocated on first
  use by a lifted solve: the first call to `prescribed_field`, `free_mask`,
  `lift_scratch`, `project_free`, `recover` or `lifted_operator` for that
  field allocates all three in one SNode tree. The IMEX and implicit
  integrators make that call while the strategy is built.
  `has_dirichlet(name)` and `lift_state_allocated(name)` ask without
  allocating.
- The solve state used by an integrator/solver is the **homogeneous free
  correction**; `BoundBoundaryPlan.project_free` / `.recover` move between
  the free correction and the full physical field, and `.writeback` /
  `.initial_writeback` / `.final_writeback` write the exact prescribed
  boundary values back onto the physical field at every step boundary. This
  makes the operator seen by the linear/nonlinear solver symmetric,
  positive-definite where the underlying continuous operator is, and free of
  boundary residual leakage.
- `BoundBoundaryPlan.floating_fields()` exposes the allocated floating
  lifting fields (`g`, lift scratch) so
  `UnifiedSimManager._collect_allocated_fields` can register them before
  `assert_precision_invariant()` — they are real device allocations, not
  incidental scratch. Lifting state not yet allocated is not listed.

## Direct Python construction (no string fallback)

`UnifiedSimManager` compiles the plan from `SimConfig.bc` and injects it. A
direct caller of `KKSModel` / `BinaryAllenCahn` must do the same:
`boundary_plan=` is a **required** keyword-only argument, `None` (or any
non-`BoundaryPlan`) raises `TypeError`, and the legacy dictionary key
`Boundary_conditions: "periodic" | "neumann"` is not read. The pre-release
`boundary_plan=None` fallback that synthesized a uniform plan with a
`DeprecationWarning`, and the string-kind normalizer
`tipf.bcs.schema.normalize_field_bc` (also re-exported from
`tipf.Sim_managers.config`), were removed before the first `apps/tipf`
release (no compatibility window remains).

The canonical one-shot recipe, for uniform homogeneous Neumann on a 3-phase /
1-species KKS model in 2-D (Binary passes only `BoundaryFieldSpec("phis", 1)`):

```python
import taichi as ti

from tipf.bcs import BCConfig, FieldBCConfig
from tipf.bcs.runtime import BoundaryPlan
from tipf.grid import grid_2D
from tipf.Models.kks import KKSModel
from tipf.Models.registry import BoundaryFieldSpec

grid = grid_2D(legacy_dict)
specs = (BoundaryFieldSpec("phis", 3), BoundaryFieldSpec("c", 1))
plan = BoundaryPlan.compile(
    BCConfig(fields={s.name: FieldBCConfig.uniform("neumann", 2) for s in specs}),
    specs,
    grid,
    ti.f64,
)
model = KKSModel(legacy_dict, grid, folder, dtype=ti.f64, boundary_plan=plan)
```

- `BCConfig()` with empty `fields` compiles to **uniform periodic** on every
  field, so an all-periodic plan is `BoundaryPlan.compile(BCConfig(), specs,
  grid, dtype)`.
- Mixed or Dirichlet faces use a per-face `FieldBCConfig.model_validate({...})`
  exactly as in the YAML shape above; Dirichlet `value` length must equal the
  spec's component count.
- The plan must be compiled with the **same grid object** handed to the model
  (a foreign grid raises `ValueError` before any field allocation). The model
  binds it (`model.boundary`, a `BoundBoundaryPlan`) and applies the initial
  Dirichlet writeback itself.
- The same holds one level down: `tipf.integrators.IMEXIntegrator` and
  `ImexFDStrategy` take a required `boundary_plan=` **bound** runtime
  (`plan.bind({"phis": field})`, a `BoundBoundaryPlan`) for their scalar
  `phis` solve field; the former `bc="periodic" | "neumann"` /
  `FieldBCConfig` argument is gone. A plan without Dirichlet faces keeps the
  bare Helmholtz operator (no lifting). `ImplicitFDStrategy` accepts an
  optional `BoundBoundaryPlan` and otherwise uses `model.boundary`.
- The tipf test suite's `uniform_boundary_plan` (models) and
  `bound_scalar_plan` (IMEX) fixtures (`apps/tipf/tests/conftest.py`) wrap
  these recipes for tests.

## Total species no-flux (conservative KKS transport)

For KKS, a homogeneous-Neumann `c` face must conserve total species mass
exactly (up to floating-point roundoff), because a phase-field simulation
with a closed, zero-flux domain has no species source or sink. This
requires the **conservative total flux** — diffusion **plus** the
antitrapping current — not a gradient-only stencil:

- `tipf.stencils.divergence.antitrapping_face_divergence_3d_row` (3-D) and
  `antitrapping_face_divergence_2d_row` (2-D) average the node-centered
  antitrapping current onto axis faces, override the antitrapping
  contribution to zero on exterior Neumann faces, and sum with the diffusion
  divergence from the conservative 19-point (3-D) / periodic (2-D)
  variable-coefficient link operator.
- A gradient-only Neumann implementation that omits the antitrapping face
  term is **not** conservative: it silently drops the antitrapping current's
  contribution at the boundary and leaks total species mass (empirically
  ~1e-6 relative per step in the regression that caught this — see
  [Failure lessons](#failure-lessons-l080-l083), lesson on total-flux vs.
  gradient-only Neumann semantics). Both `compute_c` branches (2-D and 3-D)
  route the antitrapping term through the conservative face reconstruction.

## Supported strategy matrix

| `solver.kind` | Strategy | Binary (`phis` only) — 2-D | Binary — 3-D | KKS (`phis`, `c`) — 2-D | KKS — 3-D |
|---|---|:---:|:---:|:---:|:---:|
| `explicit_fd` | `ExplicitFDStrategy` | Supported | Supported | Supported | Supported |
| `implicit_fd` | `ImplicitFDStrategy` (backward-Euler outer Newton-Krylov, `tisolvers`) | Supported | Supported | Supported (phase-implicit / concentration-explicit) | Supported (phase-implicit / concentration-explicit) |
| `imex_fd` | `ImexFDStrategy` (single scalar field, `tisolvers` MINRES/GMRES) | Supported | Supported (uniform / bound scalar boundary; **mixed-BC 3-D IMEX is not supported**) | **NOT SUPPORTED** — vector KKS IMEX is explicitly out of scope | **NOT SUPPORTED** — vector KKS IMEX is explicitly out of scope |

`imex_fd` wires only through a model exposing a scalar `imex_split()`
(single order parameter, uniform or bound scalar boundary policy). KKS's
`phis` is a vector field with a monolithic multiphase reaction/diffusion
coupling; `StrategyFactory` raises an actionable `NotImplementedError`
(`apps/tipf/src/tipf/Sim_managers/factories/strategy_factory.py`) rather than
silently degrading. Use `solver.kind: implicit_fd` or `explicit_fd` for
`multiphase_kks`. See
[Strategy and Integrator Selection](./strategies-integrators.md) for the
integrator/operator-adapter surface.

## Migration and rollback

Convert a legacy flat-key `Case_*.yaml` (archived in
`examples/pf/legacy_analysis/cases/`) or a stale schema-v1
`bc.<face>: <kind>` document to schema v2:

```bash
python tools/migrate_tipf_case.py INPUT OUTPUT
```

- `tools/migrate_tipf_case.py` is a human-supervised migration
  aid, **not** a CI gate. It infers `phis`-only (Binary) or `phis`+`c` (KKS)
  boundary fields from legacy arity and applies the migrated `bc.fields.*`
  policy uniformly per face; legacy Dirichlet/`drichlet` values raise
  `MigrationError` because a flat scalar cannot supply the per-field
  component vectors schema v2 requires — those must be added by hand.
- **INPUT and OUTPUT must be different paths**; the migrator never edits a
  config in place (a hard `INPUT == OUTPUT` error, not a silent overwrite).
- **Schema v2 changed no persistent checkpoint or simulation-output format.**
- Version-2 config documents are **not** silently accepted by pre-migration
  code: `extra="forbid"` on the old flat `BCConfig` and the new nested
  `bc.fields` shape are mutually rejecting, so an accidental mixed rollout
  fails loudly at config validation rather than misinterpreting boundary
  data.

## Failure lessons (L080-L083)

Concrete failure modes discovered while building this feature are recorded
in `.knowledge/lessons/`:

- **L080** — the single-map ownership trap (a field reading the wrong
  compiled neighbor map silently produces stale/wrong transport).
- **L081** — constructor-initialization ordering (per-field map binds must
  run, guarded, before any `ti.field` allocation).
- **L082** — total-flux vs. gradient-only Neumann semantics (the 2-D Neumann
  conservation regression).
- **L083** — the non-constructible vector-KKS IMEX branch.
