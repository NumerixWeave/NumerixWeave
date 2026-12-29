# Supported physics matrix (tifem `SolveStrategyOrchestrator`)

This document is the **single source of truth** for which
`(analysis_type × damage.model)` physics combinations the tifem
`UnifiedSimManager` accepts. It enumerates the full Cartesian product of the
two schema enums and marks each cell `supported`, `orchestrator-rejected`, or
`warns`.

The authority for *supported* combinations is the
`SolveStrategyOrchestrator._STRATEGY_MAP` dictionary in
[`apps/tifem/src/tifem/Sim_managers/strategies/__init__.py`](../src/tifem/Sim_managers/strategies/__init__.py).
Per design decision C (post-#553) the schema does **not** gate physics combos;
the orchestrator's `create()` early-error is the sole combo gate, and this
document is its prose mirror. The
`SUPPORTED-KEYS` block below is kept in lock-step with `_STRATEGY_MAP`.
If you add or remove a supported combination, update **both** the table and the
`SUPPORTED-KEYS` block in this file.

## Axes

- **`analysis_type`** (schema: `physics.mechanics.analysis_type`,
  `Literal["quasi_static", "explicit_dynamic", "implicit_dynamic"]`).
- **`damage.model`** (schema: `physics.damage.model`,
  `Literal["phase_field", "gtn", "none"]`, default `"none"`). The orchestrator
  treats `damage.model == "none"` *and* `damage.enabled == False` identically:
  both collapse to the Python `None` no-damage key. In this document the
  no-damage column / key is written `none`.

> Thermal coupling is an orthogonal axis: whenever `physics.thermal.enabled`
> is true the orchestrator routes to `StaggeredMultiPhysicsStrategy`
> *regardless* of the cell below, so the matrix describes the
> no-thermal dispatch only.

## Legend

- **supported** — present in `_STRATEGY_MAP`; `create()` returns a strategy.
- **orchestrator-rejected** — absent from `_STRATEGY_MAP`; `create()` raises
  `ValueError("Unsupported physics combination: …")`.
- **warns** — accepted, but emits a `UserWarning` for a suspicious-but-legal
  configuration. (No cell is currently `warns`; the status exists for future
  rows such as the GTN-with-implicit-solver advisory.)

## Matrix

| `analysis_type` \ `damage.model` | `none` | `phase_field` | `gtn` |
|---|---|---|---|
| `quasi_static`     | supported | supported | supported |
| `explicit_dynamic` | supported | supported | supported |
| `implicit_dynamic` | supported | **orchestrator-rejected** | **orchestrator-rejected** |

**7 supported / 2 orchestrator-rejected.**

> `(quasi_static, phase_field)` with `physics.coupling_mode: monolithic` (experimental) is
> served by `QuasiStaticMonolithicStrategy`.
> `(quasi_static, gtn)` is served by `QuasiStaticGTNStrategy`.
> `(implicit_dynamic, gtn)` and `(implicit_dynamic, phase_field)` are rejected
> by the orchestrator: a Newmark inner loop with inertial GTN needs separate
> verification that `ImplicitDynamicStrategy` archives the GTN history
> correctly.

### What the classical GTN routes do

- **Hardening.** With `GTN.update_flag: implicit` the flow stress of a step is that of its end,
  as in the J2 routes; a bar without voids gives the J2 stress at any step size. The porosity
  in the matrix work, the void growth and the strain nucleation use the start of the step, and
  so does the temperature. Their error is proportional to the step size: halve the step to see
  how large it is.
- **Coalesced points** (`f*` at its failure value `0.9/q1`). On the implicit routes they keep
  flowing on the yield surface of that porosity, so they carry at most a tenth of the flow
  stress. From there the strength falls linearly to almost nothing over the plastic strain
  `GTN.coalescence_drop_strain` (default 0.05). A step uses the strength at its start, so the
  strength lags by about one step. The output field `gtn_strength` is the remaining share (1
  before coalescence, 1e-5 at the end of the drop). The continuum tangent of the element dump
  shows such a point with its elastic stiffness. Coalesced points are not failures and the step is accepted. On
  `explicit_dynamic` they are removed: their nodal forces are ramped to zero
  (`damage.ramp_window`), together with the other points of an element that is deleted, and none
  of them takes another constitutive update; `coalescence_drop_strain` has no effect. The generalized GTN
  laws refuse a value other than the default.
- **Failed local returns.** A `quasi_static` step is not accepted when a return failed at a
  Gauss point of the state the solve ended on. It is then cut (`solver.time.cutback`), or the
  run stops when cut-back is off. `solve_static` reports it as not converged, with status
  `material_failure`. With several material cards a failure at any iterate rejects the
  attempt. With the heat equation, `implicit_dynamic` and the quasi-static thermal stagger
  follow the same rule. `explicit_dynamic` first repeats a failed return in up to 64 sub-steps
  at the Gauss point. If that fails too, a run with one GTN card stops, and the error names the
  element, the Gauss point and the reason. With several cards the step is rejected; it is cut
  with `solver.time.cutback`, else the run stops. A coalesced or deleted point is not a failed return.
- **Search for the state.** Where Newton does not solve a return, the law can search for the state
  (falling tables and very small initial strengths; see the ticonstit document). The log holds the
  number of such returns at the end of the run, and how many of them jumped over a drop of the
  strength.

## Machine-readable supported-keys block

The fenced block between the `SUPPORTED-KEYS-BEGIN`/`SUPPORTED-KEYS-END` HTML
comment markers is the machine-readable contract parsed by the doc↔map
equality test. Format rules:

- One supported key per line.
- Each line is `analysis_type, damage` — exactly the analysis type, a comma,
  a single space, then the damage model.
- The literal `none` denotes the Python `None` no-damage key.
- Blank lines and lines inside the fence that are *only* a comment (`# …`) are
  ignored by the parser; everything else must be a valid key line.
- The set of key lines here must equal `_STRATEGY_MAP.keys()` exactly.

<!-- SUPPORTED-KEYS-BEGIN -->
```text
# (analysis_type, damage) — `none` == the Python None no-damage key.
quasi_static, none
quasi_static, phase_field
quasi_static, gtn
explicit_dynamic, none
explicit_dynamic, phase_field
explicit_dynamic, gtn
implicit_dynamic, none
```
<!-- SUPPORTED-KEYS-END -->
