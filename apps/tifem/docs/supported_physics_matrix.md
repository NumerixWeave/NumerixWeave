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

> `(quasi_static, gtn)` is served by `QuasiStaticGTNStrategy`.
> `(implicit_dynamic, gtn)` and `(implicit_dynamic, phase_field)` are rejected
> by the orchestrator: a Newmark inner loop with inertial GTN needs separate
> verification that `ImplicitDynamicStrategy` archives the GTN history
> correctly.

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
