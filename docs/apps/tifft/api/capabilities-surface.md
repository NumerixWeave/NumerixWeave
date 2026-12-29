# tifft Capability Surface

The NW_Studio GUI lives in a separate Tauri repository and never
imports tifft. Everything it can show or offer arrives over the installed
`nw-capabilities` service, which loads the tifft provider through the
entry point declared in `apps/tifft/pyproject.toml`:

```toml
[project.entry-points."numerixweave.capability_providers"]
tifft = "tifft_capability_descriptor:registration"
```

Discovery reads only the import-light descriptor in
`apps/tifft/src/tifft_capability_descriptor/`; the application, Taichi, and
Torch are imported only when the host selects the provider.

## What the service publishes

| Endpoint | Provider method | Source |
|---|---|---|
| `/api/apps/tifft/manifest` | `manifest()` | `capabilities/provider.py` |
| `/api/apps/tifft/schemas` | `schemas()` | generated from `SimConfig` |
| `/api/apps/tifft/presentation` | `authoring_profile()` | `capabilities/authoring.py` |
| `/api/apps/tifft/catalogs` | `catalogs()` | `capabilities/catalogs.py` |
| `/api/apps/tifft/templates` | `templates()` | discovered from `examples/fft/demos/` |
| `/api/apps/tifft/operations` | `operations()` | `capabilities/operations.py` |
| `/api/apps/tifft/documents/*` | parse / evaluate / normalize / render / migrate | `capabilities/documents.py` |
| `/api/apps/tifft/run-options` | `run_options()` | `capabilities/runs.py` |
| `/api/runs/*` | `prepare_run()` | `capabilities/runs.py` |

Only one of these tracks the schema automatically.

**The schema bundle is generated.** `schema_bundle()` calls
`SimConfig.model_json_schema(mode="validation")`, so any new Pydantic field
appears in `/schemas` the moment it lands, with its type, default, and
constraints.

**The authoring profile and the catalogs are hand-written.** The guided pages
list document pointers explicitly, and each enumerated choice is a curated
catalog entry carrying a label, a description, a support maturity, an
availability flag, and source evidence. A new field is therefore *visible* in
the schema but *unreachable* in the guided UI until it is added to these two
files. Adding a knob to `SimConfig` is not the whole job.

`apps/tifft/tests/capabilities/test_authoring.py` keeps the two in step:

- every catalog is pinned. Catalogs backed by a schema literal must equal its
  allowed values exactly; `tifft.material.types` (a free string in the schema)
  must name only types the `MaterialFactory` dispatches and must include every
  registered small-strain plasticity law; `tifft.output.fields` must name only
  keys `SimDataBridge.field_provider` returns;
- every guided and expert field pointer must resolve to a field of the
  generated schema, and the expert view must cover every top-level section.

It does not check that a schema field *has* an authoring field: a new knob is
still invisible in the guided pages until it is added there. A new field also needs a name
in `capabilities/field_titles.py`, and a new demo a title in `DEMO_TITLES` of
`capabilities/catalogs.py`; a test fails without them. The label of a field on a guided page is
its name in the schema.

**The questions of the physics page are hand-written too**, in
`capabilities/guided_setup.py`, with the answers that lead to each demo workflow.
Every demo needs either answers or a reason for having none, and no combination of
answers may lead to two demos. What a workflow sets (`identity`) and suggests
(`starting_values`) is read from its demo document.
`apps/tifft/tests/capabilities/test_guided_setup.py` fails for a new demo without an
entry; until it has one, the service lists its workflow with a general reason.

## Catalogs

| Catalog id | Backing field |
|---|---|
| `tifft.loading.controls` | `loading.control` |
| `tifft.loading.schedules` | `loading.schedule` |
| `tifft.microstructure.types` | `microstructure.type` |
| `tifft.physics.formulations` | `physics.mechanics.formulation` |
| `tifft.damage.models` | `physics.damage.model` |
| `tifft.damage.couplings` | `physics.damage.coupling` |
| `tifft.material.types` | `materials[].type` (finite-strain laws plus every registered small-strain EVP plasticity law) |
| `tifft.fft.backends` | `solver.fft.backend` |
| `tifft.fft.schemes` | `solver.fft.mechanical_scheme` |
| `tifft.fft.phase-field-schemes` | `solver.fft.phase_field_scheme` |
| `tifft.fft.nyquist` | `solver.fft.nyquist` |
| `tifft.solver.mechanical.linear` | `solver.mechanical.linear_solver` |
| `tifft.solver.preconditioners` | `solver.mechanical.preconditioner` |
| `tifft.solver.mechanical.composite-jacobian` | `solver.mechanical.composite_jacobian_policy` |
| `tifft.solver.mechanical.nk-eta` | `solver.mechanical.nk_eta_choice` |
| `tifft.pf.types` | `materials[].PF_model.pf_type` |
| `tifft.pf.material-families` | `materials[].PF_model.params.model` (incl. the yarn transverse cohesive plane `smeared_cohesive` + `yarn_cohesive`) |
| `tifft.composite.pf-families` | `composite_boxel.pf.model` |
| `tifft.pf.mechanical-degradations` | `materials[].PF_model.mechanical_degradation` |
| `tifft.output.formats` | `output.format` |
| `tifft.output.fields` | `output.fields` |

The damage solver block (`solver.damage`, including every `phi_solver` knob:
`type`, `rtol`, `maxiter`, `atol_state`, `dtol`, `active_frac_cap`, `stop_units`,
`inner_maxiter`, `inner_rtol`, `inner_atol`, `warmup_iters`, the Lipschitz policy)
is NOT cataloged: the authoring profile exposes it as one schema-driven
`field-group` (`/solver/damage`, `capabilities/authoring.py`), so the GUI renders
the sub-schema generically — enumerated fields such as `phi_solver.type` and
`phi_solver.stop_units` become selects straight from the generated schema. A new
`PhiSolverConfig` field is therefore reachable in Studio without touching the
catalogs; the semantics live in
[config-reference.md](config-reference.md#solverdamagephi_solver-phisolverconfig).

A catalog entry is allowed to be present and unavailable. That is how the
surface stays honest about values the schema accepts but the runtime refuses —
`loading.control` values `stress`, `mixed`, and `displacement`,
`microstructure.type: order_parameter_voxel`, `damage.model: GTN`, and
`damage.coupling: monolithic` are all published with `available: false` and a
reason.

`tifft.pf.types` and `tifft.pf.mechanical-degradations` are a subtler case: the
`modal_amor` entry in each is *available*, but acceptance is a matched-pair
property that neither value can decide alone. Each entry's description says so,
and `documents/evaluate` returns the validator's own message when the pair is
broken. See [config-reference.md](config-reference.md#modal_amor-is-a-matched-pair).

## Manifest capabilities

Beyond the core document capabilities, the tifft manifest declares:

| Capability | State |
|---|---|
| `voxel.inspect` | available (beta) — inspect a `.npz` voxel archive |
| `run.execute` | available |
| `phase_field.anisotropic_ell` | available (experimental) — `materials[].PF_model.params.ell_axes` |
| `phase_field.frozen_damage` | available (experimental) — `physics.damage.frozen` |
| `mechanics.anderson_fixed_point` | available (experimental) — Anderson-accelerated reference-medium fixed point for the mechanical solve |
| `parallel.x_slab` | available (experimental) — `parallel.decomposition: x_slab`, run by `python -m tifft.parallel`, also with yarn crack planes and fiber rupture; the local run of the service starts one process and cannot run it |
| `phase_field.composite_bulk_pf` | available (experimental) — bulk phase field on pure and pair composite boxels beside the interface CZM |
| `solver.variational_energy` | available (experimental) — incremental-energy route on composite boxel lattices |
| `phase_field.coupled_corrections` | available (experimental) — fixed-strain reduced cohesive and fiber damage corrections between stagger passes |
| `phase_field.fiber_rupture` | available (experimental) — tensile fiber-rupture plane inside a yarn material |
| `phase_field.a1_latch_monotone` | available (experimental) — `physics.damage.a1_latch: monotone` |
| `phase_field.composite_smeared_cohesive` | available (experimental) — `composite_boxel.pf.model: smeared_cohesive`, catalog `tifft.composite.pf-families`, authoring fields `/composite_boxel/pf/{model,sigma_n}` |
| `phase_field.yarn_cohesive` | available (experimental) — `materials[].PF_model.params.model: smeared_cohesive` + `yarn_cohesive` block, catalog `tifft.pf.material-families`, authoring fields `/materials/0/PF_model/params/{model,yarn_cohesive/normal,yarn_cohesive/sigma_n,yarn_cohesive/crack_spacing}`; the blocks travel in the exported JSON schema (`YarnCohesiveParams`) |

`phase_field.anisotropic_ell` is wired through the YAML deck: the manager calls
`SimData.enable_anisotropic_pf_ell` from the materials' `ell_axes` (one
grid-wide ratio; see
[config-reference.md](config-reference.md#ell_axes-per-axis-regularization-length)).

## Scope decisions

### Catalogs carry document grammar only

The provider publishes only values that are `SimConfig` fields; it defines no
solver presets. A reusable starting point is a template: every
`config*.yaml` under `examples/fft/demos/*/` is discovered as one, with no
allowlist.

### Grid spacing and voxel inspection

`grid.spacing` accepts a scalar or `(dx, dy, dz)` and is an essential authoring
field (`/grid/spacing`). A `.npz` voxel archive does not store spacing, so
`voxel.inspect` returns `spacing: null` with a fact that points to
`grid.spacing` in the document.

## Related

- [config-reference.md](config-reference.md) — the fields behind these catalogs.
- [../workflows/providers.md](../workflows/providers.md) — the in-process
  override callables, which are a different surface from this one.
- `docs/capabilities/studio-setup.md` — installing and running the service.
