# tifem API Stability

See [../document.md](../document.md) for the package manual.

## Public

- `tifem.Sim_managers.unified_manager.UnifiedSimManager`
- `tifem.Sim_managers.config.loader.ConfigLoader`
- `tifem.Sim_managers.config.schema.SimConfig` and nested Pydantic models
- `tifem-to-vtu`

These are the supported entry points for current examples, tests, and user
workflows.

## Semi-public

- `tifem.Sim_managers.factories.*`
- `tifem.Sim_managers.strategies.*`
- `tifem.fe_operators.*`
- `tifem.bc_loads.*`
- `tifem.IOPost.AssembleVTU.VTUAssembler` — deprecated compatibility re-export; the
  implementation now lives in `tiprpo.post` (`from tiprpo.post import
  SPRMethod, VTUAssembler`). The `tifem.IOPost.AssembleVTU` import path still
  resolves.

These are tested and used by package internals, examples, and integration
tests, but may change as the unified manager stabilizes.

## Experimental

Reachable from a config and covered by config-to-manager tests, but without an
admission-rule reference test and outside the release gate: these may change or
be removed in any minor release without a deprecation period (`INV-EXP-*` in
`INVARIANTS.md`). Each one needs the top-level `allow_experimental: true`; a run
that uses one warns once and writes `run_metadata.json` (with
`experimental_options`) to `output.directory`.

| Config path | Experimental part |
|---|---|
| `materials[].PF_model.deviatoric_spall_closure` | value `crack_normal` (fixed smeared-crack spall closure; explicit TL phase-field route only) |
| `materials[].PF_model.pf_type`, `physics.damage.pf_type` | values `spectral`, `modal_amor` (tension/compression split drives; quasi-static small-strain degraded-elastic route only, see `../workflows/phase-field-families.md`) |
| `materials[].PF_model.mechanical_degradation` | values `spectral`, `modal_amor` (split stress and tangent; same route) |
| `materials[].PF_model.params.dev_degradation_beta` | whole field (second degradation of the modal-Amor traceless modes) |
| `solver.damage.phi_solver.type` | value `hybrid` (`HybridDamageSolver`; factory-supported, no smoke-demo gate) |
| `solver.thermal.type` | value `implicit_mcv` (Maxwell-Cattaneo-Vernotte hyperbolic heat transport; numerics not yet backed by a reference test) |
| `composite_boxel` | whole block (composite boxels with a Chen 2021 cohesive interface on tiprpo voxel HEX8 meshes; quasi-static small strain, full HEX8, f64; see `../workflows/composite-boxel-interface.md`) |

The capability provider derives maturity from these markers: the `thermal_mcv`
workflow and the `phi_solver.type = hybrid` constraint entries carry maturity
`experimental`, and a workflow seed that selects a marked value also sets
`allow_experimental: true`.

tifem has no separate config reference page; this table is the flag for each
experimental field.

## Internal

- Leading-underscore helper kernels and modules.

## Dependency Surface

`apps/tifem` may consume workspace libraries (`ticonstit`, `tisolvers`,
`tiprpo`, `nw_capabilities`) and third-party runtime dependencies declared in
`apps/tifem/pyproject.toml`. It must not import another app or any bundle.
