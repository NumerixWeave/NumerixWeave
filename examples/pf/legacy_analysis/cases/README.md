# Legacy tipf Cases

These are the simulation cases that came with the upstream CEmM2 / FD_PF
phase-field code. Until 2026-09-30 they lived in `apps/tipf/Cases/`.
They are kept for provenance and as migrator input. They are not demos, and
no test or demo sweep runs them.

## Contents

- `Case_1.yaml` .. `Case_57.yaml`: legacy flat-key case files (one key per
  parameter, `Boundary_conditions` as a single string, typo'd keys such as
  `Newton_norm_tolarence`). The current `SimConfig` loader rejects them.
- `Dictionary.yaml`: the template the upstream case generator expanded into
  individual cases.

`examples/pf/demos/01a`/`01b` derive from `Case_1.yaml`, and `02a`/`02b`
derive from `Case_18.yaml`.

## Migrating a case

`tools/migrate_tipf_case.py` converts a legacy case to a schema-v2 `SimConfig`
YAML and validates the result:

```bash
uv run python tools/migrate_tipf_case.py \
    examples/pf/legacy_analysis/cases/Case_1.yaml /tmp/case_1.yaml
```

Keys with no `SimConfig` analog (`time_factor`, `length_factor`,
`energy_factor`, `showFrameFrequency`, `load_simulation`) are dropped with a
warning. Pass `-v` to see how each key is mapped. The migrator is a
human-supervised aid, not a CI gate. Review the output before you run it.
