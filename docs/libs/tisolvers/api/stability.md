# tisolvers API Stability

## Public

- Symbols exported by `tisolvers.linear.__all__`
- Symbols exported by `tisolvers.nonlinear.__all__`
- Symbols exported by `tisolvers.damage.__all__`
- Symbols exported by `tisolvers.eigen.__all__`
- `tisolvers.utils.layout.Layout`
- `tisolvers.check_dependencies`

## Semi-public

- Concrete solver diagnostics dictionaries.
- Preconditioner `assemble`, `apply_metric`, and `apply_and_rz` extension hooks.
- Solver factory expectations in consuming apps.

## Experimental

Library classes have no config of their own; these are experimental (no
admission-rule reference test, may change or be removed in any minor release
without a deprecation period; `INV-EXP-*` in `INVARIANTS.md`):

- `tisolvers.linear.gmres_fast.GMRESSolverFast` — per-coefficient MGS GMRES
  variant, not exported from `tisolvers.linear`. No application config selects
  it and no application imports it; only the GMRES unit tests exercise it. Use
  `GMRESSolver` for the public API.

## Internal

- Leading-underscore kernels and helper fields.
- `ti.FieldsBuilder` placement details.
- Temporary work fields and reduction workspaces.

## Dependency Surface

`libs/tisolvers` declares two runtime dependencies, `taichi` and `numpy`.
SciPy is the optional extra `nw-tisolvers[scipy]`
(`pip install "nw-tisolvers[scipy]"`): `TwoLevelSchwarzPreconditioner` and
`SparseA1Operator.assemble` import it when they need it, and
`tisolvers.nonlinear.lbfgsb_reference` imports it at module import. Without
SciPy those raise `ImportError` naming the extra; `import tisolvers` works
without it. It must not import `ticonstit`, `tifem`, `tifft`, or any other
workspace member.
