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

- `tisolvers.utils.collective` (`ReductionProvider`, `SERIAL_REDUCTIONS`,
  `DistributedReductionsUnsupported`) and the keyword-only `reductions=` parameter of the
  solver constructors — the seam that sums a distributed solve's inner products across
  ranks. Only `MINRESSolver` with the identity preconditioner accepts a provider spanning
  more than one rank; every other solver refuses one at construction. See
  [Distributed reductions](../reduction-provider.md).

## Internal

- Leading-underscore kernels and helper fields.
- `ti.FieldsBuilder` placement details.
- Temporary work fields and reduction workspaces.

## Dependency Surface

`libs/tisolvers` declares one runtime dependency, `numpy`. It uses Taichi but
does not declare it (`INV-DG-6`): the Taichi backend, NW_Engine (`nw-engine`),
comes from the `numerixweave-engine` bundle.
SciPy is the optional extra `nw-tisolvers[scipy]`
(`pip install "nw-tisolvers[scipy]"`): `TwoLevelSchwarzPreconditioner` and
`SparseA1Operator.assemble` import it when they need it, and
`tisolvers.nonlinear.lbfgsb_reference` imports it at module import. Without
SciPy those raise `ImportError` naming the extra; `import tisolvers` works
without it. It must not import `ticonstit`, `tifem`, `tifft`, or any other
workspace member.
