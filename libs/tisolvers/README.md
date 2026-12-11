# tisolvers

`tisolvers` is NumerixWeave's Taichi-field solver library. It provides
layout-aware linear, nonlinear, and constrained damage solvers while keeping
physics outside the library boundary.

The canonical package manual is
[`docs/libs/tisolvers/document.md`](https://github.com/NumerixWeave/NumerixWeave/blob/main/docs/libs/tisolvers/document.md).

## Public Areas

- `tisolvers.linear`: CG/PCG, restarted GMRES with Fused and FusedV2 presets, flexible GMRES, BiCGSTAB,
  MINRES, and preconditioners.
- `tisolvers.nonlinear`: Newton-Krylov, L-BFGS, Fletcher-Reeves NCG, Type-II
  Anderson mixer, arc-length (Riks / Crisfield) path following.
- `tisolvers.damage`: FISTA, PDAS-CG, PDAS-VI, hybrid damage solving, and
  diagnostics.
- `tisolvers.eigen`: device-resident symmetric eigenpair solvers (LOBPCG,
  projected Jacobi, and their batched forms).
- `tisolvers.utils.layout.Layout`: scalar/vector/matrix grid layout descriptor.

## Install

Install the beta engine bundle using the [installation guide](../../docs/installation.md).
To add SciPy to that environment, run `pip install "nw-tisolvers[scipy]"`.

SciPy is needed only by `TwoLevelSchwarzPreconditioner`,
`SparseA1Operator.assemble` and `tisolvers.nonlinear.lbfgsb_reference`; without
it they raise `ImportError` with the install command. `import tisolvers` does
not need it.

## Design Boundary

`tisolvers` does not import `ticonstit`, `tifem`, `tifft`, or any other
workspace member. Applications inject operators and objectives as callables.

## Test

```bash
uv run pytest libs/tisolvers/tests -x
```
