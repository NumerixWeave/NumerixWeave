# tisolvers Units, Layouts, and Numerical Conventions

`tisolvers` is unit-agnostic. Units and physical frames are owned by callers.

## Layout

- `ndim` must be 1, 2, or 3 for `Layout.axes()`.
- `dims` length should match `ndim`.
- `kind` is `scalar`, `vector`, or `matrix`.
- `vec_dim` applies when `kind == "vector"`.
- `mat_dim` applies when `kind == "matrix"`.

## Precision

- Linear and nonlinear bases default to `ti.f64`.
- Damage solvers default to `ti.f32` for large GPU damage fields, while
  reductions use `ti.f64` accumulators (the field dtype on Metal and Vulkan,
  which have no `f64`).
- `NewtonKrylov` takes `dtype=None` by default and follows the active
  `default_fp`.
- Reduction mode is `pairwise` or `kahan`.

## Operator Convention

Matrix-free operators use `y = A x`. Preconditioners use `z = M^{-1} r`;
metric-aware preconditioners may also provide `mz = M x`.
