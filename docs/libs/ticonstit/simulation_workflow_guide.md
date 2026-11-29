# ticonstit Consumer Workflow Guide

This page is intentionally minimal because complete simulations belong to
consumer apps (`tifem`, `tifft`, `tipf`) rather than to `ticonstit`.

Use the current package manual instead:

- [document.md](document.md)
- [examples.md](examples.md)

Current boundary:

- `ticonstit` provides point-wise material objects and local constitutive
  functions.
- Consumers provide mesh/grid storage, quadrature loops, boundary conditions,
  global residual/tangent assembly, nonlinear/linear solvers, and time stepping.
- Consumers should import from `ticonstit.*`, not legacy
  `constitutive_laws.*` paths.
