# tisolvers Documentation

<img src="assets/logo.webp" alt="tiSolvers logo" class="nw-pkg-logo">

This page is the entry point of the tisolvers documentation. The package
manual is [document.md](document.md).

Use these pages as navigation:

- [Package manual](document.md)
- [Public API](api/public-api.md)
- [Flexible GMRES](fgmres.md)
- [Sparse direct solve (experimental)](sparse_direct.md)
- [Arc-length path following (Riks / Crisfield)](arc_length.md)
- [Block systems and bounded Newton (experimental)](block_newton.md)
- [API stability](api/stability.md)
- [Architecture overview](architecture/overview.md)
- [Entry points](workflows/entrypoints.md)
- [Validation map](validation/verification-map.md)
- [Glossary](glossary/data-types-and-symbols.md)

## Backends

On Apple Metal (experimental, f32 only) CG, MINRES, GMRES, L-BFGS-box and NewtonKrylov are covered; BiCGSTAB, AMG/Schwarz setup and the f64-only eigen family are not. In f32 use `rtol >= 1e-5` (`1e-4` for MINRES/GMRES). `NewtonKrylov` takes `dtype` from the active `default_fp` and scales its default finite-difference step to the dtype. The beta's macOS arm64 NW_Engine wheel is CPU only, so Metal is not available with it. See [backend and precision support](../backend_support.md).
