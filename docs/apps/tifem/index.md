---
title: "tifem Documentation"
format:
  html:
    toc: true
    toc-depth: 2
---

# tifem Documentation

<img src="assets/logo.webp" alt="tiFEM logo" class="nw-pkg-logo">

This page is the entry point of the tifem documentation. The package manual is
[document.md](document.md).

Use these pages as navigation:

- [Package manual](document.md)
- [API stability](api/stability.md)
- [Flexible GMRES mechanical solves](api/fgmres.md)
- [Architecture overview](architecture/overview.md)
- [Entry points](workflows/entrypoints.md)
- [Capability-service and Studio setup](../capabilities/studio-setup.md)
- [FEM demo reference](workflows/fem-demos.md)
- [Validation map](validation/verification-map.md)
- [Glossary](glossary/data-types-and-symbols.md)

Where a page and the code disagree, `apps/tifem/src/tifem`, `apps/tifem/tests`,
the capability provider and the examples are the authority.

## Backends

tifem runs on CPU and CUDA. It is **not supported on Apple Metal**: `UnifiedSimManager` raises `UnsupportedBackendError` on a Metal runtime, and the capability provider refuses `TI_BACKEND=metal`. On macOS use `TI_BACKEND=cpu`. See [backend and precision support](../backend_support.md).
