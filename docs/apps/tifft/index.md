# tifft Documentation

<img src="assets/logo.webp" alt="tiFFT logo" class="nw-pkg-logo">

This page is the entry point of the tifft documentation. The package manual is
[document.md](document.md).

Use these pages as navigation:

- [Package manual](document.md)
- [Public API](api/public-api.md)
- [Configuration reference](api/config-reference.md)
- [Capability surface](api/capabilities-surface.md)
- [API stability](api/stability.md)
- [Architecture overview](architecture/overview.md)
- [Entry points](workflows/entrypoints.md)
- [Provider callables](workflows/providers.md)
- [Four-phase composite boxels](workflows/four_phase_composite_boxels.md)
- [Four-phase composite boxels (finite strain)](workflows/four_phase_composite_boxels_finite_strain.md)
- [Validation map](validation/verification-map.md)
- [Glossary](glossary/data-types-and-symbols.md)

## Backends

tifft runs Taichi on CPU and CUDA. It is **not supported on Apple Metal** (lesson L251; f64-only finite-strain paths): `UnifiedSimManager` raises `UnsupportedBackendError` on a Metal runtime, and the capability provider refuses `TI_BACKEND=metal`. The torch MPS FFT device (`optimization.torch_device`) is a separate setting. See [backend and precision support](../backend_support.md).
