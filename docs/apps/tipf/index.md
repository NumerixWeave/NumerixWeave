# tipf Documentation

<img src="assets/logo.webp" alt="tiPF logo" class="nw-pkg-logo">

`tipf` is the phase-field application member. Its public surface is the
validated `SimConfig` YAML shape, the `UnifiedSimManager` assembly path, the
model registry under `tipf.Models.registry`, and the debug toolkit exposed by
`python -m tipf.debug`.

Use these pages as navigation:

- [Package manual](document.md)
- [Config reference](api/config-reference.md)
- [Models registry](api/models-registry.md)
- [Strategy and integrator selection](workflows/strategies-integrators.md)
- [Mechanical coupling](workflows/mechanical-coupling.md)
- [Debug toolkit](workflows/debug-toolkit.md)
- [Validation map](validation/verification-map.md)

The examples live under `examples/pf/`, not under the app package.

## Backends

On Apple Metal tipf is **experimental and f32 only**: `explicit_fd` and `imex_fd` run, `implicit_fd` is refused. The demo `run.py` files select f32 on `TI_BACKEND=metal`. `solver.imex.tol` defaults to `1e-8` in f64 and `1e-5` in f32. The beta's macOS arm64 NW_Engine wheel is CPU only, so Metal is not available with it. See [backend and precision support](../backend_support.md).
