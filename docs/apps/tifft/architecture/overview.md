# tifft Architecture Overview

`tifft` is organized around a structured-grid FFT-Galerkin runtime. The active
path starts from `SimConfig`, enters `UnifiedSimManager`, and wires factories,
bridge callables, solvers, FFT backend, Green operator, strategy, and output.

```mermaid
flowchart TD
  Config["SimConfig"] --> Manager["UnifiedSimManager"]
  Manager --> Grid["GridFactory"]
  Manager --> Material["MaterialFactory -> ticonstit"]
  Manager --> Micro["MicrostructureFactory"]
  Manager --> FFT["FFTBackendFactory"]
  Manager --> GOps["OperatorFactory / GOps"]
  Manager --> Solvers["SolverFactory -> tisolvers"]
  Manager --> Bridge["SimDataBridge or overrides"]
  Bridge --> Strategy["MacroStrainStrategy"]
  Strategy --> Output["OutputFactory / manifest / VTI / fastdump"]
  Config --> Caps["capabilities provider -> nw-capabilities"]
```

The source package has 127 Python files. The largest active
subsystem is `Sim_managers`, which owns config, factories, strategies,
precision checks, bridge wiring, and the unified manager. See
[../document.md](../document.md#4-module-inventory).

A second, out-of-band entry path exists alongside the manager: the
`capabilities` subpackage adapts `SimConfig` to the app-neutral
`nw-capabilities` contracts so the Studio GUI can author, validate, and launch
tifft configurations without importing tifft. It reads the same configuration
authority (`ConfigLoader` / `SimConfig`) and owns no parallel model. See
[../api/capabilities-surface.md](../api/capabilities-surface.md).
