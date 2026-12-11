# tifft Data Types and Symbols

| Term | Code identifiers | Meaning |
|---|---|---|
| Simulation config | `SimConfig` | Root Pydantic model. |
| Grid | `GridConfig`, `grid.dims` | Structured FFT grid. |
| Microstructure | `MicrostructureConfig`, phase array | Voxel phase assignment. |
| FFT backend | `FFTBackend.backend_name` | `pytorch`, `cufft`, or `taichi_f64`. |
| Green operator | `GOps`, `Frequencies` | Fourier-space operator machinery. |
| Macro loading | `LoadingConfig`, `LoadingComponentEntry` | Macro strain component schedule. |
| Damage solver | `DamageSolverConfig`, `PFFSubSolver` | Optional phase-field damage solve path. |
| Bridge | `SimDataBridge` | Adapter from older SimManager stack to strategy callables. |
| Step result | `StepResult` | Strategy result yielded during `run()`. |
| Manifest | `manifest.json` | JSON summary written after run. |
