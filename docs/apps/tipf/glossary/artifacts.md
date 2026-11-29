# tipf Artifacts

| Artifact | Producer | Consumer |
|---|---|---|
| `results/*.npz` field dump | `OutputConfig.format: npz` or debug dump helpers | Debug inspector, reference comparator, external scripts. |
| `handoff_label.npz` | Final-state handoff label channel | `tiprpo.pre.microstructure.voxel_file` and PF-to-FFT consumer examples. |
| `handoff_continuous.npz` | Final-state continuous handoff channel | `tiprpo.pre.microstructure.order_parameter_voxel`. |
| `*.vti` | VTK image-data output channel | ParaView/VTK tooling. |
| debug snapshot `.npz` | `tipf.debug.field_dumper.dump_state` | `python -m tipf.debug invariants`, `slice`, `compare`. |
