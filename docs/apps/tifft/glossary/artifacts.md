# tifft Artifacts and File Formats

| Artifact | Path pattern | Format | Producer/consumer |
|---|---|---|---|
| Simulation config | `*.yaml` | YAML | Loaded by `ConfigLoader` into `SimConfig`. |
| Microstructure | case/config dependent | phase array | Built by `MicrostructureFactory` using tiprpo schema. |
| Manifest | `<output_dir>/manifest.json` | JSON | Written by `UnifiedSimManager._write_manifest`. |
| Per-step chunks | output manager directory | app-specific arrays | Intermediate output before finalization. |
| VTI/PVD | output directory | VTK Image Data / collection XML | Produced when `output.format: vti`. |
| NPZ | output directory | NumPy archive | Produced when configured. |
| Fast dump | `<output_dir>/t{step:06d}/<field>.bin` + `meta.json` | Raw binary + JSON sidecar | Produced when `output.format: fastdump`, by `tiprpo.post.fast_dump.VoxelFieldDumper`. Native dtypes, no post-convert. |
