# tifem Artifacts and File Formats

| Artifact | Path pattern | Format | Producer/consumer |
|---|---|---|---|
| Simulation config | `*.yaml`, examples under `examples/fem/demos/*` | YAML | Loaded by `ConfigLoader` into `SimConfig`. |
| Mesh input | `*.msh`, `*.inp`, generated mesh scripts | Mesh-specific | Loaded through `MeshFactory` and mesh classes. |
| FastDump manifest | `<dump_dir>/manifest.json` | JSON | Required by `tifem-to-vtu`. |
| FastDump field payloads | `<dump_dir>/*` | Binary/array payloads as declared by manifest | Produced by strategy output paths; consumed by VTU assembly. |
| VTU files | `<out_dir>/*.vtu` | VTK XML unstructured grid | Written by `VTUAssembler`. |
| PVD files | `<out_dir>/*.pvd` | VTK collection XML | Written for time-series viewing. |
| Solver diagnostics | user-configured CSV paths | CSV | Optional debug output from configured solver diagnostics. |
