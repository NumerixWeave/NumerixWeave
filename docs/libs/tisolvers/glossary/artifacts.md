# tisolvers Artifacts and File Formats

`tisolvers` does not define persistent package-owned file formats.

| Artifact | Format | Owner |
|---|---|---|
| Solver workspace | Taichi fields | `tisolvers` |
| Caller operator/RHS/objective | Taichi kernels and fields | consuming app/library |
| Solver diagnostics | Python dictionaries | `tisolvers` and caller |
| CSV/output files | CSV or app-specific files | consuming app, not `tisolvers` |
