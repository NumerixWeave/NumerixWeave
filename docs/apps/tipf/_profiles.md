# tipf Profiles

| Profile | Config marker | Current support |
|---|---|---|
| Multiphase KKS | `physics.model: multiphase_kks` | Three phases, one species, explicit/implicit FD paths. |
| Binary Allen-Cahn | `physics.model: binary_allen_cahn` | One scalar order parameter, no species, explicit FD and scalar IMEX comparison. |
| PF handoff producer | `output.handoff: label`, `continuous`, or `both` | Final-state `.npz` handoff for label and continuous channels. |
| PF-to-FFT consumer | `examples/pf/04_grain_structure_to_fft_elasticity/config.yaml` | Consumer-side elasticity config that reads a PF label handoff through `microstructure.type: voxel_file`. |

The schema is strict: top-level and nested config models use `extra="forbid"`
unless a delegated consumer config is explicitly documented as outside
`tipf.SimConfig`.
