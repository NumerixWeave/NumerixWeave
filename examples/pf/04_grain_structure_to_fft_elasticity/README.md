# Grain Structure to FFT Elasticity

This demo composes two workspace applications at the script layer:

1. `tipf` runs a small three-phase grain-structure problem and emits the
   handoff files.
2. The label handoff is converted into a thin 3-D `voxel_file` archive.
3. `tifft` reads that voxel file through `MicrostructureConfig` and runs a
   one-step small-strain elastic homogenization with per-phase moduli.

The workflow intentionally avoids app-to-app imports in production packages.
Only this example script imports both apps; the data boundary is the tiprpo
voxel format.

Run from the repository root:

```bash
TI_BACKEND=cpu uv run python examples/pf/04_grain_structure_to_fft_elasticity/run.py
```

Main outputs under `examples/pf/04_grain_structure_to_fft_elasticity/results/`:

- `tipf/stage1_tipf_grain_structure/handoff_label.npz`
- `tipf/stage1_tipf_grain_structure/handoff_continuous.npz`
- `tipf/stage1_tipf_grain_structure/stage1_tipf_grain_structure.pvd`
- `tifft_input/microstructure_from_tipf.npz`
- `tifft_elasticity/grain_structure_to_fft_elasticity.pvd`
- `effective_stiffness.json`

The two `.pvd` files reference VTI outputs that can be opened in ParaView.
