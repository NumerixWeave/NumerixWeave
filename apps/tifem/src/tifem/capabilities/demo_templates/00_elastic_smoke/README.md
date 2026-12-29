# Demo 00 — `type: Elastic` smoke test

Smallest possible tifem demo exercising the native `MODEL_TABLE['Elastic']`
route. Linear elastic mild-steel
block (25 mm cube, hex8, 12 x 12 x 12 = 1,728 elements, `meshes/block.inp`)
under a small uniaxial stretch — 0.2 % nominal strain over 5
quasi-static steps. The intent is fast verification, not physics
fidelity: the demo exists to prove that a YAML config with `type: Elastic`
and no `Plastic` sub-block runs end-to-end.

## What this demo demonstrates

- **Native `type: Elastic`.** The route goes straight through
  `ticonstit.Mat_Obj_builder.MODEL_TABLE['Elastic'] = PureElastic`,
  the no-op-plasticity wrapper around `ElasticIsotropic`; no power-law
  model with a sentinel yield stress is involved.
- **No `Plastic` sub-block needed.** The YAML below carries only
  `Elastic`. `build_material_objects` defensively injects empty
  `Plastic` / `Thermal` defaults for `type: Elastic` materials so
  `SM_factory.StressModel.__init__` (which indexes those keys
  unconditionally) does not `KeyError`.
- **No `DeprecationWarning`.** The route emits no warning.

## Material

| Property | Value | Units |
|---|---|---|
| Young's modulus E | 200 | GPa |
| Poisson's ratio ν | 0.29 | — |
| Density ρ | 7850 | kg/m³ |

## Geometry & BCs

- 25 mm cube (`meshes/block.inp`, hex8, 1,728 elements). Generated, not committed: `run.py` builds it on first use, or run `python tools/gen_all_meshes.py --only fem00_block` from the repository root (needs gmsh, the `mesh` extra).
- `bottom` face: `u_z = 0` (z-restraint).
- `top` face: ramp `u_z` from 0 to 5e-5 m over t = 0 → 5 s — that is,
  0.2 % strain across the 0.025 m cube (the displacement is in metres; `mesh.scale_factor` scales the mesh coordinates only).

## Run

From the repository root, or `TI_BACKEND=cpu uv run python run.py` from this
folder:

```bash
TI_BACKEND=cpu uv run python examples/fem/demos/00_elastic_smoke/run.py
```

Optional CUDA / Vulkan via `TI_BACKEND=...` (tifem is not supported on Apple Metal).

`run.py` resolves `mesh.file` against this folder, so the command works from
any directory. `output.directory` resolves against the directory you run from.

Output lands under `results/sim00_elastic_smoke/`: raw binary step dumps
(`X0.bin`, `conn.bin`, `types.bin` for mesh; per-step field binaries) plus
a `manifest.json` run manifest. Post-process with `VTUAssembler` to produce
ParaView-compatible VTU files.

## Expected behaviour

- 5 Newton steps total. Each step's residual converges in 1–2 Newton
  iterations because the load is purely elastic and the consistent
  tangent equals the elastic stiffness (PureElastic contributes zero to
  the plastic correction).
- Wall-clock target: < 30 s on CPU.
- No `DeprecationWarning` on stderr.

## Related

- `PureElastic`: `libs/ticonstit/src/ticonstit/Stress_models/PlasticityModels.py`.
- `examples/fem/demos/10_qs_tl_powerlaw_plastic/` — the structural
  template this demo derives from (mesh + solver knobs reused).
