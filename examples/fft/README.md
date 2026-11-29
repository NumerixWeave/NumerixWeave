# FFT examples

FFT-Galerkin homogenization examples for `tifft`. Each folder has a `run.py`
and a `README.md` with the run command, the outputs and what to change; the
demos also carry the `config.yaml` that `run.py` loads into `SimConfig` and
passes to `UnifiedSimManager`.

Run an example from the repository root, for example:

```bash
uv run python examples/fft/demos/01_elastic_pff_random_spheres/run.py
```

## Demos

| Folder | What it shows |
|---|---|
| [`demos/01_elastic_pff_random_spheres`](demos/01_elastic_pff_random_spheres/) | Elasticity with staggered phase-field fracture on a two-phase random-spheres microstructure |
| [`demos/02_constrained_damage`](demos/02_constrained_damage/) | The same problem with the constrained (PDAS-CG) phase-field sub-solve |
| [`demos/03_linear_elasticity_homogenization`](demos/03_linear_elasticity_homogenization/) | Small-strain linear elasticity, one cubical inclusion, matched to a GooseFFT reference |
| [`demos/04_linear_elasticity_spheres`](demos/04_linear_elasticity_spheres/) | Linear elasticity with random spheres on an even grid, matched to a GooseFFT reference |
| [`demos/05_hyperelasticity_homogenization`](demos/05_hyperelasticity_homogenization/) | Finite-strain hyperelasticity, matched to a GooseFFT reference |
| [`demos/06_woven_fibre_orientation`](demos/06_woven_fibre_orientation/) | Plain-weave composite with a local fibre orientation per tow |
| [`demos/07_anisotropic_plasticity`](demos/07_anisotropic_plasticity/) | Two-phase anisotropic (Hill48) plasticity |
| [`demos/07_seeded_damage_npz`](demos/07_seeded_damage_npz/) | AT1 phase-field fracture with a flaw seeded from an NPZ voxel array |

## Composite-boxel examples

| Folder | What it shows |
|---|---|
| [`composite_boxel_homogenization`](composite_boxel_homogenization/) | Effective stiffness of a composite-boxel fixture from six macro-strain load cases |
| [`composite_boxel_4phase`](composite_boxel_4phase/) | Four-phase composite-boxel homogenization, small strain |
| [`composite_boxel_4phase_finite`](composite_boxel_4phase_finite/) | The finite-strain twin of the four-phase example |

## Related documentation

- [tifft configuration reference](../../docs/apps/tifft/api/config-reference.md)
- [tifft provider callables](../../docs/apps/tifft/workflows/providers.md)
- The constrained damage solvers in the [tisolvers manual](../../docs/libs/tisolvers/document.md)
