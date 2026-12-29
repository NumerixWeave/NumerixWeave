# Case 4b: Notched Round Bar — GTN Ductile Damage, Quasi-Static

## Overview

This demo is the **quasi-static** companion to
[`04_gtn_round_bar`](../04_gtn_round_bar/) (explicit dynamic). It solves the same
quarter-symmetry notched round bar with the same Voce-hardening + GTN
(Gurson–Tvergaard–Needleman) void model, but with an **implicit Newton–Krylov
quasi-static load-stepping** scheme (`analysis_type: quasi_static`,
`solver.mechanical.type: newton_krylov`) instead of explicit central difference,
with the implicit Aravas return map (`GTN.update_flag: implicit`).

The `(quasi_static, gtn)` physics pair is dispatched to
`QuasiStaticGTNStrategy` — see the supported-physics matrix
[`apps/tifem/docs/supported_physics_matrix.md`](../../../../apps/tifem/docs/supported_physics_matrix.md)
(`(quasi_static, gtn)` is *supported*; `(implicit_dynamic, gtn)` is deferred and
orchestrator-rejected).

> **`INV-IMP-4`.** The GTN return map, void evolution, and consistent
> tangent live entirely in the `ticonstit` library (`GTN_Uni`). The app owns only
> assembly, history, BCs, and I/O — and the base `QuasiStaticStrategy` Newton
> loop. No solver or constitutive logic is reimplemented in the demo or strategy.

## Load calibration (capped load)

The prescribed axial displacement is small: it yields the whole throat section but stays far
below coalescence (`fc = 0.15`), where the GTN softening makes the quasi-static problem hard
to solve. At the end of the load the largest void fraction is `1.49e-4`, half as much again
as the initial `1.0e-4`. The demo shows the start of void growth, not failure; for failure
see demo 04.

### Units note (load-bearing)

The Dirichlet ramp `end` value is consumed in **metres** and is **not** scaled by
`mesh.scale_factor` — only node coordinates are scaled. The bar is **~0.020 m**
long *post-scale* (`scale_factor: 1.0e-3`), so the ramp `end` is a post-scale
displacement **in metres**, not millimetres. (Demo 04 once had `end: 2.0` with the
comment "2 mm", which was really 2.0 m; it now reads `end: 2.0e-3`.)

### GTN stress update: implicit only

Quasi-static and implicit-dynamic runs refuse `GTN.update_flag: rate_tangent` at
validation. The Peirce–Needleman rate tangent is an explicit-dynamic update: under a
quasi-static Newton solve of a notched bar it gave equivalent plastic strains above 1 at
hundreds of Gauss points (largest 67) where the implicit update gives 0.027, and a void
fraction that did not converge as the load step was refined (0.00314 / 0.00161 / 0.00109
at 30 / 60 / 120 increments, against 0.00217 / 0.00199 / 0.00191 with the implicit
update). This demo therefore sets `update_flag: implicit`, which is also the default and the
update that demo 04 uses.

### Prescribed load

| Key | Value |
|-----|-------|
| Prescribed `loaded_end` z-displacement | **`6.0e-5 m`** (`end: 6.0e-5`) |
| ≈ nominal axial strain on the ~0.020 m bar | **~0.3 %** (throat strain ≫ nominal) |
| Load steps | 30 (`n_steps: 30`, fixed pseudo-time `dt: 1.0`) ⇒ **2.0e-6 m/step** |
| Initial void fraction (seed) | `1.0e-4` |
| GTN update | `update_flag: implicit` (Aravas return map) |

> **Do not chase near-failure convergence.** Past the `fc = 0.15` coalescence onset the
> GTN softening is non-convex and the Newton solve may stall. To grow more porosity, raise
> `solver.time.n_steps` with the load rather than the per-step increment, and expect
> non-convergence near failure. A point that has coalesced loses its remaining strength over
> the plastic strain `GTN.coalescence_drop_strain` (default 0.05); this demo stops long before that.

## Material & geometry

Identical to [demo-04](../04_gtn_round_bar/) except for the analysis type, the
solver, the initial void fraction (1.0e-3 in demo 04) and the capped load:

- **Elastic**: E = 210 GPa, ν = 0.3, ρ = 7800 kg/m³
- **Plastic (Voce)**: σ₀ = 400 MPa, Q_inf = 200 MPa, b = 10, rate-independent
- **GTN**: q1 = 1.5, q2 = 1.0, fc = 0.15, ff = 0.25, f_N = 0.04,
  nucleation_strain = 0.3, gaussian_width = 0.1, **initial_void_fraction = 1.0e-4**
- **Mesh**: quarter-symmetry round bar (HEX8), R = 5 mm, 20 mm long, with a
  semicircular groove of radius 2.5 mm centred at z = 10 mm (root radius 2.5 mm,
  shoulders at z = 7.5 and 12.5 mm); 44,480 HEX8 in 64 uniform layers, not refined at
  the throat. Node sets `sym_x`, `sym_y`, `fixed_end`, `loaded_end`;
  `scale_factor: 1.0e-3` (mm → m). Same mesh file as demo 04, which describes it in
  detail.

## Expected results

Values of the shipped `config.yaml` in double precision on a GPU. Forces are for the whole
bar (four times the quarter model). The load step counts from 1; the output folder of load
step `n` is `step_<n-1>`.

| Load step | Displacement [µm] | Axial force [kN] | Largest void fraction | Largest plastic strain |
|---|---|---|---|---|
| 1 | 2 | 0.95 | 1.000e-4 | 0 |
| 6 | 12 | 5.70 | 1.000e-4 | 0 |
| 11 | 22 | 9.79 | 1.048e-4 | 0.0024 |
| 16 | 32 | 10.90 | 1.137e-4 | 0.0065 |
| 21 | 42 | 11.25 | 1.247e-4 | 0.0109 |
| 26 | 52 | 11.51 | 1.374e-4 | 0.0152 |
| 30 | 60 | 11.69 | 1.489e-4 | 0.0187 |

What you should see:

- **Load curve**: linear up to about 12 µm (stiffness 475 kN/mm), first yield at the notch root
  in load step 7, a bend between about 20 and 26 µm while the throat section becomes fully
  plastic, then a slow rise with the hardening. There is no force drop. At the end the mean
  axial stress in the throat (diameter 4.95 mm) is about 607 MPa, above the matrix flow
  stress because the notch constrains the plastic flow.
- **Plastic strain** starts at the notch root at z = 10 mm. The plastic zone stays inside the
  notch, between about z = 7.9 and 12.1 mm.
- **Void fraction**: nearly uniform over the throat section, from 1.43e-4 on the axis to
  1.48e-4 near the root: the axis has the higher triaxiality (1.13 against 0.44 at the root), the
  root the larger plastic strain. The largest value is in the two element layers next to
  z = 10 mm, about 0.4 mm under the root surface (r = 2.1 mm).
- **Solver**: all 30 load steps converge without a cut of the step, with 106 Newton iterations
  in total. The log says that the inner CG solve stopped at its cap of 300 iterations in 91
  of them. That is expected here: Newton goes on with the inexact direction and still reaches
  its tolerance.
- **Time**: about 4 minutes, compilation included, on one GB10 GPU that was shared.

## Running the demo

`run.py` is a thin shim: it loads `config.yaml` into a `SimConfig` and calls
`UnifiedSimManager(config=cfg).run()`. It `chdir`s to its own directory first
because `MeshFactory` resolves `mesh.file` relative to the current working
directory, so the run command works from anywhere:

```bash
uv run python examples/fem/demos/04b_gtn_round_bar_quasistatic/run.py
# or, from the demo directory:
cd examples/fem/demos/04b_gtn_round_bar_quasistatic && uv run python run.py
# GPU backend:
TI_BACKEND=cuda uv run python run.py
```

### Output

Written to `results/gtn_bar_quasistatic/` every 5 load steps and at the last one, one folder
`step_<number>` each with a binary file per field:

- `displacement` — nodal displacements
- `stress` — Cauchy stress per Gauss point
- `peeq` — equivalent plastic strain per Gauss point
- `volfrc` — GTN void volume fraction f per Gauss point
- `triaxiality` — stress triaxiality σ_m / σ_eq of the Cauchy stress per Gauss point

Add `gtn_strength` to `output.fields` for the remaining share of the strength per Gauss point
(1 before coalescence, so 1 everywhere in this demo).

Convert the folder to ParaView files, then open the `.pvd` time series in
`results/gtn_bar_quasistatic/vtu/` and colour by `volfrc`:

```bash
uv run tifem-to-vtu results/gtn_bar_quasistatic
```

## Inspecting / modifying

- **Peak porosity**: colour by `volfrc`; the peak should sit at the notch, close to
  z = 10 mm, and reach about 1.5e-4.
- **Push the load** (carefully): raise `boundary_conditions.dirichlet[loaded_end]
  .value.end` (post-scale **metres**) and increase `solver.time.n_steps`
  proportionally to keep the per-step increment small. Expect non-convergence
  before large porosity; that is the near-failure regime, not a bug.
- **The rate tangent** (`update_flag: rate_tangent`, with `corrector`) is refused
  here; set it in the explicit-dynamic demo 04 to try it.

## Automated regression

`apps/tifem/tests/regression/gtn/test_gtn_demo.py` (`TestDemo04bQuasiStaticGTN`,
`@pytest.mark.regression`) drives this exact `config.yaml` (material, solver, GTN
block) on an in-memory throat column and checks that the run dispatches to
`QuasiStaticGTNStrategy`, every load step's Newton converges, stress stays finite,
and the peak `VolFrc` lies between the `1e-4` seed and `0.10`, growing monotonically
(about 2.8e-4 at 5 % strain of the column). A cheap schema test (config validates as
quasi-static + newton_krylov + implicit GTN, load in metres) runs always-on.

## References

- Gurson, A. L. (1977). *J. Eng. Mater. Tech.*, 99(1), 2–15.
- Tvergaard, V., & Needleman, A. (1984). *Acta Metall.*, 32(2), 157–169.
- Aravas, N. (1987). "On the numerical integration of a class of pressure-dependent
  plasticity models." *Int. J. Numer. Methods Eng.*, 24(7), 1395–1416.

## Files

- `config.yaml` — `SimConfig`: quasi-static + Newton–Krylov + GTN (capped load)
- `run.py` — thin YAML → `SimConfig` → `UnifiedSimManager(config=cfg).run()` shim
- `meshes/round_bar_quarter.inp` — quarter-symmetry grooved round bar. `meshes` links to
  demo 04's `meshes/`; `run.py` generates the file there on first use
  (`examples/meshes.json`, entry `fem04_round_bar_quarter`)
- `README.md` — this file
