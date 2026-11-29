# Case 4b: Notched Round Bar — GTN Ductile Damage, Quasi-Static

## Overview

This demo is the **quasi-static** companion to
[`04_gtn_round_bar`](../04_gtn_round_bar/) (explicit dynamic). It solves the same
quarter-symmetry notched round bar with the same Voce-hardening + GTN
(Gurson–Tvergaard–Needleman) void model, but with an **implicit Newton–Krylov
quasi-static load-stepping** scheme (`analysis_type: quasi_static`,
`solver.mechanical.type: newton_krylov`) instead of explicit central difference.

The `(quasi_static, gtn)` physics pair is dispatched to
`QuasiStaticGTNStrategy` — see the supported-physics matrix
[`apps/tifem/docs/supported_physics_matrix.md`](../../../../apps/tifem/docs/supported_physics_matrix.md)
(`(quasi_static, gtn)` is *supported*; `(implicit_dynamic, gtn)` is deferred and
orchestrator-rejected).

> **`INV-IMP-4`.** The GTN return map, void evolution, and consistent/rate
> tangent live entirely in the `ticonstit` library (`GTN_Uni`). The app owns only
> assembly, history, BCs, and I/O — and the base `QuasiStaticStrategy` Newton
> loop. No solver or constitutive logic is reimplemented in the demo or strategy.

## Load calibration (capped load)

The prescribed axial displacement is **capped** so the converged peak porosity
stays below a sub-coalescence cap of **`f < 0.10`** (≈⅔ of `ff = 0.25`, under the
`fc = 0.15` coalescence onset), leaving margin before the non-convex GTN
softening regime (**Risk R2**).

### Units note (load-bearing)

The Dirichlet ramp `end` value is consumed in **metres** and is **not** scaled by
`mesh.scale_factor` — only node coordinates are scaled. The bar is **~0.020 m**
long *post-scale* (`scale_factor: 1.0e-3`), so the ramp `end` is a post-scale
displacement **in metres**, not millimetres. (Demo 04 once had `end: 2.0` with the
comment "2 mm", which was really 2.0 m; it now reads `end: 2.0e-3`.)

### Calibrated value

| Key | Value |
|-----|-------|
| Prescribed `loaded_end` z-displacement | **`6.0e-5 m`** (`end: 6.0e-5`) |
| ≈ nominal axial strain on the ~0.020 m bar | **~0.3 %** (throat strain ≫ nominal) |
| Load steps | 30 (`n_steps: 30`, fixed pseudo-time `dt: 1.0`) ⇒ **2.0e-6 m/step** |
| Initial void fraction (seed) | `1.0e-4` |
| Integrator path | **cascade Step 3:** `update_flag: rate_tangent` + `corrector: newton_sbar` |
| Observed peak `VolFrc` (throat reproducer) | **~7.4e-3** (monotonic, `< 0.10`, `> 1e-4` seed) |

The recorded peak `f` (≈ 7.4e-3) is far below the `0.10` sub-coalescence cap and
the `fc = 0.15` coalescence onset, yet clearly above the `1e-4` seed — porosity
**grows** under the capped load, which confirms the GTN void path is engaged
(seed-too-low would leave `d ≡ 0`; cf. the `#579` seeded-crack lesson). That peak
`f` is from the deterministic throat reproducer (the regression test); see the
**Real-mesh throat cliff** note below for why the real notched mesh runs near
the elastic/cliff boundary instead.

### Real-mesh throat cliff (why `end` is small)

The `04b` mesh is a **sharp** notched bar: the throat concentrates strain far
above the nominal value, so the real-mesh convergent window is much narrower than
the *uniform reproducer column*. Real-mesh dry runs (4-step probes at the full
config's per-step increment) found a **hard cliff**, not a gradual growth band:

| per-step increment | real-mesh behaviour |
|--------------------|---------------------|
| `2.0e-6 m` (this demo) | converges; near-elastic at the throat |
| `3.0e-6 m`             | converges; still near-elastic |
| `5.0e-6 m`             | throat jumps **straight to `ff = 0.25` / NaN** at step 2 (diverges) |
| `1.0e-5`–`2.0e-5 m`    | NaN at step 0–2 (diverges) |

There is **no convergent-with-gradual-growth window** on the sharp real throat at
practical step counts — the transition from elastic to catastrophic happens
within one increment (Risk R2 on the real geometry; echoes prior probe #26107).
The demo therefore runs the real mesh at the cleanly-convergent `2.0e-6 m/step`,
and the **porosity-growth-above-seed** behaviour of the cascade-Step-3 integrator
is demonstrated by the deterministic throat reproducer in the regression test
(a 1×1×4 HEX8 column — the same material + solver + GTN block, where the uniform
strain field reaches ~7.4e-3 porosity monotonically while converging all steps).

### Why cascade Step 3 (rate_tangent + newton_sbar), not implicit?

The task's calibration cascade was followed **in order**, stopping at the first
step that satisfies *both* "Newton converges for the run's steps" *and* "peak
`VolFrc < 0.10`, grown above the seed". A dry-run sweep on a hermetic throat
reproducer (a `1×1×4` HEX8 column — the quarter-symmetry bar reduces, at the
throat, to an axially pulled column) found:

| Cascade step | Config | Result |
|--------------|--------|--------|
| **1** — implicit + low seed | `update_flag: implicit`, 3–10 % strain, 20 steps | **2–6 / 20** steps converge; porosity bounces erratically once void growth begins. **FAIL.** |
| **2** — slower ramp | `update_flag: implicit`, 1.5–3 % strain, 60–100 steps | still **8–11** of 60–100 steps converge — smaller increments *delay* but do not *prevent* the stall. **FAIL.** |
| **3** — rate_tangent + phichk | `update_flag: rate_tangent`, `corrector: newton_sbar`, ~5 % strain, 20 steps | **20 / 20** steps converge, porosity **monotonic** `1e-4 → 7.4e-3`. **SUCCESS.** |

**Why implicit (Steps 1–2) was insufficient (Risk R2).** The implicit Aravas
consistent tangent + Armijo line search stalls the moment void *growth* engages —
at **nucleation onset**, *not* near the `fc = 0.15` coalescence threshold the plan
anticipated. The stall is intrinsic to the GTN consistent tangent on this
geometry, not a load-magnitude artefact: lowering the load (Step 1) or shrinking
the per-step increment over many more steps (Step 2) only postpones the stall by a
few steps — neither converges a full run. (This matches the standing memory:
"GTN consistent tangent diverges in Newton for mild plasticity".)

The Step-3 path is the explicit **Peirce–Needleman rate tangent** with the
**PHICHK σ̄-Newton drift corrector** (`corrector: newton_sbar`, issue #531). Its
inner σ̄-Newton iteration cap is **30** (`GTN_Uni.py` `max_iter=30` default — no
extra key needed). It converges every load step with smooth, monotonic porosity
growth, provided the per-step increment stays inside its stable envelope. On the
uniform reproducer column that envelope is generous (`~0.25 %` strain/step → peak
`f ≈ 7.4e-3`); on the **sharp real throat** it is tiny (`<= 3.0e-6 m/step`, see
*Real-mesh throat cliff* above), so the demo's `n_steps: 30` is sized to keep the
real-mesh increment at `2.0e-6 m/step`.

> **R2 — do not chase near-failure convergence.** Raising the prescribed
> displacement or the per-step increment to grow more porosity drives the throat
> *past* the rate-tangent stable envelope (NaN stress) or, on the implicit path,
> into the non-convex softening regime where Newton stalls. **Reduce the load
> instead.** The cap is deliberate.

## Material & geometry

Identical to [demo-04](../04_gtn_round_bar/) except for the analysis type, the
solver, and the calibrated capped load:

- **Elastic**: E = 210 GPa, ν = 0.3, ρ = 7800 kg/m³
- **Plastic (Voce)**: σ₀ = 400 MPa, Q_inf = 200 MPa, b = 10, rate-independent
- **GTN**: q1 = 1.5, q2 = 1.0, fc = 0.15, ff = 0.25, f_N = 0.04,
  nucleation_strain = 0.3, gaussian_width = 0.1, **initial_void_fraction = 1.0e-4**
- **Mesh**: quarter-symmetry notched round bar (HEX8), ~0.020 m gauge length,
  refined at the notch throat; node sets `sym_x`, `sym_y`, `fixed_end`,
  `loaded_end`; `scale_factor: 1.0e-3` (mm → m).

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

Written to `results/gtn_bar_quasistatic/` every 5 steps (`format: vtu`):

- `displacement.vtu` — nodal displacements
- `stress.vtu` — Cauchy stress
- `peeq.vtu` — equivalent plastic strain
- `volfrc` — GTN void volume fraction f (`VolFrc`) per Gauss point — inspect
  this to confirm the peak porosity stays under the `0.10` cap.
- `triaxiality` — stress triaxiality σ_m / σ_eq of the Cauchy stress per Gauss point.

Open the `.pvd` time series in ParaView and colour by `volfrc` to watch
porosity grow (monotonically) at the notch throat.

## Inspecting / modifying

- **Peak porosity**: colour by `volfrc`; the peak should sit
  at the notch throat and stay `< 0.10`.
- **Push the load** (carefully): raise `boundary_conditions.dirichlet[loaded_end]
  .value.end` (post-scale **metres**). Above the cap the rate-tangent throat
  increment leaves its stable envelope — increase `solver.time.n_steps`
  proportionally to keep the per-step increment small. Per **R2**, expect
  non-convergence (or NaN stress) before large porosity; that is the documented
  near-failure regime, not a bug.
- **Try the implicit path**: set `GTN.update_flag: implicit` and drop the
  `corrector` key. Expect Newton to stall at nucleation onset (Steps 1–2 above) —
  this is the non-convex GTN tangent (R2), preserved here as a documented caveat.

## Automated regression

`apps/tifem/tests/regression/gtn/test_gtn_demo.py` (`TestDemo04bQuasiStaticGTN`,
`@pytest.mark.regression`) drives this exact `config.yaml` (material, solver, GTN
block) on the in-memory throat reproducer and asserts: the run dispatches to
`QuasiStaticGTNStrategy`, every load step's Newton converges, stress stays finite,
and the peak `VolFrc` is both `< 0.10` (capped) **and** `> 1e-4` (grown above the
seed → GTN path engaged), monotonically. Cheap schema tests (config validates as
quasi-static + newton_krylov + GTN, config records the calibrated strain) run
always-on.

## References

- Gurson, A. L. (1977). *J. Eng. Mater. Tech.*, 99(1), 2–15.
- Tvergaard, V., & Needleman, A. (1984). *Acta Metall.*, 32(2), 157–169.
- Aravas, N. (1987). "On the numerical integration of a class of pressure-dependent
  plasticity models." *Int. J. Numer. Methods Eng.*, 24(7), 1395–1416.

## Files

- `config.yaml` — `SimConfig`: quasi-static + Newton–Krylov + GTN (capped load)
- `run.py` — thin YAML → `SimConfig` → `UnifiedSimManager(config=cfg).run()` shim
- `meshes/round_bar_quarter.inp` — quarter-symmetry notched round bar. `meshes` links to
  demo 04's `meshes/`; `run.py` generates the file there on first use
  (`examples/meshes.json`, entry `fem04_round_bar_quarter`)
- `README.md` — this file
