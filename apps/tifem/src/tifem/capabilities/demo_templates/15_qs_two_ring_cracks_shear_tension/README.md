# Demo 15 — QS Implicit, Two Ring Cracks under Combined Shear + Tension

> **Retired from the current release.** The seed was redesigned on 2026-11-07 (full rings that the mesh resolves, see below); the full load ramp has not been verified yet. `tools/run_all_demos.py` skips this demo unless `--include-retired` is passed; see `examples/retired_demos.toml`.

3D quasi-static implicit pull + shear of a 25 mm steel cube that already
contains two full ring cracks on the x = const and y = const planes through
the cube centre.

* **Mesh.** `meshes/cube_n32.inp`: a structured 32^3 HEX8 cube of 25 mm
  (h = 0.78 mm), scaled to metres by `scale_factor=1e-3`. `gen_mesh.py`
  builds it (`--n 32`); N is kept even so the two ring planes are node planes.
  The mesh is not committed: `run.py` builds it on first use.
* **Physics.** Power-law J2 plasticity + AT1 phase-field fracture
  (canonical, `xi = 1`, `ell = 1 mm`) driven by the volumetric-tensile
  energy (`pf_type: spall`). The PFF stagger uses the **history approach**:
  each stagger is one Newton-Krylov solve on `u` and one FISTA box solve on
  `phi`; a step is accepted once `max|dphi| < stagger_tol = 1e-4` (the first
  step takes 4 staggers while the Gaussian seed relaxes to the AT1 profile,
  later steps take 1). The run is f64: in f32 Newton stalls at a residual of
  ~1e-3.
* **Initial damage.** `physics.damage.initial_damage` carries TWO
  `pattern: curved_band` seeds with `use_anisotropic_metric: false`, so
  each is a Gaussian tube of width `ell0` around the whole ring (radius
  5 mm, crack normals `+x` and `+y`, common centre at 12.5 mm). The seed
  family is `at1`, the material's. Each pattern goes through the AT1 PF-FFT
  seeder in `tiprpo.pre.damage_seeding` (spacing `ell0/5`, a grid that holds
  the ring, its profile tail and the seeder's edge band); the adapter takes
  the node- and Gauss-point-wise maximum of the two damage and history
  fields before pushing them into `Phi`/`Phi0`/`History`.
* **Seed resolution.** `ell0/h = 1.28`. The seeded nodal `Phi` peaks at
  0.988 on each ring and every 45° sector of each ring is damaged;
  `apps/tifem/tests/regression/test_demo15_18_ring_seed.py` checks
  `Phi max >= 0.95 d0`, the ring radius and the full circumference from the
  shipped config. tifem refuses a pattern seed with `ell0/h < 1` (and a seed
  family other than the material's unless `allow_family_mismatch: true`).
  Before the redesign the rings were 1.5 mm arcs with `ell0 = 0.5 mm` on a
  12^3 mesh (`ell0/h = 0.24`) and the seeded nodal damage was 6e-5.
* **Loading.** Clamp the `z = 0` face (`sym_z`); ramp the `top` face
  through u_z = 0 → 125 µm (tension, ~0.5 % strain) and u_x = 0 → 62.5
  µm (shear, ~0.25 % strain) simultaneously over `t ∈ [0, 1]` in 100 steps.

## Running

```bash
uv run python run.py                        # config.yaml, 32^3
uv run python run.py refined_config.yaml    # 64^3, same ell (ell/h = 2.56)
TI_BACKEND=cuda uv run python run.py
```

`run.py` resolves `mesh.file` against the config's directory and builds a
missing `meshes/cube_n<N>.inp` with `gen_mesh.py`; the 64^3 mesh of
`refined_config.yaml` (~37 MB) is not committed and is built on first use.

Cost on one Apple-silicon CPU (f64, measured 2026-11-07): seeding 2.5 s,
4.9 s per load step averaged over the first 15 steps (JIT included), so the
100-step ramp is about 8 minutes. The refined 64^3 run has 8x the nodes.

Watch how the x-plane ring (whose normal aligns with the shear axis)
trends opening-plus-sliding while the y-plane ring opens predominantly
in mode III — both fronts grow under the same applied state.
