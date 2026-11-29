# Demo 01: Taylor Impact — JC + EOS + Spall Phase-Field Fracture

## What it demonstrates

- High strain-rate explicit dynamics (central difference, CFL-based `dt: auto`)
- Johnson-Cook viscoplasticity (rate hardening + adiabatic thermal softening)
- Mie-Grüneisen equation of state (shock / high-pressure volumetric response)
- Phase-field fracture with the **spall** driver (`pf_type: spall`): damage is
  driven by the tensile volumetric energy of the full EOS pressure
  (`drive: {eos_energy: full}`, Zhang 2023 eq. 19), so it can grow only where
  the rod is in hydrostatic tension
- Fully integrated HEX8 with F-bar (`mesh.volumetric: fbar`)
- Sub-case (b): a pre-seeded penny crack through `physics.damage.initial_damage`

There is one damage field. The config does **not** run the ASB (deviatoric)
driver or the coupled ASB + spall model.

## Physics

An OFE copper cylinder (Ø6 mm × 25 mm) flies at 300 m/s into a rigid wall:

- `boundary_conditions.initial_velocity` gives every node v_z = −300 m/s.
- The wall is a velocity BC on `impact_face` (z = 0): its v_z goes from
  −300 m/s to 0 over a 3 µs cosine ramp, after which the face is a unilateral
  rigid wall (`after_ramp: contact`, as in demo 12).

The impact produces large plastic flow and mushrooming at the impact end. The
compressive wave reflects from the free end (z = 25 mm) as tension; the spall
phase field grows wherever hydrostatic tension passes its onset. The shipped
config stops at 30 µs (`solver.time.total: 30.0e-6`, about 15 min on a 24-core
CPU); the plastic arrest of the rod takes about 100 µs, which is a cluster job
(see **Run time** below).

### Loading and kinematics: why not the instantaneous stop

Three choices keep the spall drive from reading tension that is not there.
Each was measured on this mesh (F-bar unless stated, phase field switched off
by a huge `Gc`, element-mean pressure):

| Choice | Without it |
|---|---|
| 3 µs ramp instead of the instantaneous stop | The stop drives a 14 GPa uniaxial-strain shock, which the explicit scheme (no artificial bulk viscosity) carries with ringing (≈0.5 GPa tension at the front within 0.1 µs). The release from the lateral surface then focuses on the axis as up to **7 GPa hydrostatic tension** 0–4 mm from the face at 1–1.5 µs; part of that focusing belongs to the idealised problem itself, but it is far beyond what the spall model and this mesh resolve. With a 1 µs ramp the peak is still 4.2 GPa. With the 3 µs ramp (≈5 radial transit times R/c_L ≈ 0.64 µs, 3 % of the run) the peak compression is 2.8 GPa and the largest element tension stays below 0.25 GPa through 15 µs. |
| F-bar | The standard 2x2x2 HEX8 locks under isochoric JC flow and checkerboards the per-GP volume: single GPs in the compressed impact zone reach ln J ≈ +0.02 (≈2.5 GPa tension) while their element is in compression. |
| `eos_energy: full` (the default for an EOS material with plasticity, set explicitly here) | The `cold` drive (the default before 2026-11-08, still selectable) `K (ln J + 1/J − 1)` is a function of J alone. The plastically heated impact end has J > 1 under the Grüneisen thermal pressure, and the cold form reads that thermal dilatation as tensile strain energy: on the mushroom rim it passes the AT1 onset `3 Gc/(16 ℓ)` = 3 MJ/m³ at ≈7 µs (9 MJ/m³ at 15 µs) where the full EOS-pressure drive is at most 0.9 MJ/m³. |

With the original settings (instantaneous stop, standard HEX8, `cold`) the
drive damaged the compressive impact end from the first microsecond, and the
run failed at 13.5 µs with Phi > 0.9 on 27 % of the nodes, all at z < 7 mm.

Units: the mesh is in mm and scaled to m by `mesh.scale_factor: 1.0e-3`; all
material and BC values are SI.

### Sub-case (b): `--seeded`

`run.py --seeded` adds one `initial_damage` entry to the same config before it
is validated. The entry is a tiprpo PF-AT1 penny pattern, the family of the
material's canonical PF params (xi = 1):

- centre on the rod axis on the axial node layer 14.83 mm from the impact face
  (layer 35 of 59, `SEED_Z` in `run.py`), normal +z, radius 1.5 mm;
- d0 = 0.999 at the centre, transition width ℓ0 = the PF `ell` (0.5 mm);
- the GP history field is seeded too, so the crack is irreversible from t = 0.

The axial node layers are 25/59 = 0.42 mm apart. A Gaussian band of ℓ0 = 0.5 mm
centred between two layers is sampled at no more than exp(−(h/2ℓ0)²) = 0.84 of
d0, and at z = 15 mm (0.17 mm off layer 35) the nodal peak was 0.873 d0. On the
layer the nodal peak is 0.972 (0.973 d0); the 3 % shortfall is the seeder's FFT
grid, whose even size puts the disc midway between two grid planes ℓ0/6 apart.
The disc lies across the axis, so the axial tension opens it. Results go to
`results/taylor_impact_seeded/`, which keeps them apart from the pristine run.

## Mesh

| Property     | Value                                                     |
|--------------|-----------------------------------------------------------|
| File         | `meshes/taylor_cylinder.inp` (Abaqus)                     |
| Elements     | 57,348 HEX8, full cylinder (no symmetry)                  |
| Nodes        | 60,540                                                    |
| Dimensions   | Ø6 mm × 25 mm, axis z                                     |
| Node sets    | `impact_face` (z = 0), `top` (z = 25 mm), `sides`         |

Generated, not committed: `run.py` builds it on first use, or run `python tools/gen_all_meshes.py --only fem01_taylor_cylinder` from the repository root (needs gmsh, the `mesh` extra).

## Expected results

- Mushrooming at the impact face (radial expansion) and peak `peeq` there.
- Temperature rise from plastic work (Taylor-Quinney β = 0.9).
- No spall damage in the pristine rod (Phi = 0 everywhere through 51 µs): the
  largest element hydrostatic tension, ≈0.24 GPa in the first element layer at
  the face, stays well below the ≈0.9 GPa onset of the AT1 phase field with
  `Gc = 8000 J/m²`, `ℓ = 0.5 mm` (onset energy `3 Gc / (16 ℓ)` = 3 MJ/m³).
- Sub-case (b): damage starts from the seeded disc at z = 14.83 mm.

Measured 2026-11-07 (CPU, f64, 24 threads), pristine run stopped at 51.4 µs
after 33,100 steps (2 h wall, partly shared with other jobs): length 11.8 mm
(L0 = 25 mm), impact-face radius 8.5 mm (R0 = 3 mm), rear velocity −170 m/s
and falling by ≈4.5 m/s per µs, `peeq` max 4.9 at the centre of the impact face,
no unconverged phase-field solve.

**Run time: why the config stops at 30 µs.** The stable step follows the
deformed mesh (total Lagrangian explicit dynamics rescales the CFL limit by the
smallest current element height). The wall is frictionless, so the element on
the axis at the impact face sits at a stagnation point and keeps flattening: dt
falls from 12.6 ns to 0.48 ns at 51 µs and keeps falling. The 30 µs of the
shipped config take about 15 min on a 24-core CPU (measured 2026-11-08, CPU f64,
24 threads: 5,214 steps in 12.1 min, dt 1.07 ns at 30 µs, Phi = 0 everywhere, no
unconverged phase-field stagger, 0.85 GB peak RSS). The
remaining ~70 µs to the plastic arrest at ~100 µs need well over 100,000 more
steps (0.19 s each on a 24-core CPU), of the order of 5–15 h: run them as a
cluster job with `solver.time.total: 100.0e-6`.

## Running

```bash
# (a) Pristine cylinder
python run.py

# (b) Pre-seeded crack
python run.py --seeded
```

`run.py` currently selects the CPU backend in f64.
