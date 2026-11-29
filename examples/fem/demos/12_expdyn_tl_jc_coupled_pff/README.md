# Demo 12: Explicit Dynamic TL + Johnson-Cook + Coupled Phase-Field Fracture

## What it demonstrates

- 3D explicit dynamic analysis (central difference with CFL-bound dt)
- Total-Lagrangian kinematics
- Johnson-Cook rate- and temperature-dependent viscoplasticity:
  `sigma_y = [A + B*eps_p^n] * [1 + C*ln(edot*)] * [1 - T*^m]`
- Coupled phase-field fracture with two damage fields:
  - **ASB** (adiabatic shear): deviatoric energy drives phase field
  - **SPALL** (tensile): volumetric tensile energy drives phase field
- Adiabatic heating via Taylor-Quinney factor

## Physics

High-strain-rate deformation where thermal softening competes with strain
hardening, driving adiabatic shear localization. On unloading (tensile
waves), spall fracture is captured by the volumetric-tensile branch of the
coupled decomposition.

The coupled damage is handled by the `COUPLED` decomposition adapter in
`thirdparty/ticonstit/.../PFF/decomposition_adapter.py`, which fuses the ASB
(deviatoric) and SPALL (volumetric-tensile) driving energies.

## Mesh requirements

| Property     | Value                                              |
|--------------|----------------------------------------------------|
| Element type | HEX8, fully integrated with F-bar (`mesh.volumetric: fbar`) |
| Geometry     | Full cylinder or block (impact / spall geometry)   |
| Point sets   | `impact_face`, `free_face`                         |

## Runtime status

> **Current status: runtime validated on the real demo mesh.**
>
> Verified on 2026-05-06 with the unified runtime using the
> `impact_bar.inp` mesh (generated, not committed; `run.py` builds it on first use):
>
> - `SimConfig` validation passes
> - `UnifiedSimManager` construction succeeds
> - `ExplicitDynamicPFFStrategy.initialize()` succeeds
> - a real-mesh explicit `_step()` succeeds
> - a short `manager.run()` writes output on the configured
>   `output.time_interval` cadence
> - VTU time-series output now carries the physical simulation time
>   into `series.pvd`, and the demo config can write
>   `step_diagnostics.csv` with per-step `time` and `dt`
>
> The demo now uses a Taylor-impact-style setup with:
>
> - full-domain initial velocity in `z`
> - impacted-face velocity ramp that starts at the same launch speed and
>   brakes to the rigid-wall state (`v_z = 0`) over a short window
> - time-based output scheduling instead of step-count output

## Expected results

Measured 2026-11-06 on the shipped `config.yaml` (F-bar HEX8, 5000 elements; ASB
`Gc = 1.6e4` J/m^2, `ell = 0.5` mm; erosion `combined >= 0.99` at every Gauss point plus
`min_jacobian: 0.1`, `mode: delete`; the impact face braked to the wall over 5 us, then
`after_ramp: contact`), CPU f64, 8 threads, about 4.6 min for 2002 steps (`dt = 5.0e-8` s):

| Quantity | Value |
|---|---|
| ASB initiation (first node `d_s > 0.1`) | 6.55 us, impact-face layer, element `eps_p = 0.29`, stored drive `H = 36` MJ/m^3 |
| ASB band (first element, corner mean `d_s > 0.9`) | 7.45 us, `eps_p = 0.27`, `H = 33` MJ/m^3 |
| Spall onset (first element `d_t > 0.9`) | 21.2 us |
| Eroded elements at 99 us | 1104 (124 erosion steps), 1332 nodes frozen |
| PF stagger | 98 of 2002 steps miss `stagger_tol` (`accept_best`); no box-solve retry |

The stagger does not converge while the band nucleates or elements erode: the damage of the
band nodes flips between 0 and 1 from one iterate to the next (`max|dphi|` of 0.5 to 1 in all
three). `on_stagger_failure: accept_best` keeps the iterate with the smallest change;
`accept_last` (the behaviour before 2026-11-06) gives the band at 6.75 us, `eps_p = 0.31`,
spall at 12.9 us, and 403 unconverged steps. The calibration table in `config.yaml` was
taken with `accept_last`. `refined_config.yaml` (40000 elements, `Gc = 4e3`, `ell = 0.125`
mm, checked to 14 us): band at 6.47 us, `eps_p = 0.30`; 143 of 562 steps miss the stagger.
Its shear increment is non-convex at nucleation (the PF operator has a dominant negative
eigenvalue); FISTA takes its spectral radius as the Lipschitz constant since 2026-11-06,
before which the box solve ran with a clamped 1e12 step there.

**Energy ledger** (`<output>/erosion_log.csv`, J, at 98.9 us; impact energy `KE_0 = 196.25`):

| Term | Value | Meaning |
|---|---|---|
| `KE` | 1.16 | kinetic energy left |
| `W_F` | 148.06 | work of the internal forces (plastic, elastic, damage; live + eroded elements) |
| `W_R` | -13.38 | work of the constraint reactions `R = M a + F` (the 5 us braking ramp) |
| `E_kin_eroded` | 25.52 | kinetic energy removed with the mass of eroded elements |
| `E_wall` | 8.07 | rigid-wall impact loss: normal velocity of the nodes the wall stops |
| `E_bc_kin` | 0.07 | the same kinematic term on the velocity-BC dofs of the ramp |
| `C` | 0.0005 | central-difference `dt^2/8 d(a M a)` term |
| balance | -6e-14 | `KE + E_kin_eroded + E_wall + E_bc_kin + W_F - W_R - C - KE_0` |

Without `E_wall` the balance drifted to -1.5 % at 20 us and -4.1 % at 100 us: every
exposed surface that hits the wall after an erosion loses its normal velocity there
(perfectly plastic rigid wall). `E_bc_kin` and `E_wall` are exact (see
`docs/apps/tifem/workflows/element-erosion.md`, "Energy ledger"); what remains is round-off.
`mode: compression_only` also reaches 100 us and closes the ledger, but its inversion guard
deletes 1208 of its 1455 eroded elements (they are crushed against the wall), 144 steps miss
the stagger and it runs 27 % longer, so the demo uses `delete`.

## Running

```bash
uv run python run.py                 # uses ./config.yaml
uv run python run.py path/to/cfg.yaml
TI_BACKEND=cuda uv run python run.py  # override Taichi backend
```

The seeded variants `_asb_only_refined_v250.yaml` (AT1 seed, canonical `xi = 1`) and
`_spall_only_refined_v250.yaml` (PF-CZM seed) read `meshes/impact_bar_n52.inp`:
52 × 52 × 520 cubes, h = 0.096 mm, so their ell0 = 0.125 mm seed has ell0/h = 1.30
(tifem refuses a pattern seed below 1). The file (~220 MB) is not committed; `run.py`
builds it with `tools/gen_fem_meshes.py` on first use (~20 s). `mesh.file` is resolved
against the config's directory.

## Derived VTU outputs: von Mises + Green-Lagrange

This demo now includes `postprocess_derived_fields.py`, which converts an
existing FastDump result directory twice and adds the derived fields:

- `von_mises`
- `green_lagrange`

Generated outputs:

- `results/.../vtu_derived_spr/series.pvd` — with SPR smoothing
- `results/.../vtu_derived_no_spr/series.pvd` — without SPR smoothing

Run it after the simulation has produced the FastDump directory referenced by
`output.directory` in `config.yaml`:

```bash
uv run python postprocess_derived_fields.py
TI_BACKEND=cuda uv run python postprocess_derived_fields.py
uv run python postprocess_derived_fields.py --only spr
uv run python postprocess_derived_fields.py --only no-spr
```

Notes:

- The raw simulation `output.fields` list contains only directly dumped fields.
- `von_mises` and `green_lagrange` are derived during VTU conversion.
- The helper auto-includes whatever raw fields are already in the dump, then
  adds the two derived fields on top.
