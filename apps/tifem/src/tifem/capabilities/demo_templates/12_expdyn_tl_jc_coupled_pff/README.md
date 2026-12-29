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
> The shipped `config.yaml` ran to 100 us on 2026-12-25; the numbers are under
> [Expected results](#expected-results).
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

Measured 2026-12-25 (a development version between tifem 0.8.0 and 0.9.0) on the
shipped `config.yaml` (F-bar HEX8, 5000 elements; ASB `Gc = 1.1e4` J/m^2, `ell = 0.5` mm;
erosion `combined >= 0.99` at every Gauss point plus `min_jacobian: 0.1`, `mode: delete`; the
impact face braked to the wall over 5 us, then `after_ramp: contact`), CPU f64 on Linux arm64:

| Quantity | Value |
|---|---|
| Steps to 100 us | 12256; `dt = 5.0e-8` s at the start, 8.2e-10 s at the smallest |
| ASB initiation (first node `d_s > 0.1`) | 3.50 us, element `eps_p = 0.071` to `0.074` |
| ASB band (first element, corner mean `d_s > 0.9`) | 5.55 us, `eps_p = 0.29` to `0.31` over its Gauss points |
| Spall onset (first element, corner mean `d_t > 0.9`) | 16.32 us |
| Eroded elements at 99 us | 1475, 1750 nodes frozen (333 erosion steps in the whole run) |
| PF stagger | 53 of 12256 steps miss `stagger_tol` (`accept_best`) |
| Wall time | 55 min, with other work on the machine |

Most steps are short because `dt` follows the smallest deformed element that is still live,
and the wall crushes elements before they erode. The table has no stored drive `H`:
`solver_approach: damage_solver` keeps damage irreversible by a bound constraint and allocates
no history field.

**Choice of `Gc`.** The demo aims at a shear band at `eps_p` of about 0.31, and `Gc` sets where
the band forms. Damage starts near the homogeneous limit `H_c = 3 Gc / (8 ell)` (8.25 MJ/m^3
here), but the band needs several times that plastic strain, so `Gc` was chosen from runs of
this config:

| `Gc` [J/m^2] | Band [us] | `eps_p` over the Gauss points |
|---|---|---|
| 0.6e4 | 4.30 | 0.17 to 0.19 |
| 0.8e4 | 4.85 | 0.23 to 0.25 |
| 1.0e4 | 5.35 | 0.28 to 0.30 |
| **1.1e4** | 5.55 | 0.29 to 0.31 |
| 1.2e4 | 5.80 | 0.32 to 0.34 |
| 1.4e4 | 6.25 | 0.37 to 0.39 |
| 1.6e4 | 6.65 | 0.42 to 0.44 |

The table holds for this mesh, element and `ell` only. `variants/hex20_contact` uses the same
`Gc` without a calibration of its own.

**Refined mesh.** On `refined_config.yaml` (40000 elements, `ell = 0.125` mm) damage jumps to
full in the step in which it starts, so `Gc` cannot place the band at the target strain. GPU
runs gave the band at `eps_p` 0.06 to 0.07 (3.67 us) with the shipped `Gc = 4e3`, and at 0.04
to 0.05 (3.25 us) with 2.75e3, the value with the `H_c` of `config.yaml`. The shear increment
is non-convex at nucleation (the PF operator has a dominant negative eigenvalue), so FISTA
takes the spectral radius as its Lipschitz constant.

**Stagger.** The stagger does not converge on some steps while the band nucleates or elements
erode: the damage of the band nodes flips between 0 and 1 from one iterate to the next (seen
2026-11-06). `on_stagger_failure: accept_best` keeps the iterate with the smallest change.

**Why `mode: delete`.** `mode: compression_only` gives the same onsets and also closes the
ledger, but it takes 13.5 times as many steps. It keeps an eroded element as long as it can
carry pressure; the ones that stay flatten against the wall and shorten the stable step.

| To 100 us | `delete` | `compression_only` |
|---|---|---|
| Steps | 12256 | 165509 |
| Smallest `dt` | 8.2e-10 s | 9.9e-11 s |
| Steps that miss the stagger | 53 | 27 |
| Eroded at 99 us | 1475 | 1291, of which 1165 deleted by the guard |
| Wall time | 55 min | 8.4 h |

**Energy ledger** (`<output>/erosion_log.csv`, J, at 98.91 us of the `delete` run; impact
energy `KE_0 = 196.25`):

| Term | Value | Meaning |
|---|---|---|
| `KE` | 58.02 | kinetic energy left |
| `W_F` | 39.24 | work of the internal forces (plastic, elastic, damage; live + eroded elements) |
| `W_R` | -10.43 | work of the constraint reactions `R = M a + F` (the 5 us braking ramp) |
| `E_kin_eroded` | 74.69 | kinetic energy removed with the mass of eroded elements |
| `E_wall` | 13.85 | rigid-wall impact loss: normal velocity of the nodes the wall stops |
| `E_bc_kin` | 0.02 | the same kinematic term on the velocity-BC dofs of the ramp |
| `C` | 0.0004 | central-difference `dt^2/8 d(a M a)` term |
| balance | -2e-12 | `KE + E_kin_eroded + E_wall + E_bc_kin + W_F - W_R - C - KE_0` |

Without `E_wall` the balance would miss 0.04 % of `KE_0` at 20 us and 7.1 % at 99 us: every
exposed surface that hits the wall after an erosion loses its normal velocity there
(perfectly plastic rigid wall). `E_bc_kin` and `E_wall` are exact (see
`docs/apps/tifem/workflows/element-erosion.md`, "Energy ledger"); what remains is round-off.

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
