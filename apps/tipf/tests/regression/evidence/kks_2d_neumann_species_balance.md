# 2-D KKS c:neumann global species balance

**Fixtures:** `apps/tipf/tests/regression/fixtures/kks_2d_neumann_golden_01a.npz`,
`apps/tipf/tests/regression/fixtures/kks_2d_neumann_golden_02a.npz`, captured from
the current `KKSModel` by `fixtures/_capture_kks_2d_neumann_goldens.py`.

## What the goldens pin

`KKSModel.compute_c` (`apps/tipf/src/tipf/Models/kks.py`) drives the 2-D
antitrapping divergence through `antitrapping_face_divergence_2d_row`
(`apps/tipf/src/tipf/stencils/divergence.py`), the 2-D analogue of
`antitrapping_face_divergence_3d_row`. It averages the node-centered antitrapping
current onto axis faces and sets the normal flux on every exterior-Neumann face
(outer-neighbor index == center index) to exactly zero, so the total normal flux
(diffusion + antitrapping) vanishes on a Neumann face and the domain species sum
is conserved. On interior and periodic faces it equals the centered
`divergence_3pt_2d`, so the 2-D periodic trajectory is unchanged.

A centered `divergence_3pt_2d` over the clamped Neumann `c` map, without the
exterior override, leaks species mass at ~1e-6 relative. The diffusion term
alone carries zero exterior flux on the clamped map.

## Global species balance

Config: `n_steps = 8`, f64, CPU, `Boundary_conditions = "neumann"`,
`Antitrapping_correction_phases_13/23 = 1`. `S = Σ_grid c`; residual
`= |S_final − S_0| / |S_0|`.

| Case (grid) | `S_0` | conservative face form | centered, no override |
|---|---|---|---|
| 01a `CASE_2` (24×12) | 2.581268466691023e1 | 1.38e-16 | 5.91e-06 |
| 02a `CASE_5` (30×12) | 7.470913833793001e1 | 1.90e-16 | 3.87e-07 |

Max ‖J_at‖ over the run: ≈ 0.30 (01a), 0.96 (02a).

### Isolation (02a, 8 steps, centered form)

| 2-D Neumann variant | global residual | max‖J_at‖ |
|---|---|---|
| antitrapping off (diffusion only) | 1.90e-16 | 0.0 |
| antitrapping on | 3.87e-07 | 0.956 |

### 3-D reference (6×6×6, 6 steps, max‖J_at‖ ≈ 0.263)

| policy (phis / c) | global residual |
|---|---|
| periodic / periodic | 1.30e-16 |
| periodic / neumann | 0.00e+00 |

## Tests

`apps/tipf/tests/regression/models/test_kks_model.py`:

- `test_per_species_periodic_conservation` — periodic conservation to roundoff.
- `test_per_species_neumann_total_flux_conservation` — 3-D Neumann and 2-D
  diffusion-only Neumann conserve.
- `test_2d_neumann_antitrapping_conservation` — 2-D antitrapping-on Neumann
  conserves to `rtol = 1e-11`.
- `test_regression_shrunk_01a_golden_trajectory`,
  `test_regression_shrunk_02a_golden_trajectory` — the 2-D Neumann
  trajectories match the goldens at `rtol = 1e-10`.
