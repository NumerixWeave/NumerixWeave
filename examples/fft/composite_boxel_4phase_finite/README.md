# Four-phase finite-strain composite-boxel run

YAML-driven example — the finite-strain twin of
[`../composite_boxel_4phase/`](../composite_boxel_4phase/). Same
microstructure, same committed ComBoNormal HDF5s for the
`four_phase_slabs` fixture (geometry class **`four_phase_slabs`**), four
**log-`J` Neo-Hookean** constituents instead of four linear-elastic ones.
`combo_normal_torch.py` is not run here and must not be edited. Frozen
sha256:

```
42efdb317d242e5005b0c3830e2e0c6767ef1ce64cc0af0e013b7cca81d4bd67
```

The deck assembles the four-phase pairwise bundle (six pair families),
attaches the compact per-boxel finite caches, and drives a ramped
macroscopic **deformation gradient** over three increments. At each
residual evaluation every pair boxel solves its own rank-one laminate
equilibrium `r(a) = (P⁺ − P⁻)n = 0`; the condensed `9×9` tangent is
cached and **replayed** by every Krylov action, never re-solved.

The printed report is the F6 four-**physical**-phase report (`⟨P⟩_p`,
`⟨σ⟩_p` for IDs `0–3` only) plus the F6.4 local-solve diagnostics
(iteration and back-projection distributions, failure reasons, the `J^±`
range) and CPU timings. Runtime IDs `4–10` are never reported as phases.

## Run

From the repository root:

```bash
TI_BACKEND=cpu uv run python examples/fft/composite_boxel_4phase_finite/run.py --help
TI_BACKEND=cpu uv run python examples/fft/composite_boxel_4phase_finite/run.py
TI_BACKEND=cpu uv run python examples/fft/composite_boxel_4phase_finite/run.py \
    --out results/composite_boxel_4phase_finite/report.json
```

`config.yaml` paths are relative to that file. `run.py` passes
`config_dir` into `UnifiedSimManager` so the pair HDF5s resolve from any
CWD. `output.directory` is relative to the **working** directory.

CPU, three increments, `4×3×2` coarse grid: about one second of manager
construction and under ten seconds of solve on a laptop, plus first-call
Taichi compilation of the `9×9` tangent kernels.

## What the YAML owns

| Block | Role |
|---|---|
| `physics.mechanics.formulation: finite_strain` | Selects the 9-component DOF, the non-symmetric Green operator, and the F5 composite pair dispatch |
| `materials` ids `0–3` | Four **distinct** `HyperElasticNeoHookeanLogJ` phases; `(E, ν)` or `(λ, μ)`, never a mixture |
| `microstructure.type: composite_boxel_bundle` | Fine labels + block shape + six pair HDF5s |
| `composite_boxel.local_solver` | The plan §13.2 local-Newton block: `rel_tol`, `abs_tol`, `max_iter`, `warm_start`, `selective_backprojection` |
| `grid.dims: [4, 3, 2]` | Must match the assembled coarse shape |
| `solver.mechanical` | `newton_krylov` + **`gmres`** — the F5.4 selection; the finite composite gate rejects `cg`/`minres` |
| `loading.control: deformation_gradient` | All nine `F_*` components, ramped over the three increments |
| `optimization.ti_type: f64` | Mandatory — the first finite-strain release is f64-only |
| `output.fields` | `P` / `F` plus the seven frozen `combo_*` diagnostics |

Three gates will refuse a deck rather than run a wrong one:

- `composite_boxel:` is rejected unless the deck is *both* a
  `composite_boxel_bundle` *and* `finite_strain`;
- `ti_type: f32` is rejected at deck validation, at factory construction
  and at cache allocation;
- `linear_solver` other than `gmres` is rejected at material construction.

## What the run prints

- **Four physical phase averages** — `⟨P⟩_p` (reference-volume weighted)
  and `⟨σ⟩_p` (current-volume weighted), aggregating pure voxels, pair
  constituents and Taylor constituents into the same four buckets.
- **Local-solve diagnostics** — the F6.4 distributions plus the `J^±`
  interval over all pair boxels.
- **Cached-tangent counters** — local pair solve launches, cached-`K4`
  applications, and the Gate-F7 probe: five pure `Apply_C_deps` calls
  must move the solve counter by exactly zero.
- **CPU performance** — manager construction, solve wall time, and the
  compact composite storage in bytes.

`--out` writes the same content as JSON.

## Emitted fields

`output.format: npz` writes one archive per step containing `P`, `F` and
the seven scattered §14.5 diagnostics:

```
combo_local_iterations  combo_backprojection_count  combo_local_converged
combo_failure_reason    combo_a                     combo_J_plus  combo_J_minus
```

Every voxel that is **not** a pair boxel carries a documented sentinel:
`-1` for the four `i32` views (zero iterations, zero back-projections,
"not converged" and reason `none` are all live pair values, so `0` would
be ambiguous) and `0.0` for `combo_J_plus` / `combo_J_minus`.

## If it fails

A local solve that does not converge does **not** produce NaN. The
Taichi kernel writes zeros, sets `SimData.local_constitutive_failed`,
records the first failing flat voxel in `composite_failed_voxel` and the
per-boxel code in the compact `failure_reason` field. The step is then
rejected: `mech_step` returns `converged=False` with the pre-step state
restored, a `RuntimeWarning` names `status=local_constitutive_failed`,
and `MacroDeformationGradientStrategy` raises `RuntimeError` and stops
the load schedule. The reason code and the voxel index are **not** in
that message — read them from the diagnostics report, which renders the
code by name.

| Code | Name | Raised when |
|---:|---|---|
| 0 | `none` | converged |
| 1 | `max_iter` | the local Newton cap was reached |
| 2 | `singular_K` | the acoustic tensor `K_lam` is singular |
| 3 | `nonpositive_macro_J` | `det F̄ ≤ 0` at the boxel |
| 4 | `nonpositive_phase_J` | `J⁺ ≤ 0` or `J⁻ ≤ 0` at an accepted iterate |
| 5 | `nonfinite_input` | non-finite `F̄`, `a`, or law output |

## Related

- Workflow: `docs/apps/tifft/workflows/four_phase_composite_boxels_finite_strain.md`
- Local solve and law: `docs/libs/ticonstit/composite_boxel_finite_strain.md`
- Linear counterpart: `examples/fft/composite_boxel_4phase/`
