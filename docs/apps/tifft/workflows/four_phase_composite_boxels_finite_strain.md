# Four-phase composite boxels (finite strain)

Current `tifft` path for a four-phase **finite-strain** RVE with pairwise
composite boxels. Condensation and the local solve live in `ticonstit`
([composite_boxel_finite_strain.md](https://github.com/NumerixWeave/NumerixWeave/blob/main/docs/libs/ticonstit/composite_boxel_finite_strain.md)).
Geometry aggregation lives in `tiprpo`. This page is the FFT workflow.
The small-strain counterpart is
[four_phase_composite_boxels.md](four_phase_composite_boxels.md).

## What the deck is

Four physical phases (`0–3`) produce six unordered pair families plus a
Taylor fallback for three- and four-phase coarse boxels. Pair HDF5s are
**external ComBoNormal outputs**. `combo_normal_torch.py` is frozen
(sha256 `42efdb317d242e5005b0c3830e2e0c6767ef1ce64cc0af0e013b7cca81d4bd67`)
and is not invoked by this workflow. Geometry is shared byte-for-byte
with the linear deck — only the constitutive law and the dispatch change.

`UnifiedSimManager` with `microstructure.type: composite_boxel_bundle`
and `physics.mechanics.formulation: finite_strain`:

1. Assembles the bundle (`assemble_composite_boxel_bundle`).
2. Emits the seven runtime pair / mixture materials (IDs `4–10`), in the
   **finite** families `composite_boxel_finite_laminate` and
   `composite_boxel_finite_taylor`, carrying the deck's `local_solver`
   block.
3. Attaches the compact per-boxel finite caches
   (`c_plus`, `normal_xyz`, `a_cache`, `P_cache`, `K4_cache`,
   `local_iterations`, `local_converged`, `backprojection_count`,
   `failure_reason`). No full-lattice `9×9`.
4. **Residual pass:** each pair boxel runs one local Newton solve and
   writes `P_cache` / `K4_cache`.
5. **Krylov pass:** the cached `9×9` is contracted with `δF`. Zero
   constituent evaluations, zero local solves.

Physical reports use IDs `0–3` only. Runtime IDs `4–10` are never phases.

### Three gates that refuse a wrong deck

- `composite_boxel:` is rejected unless the deck is a
  `composite_boxel_bundle`, and `composite_boxel.local_solver:` is rejected
  unless the deck is also `finite_strain`. `composite_boxel.pf` and
  `composite_boxel.interface` are small-strain only, so on this finite-strain
  deck the block carries `local_solver` alone.
- `optimization.ti_type: f32` is rejected at deck validation, at
  `MaterialFactory.create`, and again at cache allocation. The first
  finite-strain release is f64-only because the determinant margin the
  admissibility interval depends on is not safe in `f32`.
- `solver.mechanical.linear_solver` other than `gmres` is rejected. The
  condensed operator is not known to be SPD, so CG/MINRES are withheld
  pending an operator measurement (plan F5.4) rather than allowed to
  stall silently.

## YAML example

```text
examples/fft/composite_boxel_4phase_finite/
```

`config.yaml` points at the committed `four_phase_slabs` pair files and
fine labels. `run.py` loads the YAML, constructs `UnifiedSimManager` with
`config_dir` set to the YAML directory, calls `.run()`, and prints the
four-physical-phase report plus the local-solve diagnostics and the
cached-tangent counters.

```bash
TI_BACKEND=cpu uv run python examples/fft/composite_boxel_4phase_finite/run.py --help
TI_BACKEND=cpu uv run python examples/fft/composite_boxel_4phase_finite/run.py
```

`grid.dims` must equal the assembled coarse shape. Relative pair and
label paths resolve against `config_dir`; `output.directory` resolves
against the working directory.

### The local-solver block

```yaml
composite_boxel:
  local_solver:
    rel_tol: 1.0e-10
    abs_tol: 0.0
    max_iter: 20
    warm_start: true
    selective_backprojection: true
```

These are the frozen defaults, so omitting the block entirely gives the
same solver. `selective_backprojection: false` is permitted only as a
diagnostic setting and warns — production finite-strain ComBo requires
the projection.

### Loading

`loading.control: deformation_gradient` with all nine `F_*` components.
Ramp them with `{ type: ramp, start: …, end: …, t_start: …, t_end: … }`
to get a genuine multi-increment schedule;
`MacroDeformationGradientStrategy` differences the absolute targets into
per-step increments and stops the schedule on the first rejection.

## End-to-end numbers (CPU, `ti.f64`)

Every ratio below names its **geometry class**.

### Exact laminate — `axis_aligned_laminate`

A planar two-phase laminate is not an approximation for ComBo: at the
laminate normal the local pair solve *is* the analytic solution. Both
directions of the check agree to machine precision, at `F̄ = I + dF` with
`dF` a mixed normal/shear increment and 4× modulus contrast:

| Model | resolution | ‖P̄ − P_eff‖_F / ‖P_eff‖_F |
|---|---|---|
| Fine binary (ordinary) | `8×2×2`, 8 voxels across | machine precision (`2e-16` on `⟨P⟩`) |
| Coarse ComBo | `2×2×2`, **1 boxel** across | `1.1e-15` (`c⁺=¼`), `4.8e-16` (`c⁺=¾`) |
| Majority-vote coarse | `2×2×2` | `4.2e-1` (`c⁺=¼`), `1.7e-1` (`c⁺=¾`) |

The fine solve also reproduces the local solve's `F^±` per voxel exactly
and carries zero traction jump across the interface (`<1e-9`). ComBo
recovers the exact laminate at a quarter of the resolution; majority vote
loses the interface entirely.

`c⁺ = ½` is excluded from the headline parameterization on purpose — at
half fraction a plus/minus swap is invisible, so it is an oracle but not
a discriminator.

### Curved interface — `curved_interface`

A sphere is *not* a rank-one laminate, so one normal per boxel is an
approximation by construction and agreement is a **band**, not an
identity. Centered spherical inclusion, fine `12³` binary vs coarse `4³`
(block `3×3×3`), 4× contrast, inclusion volume fraction ≈ 0.12:

| Model | geometry class | ‖P̄ − P̄_fine‖_F / ‖P̄_fine‖_F |
|---|---|---|
| Majority-vote coarse | `curved_interface` | `4.26e-3` |
| Coarse ComBo | `curved_interface` | `7.49e-4` |

About `5.7×` closer, and well inside the documented `1e-1` band. 32 of
the 64 coarse boxels are pair boxels; all converge with reason `none`
and `J^± > 0`.

### Four-phase RVE — `four_phase_slabs`

Fine binary `8×6×4` reference vs majority-vote coarse `4×3×2` (block
`2×2×2`, ties take the lowest phase id) vs coarse ComBo `4×3×2`. Four
distinct log-`J` Neo-Hookean phases at the same `(E, ν)` the linear deck
uses: `(100, 0.25)`, `(200, 0.30)`, `(50, 0.20)`, `(150, 0.28)`. One
macro increment `F̄ = I + dF`, `dF` mixed normal/shear.

| Model | newton | krylov | ‖P̄ − P̄_fine‖_F / ‖P̄_fine‖_F | wall s |
|---|---:|---:|---:|---:|
| Fine binary `8×6×4` | 3 | 83 | — | 2.03 |
| Majority-vote coarse `4×3×2` | 3 | 57 | `1.420e-1` | 1.59 |
| Coarse ComBo `4×3×2` | 3 | 58 | `1.240e-1` | 7.58 |

`krylov` is the tisolvers `NewtonKrylov` `total_krylov_iters` summed over
the step. ComBo does not cost the outer solver more iterations than the
ordinary coarse model of the same size; its extra wall time is the local
Newton and the `9×9` kernels, not a harder linear system.

Phase-average PK1 relative error vs the fine reference:

| Phase | majority coarse | coarse ComBo | margin |
|---:|---:|---:|---:|
| 0 | `2.211e-1` | `2.631e-1` | `−4.20e-2` |
| 1 | `3.270e-1` | `2.964e-1` | `+3.06e-2` |
| 2 | `1.527e-1` | `1.258e-1` | `+2.68e-2` |
| 3 | `6.097e-1` | `4.637e-1` | `+1.459e-1` |
| **RMS** | **`3.711e-1`** | **`3.114e-1`** | **`+5.96e-2`** |

Cauchy statistics (`σ = P Fᵀ / J`), von Mises range over the lattice:

| Model | `J` range | vM range | vM mean |
|---|---|---|---:|
| Fine | `[1.0118, 1.0819]` | `[3.685, 9.377]` | `6.549` |
| Majority coarse | `[1.0152, 1.0676]` | `[3.547, 10.148]` | `6.779` |
| Coarse ComBo | `[1.0199, 1.0611]` | `[3.547, 10.088]` | `6.694` |

Populations: `pure=18`, `pair=6`, `multiphase=0` of 24. All six pair
boxels converge with reason `none`; `J⁺ ∈ [1.0084, 1.0990]`,
`J⁻ ∈ [1.0214, 1.0646]`; back-projection count `0` everywhere.

**Why ComBo wins, and where it does not.** Majority vote *loses* the
sub-block volume fractions; ComBo keeps them exactly — its
reference phase mass `Σ_v c_p(v)` divided by the coarse voxel count
equals the fine volume fraction to `1e-12`, while majority vote is off
by up to `4.2e-2`. The global stress and the equal-weight phase-average
RMS both improve, and the phase majority vote serves worst (phase 3)
improves most.

Phase `0` — the dominant matrix phase — is slightly *worse* under ComBo.
Most of its coarse blocks are already pure, so majority vote reproduces
them exactly and pays no modelling error there at all, while ComBo's
phase-0 average additionally carries the plus-constituent of every pair
boxel, which is a laminate estimate with a real approximation error.
The result is stable across five different macro increments (mixed,
uniaxial, simple shear, large mixed, isotropic): global and RMS win in
all five, per-phase wins are 2–3 of 4. Reporting a uniform per-phase win
would be reporting something this geometry does not support.

### Load path

Five increments — load, load, unload, non-proportional detour, return —
on a `3×3×3` lattice mixing pure phase-0, pure phase-1 and six pair(0,1)
boxels at distinct `c⁺` and three normals. Measured:

| Quantity | Value |
|---|---|
| per-voxel `F` spread (vs 4 % applied strain) | `2.9e-2` … `5.7e-2` |
| outer Newton per increment | 3 |
| path independence, `max|ΔP̄|` vs cold start | `5.2e-14`, `3.6e-13` |
| path independence, `max|Δa|` vs cold start | `2.0e-13`, `9.6e-13` |
| local Newton steps over 6 boxels, cold seed | 18 |
| local Newton steps over 6 boxels, warm seed | 0 |
| poisoned-seed recovery, `max|Δa|` vs clean | `0.0` (bitwise) |

Poisoned seeds — an amplitude far outside `(β_min, β_max)`, a `NaN`, an
`Inf` — are reset to zero and re-equilibrate to the clean answer without
reporting a failure.

> **Grid-size gotcha.** On a `2×2×2` lattice every non-DC frequency is
> Nyquist, so the Green projection is identically zero and the solve
> leaves `F ≡ F̄` on every voxel however heterogeneous the material is.
> Any test that means to exercise the FFT correction needs `3×3×3` or
> larger. `test_composite_finite_local_solve.py` asserts the spread is nonzero for exactly this
> reason, and deliberately uses `2×2×2` in other tests for the opposite
> reason, because a `F̄` that cannot drift is what makes its host-side
> precondition transfer to the lattice verbatim.

### Failure behavior

| Driver | Code | Where it surfaces |
|---|---:|---|
| `local_solver.max_iter: 1` on a pair that needs 3–4 steps | `1` `max_iter` | every residual evaluation; step rejected |
| `det F̄ ≤ 0` at one boxel | `3` `nonpositive_macro_J` | that boxel only; neighbours untouched |

A rejected step is not a NaN step. The Taichi kernel writes **zeros**
into `P_cache` / `K4_cache` for the failing slot, sets
`SimData.local_constitutive_failed`, records the **smallest** failing
flat index in `composite_failed_voxel` (`atomic_min`) and the per-slot
code in the compact `failure_reason` field. `SimManager.step` then flips
the step to non-converged, restores the pre-step `F`, and warns
`status=local_constitutive_failed`; `mech_step` returns
`{"converged": False, …}`; `MacroDeformationGradientStrategy` raises
`RuntimeError` and stops the load schedule. The accepted `P` and `F`
fields are **bitwise** what they were before the rejected increment, and
finite.

The reason code and the voxel index are **not** in the `mech_step` dict
or the warning message. They live on `SimData` and in the compact cache;
`finite_combo_diagnostics_report` is what renders them, by name. That
asymmetry is asserted in `test_composite_finite_local_solve.py`, so a change that promotes
the reason into the message has to be made deliberately.

The latch clears on the next healthy evaluation — a failure rejects one
attempt, it does not poison the lattice.

### CPU performance (this host; not a CI gate)

| Stage | seconds |
|---|---:|
| manager construction (assemble + attach + wiring) | 0.86 |
| three-increment finite-strain solve, `4×3×2` | 8.30 |
| compact composite storage | 4752 bytes |

That 4752 B is exactly `6 × 792` — six pair boxels at the plan §17 row
(`c⁺` 8 + normal 24 + `a` 24 + `P_cache` 72 + `K4_cache` 648 + four
`i32` diagnostics 16). The `9×9` tangent is 82 % of it, which is why
compact per-boxel storage is mandatory and no full-lattice `9×9` exists.

Local pair solve launches over the run: 180. Cached-`K4` tangent
applications: 1110 — a `6.2×` replay ratio. Five pure `Apply_C_deps`
calls at the converged state trigger **0** solves and 30 replays, which
is the §12.4 hard acceptance invariant measured on the real Krylov path.

First-call Taichi compilation of the `9×9` tangent kernels dominates a
cold run and is not included above.

## Outputs

`output.fields` accepts `P`, `F` and the seven frozen §14.5 scattered
diagnostics:

```text
combo_local_iterations  combo_backprojection_count  combo_local_converged
combo_failure_reason    combo_a                     combo_J_plus  combo_J_minus
```

All seven are **pair-solve** quantities. Every voxel that is not a pair
boxel carries a documented sentinel: `-1` for the four `i32` views
(`0` would be ambiguous — zero iterations, zero back-projections, "not
converged" and reason `none` are all live pair values) and `0.0` for
`combo_J_plus` / `combo_J_minus`, which is provably not a live phase
Jacobian. `J^±` are recomputed at output cadence from the converged jump
against the live `F̄`; they are not stored, because the compact cache's
whole design point is to stay small.

Requesting any of them off the finite composite path raises a `KeyError`
that says so, rather than silently omitting the field.

`recover_finite_physical_phase_fields` aggregates pure voxels, pair
constituents and Taylor constituents into the **same four physical
buckets**; which of the three a voxel came from is invisible in the
result, which is the point. `⟨P⟩_p` is reference-volume weighted,
`⟨σ⟩_p` current-volume weighted, and the two weight sets are kept
separately because they are different measures.

## Invariants the workflow relies on

- Apps do not reimplement the laminate, the local Newton, or the Krylov
  loop (`INV-IMP-4`). The local solve is `ticonstit`'s; the outer Newton
  and inner GMRES are `tisolvers`'.
- The local solve runs **once per residual evaluation** and **never**
  inside a Krylov action. Instrumented, not assumed.
- No accepted pair state has `J^± ≤ 0`. Selective back-projection is
  mandatory in production.
- Compact per-boxel storage only; no full-lattice `9×9` tangent.
- Three- and four-phase boxels use the **declared** Taylor fallback, not
  a generalized ComBo solution. Its population is always reported, even
  when zero.

## Tests

- `apps/tifft/tests/integration/finite_strain/test_composite_finite_benchmarks.py`
- `apps/tifft/tests/integration/finite_strain/test_composite_finite_local_solve.py`
- `apps/tifft/tests/integration/finite_strain/test_composite_finite_example_smoke.py`
- `apps/tifft/tests/integration/finite_strain/test_composite_finite_lattice.py`
- `apps/tifft/tests/unit/domains/test_composite_finite_phase_output.py`
