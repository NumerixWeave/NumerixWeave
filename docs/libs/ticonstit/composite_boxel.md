# Linear composite-boxel condensation

`ticonstit.CompositeBoxel` owns the infinitesimal rank-one laminate
used by four-phase composite boxels. The FFT app stores the resulting
`C_eff` and never re-derives it inside a Krylov iteration.

The **finite-strain** laminate lives in the same module and is
documented separately in
[composite_boxel_finite_strain.md](composite_boxel_finite_strain.md):
it solves a local Newton problem per boxel rather than a closed-form
condensation, and its cached tangent is a `9×9`, not a `6×6`.

This page describes the **current** host API. It does not re-derive the
closed-form condensation (Keshav, Fritzen, and Kabel 2023, Table 5).

## What is implemented

For two SPD fourth-order stiffnesses `C⁺`, `C⁻`, a plus-phase fraction
`c⁺ ∈ [0, 1]`, and a unit interface normal `n`:

- `linear_composite_boxel(C_plus, C_minus, c_plus, normal_xyz)` returns
  `C_eff` as a `3×3×3×3` tensor, its Pattern-2 `6×6` projection, and
  the `3×3` acoustic matrix `K_lam`.
- Exact endpoints `c⁺ ∈ {0, 1}` return the surviving constituent.
- Identical constituents return that stiffness.
- The open interval uses a direct `3×3` solve for `K_lam` and the
  closed-form correction of the Voigt mixture. There is no
  finite-difference tangent and no per-probe `6×6` inversion.

`linear_composite_boxel_batch` (Route A, production) is chunked host
NumPy over a compact pair domain. `linear_composite_boxel_batch_taichi`
(Route B) is a comparison kernel; locals are pinned to `ti.f64`.
`linear_voigt_mixture` / `linear_voigt_mixture_batch` are the declared
three-/four-phase fallback, not a multiphase laminate.

`recover_linear_pair_fields` reconstructs `ε±`, `σ±`, and the jump
amplitude from a boxel-average strain. Mixture identity
`c⁺σ⁺ + c⁻σ⁻ = σ̄` holds at the f64 house bar.

## Storage convention

Pattern-2 is the **runtime storage** of `C_eff` for a `σ_6 = C_P2 ε_6`
product with tensorial shear components. It is not the SPD or symmetry
oracle. Eigenvalues and major-symmetry checks use the Mandel lift of
the Pattern-1 matrix (`tensor4_to_mandel`).

## What ticonstit does not own

- Pair HDF5s, coarse classification, and runtime IDs `4–10` — `tiprpo`.
- Compact domain fields, FFT residual/tangent, six-load report —
  `tifft` ([workflow](../tifft-documentation/workflows/four_phase_composite_boxels.md)).
- `combo_normal_torch.py` is frozen and is not imported here.

## Analytic check the FFT workflow uses

On `planar_x` (`c⁺=½`, `n=e_x`) the homogenized six-load `C_eff`
matches `linear_composite_boxel` at `rtol=1e-10`. n-aligned shears are
Reuss; in-plane shear is Voigt. That fixture is the oracle for those
modes; it is not a discriminator for plus/minus, gather order, or
Mandel vs Pattern-2.

## Tests

`libs/ticonstit/tests/composite_boxel/` covers identical phases, sign
reversal, phase swap, traction continuity, Milton oracle, and Route A/B
agreement. Anisotropic constituents through the tifft gather → store →
consume chain remain uncovered (Route B covers anisotropic `C±` on the
host).
