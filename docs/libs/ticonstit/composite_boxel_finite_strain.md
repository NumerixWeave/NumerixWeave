# Finite-strain composite-boxel condensation

`ticonstit.CompositeBoxel` owns the **finite-strain** rank-one laminate
used by four-phase composite boxels, alongside the infinitesimal one
described in [composite_boxel.md](composite_boxel.md). The FFT app stores
the resulting effective PK1 stress and condensed `9×9` tangent and never
re-derives them inside a Krylov iteration.

This page describes the **current** host API. It does not re-derive the
condensation; the small-strain derivation in
[composite_boxel.md](composite_boxel.md) carries over, and the finite-strain
local-solver contract is the behaviour stated below.

## The law

`ticonstit.HyperElasticNeoHookeanLogJ` is the compressible Neo-Hookean
with the **log-`J`** volumetric term (plan §9):

```text
W(F) = ½ μ (tr(FᵀF) − 3) − μ ln J + ½ λ (ln J)²
P    = μ (F − F⁻ᵀ) + λ (ln J) F⁻ᵀ
```

It is deliberately *distinctly named*: the workspace already carries a
different Neo-Hookean energy, and the plan's §18 risk register lists
"existing Neo-Hookean is mistaken for the paper law" as a real hazard.
Both energies are documented; neither is the other's default.

- `HyperElasticNeoHookeanLogJ(lam, mu)` or `.from_E_nu(E, nu)` — exactly
  one parameterization, never a mixture. `(E, ν) → (λ, μ)` goes through
  `ticonstit.utils.elastic_tensor.lame_from_Ev`, the workspace's single
  conversion source.
- `stress_pk1(F)`, `tangent_pk1(F)`, `tangent_pk1_flat81(F)`,
  `energy(F)` — the NumPy twin; `stress_pk1_ti` / `eval_pk1` — the
  Taichi twin.
- `reference_stress_scale()` returns `σ₀ = λ + 2μ`, the P-wave modulus.
  It is a **required** part of the §13.3 compatibility gate: a law that
  cannot state its own stress scale is rejected at manager construction,
  because the local convergence criterion has no well-posed floor
  without it.
- `requires_history = False`. Stateless is a gate, not a convenience —
  the pair descriptors reject history-carrying or orientation-carrying
  constituents in the first release.

## The local solve

For a boxel of average deformation gradient `F̄`, plus-phase reference
fraction `c⁺ ∈ (0, 1)`, and reference interface normal `n`, the phase
gradients differ by a rank-one jump:

```text
F⁺ = F̄ + c⁻ a ⊗ n        F⁻ = F̄ − c⁺ a ⊗ n
```

so `c⁺F⁺ + c⁻F⁻ = F̄` holds identically for any `a`. The jump amplitude
is fixed by traction continuity:

```text
r(a) = (P⁺(F⁺) − P⁻(F⁻)) n = 0
```

`eval_composite_pair(F_bar, c_plus, normal_xyz, a_seed, law_plus,
law_minus, options)` solves this by Newton on the analytic `3×3`
Jacobian `K_lam` and returns a `FiniteCompositeBoxelResult`: the
converged `a`, both phase gradients and stresses, both phase Jacobians,
the effective `P_eff = c⁺P⁺ + c⁻P⁻`, and the condensed `9×9` tangent
`A_eff_flat81`. The argument order is frozen (`LOCAL_API_ARGS`), as is
the result's field set (`LOCAL_RESULT_FIELDS`).

Flat orderings, defined by index rather than transcribed from a printed
matrix:

```text
vec(F)[3i + J]                  = F_iJ
A_flat81[i·27 + j·9 + k·3 + l]  = A_iJkL
D[3i + J, p]                     = δ_ip · n_J        (9×3)
```

`Dᵀ vec(P) = P n` is the frozen consequence; a column-major
transcription of `D` gives a *different* operator, which is why the
index definition is normative.

### Convergence

```text
converged  ⟺  ‖r‖₂ ≤ abs_tol + rel_tol · max(‖t⁺‖₂, ‖t⁻‖₂, σ₀)
```

with `t^± = P^± n`. `σ₀` is a **floor**, not a scale: at `F̄ ≈ I` — the
first Newton state of every load step — both phase tractions vanish, and
a purely relative test with `abs_tol = 0` would demand an unreachable
residual. Per pair, `σ₀ = max(σ₀⁺, σ₀⁻)`; the stiffest constituent sets
the floor, so a soft phase cannot drag it below the stress the stiff one
actually carries.

### Selective back-projection

`J^±` are affine-then-linear in the scalar `β = a · m_β`, so
admissibility (`J⁺ > 0` *and* `J⁻ > 0`) is an open interval
`(β_min, β_max)` computed once per boxel by `finite_beta_interval`. An
undamped Newton step that would leave the interval is damped to the
midpoint by `finite_selective_backprojection` instead of being accepted
and failing at the next determinant gate. The projection is **mandatory
in production**; `selective_backprojection: false` is a diagnostic
setting and warns.

The `a = 0` seed is always admissible whenever `c^± > 0` and `J̄ > 0`, so
the projection always has somewhere to fall back to. That is also what
makes the warm-start reset rule below total.

### Warm start, not history

`a_cache` is a numerical warm start. The frozen rule list is:

1. initialize to zero;
2. update after every successful local solve;
3. a stale value is acceptable — the local solver re-equilibrates it;
4. reset to zero if inadmissible for the current `F̄` (i.e.
   `a·m_β ∉ (β_min, β_max)`, or non-finite);
5. **never commit as constitutive history**;
6. include in transaction rollback only if a test requires bitwise
   replay.

Rule 5's observable consequence is path independence: for these
stateless laws, a load path that unloads and returns to a previously
visited macro state must reproduce that state's cold-start answer
exactly. That is asserted in
`apps/tifft/tests/integration/finite_strain/test_composite_finite_local_solve.py`.

### Failure

A failure never raises. The result carries `converged = False` and one
of the frozen `FINITE_LOCAL_FAILURE_REASONS`:

| Code | Name | Raised when |
|---:|---|---|
| 0 | `none` | converged |
| 1 | `max_iter` | iteration cap reached |
| 2 | `singular_K` | `K_lam` is singular (row-equilibrated Hadamard guard) |
| 3 | `nonpositive_macro_J` | `det F̄ ≤ 0`, before any constituent call |
| 4 | `nonpositive_phase_J` | `J⁺ ≤ 0` or `J⁻ ≤ 0` at an accepted iterate |
| 5 | `nonfinite_input` | non-finite `F̄`, `a`, or law output |

The §8 post-projection recheck reuses code **4**; it is not a sixth code.
Structurally invalid input — a normal that cannot be normalized, or
`c_plus` outside `(0, 1)` — raises `ValueError` instead, because that is
a construction error rather than a per-boxel numerical failure.

`ValueError` vs reason code is the line between "this deck is wrong" and
"this boxel did not converge".

**The NumPy twin and the Taichi twin fail differently on purpose.**
`eval_composite_pair` sets `P_eff` / `A_eff_flat81` to all-NaN on
failure, so a host caller that ignores `converged` gets a loud answer.
The Taichi kernel leaves them at **zero**, because a GPU kernel cannot
raise and because the two twins must agree bit-for-bit on what the
*caches* contain. In both cases the failure is carried by the flags,
never by the tensor values.

## Three- and four-phase boxels

There is no multiphase laminate. `finite_taylor_mixture` is the declared
§11 fallback: every constituent is evaluated at `F̄` and the results are
mixed by volume fraction, `P_eff = Σ_p c_p P^(p)(F̄)`. No local solve, no
jump, no iteration count — which is why `FiniteTaylorMixtureResult` is
deliberately *not* shaped like the pair result, and why the reachable
reason set is only `("none", "nonpositive_macro_J", "nonfinite_input")`.
`max_iter` and `singular_K` presuppose a Newton the fallback never runs,
and `nonpositive_phase_J` cannot fire separately because `F^(p) = F̄`
makes every phase Jacobian equal to `J̄` — the macro gate already *is*
that check.

Stating the reachable set in production (`FINITE_TAYLOR_REACHABLE_REASONS`)
keeps a later phase from "closing the gap" by inventing an unreachable
branch.

## Storage convention

`P_eff` is a plain `3×3`; `A_eff_flat81` is the flat-81 `A_iJkL`. Unlike
the linear path there is no Pattern-2 / Mandel question: PK1 and `∂P/∂F`
are non-symmetric by construction, so there is no `6×6` reduction to get
wrong. Major symmetry of the effective tangent holds for hyperelastic
constituents and is checked as a `9×9` transpose norm.

## dtype

`f64` only for the first release (`FINITE_LOCAL_DTYPE`). The determinant
margin that the admissibility interval depends on is not safe in `f32`,
so the restriction is enforced at three independent places — deck
validation, factory construction, and cache allocation — rather than
documented and hoped for.

## What ticonstit does not own

- Pair HDF5s, coarse classification, and runtime IDs `4–10` — `tiprpo`.
- Compact per-boxel caches, the FFT residual/tangent dispatch, the phase
  reconstruction and the `combo_*` outputs — `tifft`
  ([workflow](../tifft-documentation/workflows/four_phase_composite_boxels_finite_strain.md)).
- `combo_normal_torch.py` is frozen and is not imported here.

## Analytic checks the FFT workflow uses

A **planar laminate** is not an approximation: for uniform `F̄` and a
two-phase laminate with normal `n`, the periodic finite-strain solution
*is* piecewise constant with `F^± = F̄ ± c^∓ a ⊗ n` and `(P⁺ − P⁻)n = 0`.
So a resolved fine binary FFT solve and a coarse ComBo pair lattice both
have to reproduce `eval_composite_pair` at that normal, and they do — to
`1e-15` relative on `⟨P⟩` and to machine precision on `F^±`.

The **paper pure-shear** case is the frozen A6 amplitude
`F̄ = diag(5/4, 4/5, 1)` (isochoric, `J̄ ≡ 1.0` exactly in f64) with
in-repo Lamé moduli. Keshav et al. Table 5 is not in the repository, so
the amplitude is recorded on the fixture as a **non-paper** choice rather
than presented as the paper's number.

## Tests

`libs/ticonstit/tests/composite_boxel/` covers the log-`J` law's stress
and tangent against finite differences, the local residual Jacobian, the
`β` interval and the projection algebra, Taichi/NumPy parity, the
effective-tangent re-equilibrated finite difference, and the frozen F0
contract registry. The end-to-end lattice benchmarks live in
`apps/tifft/tests/integration/finite_strain/`.
