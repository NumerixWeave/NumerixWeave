# Finite-strain composite-boxel local fixtures

Ten deterministic **local** (single-boxel) fixtures for the finite-strain
composite-boxel local solve.

The capability matrix, the frozen solver options and the failure-reason
table live in `libs/ticonstit/tests/_helpers/combo_finite_contract.py`;
this file is a prose summary of that module, never the other way round.

These are *local* fixtures. The *geometry* fixtures (fine label images,
pairwise ComBoNormal HDF5, coarse classification) of the linear composite
boxel stay at `libs/tiprpo/tests/_fixtures/composite_boxel/`.

## Layout

```text
composite_boxel_finite/
  README.md            # this file
  SHA256SUMS           # sha256 of every expected.json
  generate.py          # deterministic regenerator (numpy + ticonstit only)
  identical_phases/expected.json
  moderate_contrast/expected.json
  high_contrast/expected.json
  thin_plus/expected.json
  thick_plus/expected.json
  lower_bound_crossing/expected.json
  upper_bound_crossing/expected.json
  nonsymmetric_fbar/expected.json
  pure_shear_paper/expected.json
  invalid_macro_j/expected.json
```

## What a record contains

| Block | Contents |
|---|---|
| `intentional_degeneracy` | what this fixture deliberately cannot see |
| `may_certify` | sorted copy of `CERTIFIES[name]` in the helper |
| `local_solver_options` | copy of the frozen `local_solver` block |
| `inputs` | `F_bar`, `c_plus`, `normal_raw_xyz`, `a_seed_xyz`, two material blocks |
| `derived` | `c_minus`, unit normal, `J_bar`, `F_bar_asymmetry`, `sigma0_pair`, and (valid-`J` fixtures only) `q_xyz`, `eta`, `m_beta_xyz`, `beta_lo`, `beta_hi` |
| `admissibility_samples` | per jump amplitude `a`: `beta`, `J^±` by the matrix-determinant lemma **and** by direct `det`, and the volume-average residual |
| `projection` | crossing fixtures only: `a0`, naive `a_trial`, `beta_c`, `beta_star`, `a_star`, orthogonal residual |
| `expected_failure` | rejection fixtures only: reason name + frozen int code |

Everything above is **law-free**: macro/phase kinematics, the
phase-Jacobian admissibility interval, and the selective back-projection
algebra need no constitutive response, so the fixtures do not depend on
any reference law. The material blocks carry elastic parameters and the
frozen reference stress scale only — no stress, no tangent.

## Fixtures and their intentional degeneracy

Full text lives in `DEGENERACY` in the helper module. Summary:

| Fixture | Deliberately blind to |
|---|---|
| `identical_phases` | everything downstream of `ΔA` — `ΔA ≡ 0`, so the condensation term vanishes; `F̄` diagonal, `n = e_x` |
| `moderate_contrast` | condensation *sign* (only 2× contrast ⇒ the term is a small correction) |
| `high_contrast` | a `1/c⁺ ↔ 1/c⁻` swap (`c⁺ = 1/2` exactly) |
| `thin_plus` | the `x` component of the normal (`n_x ≡ 0`) |
| `thick_plus` | same as `thin_plus` — it *is* `thin_plus` under the complete swap |
| `lower_bound_crossing` | whether the reference law's Newton step really oversteps (the trial step is prescribed data) |
| `upper_bound_crossing` | same, plus it shares `lower_bound_crossing`'s geometry |
| `nonsymmetric_fbar` | a permutation of the normal's components (`n = (1,1,1)/√3`) |
| `pure_shear_paper` | any volumetric term that only misbehaves at `J ≠ 1` (`J̄ ≡ 1`); `n_z ≡ 0` |
| `invalid_macro_j` | anything past the sign gate — `det F̄ = −1` exactly, not near-singular |

Reason codes `singular_K` (2) and `nonfinite_input` (5), and the Taichi
twin, have **no** stored fixture; the tests that cover them build their
inputs in-test (see `CONTRACT_LEDGER` in the helper module).

## Regenerate

```bash
uv run python libs/ticonstit/tests/_fixtures/composite_boxel_finite/generate.py
```

Running it twice must rewrite every `expected.json` byte-identically and
reproduce `SHA256SUMS`. No RNG, no timestamps, no environment probing:
every number is an exact literal or a closed-form function of literals.

## Integrity tests

```bash
uv run pytest libs/ticonstit/tests/composite_boxel/test_finite_fixture_integrity.py -q
uv run pytest libs/ticonstit/tests/composite_boxel/test_finite_frozen_contracts.py -q
```
