# Demo 05 — Binary Allen-Cahn (3D, mixed Dirichlet/Neumann)

## What this demo does

A single order-parameter (species-free) binary Allen-Cahn model on a small
9×9×9-point grid (8 nm cube, dx = 1 nm), exercising schema-version-2
**field-keyed** boundary conditions with a **mixed Dirichlet/Neumann** policy
on the scalar `phis` field:

- **x axis** — Dirichlet: `phi = 0` at `x_min`, `phi = 1` at `x_max`.
- **y axis** — homogeneous Neumann (zero normal gradient).
- **z axis** — homogeneous Neumann (zero normal gradient).

`binary_allen_cahn` has no concentration field (`n_species = 0`), so `phis` is
its only boundary field; the "mix" lives in the per-face policies of that single
field. Dirichlet face values are single-component vectors in `[0, 1]` (`phis` is
unit-interval constrained), and the x axis carries 9 grid points — at or above
the 3-point minimum a Dirichlet face requires.

The model seeds φ = (1 + tanh((x − 4)/(2δ)))/2 with δ = 2 dx, which rises with
x like the prescribed faces, and sets W = 3γ/δ = 1.5 and κ = 6γδ = 12 from
γ = 1. The run (1 000 explicit steps of dt = 5·10⁹; relaxation time
1/(2LW) ≈ 3.3·10¹¹) relaxes the field to the steady front between the two
pinned faces. The model clamps dt at dx²/(4·dims·L·κ) ≈ 6.9·10⁹; forward Euler
with the 19-point Laplacian is stable up to 2/(L(16κ/3 + 2W)) ≈ 3.0·10¹⁰.

## Purpose

Demonstrates a mixed Dirichlet/Neumann 3D configuration end to end:
field-keyed schema-v2 policies, Dirichlet component vectors, per-axis
heterogeneity, and a steady state whose symmetry can be checked exactly.

## Running

```bash
TI_BACKEND=cpu uv run python run.py
```

## Expected runtime

- CPU (f64): a few seconds for the 1 000 steps on the 9×9×9 grid.

## What is validated

Final state of the full run, CPU f64:

| Check | Expected | Measured |
|---|---|---|
| Dirichlet faces | φ = 0 at x_min, 1 at x_max, bitwise | exact |
| y/z invariance max\|φ − φ[:, :1, :1]\| | ≤ 1e-14 | 0 |
| bounds | 0 ≤ φ ≤ 1 | [0, 1] |
| monotone in x | yes | yes |
| φ on the mid-plane x = 4 | 0.5 | 0.5 − 5·10⁻¹⁶ |
| antisymmetry φ(x) = 1 − φ(8 − x) | ≤ 1e-12 | 2.4·10⁻¹⁵ |
| steady state: change in one more step | 0 | 0 |

The steady profile along x is
0, 0.0955, 0.2085, 0.3455, 0.5, 0.6545, 0.7915, 0.9045, 1.

`apps/tipf/tests/e2e/test_binary_demo_acceptance.py` runs this config and
checks the table above; `test_binary_mixed_bc_3d_smoke` in
`apps/tipf/tests/e2e/test_3d_demo_smokes.py` checks the exact faces on a 10-step
run.

## Expected qualitative result

Per-step NPZ snapshots at steps 0, 100, …, 1 000 and the handoff files in
`results/05_binary_allen_cahn_mixed_bc_3d/`. `phis` is a front across x
(φ = 0 at `x_min`, φ = 1 at `x_max`, 0.5 in the middle), invariant along y and
z. The prescribed Dirichlet face values remain exact throughout the run.
