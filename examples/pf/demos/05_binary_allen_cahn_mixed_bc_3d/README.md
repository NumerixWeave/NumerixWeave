# Demo 05 — Binary Allen-Cahn (3D, mixed Dirichlet/Neumann)

> **Retired from the current release.** This demo is not validated: mobility x dt is ~1e-21, so the field never changes. `tools/run_all_demos.py` skips it unless `--include-retired` is passed; see `examples/retired_demos.toml`.

## What this demo does

A single order-parameter (species-free) binary Allen-Cahn model on a small
8×8×8 grid, exercising schema-version-2 **field-keyed** boundary conditions
with a **mixed Dirichlet/Neumann** policy on the scalar `phis` field:

- **x axis** — Dirichlet: `phi = 1` at `x_min`, `phi = 0` at `x_max`. The order
  parameter is pinned at the two x faces, holding a stationary tanh front across
  the x direction.
- **y axis** — homogeneous Neumann (zero normal gradient).
- **z axis** — homogeneous Neumann (zero normal gradient).

`binary_allen_cahn` has no concentration field (`n_species = 0`), so `phis` is
its only boundary field; the "mix" lives in the per-face policies of that single
field. Dirichlet face values are single-component vectors in `[0, 1]` (`phis` is
unit-interval constrained), and the x axis carries 9 grid points — at or above
the 3-point minimum a Dirichlet face requires.

## Purpose

Demonstrates a mixed Dirichlet/Neumann 3D configuration for the boundary-
conditions work: field-keyed schema-v2 policies, Dirichlet component vectors,
and per-axis heterogeneity in one small, CI-affordable example.

## Running

```bash
TI_BACKEND=cpu uv run python run.py
```

## Expected runtime

- CPU (f64): a few seconds for the 10-step smoke on the 8×8×8 grid.

## Expected qualitative result

A tanh-like front in `phis` across the x direction (φ ≈ 1 near `x_min`, φ ≈ 0
near `x_max`), invariant along y and z. The prescribed Dirichlet face values
remain exact at `x_min` / `x_max` throughout the run.
