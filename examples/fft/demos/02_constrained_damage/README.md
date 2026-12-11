# Demo 02 — Constrained Phase-Field Damage

Same FFT-Galerkin homogenization shape as demo 01 (grid, random-spheres
microstructure, penny seed), but the seeded crack is not frozen: every
load step solves the bounded phase-field problem with the constrained
PDAS-CG solver (`solver.damage.phi_solver.type: pdas_cg`, at most 2000
iterations) in up to five staggered mechanical/phase passes. Both cards
state the quadratic AT1 law (`xi 1, m 2, a1 2, a2 -0.5, a3 0`, so
`g = kappa + (1 - kappa)(1 - d)^2`). The strain `eps_xx` ramps to 0.030
in 10 steps.

## What it shows

Measured on CPU (arm64, f64), about 105 s for the whole run:

| | |
|---|---|
| Damage above 0.05 outside the seed | from step 5 (`eps_xx` = 0.018) |
| Damage above 0.5 outside the seed | from step 8 (`eps_xx` = 0.027) |
| Peak homogenized stress `sigma_xx` | 597 at step 8 (`eps_xx` = 0.027) |
| Final stress | 227 at step 9 (`eps_xx` = 0.030) |
| Voxels with `d > 0.5` at the end | 2352 of 16384, one connected band |
| The band | a through-crack across the cell: 8 voxels thick in x, spanning y and z, through 8 inclusions |

So the run shows damage onset at the seed, a peak and a through-crack
with a sharp stress drop.

Steps 0-5 converge in 3-5 staggered passes. Steps 6, 7, 8 and 9 use all
five passes and report `converged=False` in the per-step diagnostics
(`stagger passes=5 converged=False`). Every PDAS solve converges within
its 2000-iteration cap: a phase solve that stops at the cap unconverged
fails the stagger pass and ends the run (`solver.damage.on_stagger_failure:
raise`). The reason the staggered iteration does not converge: with fixed
load steps, the problem snaps through when the crack localises, and the
staggered iteration cannot converge within one step while the equilibrium
jumps to the cracked state. A converged softening branch would need
adaptive load stepping (smaller steps or arc length through the snap),
which this route does not have. Read the last steps as the state after
the snap, not as a converged softening curve.

## How to run

```bash
uv sync --all-packages   # one-time setup from the repo root
TI_BACKEND=cpu uv run python examples/fft/demos/02_constrained_damage/run.py
```

Expected output layout matches demo 01 — see
[`../01_elastic_pff_random_spheres/README.md`](../01_elastic_pff_random_spheres/README.md#how-to-run)
for the directory tree and ParaView entry point.

## How it differs from demo 01

| Aspect | Demo 01 | Demo 02 |
|---|---|---|
| Microstructure, seed | Two-phase random spheres, penny seed | Same |
| Loading | `eps_xx` to 0.0015 | `eps_xx` to 0.030 |
| Mechanical solver | CG | Same |
| Damage | Frozen seed (`physics.damage.frozen`), no phase solve | Evolving, `phi_solver.type: pdas_cg` (Primal-Dual Active-Set + inner CG) |

PDAS imposes the box constraint exactly via active-set updates rather
than projecting after a gradient step.  It typically converges in fewer
outer iterations once the active set stabilises, at the cost of an
inner CG solve over the inactive subdomain per iteration.

## How to inspect

The output schema is identical to demo 01, so the ParaView walkthrough
in [demo 01's README](../01_elastic_pff_random_spheres/README.md#how-to-inspect)
applies verbatim.  What changes is the `damage` field: in demo 01 it is the
seed in every frame; here it is the bounded solution, which never
decreases between frames and ends as a band across the cell.

## How to modify

YAML → schema map is the same as demo 01 (`schema.py` is shared); the
difference is the `solver.damage` block (and no `physics.damage.frozen`):

| YAML key | Notes |
|---|---|
| `phi_solver.type` | `pdas_cg`. |
| `phi_solver.inner_method` | Krylov method for the inner solve on the inactive set (`cg` \| `minres` \| `gmres`). Honoured for PDAS — see issue #239. |
| `phi_solver.rtol`, `.maxiter` | Outer-loop tolerances. |

To experiment with a custom PF residual / operator, see
[`providers.md`](../../../../docs/apps/tifft/workflows/providers.md) — `pff_operator_builder`
and `pff_rhs_builder` are the two override surfaces involved.

## Troubleshooting

Demo 01's troubleshooting table applies verbatim.  PDAS-specific gotchas:

| Symptom | Likely cause | Fix |
|---|---|---|
| PDAS outer iterations stall (active set oscillates) | Loading step too large; constraint set flips every iteration | Reduce `solver.time.n_steps` step size or relax `phi_solver.rtol`. |
| Inner CG fails to converge | Operator near-singular on the inactive set | Try `phi_solver.inner_method: minres` (better behaved on indefinite systems). |

## Notes

- Migrated from `examples/fft/constrained_damage_example.py`, now retired
  (see `CHANGELOG.md`).
