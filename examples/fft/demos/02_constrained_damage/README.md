# Demo 02 — Constrained Phase-Field Damage

Same FFT-Galerkin homogenization shape as demo 01, but routes the
phase-field sub-solve through the constrained (PDAS-CG) variant
instead of the unconstrained FISTA path.  Prefer this demo when the
unilateral bound `0 ≤ d ≤ 1` is active for a non-trivial fraction of
voxels (sharp localisation, irreversibility-driven evolution).

## How to run

```bash
uv sync --all-packages   # one-time setup from the repo root
TI_BACKEND=cpu uv run python examples/fft/demos/02_constrained_damage/run.py
```

Expected output layout matches demo 01 — see
[`../01_elastic_pff_random_spheres/README.md`](../01_elastic_pff_random_spheres/README.md#how-to-run)
for the directory tree and ParaView entry point.

## How to differ from demo 01

| Aspect | Demo 01 | Demo 02 |
|---|---|---|
| Microstructure | Two-phase random spheres | Same |
| Mechanical solver | CG | Same |
| `phi_solver.type` | `fista` | `pdas_cg` (Primal-Dual Active-Set + inner CG) |

PDAS imposes the box constraint exactly via active-set updates rather
than projecting after a gradient step.  It typically converges in fewer
outer iterations once the active set stabilises, at the cost of an
inner CG solve over the inactive subdomain per iteration.

## How to inspect

The output schema is identical to demo 01, so the ParaView walkthrough
in [demo 01's README](../01_elastic_pff_random_spheres/README.md#how-to-inspect)
applies verbatim.  What changes is the `damage` field's shape: with
PDAS the constraint boundary should be sharper — voxels at `d = 1`
and `d = 0` exactly, with a thinner transition band than FISTA
produces.

## How to modify

YAML → schema map is the same as demo 01 (`schema.py` is shared); the
only difference is in `solver.damage.phi_solver`:

| YAML key | Notes |
|---|---|
| `phi_solver.type` | `pdas_cg` here (vs `fista` in demo 01). |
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
