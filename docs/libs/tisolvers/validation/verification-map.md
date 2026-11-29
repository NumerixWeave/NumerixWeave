# tisolvers Validation and Verification Map

This is a map from each area of the package to the tests that cover it, not a
record of a test run.

| Target | Tests / evidence |
|---|---|
| Linear solvers | `libs/tisolvers/tests/unit/linear/test_linear_solver_base.py`, `libs/tisolvers/tests/unit/linear/test_gmres.py`, `libs/tisolvers/tests/unit/gpu/test_solver_backend_smoke.py`. |
| Preconditioners | `libs/tisolvers/tests/unit/linear/test_block_jacobi.py`, `libs/tisolvers/tests/unit/linear/test_additive_schwarz.py`, `libs/tisolvers/tests/integration/linear/test_additive_schwarz_pcg.py`. |
| Nonlinear solvers | `libs/tisolvers/tests/unit/nonlinear/test_newton_krylov.py`, `libs/tisolvers/tests/unit/nonlinear/test_lbfgs.py`, `libs/tisolvers/tests/unit/nonlinear/test_fr_ncg.py`. |
| Arc-length path following | `libs/tisolvers/tests/unit/nonlinear/test_arc_length.py`: von Mises truss cubic snap-through (analytic path, limit point), unit-circle snap-back with a nonsymmetric Jacobian (GMRES / BiCGSTAB, secant predictor, finite-difference operator), linear problem to `rtol = 1e-10`, step controllers (built-in `iterations` / `ratio` against the closed-form rules, user controller with reject → cut-back, rotation bound on `turn_cos`), stop criteria, `history` modes (keys per mode, totals equal), host-transfer budget held under every controller. |
| Damage solvers | `libs/tisolvers/tests/unit/damage/test_damage_solvers.py`, `libs/tisolvers/tests/regression/damage/test_damage_scalar_workspace.py`, `libs/tisolvers/tests/unit/damage/test_pdas.py`. |
| Consuming app contracts | `apps/tifem/tests/integration/solvers/test_solver_contracts.py`, `apps/tifem/tests/unit/manager/test_solver_factory.py`, and `apps/tifft/tests/unit/factories/test_solver_factory.py`. |

Full package command (includes Taichi compilation):

```bash
uv run pytest libs/tisolvers/tests -x
```

Documentation-only changes should also pass:

```bash
python3 tools/check_dependency_graph.py
git diff --check -- docs/libs/tisolvers libs/tisolvers/README.md
```
