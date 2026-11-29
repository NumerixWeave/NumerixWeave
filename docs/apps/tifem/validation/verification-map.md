# tifem Validation and Verification Map

This map names the tests that cover each target; it does not report the
result of a test run.

| Target | Tests / evidence |
|---|---|
| Import and unified manager initialization | `apps/tifem/tests/integration/manager/test_unified_sim_manager_wiring.py`. |
| Config schema and migration | `apps/tifem/tests/unit/manager/test_config_loader.py`, migration and legacy wrapper tests. |
| Component/factory wiring | `test_component_factory.py`, `test_material_factory.py`, `test_operator_factory.py`, `test_solver_factory.py`. |
| Solve strategies | `test_strategy_base.py`, `test_strategy_orchestrator.py`, `test_single_physics_strategy.py`, `test_staggered_multiphysics_strategy.py`, quasi-static/explicit/implicit tests. |
| Sub-solvers and solver contracts | `apps/tifem/tests/integration/manager/test_sub_solvers.py`, `apps/tifem/tests/integration/solvers/test_solver_contracts.py`. |
| FE operators and integrators | FE operator, integrator, block-Jacobi, thermal, phase-field, and regression tests under `apps/tifem/tests`. |
| Boundary conditions and loads | `apps/tifem/tests/unit/bc_loads/`, radiation tests, thermal BC tests. |
| Output and post-processing | IOPost and VTU-assembler tests under `apps/tifem/tests/unit/io/`; SPR recovery and FastDump are tested with their implementation in `libs/tiprpo/tests`. |
| Example propagation | `examples/fem/tests/` (selected demo checks). |
| Capability provider contracts | `apps/tifem/tests/capabilities/` and the shared `nw-capabilities` provider-conformance suite. |
| Document and run integration | `tools/run_studio_integration.py` against the public capability HTTP protocol. |

Full package test command (includes compilation-heavy integration tests):

```bash
uv run pytest apps/tifem/tests -x
```

Documentation-only changes should also pass:

```bash
python3 tools/check_dependency_graph.py
git diff --check -- docs/apps/tifem apps/tifem/README.md
```

Studio's JavaScript and Rust gates live in its independent repository.
