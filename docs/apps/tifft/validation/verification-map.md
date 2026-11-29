# tifft Validation and Verification Map

Paths are relative to `apps/tifft/tests/` and include their tier directory, per
`docs/testing_strategy.md`.

| Target | Tests / evidence |
|---|---|
| Config and schema | `unit/config/test_config_loader.py`, `unit/factories/` config tests. |
| FFT backends | `unit/math/test_fft_taichi.py`, `unit/math/test_fft_pytorch.py`, `unit/factories/test_fft_backend_factory.py`. |
| Operators and tensors | `unit/operators/test_gops.py`, `unit/math/test_tensor_ops.py`. |
| Unified manager | `integration/manager/test_unified_manager.py`, `integration/strategies/test_macro_strain_load_steps.py`, `integration/wiring/test_sim_data_bridge_mech.py`. |
| Damage dispatch and solvers | `unit/factories/test_solver_factory.py`, PFF solver path tests. |
| Newton-Krylov knobs | `unit/config/test_sim_config_schema.py`. |
| Composite-boxel Jacobian policy | `integration/wiring/test_mechanical_sensitivity.py`. |
| modal-Amor split and degradation | `unit/config/test_modal_amor_pf_schema.py`, `integration/wiring/test_pf_history_drive.py`. |
| Per-axis phase-field `ell` | `integration/wiring/test_pf_aniso_ell_operator.py`. |
| Output | `unit/iopost/test_output.py`, `integration/iopost/test_output_formats.py`. |
| Capability surface | `capabilities/test_authoring.py`, `capabilities/test_documents.py`, `capabilities/test_runs.py`, plus `libs/nw-capabilities/tests/providers/test_tifft_provider.py`. |
| Examples | `integration/wiring/test_demo_smoke.py`, `examples/fft/demos/*`. |
| Four-phase composite boxels | `unit/domains/test_composite_boxel_compact_tangents.py`, `integration/domains/test_composite_boxel_fine_coarse.py`, `examples/fft/composite_boxel_4phase/`. |

Full package test command (includes compilation-heavy integration tests):

```bash
uv run pytest apps/tifft/tests -x
```

Documentation-only changes should also pass:

```bash
python3 tools/check_dependency_graph.py
git diff --check -- docs/apps/tifft apps/tifft/README.md
```
