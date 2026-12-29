# tipf Validation and Verification Map

Paths are under `apps/tipf/tests`.

## Test layout

Tests live in five directories under `apps/tipf/tests`. `apps/tipf/tests/conftest.py`
applies the `unit`, `integration`, `regression` or `e2e` marker from the
directory name. Tests under `capabilities/` get no tier marker. The same
conftest owns the single session `ti.init(default_fp=ti.f64, arch=ti.cpu)`,
and individual test files must not call `ti.init()` themselves. The full
taxonomy is in `docs/testing_strategy.md`.

| Directory | What it holds |
|---|---|
| `apps/tipf/tests/unit` | Pure unit tests of single modules. |
| `apps/tipf/tests/integration` | Manager, strategy and model wiring across modules. |
| `apps/tipf/tests/regression` | Frozen goldens, analytic references and performance gates. |
| `apps/tipf/tests/e2e` | Shortened end-to-end demo and CLI smokes. |
| `apps/tipf/tests/capabilities` | The tipf `nw-capabilities` provider: documents, authoring, runs. |

## Unit tests: what they cover

| Target | Tests |
|---|---|
| Config schema v2, loader, physics knobs | `apps/tipf/tests/unit/config` |
| Boundary schema, `BoundaryPlan` compile/bind, projection, mixed-face topology | `apps/tipf/tests/unit/bcs` |
| Grid construction (2-D/3-D, BC-neutral) | `apps/tipf/tests/unit/grid` |
| Initial-condition setters | `apps/tipf/tests/unit/initialization` |
| Integrators, matrix-free operators, lifted Helmholtz and IMEX RHS | `apps/tipf/tests/unit/integrators` |
| Model registry, protocol contracts, Binary Allen-Cahn, KKS coupling helpers, stencil guards | `apps/tipf/tests/unit/models` |
| Stencils, including the conservative 19-point link operator and KKS species flux | `apps/tipf/tests/unit/stencils` |
| Explicit-FD step-plan contract | `apps/tipf/tests/unit/strategies` |
| Precision invariant and allow-list | `apps/tipf/tests/unit/precision` |
| Debug toolkit (`tipf.debug.*` and its CLI) | `apps/tipf/tests/unit/debug` |
| Package import and version | `apps/tipf/tests/unit/package` |
| Strategy comparison harness (energy, CSV rows) | `apps/tipf/tests/unit/test_compare_harness.py` |

## Integration tests

| Target | Tests |
|---|---|
| `UnifiedSimManager`, factory, precision and boundary-plan wiring | `apps/tipf/tests/integration/manager` |
| Binary Allen-Cahn analytic checks and IMEX split | `apps/tipf/tests/integration/models` |
| Cubic anisotropy of KKS: pair fields and phase rates against a NumPy form of the law, zero strength against isotropic, a symmetric domain against its half on every wall | `apps/tipf/tests/integration/models/test_kks_cubic_anisotropy.py` |
| Cubic anisotropy on x-slabs against the serial run, with stale-exchange negatives | `apps/tipf/tests/integration/parallel/test_kks_cubic_x_slab_vs_serial.py` |
| IMEX splitting of the stiff interfacial term | `apps/tipf/tests/integration/integrators` |
| `ImplicitFDStrategy` (backward Euler via tisolvers Newton-Krylov) | `apps/tipf/tests/integration/strategies` |
| Handoff channels | `apps/tipf/tests/integration/handoff` |
| Example configs under `examples/pf` validate at schema version 2 | `apps/tipf/tests/integration/examples` |

## Numerical regression tests

| Target | Test | Reference and tolerance |
|---|---|---|
| Explicit-FD trajectory | `apps/tipf/tests/regression/test_explicit_fd_strategy_trajectory.py` | Frozen golden `apps/tipf/tests/regression/fixtures/explicit_fd_trajectory_golden.npz`, captured once from the legacy `KKSModel.Execute()` loop (13x7 cells, 3 phases, 1 species, CASE_2, Neumann, 10 steps, f64 CPU). `rtol=1e-12`. |
| KKS 2-D Neumann trajectories | `apps/tipf/tests/regression/models/test_kks_model.py` | Goldens `apps/tipf/tests/regression/fixtures/kks_2d_neumann_golden_01a.npz` and `apps/tipf/tests/regression/fixtures/kks_2d_neumann_golden_02a.npz`, `rtol=1e-10`, fixed seed and step count. |
| KKS conservative transport | `apps/tipf/tests/regression/models/test_kks_model.py` | Global species balance at `rtol=1e-11`, plus parity against the 02a golden at `rtol=1e-10, atol=0`. |
| Dirichlet lift | `apps/tipf/tests/regression/test_lifting_correctness.py` | Independent dense Dirichlet-elimination references: solves (solver `rtol=1e-13`) match at `rtol=1e-9`, projected residuals at `rtol=1e-12`, plus adjoint and symmetry checks at `rtol=1e-10`–`1e-11`. |
| Binary Allen-Cahn strategy and BC matrix | `apps/tipf/tests/regression/test_binary_mixed_boundary_matrix.py` | Seeded random states per dimension and BC policy against independent NumPy references at `rtol=1e-6` to `1e-12`. The 2-D periodic trajectory is also pinned bitwise (`np.array_equal`) to the pre-feature baseline. Cases also assert that a deliberately wrong reference does not match. |
| Handoff time metadata | `apps/tipf/tests/regression/test_handoff_time_metadata.py` | Archives record the time step that was actually integrated. |
| Boundary-runtime performance | `apps/tipf/tests/regression/test_boundary_performance_gates.py` | Kernel-launch counts from the Taichi kernel profiler, `trace_memory` allocation snapshots, warmed wall-clock medians. |

### Fixtures and provenance

- The 01a and 02a KKS goldens are regenerated by hand with
  `apps/tipf/tests/regression/fixtures/_capture_kks_2d_neumann_goldens.py`. It is
  not a pytest test. They were captured from the current `KKSModel` after the
  boundary-conditions rework changed the 2-D Neumann discretization on purpose.
  The rationale is in
  `apps/tipf/tests/regression/evidence/kks_2d_neumann_species_balance.md`.
- The explicit-FD golden cannot be regenerated: the `Execute()` loop it came
  from has been deleted. Its capture protocol and provenance keys are in the
  test module docstring.
- `*.npz` is gitignored at the workspace root, so a regenerated golden must be
  force-added (`git add -f`).
- SHA-256 at this revision:

  | Fixture | SHA-256 |
  |---|---|
  | `explicit_fd_trajectory_golden.npz` | `7f14f5d5bf03a574964ed690c4b5ef7cdc23863b61a26fb6be521dafdc36b15d` |
  | `kks_2d_neumann_golden_01a.npz` | `92291cd472c8cec54e606158e98fc4f821235d973cafe6cbe5d45eea0da146ee` |
  | `kks_2d_neumann_golden_02a.npz` | `abbb43cdc231c4810a21437f8debef3e1ae4d30c16e728dac4a3d823215509d6` |

## End-to-end tests

| Target | Tests |
|---|---|
| Shortened 3-D demos and the supported strategy matrix | `apps/tipf/tests/e2e/test_3d_demo_smokes.py` |
| `python -m tipf.compare` CLI | `apps/tipf/tests/e2e/test_compare.py` |
| Full runs of the binary Allen-Cahn demos (01a `config_binary_ac.yaml`, 05) against the analytic tanh front and the symmetric steady state | `apps/tipf/tests/e2e/test_binary_demo_acceptance.py` |

## Capability provider

| Target | Tests |
|---|---|
| Schema-v2 round trips, legacy recognition and migration, catalog and registry references, import boundaries | `apps/tipf/tests/capabilities/test_documents.py` |
| Authoring profile, guided controls, template discovery, closed operation set | `apps/tipf/tests/capabilities/test_authoring.py` |
| `RunSpec` preparation, runner events, failure classification, cancellation and cleanup | `apps/tipf/tests/capabilities/test_runs.py` |

The legacy-migration checks read the archived cases in
`examples/pf/legacy_analysis/cases`. The migration CLI itself is covered by
`tools/tests/test_migrate_tipf_case.py`.

## Not covered by pytest

| Target | Evidence |
|---|---|
| Docs to source sync | The docs-sync-checker review agent. See `docs/testing_strategy.md` §4. |

## Commands

Package suite:

```bash
uv run pytest apps/tipf/tests --strict-markers -q
```

One tier:

```bash
uv run pytest apps/tipf/tests -m regression -q
```

Documentation-only changes should also pass:

```bash
python tools/check_dependency_graph.py
uvx ruff@0.15.10 format --check .
uvx ruff@0.15.10 check .
```
