# NumerixWeave Testing Strategy

This document is the **single source of truth** for how tests are organized,
named, selected in CI, and retired.

**The principle:** tests are CI/CD assets that protect behavior, not records
that development happened.

---

## 1. Taxonomy — directories are tiers

The target layout organizes each workspace member's suite by **purpose**, one
directory per tier, filed by **subsystem** inside each tier. Most tests in the
six mechanics members now follow it; current exceptions are listed in §7:

```
<member>/tests/
├── conftest.py       # member fixtures + the tier auto-marker hook (§2)
├── unit/             # single function or kernel; ti.init(cpu) allowed; ≤10s
├── integration/      # multiple components composed (assembly+solver,
│                     #   manager+config, law+return-map); ≤60s
├── regression/       # bug pins, named by issue: test_issue440_*.py
├── e2e/              # full pipelines / demo-level runs; mark `slow` if >60s
├── plan_tests/       # QUARANTINE — tests of a change still in progress (§5)
└── _helpers/         # shared non-fixture utilities; tests NEVER import tests
```

Legacy tier vocabulary maps as: Tier A → `unit/` (no taichi), Tier B →
`unit/` (kernel correctness, taichi CPU), Tier C → `integration/` or `e2e/`.

Orthogonal markers decorate individual tests regardless of directory:
`slow`, `gpu`, `gui`, `requires_display`, `requires_gmsh`,
`requires_pyvista`, `requires_meshio`.

## 2. Markers — applied by location, enforced strictly

The tier marker is applied automatically from the directory, so placement
adds a tier classification. Tests outside those directories do not receive a
tier from this hook, and explicit markers can still add other classifications.
The six mechanics members implement the hook in `tests/conftest.py`:

```python
_TIERS = ("unit", "integration", "regression", "e2e")

def pytest_collection_modifyitems(items):
    for item in items:
        parts = item.path.parts
        for tier in _TIERS:
            if tier in parts:
                item.add_marker(tier)
                break
```

Root `addopts` carries `--strict-markers`: an undeclared marker fails
collection instead of silently selecting nothing.

## 3. Naming and hygiene rules

1. **Name by subject, never by process.** `test_field_registry_coupled_groups.py`,
   not `test_P1-1.py`. Regression tests name the issue:
   `test_issue440_implicit_dynamic_fixture.py` — the issue number *is* the
   subject there.
2. **Docstrings describe behavior**, not tasks. No plan-file paths, no plan
   line numbers, no task IDs outside `plan_tests/` (development plans are not
   part of this repository; the failure registry ships in `.knowledge/`).
   Preserve failure-registry pointers; plan references are not evidence.
3. **Tests never import tests.** Shared logic goes to `_helpers/` or a
   fixture in `conftest.py`. (Cross-test imports are what broke combined
   pytest invocations.)
4. **No `__init__.py` in tier directories.** The root config uses
   `--import-mode=importlib`; unique file basenames per member keep
   collection collision-free. Shared support packages that tests import by
   name carry one: the `_helpers/` folders, and `constitutive_harness/` and
   `composite_boxel/` in `libs/ticonstit/tests`.
5. **Numerical conventions**: `rtol=1e-10` for `ti.f64` reference checks,
   `rtol=1e-5` for `ti.f32` or nondeterministic reductions; guard NaN/Inf
   explicitly; reuse the member's Taichi fixtures from `conftest.py`.

### Taichi runtime and kernel cache

Each member's `tests/conftest.py` owns the Taichi runtime; a test file does not call
`ti.init` at import or in a test body to get the suite settings.

| Member | Runtime a test gets | How a test asks for another one |
|---|---|---|
| tisolvers | a fresh program before every test (autouse `_taichi_clean`) on `TI_ARCH`, `TI_DEFAULT_FP` and `TISOLVERS_TEST_FAST_MATH` | the `taichi_suite_init` fixture: `taichi_suite_init(default_fp=ti.f32)` starts a new program that changes only what is named, so the fast-math mode still applies |
| tifft | a fresh program before every test (autouse `_taichi_clean`) | a fixture that calls `ti.reset()` + `ti.init(...)` with its settings |
| tifem | one program for the session; `_taichi_runtime_guard` restores it when an earlier test left none and starts a new one before a test once it holds 384 SNode trees | `fresh_taichi_cpu_runtime_per_test` (per test; with the marker `small_models` it compiles without the control-flow optimization and runs on four threads) or `fresh_taichi_cpu_runtime` (per module) |
| ticonstit | one program for the session, restored before a test when an earlier one left none | a module- or function-scoped fixture that calls `ti.reset()` + `ti.init(...)` |
| tipf | one program for the session | a fixture that calls `ti.reset()` + `ti.init(...)` and restores the suite settings afterwards |

A test asks for its own program when it changes `arch`, `default_fp`, `fast_math`,
`debug`, `cfg_optimization`, `advanced_optimization` or the thread count, when it
asserts on a fresh runtime (tree counts, cold compiles), or when it builds more
SNode trees than the shared program can take (Taichi 1.7.4 crashes on the 513th
tree of one program; a tifem manager build adds about 45).

A reset is cheap: `ti.init` plus `ti.reset` cost about 0.1 s per test on a CPU.
It does not make a parameter case compile its kernels again. The kernels compile
again because each case builds new fields and new solver objects, and Taichi keys
its in-memory kernel cache on them; running the cases of a file on one shared
program compiled the same number of kernels (measured on four tisolvers files).
What saves compile time is Taichi's offline cache, keyed on the kernel's code and
settings. It only serves a kernel compiled earlier in the same process after
`ti.reset()`, because a program writes its new entries when it ends. So with the
cache on, a fresh program per test is faster than one shared program on a cold
cache, and keeping per-test resets is the right default where the cases repeat
the same kernels. The Python front end (turning a kernel into Taichi IR) runs for
every new object either way; the offline cache does not skip it.

The repository-root `conftest.py` gives every local run its own offline cache when
the environment sets neither `TI_OFFLINE_CACHE` nor `TI_OFFLINE_CACHE_FILE_PATH`
(cluster jobs set both):

```
~/.cache/numerixweave/test-ticache/<checkout>/<engine>/<member>
```

held under a lock for the whole run, or a temporary directory when another run holds
that lock. `<engine>` is the Taichi distribution (`taichi` or `nw-engine`) with its
version and build commit, a digest of the installed core library, the Python minor
version and the platform, for example
`taichi-1.7.4-b4b956fdaa67-<digest>-py3.13-darwin-arm64`, so switching engine or
Python in the same checkout never loads the other install's kernels. The build commit
is fixed when the engine build is configured, so a rebuilt wheel can report the old
one; the digest (the first 12 hex digits of the sha256 of `taichi_python*.so` or
`.pyd`, `nolib` when it cannot be found) tells such builds apart. It is memoised in
`test-ticache/core-digests.json` by the library's path, size and mtime, so an
unchanged library is hashed once. Taichi's own key adds the
kernel code and the compile settings (`arch`, `default_fp`, `fast_math`, optimisation
flags). The pytest header names the directory in use. Concurrent runs never write one
cache directory (lessons L404, L230), and suites whose files pass
`offline_cache=False` unless `TI_OFFLINE_CACHE` is set now run with the cache on
locally, as they do on the cluster.

Under pytest-xdist each worker inherits the controller's cache directory and moves
to `<dir>/<worker id>` (`gw0`, `gw1`, ...) under it, with the same lock rule, so
workers never write one directory either. This applies to an inherited directory
set by a cluster job too; a worker changes nothing when `TI_OFFLINE_CACHE` is `0`.

`NW_TEST_TI_CACHE` selects the behaviour: unset or `1` the persistent directory,
`clear` empties it before the run, `session` uses a temporary directory, `0` leaves
the environment untouched. When a test segfaults in code the change does not touch,
rerun it with `TI_OFFLINE_CACHE=0` before blaming the change; if that run passes, the
cache held a bad entry (L230): run once with `NW_TEST_TI_CACHE=clear`.

## 4. What is *not* a test (the meta-test ban)

The following never belong in a pytest suite. Delete on sight; their job is
done by other machinery:

| Anti-pattern | Where it actually belongs |
|---|---|
| Asserting docstring existence/length/wording ("mentions `assemble_residual`") | Code review |
| Running ruff/format/lint via `subprocess` inside a test | The Ruff CI job |
| "All phase-N tests pass" aggregator tests | Meaningless post-merge; CI *is* the aggregator |
| Asserting a doc/`.md` file mentions a string | Documentation review |
| Permanently-skipped stubs (`pytest.skip("stub — implement after …")`) | Deleted at plan closure (§5) |

These were acceptance-criteria verifiers — legitimate *while* a change is
in progress, dead weight after it. The lifecycle below prevents them from
accumulating again.

## 5. The plan-test lifecycle (quarantine → graduate or die)

Tests written ahead of an implementation, as acceptance criteria of a larger
change, start in `<member>/tests/plan_tests/`. That location is a
**quarantine with a lifetime**, not a home:

1. **Scaffold**: each stub carries a `Graduation:` header in its module
   docstring naming the intended destination
   (`tests/<tier>/<subsystem>/test_<subject>.py`).
2. **Implement**: the stubs become real asserting tests in place, keeping the
   `Graduation:` header intact.
3. **Close**: when the change is complete, every file of it in quarantine
   either **graduates** — moved to its tier directory, renamed by subject,
   docstrings rewritten to describe behavior — or **dies** (process
   meta-tests per §4, never-implemented stubs, tests made redundant by
   graduated siblings).

**Invariant: `plan_tests/` on the default branch contains only files of
changes still in progress.** An empty quarantine is the steady state.

## 6. CI selection — current implementation and target policy

The main test workflow, `.github/workflows/ci.yml`, runs on pull requests into
`dev` and `main`, on pushes to `main`, and on manual dispatch. `ruff.yml` and
`dep-graph.yml` use the same triggers.

On a pull request or push each member runs the fast selection in
`tools/ci/pr_member_tests.sh` (nw-flowtrace: its full suite; tipf: unit + integration + regression, not
`slow`; members with a `tests/unit` tree: that tree; the rest: `unit`-marked
tests; GPU, GUI, display and optional-dependency markers excluded). The member
matrix runs on Ubuntu and macOS (`ubuntu-latest`, `macos-latest`), with
`NW_REQUIRE_GMSH=1` so a missing gmsh fails the mesh-building tests instead of
skipping them.

| Manual selection | Implemented behavior |
|---|---|
| Member matrix | Ubuntu and macOS; full suites for `nw-flowtrace`, `tisolvers`, `tiprpo`, `tifem`, and `tipf`; `tifft` selects `not slow` |
| `run_ticonstit=true` | Opt-in full `ticonstit` suite on Ubuntu; excluded from the default matrix |
| `run_tifft_slow=true` | Opt-in `tifft -m slow` gate on Ubuntu after the member matrix |
| Other jobs | Cross-package, tools, and capability-platform checks; the aggregate job requires these and the member matrix to succeed. The `capability-platform` job is where the `nw-capabilities` suite and the apps' capabilities tests gate; they are not part of the offline GPU gate |

Manual CI runs are not cheap smoke checks: full member suites may compile
Taichi kernels and require substantial time.

The intended policy remains bounded PR checks, broader CPU regression/e2e
coverage, and separately authorized GPU validation. The previous five-minute
PR and twenty-minute merge budgets were targets, not measured guarantees.
Use one pytest invocation per member. Hosted jobs use CPU runners; they do
not establish CUDA or Metal qualification.

### Short list and complete run

Two sets of tests decide whether a tree can be published:

| Branch | Tests |
|---|---|
| `dev` | the short list below |
| `main` | the complete tests: every file of every member, on the CPU and on CUDA |
| either, with another version of NW_Engine than the last published tree | the complete tests |

The short list is meant to take 1 to 1.5 hours on a machine with 20 cores and one GPU:

1. every test file that takes up to 60 s on its own with an empty kernel cache;
2. every file, long ones included, of each changed member and of the packages that use it, where the
   change can reach them. A change in a library reaches the applications that call the changed code;
3. the fixed long files, one per main route, whatever has changed:

    | Route | File |
    |---|---|
    | crack-normal spall closure | `apps/tifem/tests/integration/pff/test_crack_normal_spall_closure.py` |
    | implicit GTN return | `libs/ticonstit/tests/integration/gtn/test_implicit_return.py` |
    | quasi-static plastic HEX20 | `apps/tifem/tests/integration/manager/test_mixed_elastic_plastic_hex20.py` |
    | oriented Hill at large strain | `libs/ticonstit/tests/unit/plasticity/test_log_strain_hill_finite_strain.py` |
    | St. Venant-Kirchhoff force on every element | `apps/tifem/tests/integration/elements/test_svk_force_native_elements.py` |
    | cohesive elements, explicit and quasi-static | `apps/tifem/tests/e2e/test_cohesive_dcb_mmb.py` |
    | tangent at the quadrature points | `apps/tifem/tests/integration/elements/test_quadrature_tangent.py` |
    | implicit tifem on several ranks | `apps/tifem/tests/integration/time_integration/test_parallel_implicit.py` |
    | direct solver | `apps/tifem/tests/integration/manager/test_direct_solver_route.py` |
    | restart of tifem | `apps/tifem/tests/integration/manager/test_restart_controls.py` |
    | restart of tifem on several ranks | `apps/tifem/tests/integration/time_integration/test_parallel_restart.py` |
    | tifft on slabs | `apps/tifft/tests/integration/parallel/test_x_slab_runs.py` |
    | restart of tifft | `apps/tifft/tests/integration/parallel/test_restart.py` |
    | KKS of tipf on slabs | `apps/tipf/tests/integration/parallel/test_kks_implicit_x_slab_vs_serial.py` |
    | restart of tipf | `apps/tipf/tests/integration/parallel/test_restart.py` |

4. files that compare a GPU with the CPU or a native operation with its reference, run on CUDA:

    - `libs/ticonstit/tests/unit/gpu/test_backend_numeric_consistency.py`
    - `libs/ticonstit/tests/unit/utils/test_native_inverse3.py`
    - `libs/ticonstit/tests/unit/utils/test_native_spectral_helpers.py`
    - `libs/ticonstit/tests/unit/gtn/test_lu9_native.py`
    - `libs/tisolvers/tests/unit/gpu/test_solver_backend_smoke.py`
    - `libs/tisolvers/tests/unit/linear/test_krylov_device_recurrence.py`
    - `libs/tisolvers/tests/unit/linear/test_sparse_direct_engine.py`
    - `libs/tiprpo/tests/unit/test_spr_native_cholesky.py`
    - `apps/tifem/tests/integration/elements/test_svk_force_native_elements.py`
    - `apps/tifem/tests/unit/elements/test_pk1_split_assembly.py`
    - `apps/tifem/tests/unit/elements/test_pk2_split_assembly.py`
    - `apps/tifem/tests/integration/manager/test_direct_solver_route.py`
    - `apps/tifft/tests/integration/parallel/test_x_slab_cuda.py`
    - `apps/tifft/tests/unit/math/test_fft_cufft.py`

5. the checks without a solver: ruff format and lint, `tools/check_dependency_graph.py`,
   `tools/check_issue_refs.py`, the check that the tree names nothing outside it, and
   `tools/smoke_test_wheels.py`, which builds the wheels and installs them in a new environment.

Run each file in its own pytest process. When a route or a long file is renamed or removed, change
the table with it.

### Generated demo meshes and gmsh

The FEM demo meshes are generated from `examples/meshes.json`, not committed
(see `tools/gen_all_meshes.py`). A test that reads one asks the root
`conftest.py` fixture for it, `demo_meshes("<name>", ...)`, which builds a
missing mesh on first use. Most generators need gmsh, which is in the
workspace `dev` group, so `uv sync --all-packages` (as CI runs it) installs it.

In an environment synced without the `dev` group those tests skip, with a
reason that starts "gmsh missing (environment without the workspace dev
group)". A release gate must not pass on such skips. Set `NW_REQUIRE_GMSH=1`
and a missing gmsh fails instead: `demo_meshes` fails the test, and
`tools/tests/test_gen_all_meshes.py::test_gmsh_imports_when_the_gate_requires_it`
fails on its own even when no mesh has to be built:

```bash
NW_REQUIRE_GMSH=1 uv run pytest tools/tests/test_gen_all_meshes.py -q
```

gmsh can be installed and still fail to import when its shared libraries
(libGLU and X11 client libraries on Linux) are missing; that counts as
missing.

### Metal smoke lane

Apple Metal is experimental and f32 only (scope in
[backend and precision support](backend_support.md)). Its evidence is an opt-in
lane of tests marked `metal`. They skip unless the host is macOS arm64 **and**
`TI_BACKEND=metal` or `NW_METAL_LANE=1` is set; no CI job runs them. Run the
lane on a Mac before promoting a change that touches the supported scope:

```bash
NW_METAL_LANE=1 uv run pytest apps/tipf/tests -m metal
NW_METAL_LANE=1 uv run pytest libs/tiprpo/tests -m metal
NW_METAL_LANE=1 uv run pytest libs/tisolvers/tests -m metal
```

| Member | Cases |
|---|---|
| tipf | `explicit_fd` binary Allen–Cahn and three-phase KKS, `imex_fd` binary Allen–Cahn, each Metal f32 against CPU f64 in the same process; the demo 01a `run.py` on Metal |
| tiprpo | Gaussian damage seeding and the voxel `Output` averages, Metal against CPU |
| tisolvers | CG, MINRES, GMRES at 64x64, NewtonKrylov with default `dtype` and FD step, the 16x16 Krylov smoke tests and the L-BFGS-box Metal test |

The tests run the CPU reference and the Metal run in one process with
`ti.reset()` between them. Tolerances follow the f32 convention (`rtol=1e-5`);
MINRES and GMRES are solved to `rtol=1e-4`, because in f32 they stall at a
true relative residual of 1.5e-5 to 2.7e-5. BiCGSTAB at 64x64 is
`xfail(strict=False)`: it reports breakdown on Metal while CPU f32 converges.
The 16x16 Krylov smoke tests and the L-BFGS-box Metal test carry the marker
too; they run whenever Metal is available, lane flag or not.

## 7. Layout exceptions

No `plan_tests/` or `phase5_stubs/` test files remain in the six mechanics
members. The on-disk layout has these exceptions:

- `libs/ticonstit/tests/composite_boxel/` holds focused composite-boxel tests.
- `apps/{tifem,tifft,tipf}/tests/capabilities/` holds provider contract tests.
- Newer libraries such as `nw-flowtrace` and `nw-capabilities`
  include root-level test files.

These paths are not tier directories. Inspect explicit markers before
assuming a tier-filtered invocation selects them.

When moving tests: put behavioral tests into the appropriate tier,
rename by subject, extract shared utilities, and account for deleted tests.
Keep open-plan scaffolds subject to the graduation lifecycle in §5.

## 8. Enforcement

- `--strict-markers` in root `addopts` (mechanical).
- Closing a change cleans up its quarantine (procedural, §5).
- Review rule: a PR adding tests outside a tier directory, or naming tests
  by task/plan ID outside `plan_tests/`, gets bounced in review (the same
  enforcement class as `INV-IMP-4`).
- Optional hardening: a CI guard that fails if
  `plan_tests/` contains files not matching an open plan slug.
