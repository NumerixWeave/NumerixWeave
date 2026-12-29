# Invariants

These are the rules that every change to NumerixWeave must keep. Each rule has
a tag (`INV-DG-1`, `INV-IMP-4`, ...); code comments, docstrings, tests and docs
cite the tag when they rely on a rule. Tags are stable: a rule keeps its tag,
and tags are never renumbered.

Every rule says what enforces it:

- **checker**: `tools/check_dependency_graph.py`, run in CI by
  `.github/workflows/dep-graph.yml` and locally with
  `python tools/check_dependency_graph.py` (exit 0 clean, 1 violation,
  2 parse or usage error). Its tests are in
  `tools/tests/test_check_dependency_graph.py`.
- **test**: a named test in the member test suites or in `tools/tests/`.
- **review**: no tool checks it; reviewers check it on every pull request.

If a rule and a requested change conflict, do not break the rule to make the
change. Raise the conflict in the issue or pull request instead.

`MONOREPO_LAYOUT.md` explains the layout and dependency graph these rules
protect.

## Dependency graph (`INV-DG`)

The workspace members form a strict directed acyclic graph: libraries
(`libs/*`) at the bottom, applications (`apps/*`) above them, and bundles
(`bundles/*`, zero-code dependency sets) on top. Both `[project].dependencies`
and every extra in `[project.optional-dependencies]` count: a forbidden member
pulled in through an extra is still a violation.

| Tag | Rule | Enforced by |
|---|---|---|
| `INV-DG-1` | A library (`libs/*`) must not depend on any other workspace member: not on another library, an application or a bundle. | checker (R1) |
| `INV-DG-2` | An application (`apps/*`) must not depend on another application or on a bundle. It may depend on any library. | checker (R2) |
| `INV-DG-3` | A bundle (`bundles/*`) must not depend on another bundle. It may depend on any library or application. | checker (R3) |
| `INV-DG-4` | When an application or a bundle depends on a workspace member, the requirement uses the distribution name with a `>=` lower bound the member's current version satisfies and a `<` upper bound at its next minor version for 0.x, or next major version from 1.0 (`nw-ticonstit>=0.18.0,<0.19`). A minor bump of a member moves the bound in every consumer in the same commit. | checker (R5) |
| `INV-DG-5` | A bundle carries no code. Its directory holds only `pyproject.toml`, `README.md` and `LICENSE`, and its `[tool.uv.build-backend]` sets `module-name = []`, so `uv_build` builds a wheel that holds only metadata. | checker (R6) |
| `INV-DG-6` | Libraries and applications declare neither backend in base dependencies or extras and have no Taichi extra. The sole bundle, `numerixweave-engine`, requires `nw-engine` in base dependencies. The workspace root selects one development backend. | checker (R7) |

Consequence of `INV-DG-1`: `tisolvers` never imports `ticonstit`. A solver
that needs constitutive behavior receives it at run time as a callable or
object passed in by the caller. This keeps `tisolvers` able to solve any
physics.

The `full = ["<pkg>[mesh,viz,...]"]` idiom, where a package's `full` extra
lists the package's own other extras, is allowed and is not a
self-dependency. `full` is the union of the feature extras.

NW_Engine and stock Taichi provide the same import package. Members that use
Taichi check that exactly one providing distribution is installed.

## `pyproject.toml` shape (`INV-PP`)

Workspace-wide configuration lives once, in the root `pyproject.toml`; each
member's `pyproject.toml` describes only that member.

| Tag | Rule | Enforced by |
|---|---|---|
| `INV-PP-1` | A member's `pyproject.toml` contains only `[build-system]`, `[project]`, `[project.optional-dependencies]`, `[project.scripts]` (console commands), `[project.entry-points."numerixweave.capability_providers"]` (capability provider registration), `[project.urls]`, `[tool.uv.build-backend]`, `[tool.ruff]` and `[tool.ruff.lint.per-file-ignores]`. Its `[tool.ruff]` table holds only `extend` plus member-local `extend-exclude` / `force-exclude`. A member that declares any `[tool.ruff*]` table must set `extend = "../../pyproject.toml"` in `[tool.ruff]`. | review |
| `INV-PP-2` | Workspace-wide configuration lives only in the root `pyproject.toml`: `[tool.uv.workspace]`, `[tool.uv.sources]`, `[[tool.uv.index]]`, `[dependency-groups]`, the root `[project].dependencies` (only the Taichi backend of the development environment, `INV-DG-6`), the base `[tool.pytest.ini_options]`, and the base ruff ruleset (`select`, `ignore`, `line-length`, `target-version`, isort `known-first-party`). Members never restate the ruleset; they inherit it through the `extend` that `INV-PP-1` requires. | review |
| `INV-PP-3` | The runtime dependencies of `libs/ticonstit` and `libs/tisolvers` are limited to `numpy`, `scipy` and `sympy`, plus `pandas` and `pyyaml` for `ticonstit`. Documentation tools, notebook kernels, `torch` and `pyvista` belong in root dependency groups or in application extras, never in these runtime dependencies. | review |
| `INV-PP-4` | The extras of `apps/tifem` and `apps/tifft` are exactly `mesh`, `viz`, `ml`, `notebooks` and `full`. Neither has a `gui` extra. Other members choose their own extras. | review |
| `INV-PP-5` | Members do not redeclare the PyTorch `[tool.uv.sources]` routing or any `[[tool.uv.index]]` block; these exist once, at the root. | review |

Why `INV-PP-1` and `INV-PP-2` matter: ruff uses the nearest `pyproject.toml`
that has a `[tool.ruff*]` table and does not merge parent configurations on
its own. So:

- a member ruff table without `extend` lints the whole member with ruff's
  built-in defaults instead of the workspace ruleset, and reports no error;
- a member's `[tool.ruff.lint.per-file-ignores]` replaces the root's instead
  of merging with it, so a workspace-wide entry the member still needs is
  repeated in the member on purpose;
- if the `[tool.ruff.lint.per-file-ignores]` header is dropped while its
  entries stay, those entries become keys of the table above them and every
  ignore is silently dead.

A green `ruff check .` is therefore not evidence that a member is configured
correctly, which is why these rules are checked in review.

## Imports and implementation boundaries (`INV-IMP`)

| Tag | Rule | Enforced by |
|---|---|---|
| `INV-IMP-1` | The package name `constitutive_laws` does not exist. Import from `ticonstit`: `from ticonstit import X`, never `from constitutive_laws import X`. | review |
| `INV-IMP-2` | `tifft.Solvers`, `tifft.Constit`, `thirdparty.tisolvers` and `thirdparty.ticonstit` do not exist. Import `tisolvers` and `ticonstit` directly; the workspace resolves them. | review |
| `INV-IMP-3` | No application imports another application: `tifem`, `tifft` and `tipf` never import from each other. Code that two applications need goes into a library under `libs/`. | review (dependency-level counterpart: `INV-DG-2`, checker) |
| `INV-IMP-4` | Applications (`tifem`, `tifft`, `tipf`) do not implement their own iterative solvers or constitutive laws. See below. | checker (R4, constitutive helpers) and review |

`INV-IMP-4` in full. An application contains none of the following:

- linear solvers (CG, PCG, MINRES, GMRES, BiCGSTAB, ...);
- nonlinear or outer solvers (Newton, Newton-Krylov, line search, Armijo,
  trust region, fixed-point iteration, L-BFGS, ...);
- constitutive logic (stress integrators, return maps, consistent tangents,
  elastic, plastic or damage models).

Solvers come from `tisolvers` and constitutive laws from `ticonstit`. An
application owns only the problem assembly: residual and operator wiring,
field and SNode layout, boundary and loading conditions, history bookkeeping,
and input/output. It calls the libraries through their interfaces, for
example `tisolvers` `solve(...)` or `NewtonKrylov`, and `ticonstit`
`eval_pk1` or `Closest_Point_Projection`. When a library lacks something an
application needs, add it to the library and use it from there.

The checker's rule R4 parses every `apps/*/src/**/*.py` file and rejects code
identifiers of constitutive helpers that belong in `ticonstit` (return maps,
yield criteria, hardening and spectral constitutive helpers), with a short
reviewed allow-list for code that only calls a `ticonstit` object. A
hand-written Newton or CG loop cannot be detected mechanically, so solver
loops are checked in review. `INV-LY-5` forbids vendored solver and law
directories in `tifft`; `INV-IMP-4` forbids that logic anywhere in application
source.

## Numerical precision (`INV-NUM`)

| Tag | Rule | Enforced by |
|---|---|---|
| `INV-NUM-1` | A floating-point constant in a `@ti.kernel` or `@ti.func` is always `f64`, written `ti.f64(C)`, whether it is a literal or a module-level name. It never takes its type from `default_fp`. An `f32` calculation converts it explicitly: `ti.cast(ti.f64(C), dtype)`. The only exception is code for a backend without `f64` (Metal), which writes `ti.f32(C)`. The rule covers new and changed code; older code follows when it is edited. | review |

Why: Taichi gives a bare Python float in kernel scope the type `default_fp`.
Under `default_fp=ti.f32` the constant is rounded to single precision before it
is used, so an `f64` calculation silently keeps only about eight correct digits
(`2.0943951023931953` is off by 3e-8 relative), and a value such as `1e-300`
becomes zero. A variable first assigned a bare `0.0` becomes an `f32` variable.

These forms look typed and are not; each rounds the constant to `default_fp`
first:

- `ti.cast(C, ti.f64)`;
- `x: ti.f64 = C`;
- `ti.Vector([C, ...], dt=ti.f64)`;
- passing a bare `C` to a `ti.func` argument annotated `ti.f64`;
- `ti.math.pi`.

Only the constructor form `ti.f64(C)` keeps every digit. A test of `f64` code
that has such constants also runs it under `default_fp=ti.f32`.

## Layout (`INV-LY`)

| Tag | Rule | Enforced by |
|---|---|---|
| `INV-LY-1` | Every member uses the `src/` layout (`<member>/src/<package>/`). No flat top-level packages. | review |
| `INV-LY-2` | Examples live under the top-level `examples/` directory, organised by workflow (for example `examples/fem/`, `examples/fft/`, `examples/pf/`), not by package. There is no `apps/<pkg>/examples/`. | review |
| `INV-LY-3` | The documentation site lives under the top-level `docs/` tree, sectioned per member (`docs/libs/<pkg>/`, `docs/apps/<pkg>/`). A member may keep a `<member>/docs/` folder for maintainer notes that are not part of the site and appear in no `mkdocs.yml`: `apps/tifem/docs/` holds the supported-physics matrix that mirrors the strategy map of `SolveStrategyOrchestrator`, and `apps/tifft/docs/` holds the `MaterialDomainManager` guide and a pointer to the provider page of the site. | review |
| `INV-LY-4` | These directories must not exist under `apps/tifem/`: `thirdparty/` (workspace members are not vendored as subtrees), `src/tifem_gui/`, `src/tifem_panel/`, `src/tifem_frontend_models/` and `schemas/`. | review |
| `INV-LY-5` | These directories must not exist under `apps/tifft/`: `src/tifft/Solvers/` (solvers come from `libs/tisolvers`), `src/tifft/Constit/` (constitutive laws come from `libs/ticonstit`) and `src/tifft/tryouts/`. | review |

A workspace member is never vendored inside another member's `src/` tree.

## Failure registry (`INV-DOC`)

| Tag | Rule | Enforced by |
|---|---|---|
| `INV-DOC-1` | Concrete bug-fix lessons and hard-won failure modes live in the failure registry `.knowledge/lessons/` (one `<ID>.json` per lesson, registry schema 2, configured by `.knowledge/failure-memory.toml`), not as long narratives in module docstrings. A docstring describes current behavior and design and may add a one-line pointer: `see lesson Lnnn`. | review; `failure-memory validate` checks the registry |
| `INV-DOC-2` | A registry entry is append-only. It records the location (app or library, module, file, function or kernel), how the failure was found, the symptom, the root cause, the fix, how to prevent it, the dates found and fixed, and the related commits, issues and pull requests. Existing ids are never renumbered or deleted. New lessons get dated ids `L<YYYYMMDD>-<4 chars>` (`validation.id_style = "dated"`); the older `Lnnn` ids never change. | `failure-memory validate` and `failure-memory ci-check` |

How to record, validate and supersede a lesson is described in
`.knowledge/README.md`.

## Experimental features (`INV-EXP`)

| Tag | Rule | Enforced by |
|---|---|---|
| `INV-EXP-1` | An experimental feature is reachable from a config and covered by at least one config-to-manager test, but has no reference test of the kind the admission rule requires (an independent reference with clearly distinct inputs), and it is outside the release gate. It may change or be removed in any minor release without a deprecation period. | review |
| `INV-EXP-2` | The option lives in the config section where it will stay once stable, and the app schema marks it through `nw_capabilities.experimental` as the field's `json_schema_extra`: `experimental_field()` when every non-default value is experimental, or `experimental_values(...)` when only some values of an otherwise stable field are. There is no separate `experimental:` block, and graduation never renames a key. The marker goes on the option that selects the feature; knobs that only validate together with that selection share its status. | review; marker inventory test (`INV-EXP-5`) |
| `INV-EXP-3` | A config that sets an experimental option to a non-default value must carry the single run-level opt-in `allow_experimental: true` at the top level, spelled the same in `tifem`, `tifft` and `tipf`. Without it the root validator `require_experimental_opt_in` fails and names each offending path and how to opt in. The opt-in is accepted silently when nothing experimental is in use. | schema validator and its tests |
| `INV-EXP-4` | A run that uses experimental options emits exactly one `ExperimentalOptionWarning` listing them and writes the same list to its output metadata: `experimental_options` in `tifft`'s `manifest.json`, and `run_metadata.json` in the `tifem` and `tipf` output directories (written only when the list is not empty). | tests in each app |
| `INV-EXP-5` | On the capability surface, experimental options carry maturity `experimental` (the schema marker, and `SupportMaturity.EXPERIMENTAL` for catalog entries and capabilities), and guided authoring views hide them by default (`hide_experimental_fields`). Each app pins its marker inventory and the agreement between markers and catalog/capability maturity in `tests/capabilities/test_experimental_options.py`. | test (`tests/capabilities/test_experimental_options.py` in each app) |
| `INV-EXP-6` | Each member's stability page has an Experimental tier; each app's config reference flags every experimental field; changelog entries for experimental features start with "Experimental:". Library classes have no config of their own: they are listed in the library's Experimental tier, and the application config path that selects one carries the marker. A host or back-end property that the config does not choose (for example a Metal run, selected by `TI_BACKEND`) is documented in the Experimental tier only and is not under the opt-in. | review |
| `INV-EXP-7` | An option graduates when it has a reference test that meets the admission rule and passes on CUDA, and its documentation is updated; then the marker is removed. Users see no config change other than no longer needing the opt-in for that option. | review |
