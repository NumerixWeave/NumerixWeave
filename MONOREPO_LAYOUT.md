# NumerixWeave — monorepo layout and release strategy

*One loom, many shuttles. Core libraries weave the warp; applications throw
the weft; students pull finished cloth off the bolt.*

This document is the canonical package-boundary, repository-layout, and
release-policy reference for NumerixWeave.

## 1. Locked decisions

| Decision | Current choice |
|---|---|
| Computational libraries | `ticonstit`, `tisolvers`, `tiprpo` (distributions `nw-ticonstit`, `nw-tisolvers`, `nw-tiprpo`) |
| Capability contract/service library (published, alpha) | `nw-capabilities` (HTTP stack in `server` extra) |
| Distributed-memory library (experimental) | `tidist` (distribution `nw-tidist`): transports, partitions, halo and interface exchange, multi-process test harness; `mpi` and `torch` extras for the transports |
| Developer/integration library (workspace only, not published) | `nw-flowtrace` |
| Applications | `tifem`, `tifft`, `tipf` (distributions `nw-tifem`, `nw-tifft`, `nw-tipf`) |
| Bundles | `numerixweave-engine` supplies the beta backend and libraries, with optional application extras |
| Build backend | `uv_build` for publishable distributions |
| Python | `>=3.12, <3.13` in every distribution and at the workspace root (§8, "Supported Python versions") |
| Distribution names | `nw-` + the import name (`nw-tifem` installs `import tifem`); `nw-capabilities` and `nw-flowtrace` already carry the prefix. The prefix is needed because the bare name `tifft` belongs to an unrelated project on PyPI |
| Source layout | `src/<import_name>/` for every distribution |
| Distribution | PyPI, built from this repository, `NumerixWeave/NumerixWeave` (public beta in preparation; see §9) |
| Documentation | one root MkDocs site with package-level included nav files |
| GUI | separate Rust/Node/Tauri toolchain outside the UV package workspace |

## 2. Repository shape

```text
NumerixWeave/
├── pyproject.toml      (uv workspace root)
├── uv.lock
├── README.md
├── MONOREPO_LAYOUT.md
├── INVARIANTS.md
├── ISSUES.md
├── CHANGELOG.md
├── CONTRIBUTING.md
├── mkdocs.yml
├── conftest.py
├── .github/            (CI workflows, issue and pull request templates)
├── .knowledge/         (failure-lesson registry)
├── libs/
│   ├── ticonstit/
│   ├── tisolvers/
│   ├── tiprpo/
│   ├── tidist/
│   ├── nw-capabilities/
│   └── nw-flowtrace/
├── apps/
│   ├── tifem/
│   ├── tifft/
│   └── tipf/
├── bundles/
│   └── numerixweave-engine/  (the umbrella on NW_Engine; outside the uv workspace)
├── laws/
├── examples/
│   ├── constit/
│   ├── damage_seeding/
│   ├── fem/
│   ├── fft/
│   └── pf/
├── docs/
│   ├── index.md
│   ├── libs/
│   ├── apps/
│   ├── tools/
│   └── performance/
├── tests/              (cross-package tests, oracles, fixtures)
└── tools/
    └── tests/
```

### Why these top-level boundaries exist

- `libs/` contains reusable distributions with no workspace dependencies.
- `apps/` owns simulation assembly, configuration, orchestration, and
  workflow-specific state.
- `bundles/` are dependency-only install surfaces (zero code). A bundle
  directory holds `pyproject.toml`, `README.md` and `LICENSE`; its
  `[tool.uv.build-backend]` sets `module-name = []`, which makes `uv_build`
  build a wheel with metadata only, so not even an `__init__.py` is needed
  (`INV-DG-5`).
- `examples/` is organized by workflow rather than import package.
- `tools/` contains maintained repository commands.
- `tests/` holds the tests that span members; each member keeps its own
  `tests/`.
- Development plans, investigation probes and evidence are kept outside this
  repository; they are not a supported API.
- The desktop client lives in the independent `NW_Studio`
  repository. NumerixWeave exposes only the neutral capability service and
  app-owned providers.

## 3. Dependency graph

### Enforced rules

1. A package under `libs/` must not depend on any NumerixWeave workspace
   member.
2. An application may depend on libraries.
3. An application must not depend on another application or a bundle.
4. A bundle may depend on libraries and applications, but not another bundle.
5. Shared code moves downward into a library; it is never copied between apps.
6. Tools may inspect or invoke any workspace member, but tools are not
   runtime dependencies of libraries or applications.

`tools/check_dependency_graph.py` enforces rules 1, 3 and 4, the version
bounds between members described in §8, the zero-code bundle rule and the
placement of the Taichi backend (§8, "Taichi requirement"). They are
`INV-DG-1..6` in
`INVARIANTS.md`, which also holds the import, layout,
`pyproject.toml`, failure-registry and experimental-feature rules.

### Current edges

| Consumer | `ticonstit` | `tisolvers` | `tiprpo` | `tidist` |
|---|---:|---:|---:|---:|
| `tifem` | yes | yes | yes | yes |
| `tifft` | yes | yes | yes | yes |
| `tipf` | yes | yes | yes | yes |

```text
ticonstit     tisolvers      tiprpo        tidist
    │             │             │             │
    ├─────────────┼─────────────┼─────────────┼──────▶ tifem
    ├─────────────┼─────────────┼─────────────┼──────▶ tifft
    └─────────────┼─────────────┼─────────────┴──────▶ tipf
```

`tidist` is a core dependency of all three applications, which use it to run one case on several
processes (`parallel.decomposition`, experimental): `tipf` and `tifft` on x slabs of the grid,
`tifem` on pieces of the mesh. An application gains the edge when it gains
distributed code, and `tidist` never becomes a dependency of `tisolvers`: tisolvers defines the reduction protocol it calls, `tidist` implements it
structurally without importing it, and the application injects the instance.

`nw-flowtrace` has no edge to any member. `tifem` imports it at run time only when
it happens to be installed (the optional capability preview), and no extra of any
member names it.

The dependency checker is `tools/check_dependency_graph.py`. It parses core
and optional PEP 621 dependencies. It should remain the executable authority
for the library/app/bundle DAG. This includes `nw-capabilities`: neither its
base dependencies nor any extra may name an application, bundle, or other
workspace member.

## 4. Package responsibilities

Headings use the import name. Each package is installed as `nw-<import name>`.

### `ticonstit`

Owns point-wise constitutive physics, material builders, stress integration,
GTN/cohesive/EOS/thermal carriers, phase-field fracture laws, and generated
material-law code. It does not own meshes, global fields, nonlinear solve
loops, or output formats.

### `tisolvers`

Owns physics-agnostic linear, nonlinear, multigrid, preconditioning, and
constrained-damage algorithms over injected operators and field layouts.

### `tiprpo`

Owns shared preprocessing and postprocessing: microstructure ingestion and
generation, damage seeding, mesh/voxel helpers, manifests, output staging,
VTI/VTU/NPZ writing, and SPR recovery.

### `tidist`

Owns the physics-free parts of a run on R processes, one rank per GPU on CUDA: rank
discovery from the launcher, the transport contract and its implementations (`serial`,
`loopback`, `host` over torch.distributed gloo or mpi4py, `nccl` with Torch CUDA buffers;
`cuda_mpi` reserved),
slab and node partitions, exchange schedules, redistribution between box decompositions and
pack/unpack kernels, collective status and
abort, device binding, the per-rank offline-cache slot, and the `run_ranks` multi-process
test harness. It does not own fields, boundary conditions, solvers or output layouts.
Experimental.

### `nw-flowtrace`

Owns evidence-aware flow tracing. Its default static AST backend is
dependency-light. Runtime inspection and Jarvis-backed static analysis are
opt-in. It is a first-party library because the tifem capability preview consumes its API,
not because simulation kernels depend on it. It is a workspace member for
development and is not published.

### `nw-capabilities`

Owns the import-light capability contracts, the experimental-option marker and
opt-in check the application configs share (`nw_capabilities.experimental`), and
the optional local HTTP service.
Providers and applications consume only the base distribution. FastAPI and
Uvicorn are isolated in `nw-capabilities[server]`; CLI help and contract imports
do not load them or discover providers.

### Applications

- `tifem` owns FEM assembly, fields, BCs, strategies, mesh orchestration, and
  FEM configuration.
- `tifft` owns FFT-Galerkin state, Green operators, FFT workflow assembly,
  and homogenization configuration.
- `tipf` owns grids, stencils, phase-field strategies, model registry,
  phase-field configuration, handoff production, and package-owned debugging; for
  its x-slab route also the padded slab storage, the boundary policy compiled into
  slab indices, the stage exchange hooks and the rank-sharded output, on top of
  `tidist`.

## 5. Extras and optional stacks

- `nw-tifem`: `mesh`, `viz`, `ml`, `notebooks`, `full`.
- `nw-tifft`: `mesh`, `viz`, `ml`, `notebooks`, `full`.
- `nw-tipf`: `debug`, `viz`, `notebooks`, `full`.
- `nw-tiprpo`: `viz`, `ml`, `mesh`, `notebooks`, `full`.
- `nw-tisolvers`: `scipy`.
- `nw-tidist`: `mpi` (mpi4py), `torch` (torch.distributed), `full`. mpi4py and
  torch are imported lazily, by the transport that needs them; the base install is `numpy`.
- `numerixweave-engine`: `tifem`, `tifft`, `tipf` (one application each, core
  install only) and `all`. The base install is `nw-engine`, `nw-ticonstit`,
  `nw-tisolvers` and `nw-tiprpo`. There is no `gui` extra: the desktop client
  is the separate `NW_Studio` repository.
- `nw-capabilities`: base contracts are the provider/client dependency;
  `server` adds FastAPI and Uvicorn for an explicit service host.
- `nw-flowtrace`: core AST tracing remains the baseline. Jarvis installation
  is managed by its package-local installer and external command template,
  not by forcing Jarvis into every workspace environment.

Heavy documentation, notebook, ML, GUI, and mesh-generation dependencies
must not leak into unrelated runtime installations.

## 6. Tools and diagnostics policy

Repository commands are divided into three stability tiers.

### Tier A — maintained workspace commands

These commands are documented, tested, and suitable for CI or contributor
workflows. Examples include documentation builds, dependency checks,
code-generation drift checks, demo discovery, mesh generation, migration
aids, and supported profiling commands.

### Tier B — maintainer and administration commands

Operations that modify branches, bundles, or release artifacts need explicit
credentials and are maintainer operations; they are not part of the
ordinary command surface.

### Tier C — evidence probes

Bounded investigation drivers tied to a defect, plan, demo, or
implementation detail are kept outside this repository. They may
monkey-patch internals and are not compatibility surfaces. Generic reusable
instrumentation is promoted into `tools/` when it is needed here.

The proposed command wrapper and migration matrix are documented under
`docs/tools/packaging-proposal.md`.

## 7. Documentation structure

Each package except `nw-capabilities` has a package-local `mkdocs.yml` under
its documentation directory. The root site includes these configurations using
`mkdocs-monorepo-plugin`; the `nw-capabilities` page
(`docs/capabilities/studio-setup.md`) is in the root navigation.

```text
docs/
├── index.md
├── libs/<package>/mkdocs.yml
├── apps/<package>/mkdocs.yml
└── tools/mkdocs.yml
```

Package README files are GitHub entry points. Canonical long-form manuals
live under `docs/`. A README must link to the canonical page rather than
duplicate large contracts.

Build gates:

```bash
uv run --group docs mkdocs build -f mkdocs.yml --strict
uv run python tools/build_docs_pdf.py
```

## 8. Versions and releases

| Distribution | Versioning | Current version |
|---|---|---:|
| `nw-ticonstit` | SemVer | `0.20.0` |
| `nw-tisolvers` | SemVer | `0.5.0` |
| `nw-tiprpo` | SemVer | `0.7.0` |
| `nw-tidist` | SemVer | `0.2.0` |
| `nw-capabilities` | SemVer | `0.3.0` |
| `nw-flowtrace` | SemVer | `0.1.0` |
| `nw-tifem` | SemVer | `0.9.0` |
| `nw-tifft` | SemVer | `0.4.0` |
| `nw-tipf` | SemVer | `0.2.0` |
| `numerixweave-engine` | SemVer | `0.2.0` |

Package tags use `<distribution>-v<version>` with the distribution name, for
example `nw-tifem-v0.6.0` or `nw-capabilities-v0.2.0`. Packages release
independently. The maintainer creates the package tags and the repo-level tag
`public-beta-YYYY.MM` on `main` of the public repository after the release pull
request is merged; contributors and automation do not tag.

### Supported Python versions

The member manifests and the workspace root require CPython 3.12, the only version
with NW_Engine wheels (Linux x86_64, Linux aarch64, macOS arm64). Widen the range
when the engine ships wheels for more versions.

### Taichi requirement

The beta uses NW_Engine 0.2 (`nw-engine` on PyPI), which supplies the `taichi` import package.
Its wheels are for CPython 3.12 on Linux x86_64 and aarch64 (CPU and CUDA) and on macOS
arm64 (CPU only). There is no Windows wheel and no wheel for another Python version.

```bash
pip install numerixweave-engine
```

Libraries and applications declare no backend. The bundle requires `nw-engine`
in its base dependencies. Each member that uses Taichi checks for exactly one
provider of the `taichi` import package. The workspace root installs `nw-engine`
from PyPI for development, on the platforms that have an engine wheel.

### Dependencies between members

An application names a library by its distribution name, with the library's
current version as the lower bound and the next minor version as the upper
bound, for example `nw-ticonstit>=0.20.0,<0.21`. Under 0.x SemVer a minor
release may break the API, so an application released against `0.17` must not
be installed next to `0.18`. Bumping a library's minor version therefore
moves the bound in every consumer in the same commit. uv ignores version
specifiers on workspace sources (`uv lock` stays green when a member's version
falls outside a consumer's bound), so `tools/check_dependency_graph.py` checks
the rule (R5, `INV-DG-4`). From 1.0 on, the upper bound is the next major
version.

Wheels carry only these PEP 508 requirements. The workspace's
`[tool.uv.sources]` entries (workspace paths and the PyTorch CUDA/CPU indexes)
are development-time routing and never appear in wheel metadata, so a wheel
asks for plain `torch` from PyPI; how to get a specific CUDA build is in
`docs/installation.md`.

### Experimental features

A feature that is reachable from a config and covered by a config-to-manager
test, but has no admission-rule reference test, is **experimental**: it is
outside the release gate and may change or be removed in any minor release
without a deprecation period. The app schema marks the option in place
(`nw_capabilities.experimental`), a config must opt in once with the top-level
`allow_experimental: true`, a run warns once and records the options in its
output metadata, guided authoring views hide them, and every member's
stability page lists them in an Experimental tier. An option graduates when a
reference test is green on the CUDA lane and the docs are updated; the marker
is then removed and no config key changes. The rules are `INV-EXP-1..7` in
`INVARIANTS.md`.

`nw-flowtrace` is a workspace member that is not published to PyPI: no released
package depends on it, and the capability preview in `nw-tifem` uses it only
when it is present in a source checkout.

## 9. Distribution pipeline

### Package index

Released distributions go to PyPI only. They are built and uploaded from the
public `NumerixWeave/NumerixWeave` repository by the tag-triggered trusted-publishing
workflow `.github/workflows/publish-pypi.yml` (see "Publishing to PyPI"
below). There is no internal index.

Published distributions: `nw-ticonstit`, `nw-tisolvers`, `nw-tiprpo`, `nw-tidist`
(experimental),
`nw-capabilities` (alpha: the capability contracts and the optional local
service), `nw-tifem`, `nw-tifft`, `nw-tipf` and the bundle `numerixweave-engine`.
`nw-flowtrace` is a workspace member and is not published.

The engine bundle is built by path because it is outside the uv workspace.

Capability providers depend on the base `nw-capabilities` wheel. A development
service environment first runs `uv sync --all-packages`, then adds the server
extra without pruning that environment via
`uv sync --package nw-capabilities --extra server --inexact`. An install that
hosts the service adds `nw-capabilities[server]` to the provider distributions
for that workflow; simulation-only installs do not acquire the HTTP stack
implicitly. Both
`numerixweave-capabilities` and `python -m nw_capabilities` invoke the same CLI.

### Development and releases

- Day-to-day work lands on `dev` through pull requests; CI runs on pull
  requests into `dev` and `main` and on pushes to `main`.
- NumerixWeave is developed in a private repository; this repository receives
  its public tree as one commit per release onto `dev`, merged through a pull
  request and later brought into `main`, where the maintainer tags the
  release. The first publication is a single seed commit, which becomes both
  `main` and `dev`.
- Pull requests from contributors are opened against `dev`. Their commits are
  carried into the private repository with their authorship and published
  with the next release; the pull request is closed with a note naming that
  release.
- Before a release, the tree is checked for references that do not belong in
  it: home-directory paths, private repository names, cluster host names and
  e-mail addresses.

### Publishing to PyPI

`.github/workflows/publish-pypi.yml` publishes one distribution per run with
PyPI Trusted Publishing (OIDC); no API token exists.

- **Trigger.** The maintainer pushes a package tag on `main` (§8):
  `<distribution>-v<version>`, one pattern per published distribution:
  `nw-ticonstit-v*`, `nw-tisolvers-v*`, `nw-tiprpo-v*`, `nw-tidist-v*`, `nw-capabilities-v*`,
  `nw-tifem-v*`, `nw-tifft-v*`, `nw-tipf-v*` and, for the umbrella,
  `numerixweave-engine-v*`. `nw-flowtrace` is not published.
- **Checks.** The run stops unless the tag's version equals the
  `[project] version` of that member's `pyproject.toml` and the tagged commit
  is on `main`. It builds that member alone,
  `uv build <member-directory> --no-sources`, which gives one sdist and
  one wheel, and checks both with `tools/smoke_test_wheels.py --check-only`
  (wheels of the NumerixWeave distributions they require are built from the
  same commit for that check only). Only the two files of the tagged
  distribution are uploaded, from the GitHub environment `pypi`.
- **Order.** A wheel's requirements on other NumerixWeave distributions
  resolve from PyPI, so libraries are tagged before the applications that
  require them, and the applications before `numerixweave-engine`. A version on
  PyPI cannot be replaced; a fix needs a new version and a new tag.
- **Dry run.** A manual run of the workflow (Actions → "Publish to PyPI" →
  Run workflow) takes a distribution and the ref to build, and uploads to
  TestPyPI from the environment `testpypi` at the version in that ref's
  `pyproject.toml`. It needs no tag and skips the `main` check; a version
  already on TestPyPI is skipped, not replaced.
- **Documentation site.** `.github/workflows/docs.yml` builds the MkDocs site
  with `--strict` on pull requests into `dev` and `main`, on pushes to `main`
  and on manual runs; a push to `main` (or a manual run on `main`) also
  deploys it to GitHub Pages at the `site_url` of `mkdocs.yml`. Pull requests
  only build.

Publishing and deploying run only in `NumerixWeave/NumerixWeave`. One-time setup by
the repository owner, before the first tag:

1. On PyPI, for each published distribution, add a trusted publisher (a
   "pending publisher" while the project does not exist yet): owner `NumerixWeave`,
   repository `NumerixWeave`, workflow `publish-pypi.yml`, environment
   `pypi`.
2. On TestPyPI, the same entries with environment `testpypi`.
3. In the repository settings, create the environments `pypi` and
   `testpypi`; restricting `pypi` to tags matching the patterns above, or
   requiring a reviewer, adds a manual gate before each upload.
4. In Settings → Pages, set the source to "GitHub Actions"; the
   `github-pages` environment comes with it.

### Reproducibility

A thesis or publication snapshot should record:

- the commit of this repository;
- exact package versions;
- the lockfile;
- backend and hardware metadata;
- relevant configuration and generated inputs.

## 10. Common workflows

### Change a constitutive API

Modify `ticonstit`, update every affected application in the same pull
request, and run each member test suite separately.

### Add a solver

Add the algorithm to `tisolvers`; applications consume it through injected
operator/layout contracts.

### Add shared pre/post-processing

Add it to `tiprpo`, not an application compatibility shim.

### Add a reusable diagnostic

First decide whether it is package-owned, workspace-wide, or a one-off probe.
Promote only reusable, tested instrumentation into the maintained tool
surface.

### Add a documentation section

Add the page to the owning package's `mkdocs.yml`; do not rely on an
unlinked Markdown file being found by readers through divine intervention.

## 11. Deliberate non-goals

- No giant single runtime distribution.
- No cross-application imports.
- No package-local lockfiles in the monorepo.
- No documentation dependencies in simulation runtime metadata.
- No promise that investigation probes are stable APIs.
- No automatic exposure of privileged administration scripts through the
  general developer CLI.
