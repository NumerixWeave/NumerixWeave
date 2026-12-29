# NumerixWeave

[![CI](https://github.com/NumerixWeave/NumerixWeave/actions/workflows/ci.yml/badge.svg)](https://github.com/NumerixWeave/NumerixWeave/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25119540.svg)](https://doi.org/10.5281/zenodo.25119540)

NumerixWeave is a family of Python packages for computational solid mechanics,
written in [Taichi](https://www.taichi-lang.org/) so the same code runs on CPU
and on NVIDIA GPUs. It provides constitutive models, iterative solvers and
pre-/post-processing as libraries, and three simulation frameworks built on
them: finite elements (`tifem`), FFT-Galerkin homogenization (`tifft`) and
multi-phase phase field (`tipf`).

## Install

The beta uses NW_Engine 0.2 (`nw-engine` on PyPI), which supplies the `taichi` import package.
Its wheels are for CPython 3.12 on Linux x86_64 and aarch64 (CPU and CUDA) and on macOS
arm64 (CPU only). There is no Windows wheel and no wheel for another Python version.

```bash
pip install numerixweave-engine
```

The base bundle includes the three computational libraries. Add the `tifem`, `tifft`,
`tipf` or `all` bundle extra for applications. See the [installation guide](docs/installation.md).

## Quickstart

The demos are not part of the installed packages: they live in the
repository's `examples/` folder, each as a `run.py` plus a `config.yaml`. Get
them with a clone:

```bash
git clone https://github.com/NumerixWeave/NumerixWeave.git
```

### FEM: elastic block under uniaxial stretch

A 25 mm linear-elastic steel cube (1,728 HEX8 elements) stretched by 0.2 %
over five quasi-static steps. It takes under a minute on a laptop CPU.
The demo builds its mesh with gmsh on first use, so install the `mesh` extra
too. The demo runs from the demo folder or from the repository root, and `run.py`
uses the repository's mesh tools, so it needs the clone.

```bash
pip install "numerixweave-engine[tifem]" "nw-tifem[mesh]"
cd NumerixWeave/examples/fem/demos/00_elastic_smoke
TI_BACKEND=cpu python run.py
```

Output goes to `results/sim00_elastic_smoke/`: raw per-step binaries and a
`manifest.json`. The [demo README](examples/fem/demos/00_elastic_smoke/README.md)
describes the setup and how to convert the output to VTU for ParaView.

### FFT: homogenization of a stiff cubical inclusion

A small-strain elastic unit cell on a 31×31×31 voxel grid with one inclusion
ten times stiffer than the matrix, under a macroscopic shear strain of 0.01.
It runs in seconds on CPU and matches the GooseFFT reference example: the
homogenized shear stress is about `8.06e-3`.

```bash
pip install "numerixweave-engine[tifft]"
cd NumerixWeave/examples/fft/demos/03_linear_elasticity_homogenization
TI_BACKEND=cpu python run.py
```

Output goes to
`results/sim03_linear_elasticity_homogenization/`: a `.vti` snapshot and a
`.pvd` index to open in ParaView. This demo reads only its own folder
(`config.yaml`, `run.py`, `microstructure.npz`), so you can copy that folder
anywhere. The [demo README](examples/fft/demos/03_linear_elasticity_homogenization/README.md)
explains each config key.

More demos: `examples/fem/demos/`, `examples/fft/demos/`, `examples/pf/` and
`examples/constit/`; most demo folders carry a README describing the problem
and how to run it.

## Packages

Application and library distribution names start with `nw-`. For example, `nw-tifem` provides `import tifem`.

| Distribution | Import | Version | Status | What it is |
|---|---|---:|---|---|
| `numerixweave-engine` | — | 0.2.0 | beta | NW_Engine and the three computational libraries, with optional application extras |
| [`nw-ticonstit`](libs/ticonstit/) | `ticonstit` | 0.20.0 | beta ([stability](docs/libs/ticonstit/stability.md)) | Constitutive laws and stress integrators: elasticity, (visco)plasticity, GTN, phase-field fracture, cohesive zones, EOS, thermal |
| [`nw-tisolvers`](libs/tisolvers/) | `tisolvers` | 0.5.0 | beta ([stability](docs/libs/tisolvers/api/stability.md)) | Matrix-free iterative solvers on Taichi fields: Krylov, Newton-Krylov, L-BFGS, multigrid, preconditioners, bound-constrained damage solvers |
| [`nw-tiprpo`](libs/tiprpo/) | `tiprpo` | 0.7.0 | alpha | Mesh and voxel pre-processing, damage seeding, VTI/VTU/NPZ output |
| [`nw-tifem`](apps/tifem/) | `tifem` | 0.9.0 | beta ([stability](docs/apps/tifem/api/stability.md)) | Finite elements (HEX8, HEX20, Tet4, Tet10): small-strain and total-Lagrangian mechanics, dynamics, fracture, GTN, heat transfer |
| [`nw-tifft`](apps/tifft/) | `tifft` | 0.4.0 | beta ([stability](docs/apps/tifft/api/stability.md)) | FFT-Galerkin micromechanics and homogenization, configured by one YAML file |
| [`nw-tipf`](apps/tipf/) | `tipf` | 0.2.0 | alpha ([stability](docs/apps/tipf/api/stability.md)) | Multi-phase, multi-species finite-difference phase field with explicit, IMEX and implicit time stepping |
| [`nw-tidist`](libs/tidist/) | `tidist` | 0.2.0 | experimental ([stability](docs/libs/tidist/stability.md)) | Multi-process (multi-GPU) building blocks: transports, partitions, halo exchange; required by `nw-tifem` and `nw-tipf` for their experimental distributed routes and by `nw-tifft` |
| [`nw-capabilities`](libs/nw-capabilities/) | `nw_capabilities` | 0.3.0 | alpha | Capability contracts and version model shared by the applications' providers and their clients; optional local service (`server` extra) |

Each stability page lists which surfaces of a package are public,
semi-public, experimental or internal. Under 0.x versioning a minor release may
change the API, so the packages require each other within one minor version
(for example `nw-ticonstit>=0.20.0,<0.21`); upgrade them together. Experimental
options may change or go in any minor release without deprecation.

The libraries do not depend on each other or on the applications; the
applications use the libraries but never another application. `nw-flowtrace`,
an execution-flow tracer in `libs/`, is a development tool and is not
published.

## Documentation and project

- [`docs/index.md`](docs/index.md): documentation home (user guides, API
  references and theory per package).
- [`CONTRIBUTING.md`](CONTRIBUTING.md): how to build, test and propose changes.
- [`CITATION.cff`](CITATION.cff): how to cite NumerixWeave
  ([doi:10.5281/zenodo.25119540](https://doi.org/10.5281/zenodo.25119540), all releases).
- [`CHANGELOG.md`](CHANGELOG.md): changes per package.
- [`MONOREPO_LAYOUT.md`](MONOREPO_LAYOUT.md): package boundaries, versioning
  and releases.
- Licence: LGPL-3.0-only ([`LICENSE`](LICENSE)).

## Developer setup

Working on NumerixWeave itself uses the uv workspace in this repository, which
installs every member in editable mode with the test and docs tooling:

```bash
# Install uv once
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/NumerixWeave/NumerixWeave.git
cd NumerixWeave

# Install every workspace member from the shared lockfile
uv sync --all-packages
```

The root project is a workspace manifest, not a published distribution. Inside
the workspace, run the quickstart demos with `uv run python run.py` from the
demo folder.

### Capability service

`nw-capabilities` hosts the capability service and the TiFEM, TiFFT and TiPF
providers. A desktop client, NumerixWeave Studio, is developed separately and
connects to the installed service; this repository contains no GUI.

```bash
uv sync --all-packages --extra server --extra mcp
uv run python -m nw_capabilities probe --json
uv run python -m nw_capabilities serve --port 8765 --token local-research
```

See [`docs/capabilities/studio-setup.md`](docs/capabilities/studio-setup.md)
for the service setup, protocol rule, output locations and troubleshooting.
The inexpensive research CI command is:

```bash
uv run --with httpx --with jsonschema python tools/run_research_ci.py
```

### Run examples

Simulation output should live outside the repository, or under an ignored
results directory. Do not make generated VTK/NPZ data part of ordinary source
changes.

Discover the maintained demo set rather than relying on a hand-maintained
count:

```bash
uv run python tools/run_all_demos.py --list
```

Run one workflow:

```bash
# FFT
TI_BACKEND=cpu uv run python tools/run_all_demos.py --filter fft/

# FEM
TI_BACKEND=cpu uv run python tools/run_all_demos.py --filter fem/

# Phase field
TI_BACKEND=cpu uv run python tools/run_all_demos.py --filter pf/
```

Run a single demo directly:

```bash
cd examples/fem/demos/05_quench_block
uv run python run.py
```

### FEM mesh generation

The FEM demo meshes are generated, not committed. `examples/meshes.json` lists each
one with the generator that builds it and a `generate` flag (true for the small meshes
the quick demos and the tests read, false for the large ones). Build the flagged set,
or pick your own:

```bash
uv run python tools/gen_all_meshes.py            # entries flagged true
uv run python tools/gen_all_meshes.py --list     # names, flags, sizes
uv run python tools/gen_all_meshes.py --only fem12_impact_bar
uv run python tools/gen_all_meshes.py --all      # every mesh (several GB)
```

To change the default set, flip an entry's `"generate"` from `false` to `true` in
`examples/meshes.json`. A demo's `run.py` also builds its own missing mesh on first
use. The gmsh meshes need gmsh, which the workspace `dev` group installs
(`uv sync --all-packages`); outside the workspace, install the `mesh` extra of tifem.
Tests that need a gmsh mesh skip without gmsh, or fail with `NW_REQUIRE_GMSH=1`
(see `docs/testing_strategy.md`).

The meshes of demos 02 and 04 (also read by 04b) depend on the processor
(`"processor_dependent": true` in the manifest). The results in the READMEs come from the
mesh built on arm64; on another processor the tool prints a note, and small differences
are expected.

List the canonical parametric geometry mappings:

```bash
uv run python tools/gen_fem_meshes.py --list
```

Regenerate one covered demo at a target element size in millimetres:

```bash
uv run python tools/gen_fem_meshes.py       --demo 10 --element-size 2.0
```

For uniform subdivision of an existing C3D8-family Abaqus mesh:

```bash
uv run python tools/refine_hex_inp.py input.inp output.inp
```

### Build the documentation

Build the unified MkDocs site, optional tiFEM Quarto theory pages, and
available PDF outputs:

```bash
uv sync --all-packages --group docs
bash tools/build_docs.sh
```

Build the Markdown documentation as one PDF (written to
`site/NumerixWeave-Documentation.pdf`; the PDF is attached to releases, not
committed):

```bash
uv run python tools/build_docs_pdf.py
```

Developer references:

- [`docs/tools/index.md`](docs/tools/index.md): developer command catalog
- [`docs/tools/diagnostics.md`](docs/tools/diagnostics.md): supported diagnostics and probe policy

### Development and release model

| Branch | Role |
|---|---|
| `dev` | Pull requests target this branch; each release arrives here first. |
| `main` | Default branch: releases are merged from `dev` and tagged here. |

How contributions are carried into a release is described in
[`CONTRIBUTING.md`](CONTRIBUTING.md).

Package releases use per-distribution tags such as `nw-ticonstit-v0.20.0`. See
[`MONOREPO_LAYOUT.md`](MONOREPO_LAYOUT.md) for the complete policy.
