# NumerixWeave

![The NumerixWeave family: engine, applications, libraries and the tools around them](assets/banner/banner-light.webp#only-light)
![The NumerixWeave family: engine, applications, libraries and the tools around them](assets/banner/banner-dark.webp#only-dark)

NumerixWeave is a family of Taichi-based numerical tools for computational
mechanics research. The documentation is organized by workspace member and
by developer workflow.

## Packages

Each package is installed under its distribution name, `nw-` + the import
name: you install `nw-tifem` and `import tifem`.

| | Package | Distribution | Type | Description |
|---|---|---|---|---|
| <img src="assets/logos/ticonstit.webp" alt="" class="nw-table-logo"> | [tiConstit](ticonstit-documentation/index.md) | `nw-ticonstit` | Library | Constitutive laws and point-wise stress updates: elastic, EVP, GTN, cohesive, EOS, thermal, phase-field fracture, and microstructure physics |
| <img src="assets/logos/tisolvers.webp" alt="" class="nw-table-logo"> | [tiSolvers](tisolvers-documentation/index.md) | `nw-tisolvers` | Library | Linear, nonlinear, multigrid, preconditioning, and constrained-damage solvers on Taichi fields |
| <img src="assets/logos/tiprpo.webp" alt="" class="nw-table-logo"> | [tiPRPO](tiprpo-documentation/index.md) | `nw-tiprpo` | Library | Shared preprocessing and postprocessing for voxel/mesh workflows, damage seeding, and VTI/VTU/NPZ output |
| <img src="assets/logos/tidist.webp" alt="" class="nw-table-logo"> | [tiDist](tidist-documentation/index.md) | `nw-tidist` | Library (experimental) | Multi-process runs of Taichi solvers: transports, partitions, halo and interface exchange, multi-rank test harness; used by the experimental distributed routes of tiFEM and tiPF |
| <img src="assets/logos/nw-capabilities.webp" alt="" class="nw-table-logo"> | [nw-capabilities](capabilities/studio-setup.md) | `nw-capabilities` | Library | Capability contracts for providers and clients, and the local capability service (`server` extra) that NumerixWeave Studio connects to; the [case tools](capabilities/assistant.md) for AI assistants (`mcp` extra) and the command line |
| <img src="assets/logos/nw-flowtrace.webp" alt="" class="nw-table-logo"> | [nw-flowtrace](nw-flowtrace-documentation/index.md) | `nw-flowtrace` | Library (workspace only, not published) | Static, runtime, and hybrid execution-flow tracing with evidence metadata |
| <img src="assets/logos/tifem.webp" alt="" class="nw-table-logo"> | [tiFEM](tifem-documentation/index.md) | `nw-tifem` | Application | FEM framework for small-strain and total-Lagrangian mechanics, dynamics, damage, and heat transfer |
| <img src="assets/logos/tifft.webp" alt="" class="nw-table-logo"> | [tiFFT](tifft-documentation/index.md) | `nw-tifft` | Application | FFT-Galerkin micromechanics and homogenization with a YAML-driven unified manager |
| <img src="assets/logos/tipf.webp" alt="" class="nw-table-logo"> | [tiPF](tipf-documentation/index.md) | `nw-tipf` | Application | Multi-phase finite-difference phase-field simulation with explicit, IMEX, and implicit strategies |

Supported Taichi backends and precisions per member (CPU/CUDA f64; Apple Metal
experimental, f32 only, for tipf, tiprpo and parts of tisolvers) are listed in
[backend and precision support](backend_support.md).

## Dependency graph

Workspace libraries are leaves. Applications may consume libraries but
never another application.

```text
ticonstit ─┬──────────────▶ tifem
           ├──────────────▶ tifft
           └──────────────▶ tipf

tisolvers ─┬──────────────▶ tifem
           ├──────────────▶ tifft
           └──────────────▶ tipf

tiprpo ────┬──────────────▶ tifem
           ├──────────────▶ tifft
           └──────────────▶ tipf

nw-capabilities ─┬────────▶ tifem
                 ├────────▶ tifft
                 └────────▶ tipf

tidist ────┬──────────────▶ tifem
           └──────────────▶ tipf
```

`nw-flowtrace` is a workspace member for development and is not published. The
capability preview in `nw-tifem` uses it when it is installed from a source
checkout; no extra installs it.

## Run the examples

List the maintained demos from source:

```bash
uv run python tools/run_all_demos.py --list
```

Run one workflow:

```bash
uv run python tools/run_all_demos.py --filter fem/
uv run python tools/run_all_demos.py --filter fft/
uv run python tools/run_all_demos.py --filter pf/
```

## Build the documentation

```bash
uv sync --all-packages --group docs

# Strict unified MkDocs build
uv run --group docs mkdocs build -f mkdocs.yml --strict

# MkDocs plus available tiFEM Quarto output
bash tools/build_docs.sh

# Single PDF assembled from every package nav
uv run python tools/build_docs_pdf.py
```

## Developer commands and diagnostics

The repository contains three distinct classes of command-line code:

1. Supported workspace commands under [`tools/`](numerixweave-developer-tools/index.md).
2. Package-owned user diagnostics such as `python -m tipf.debug`.
3. Internal, one-off evidence probes, which the maintainers keep outside this
   repository.

The failure-lesson registry ships in `.knowledge/`; a `see lesson Lnnn` pointer
in the code or the documentation names an entry of it.

See the [developer tools guide](numerixweave-developer-tools/index.md) before promoting, wrapping, or
depending on a script.
