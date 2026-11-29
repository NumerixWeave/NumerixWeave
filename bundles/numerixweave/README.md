# numerixweave

One install for the NumerixWeave packages: Taichi-based tools for
computational mechanics research. This distribution contains no code; it
installs the NumerixWeave libraries and, through extras, the applications.

| Install | You get |
|---|---|
| `pip install numerixweave` | `nw-ticonstit` (constitutive laws), `nw-tisolvers` (iterative solvers), `nw-tiprpo` (pre- and post-processing) |
| `pip install "numerixweave[tifem]"` | the above plus `nw-tifem`, the finite element framework |
| `pip install "numerixweave[tifft]"` | the above plus `nw-tifft`, the FFT-Galerkin homogenization framework |
| `pip install "numerixweave[tipf]"` | the above plus `nw-tipf`, the multi-phase phase-field simulator |
| `pip install "numerixweave[all]"` | all three applications |

Each package is imported under its short name: `nw-tifem` installs
`import tifem`. Optional stacks (mesh generation, visualization, ML) are
extras of the individual packages, for example `pip install "nw-tifem[mesh,viz]"`.

Supported: CPython 3.11 to 3.13 on Linux x86_64, macOS arm64 and Windows
x86_64. Taichi publishes no wheels for Linux aarch64.

`nw-tifft` depends on PyTorch. pip installs the PyPI build of `torch`; to
choose a specific CUDA build, install `torch` from the PyTorch index first.
The [installation guide](https://github.com/NumerixWeave/NumerixWeave/blob/main/docs/installation.md)
covers this, the platform table and how to check an install.

- Source and issues: <https://github.com/NumerixWeave/NumerixWeave>
- Documentation: <https://numerixweave.github.io/NumerixWeave/>
