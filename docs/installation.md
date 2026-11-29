# Installation

!!! warning "Not on PyPI yet"
    The packages on this page are published to PyPI with the first public beta.
    Until then the `pip install` commands below do not find them; use the
    [developer install](#developer-install) instead.

NumerixWeave is a family of Python packages. Each one installs under its
distribution name, `nw-` plus the import name: `pip install nw-tifem` gives you
`import tifem`. None of the commands below needs a checkout of the repository.

## Requirements

- CPython 3.11, 3.12 or 3.13. Taichi 1.7 publishes no wheels for 3.14,
  so every package declares `requires-python = ">=3.11, <3.14"`.
- A platform with a Taichi wheel: Linux x86_64, macOS arm64 or Windows x86_64.
- Taichi 1.7.4 is the tested version. Every package requires `taichi>=1.7.4,<1.8`; the
  bound is widened after a new Taichi minor release passes the test suites.

| Platform | Supported Taichi backends | PyTorch from PyPI | Notes |
|---|---|---|---|
| Linux x86_64 | CPU, CUDA (NVIDIA driver required) | CUDA build | The qualified configuration: CPU and CUDA in f64 |
| macOS arm64 | CPU; Metal experimental, f32 only | CPU + MPS build | Run tifem and tifft on CPU (`TI_BACKEND=cpu`); see [backend support](backend_support.md) |
| Windows x86_64 | CPU | CPU build | |
| Linux aarch64 | none | | Not supported: Taichi publishes no aarch64 Linux wheels |

## Install the packages

The `numerixweave` package installs the libraries and, through extras, the
applications:

```bash
pip install numerixweave            # nw-ticonstit, nw-tisolvers, nw-tiprpo
pip install "numerixweave[tifem]"   # + nw-tifem, finite elements
pip install "numerixweave[tifft]"   # + nw-tifft, FFT-Galerkin homogenization
pip install "numerixweave[tipf]"    # + nw-tipf, multi-phase phase field
pip install "numerixweave[all]"     # all three applications
```

Or install one package directly; its NumerixWeave dependencies come with it:

```bash
pip install nw-tifem
pip install nw-tifft
pip install nw-tipf
pip install nw-ticonstit nw-tisolvers nw-tiprpo
pip install nw-capabilities         # capability contracts for a client such as Studio (alpha)
```

`nw-capabilities` is the import-light contract package that the applications'
capability providers depend on and that a client such as NumerixWeave Studio
talks to; its status is alpha. `nw-flowtrace`, the execution-flow tracer, is a
workspace member for development and is not published: it is not on PyPI and no
extra installs it.

`uv pip install` accepts the same arguments.

Between NumerixWeave packages the requirements are pinned to one minor
version (`nw-ticonstit>=0.18.0,<0.19`): under 0.x versioning a minor release
may change the API, so upgrade the packages together, for example
`pip install -U "numerixweave[all]"`.

### Optional extras

| Package | Extra | Adds |
|---|---|---|
| `nw-tifem` | `mesh` | `pygmsh`, `gmsh` (mesh generation; gmsh is several hundred MB) |
| | `viz` | `pyvista`, `plotly`, `scienceplots` |
| | `ml` | the PyTorch stack (`torch`, `torchvision`, `torchaudio`, `lightning`, `torch_geometric`, `pyro-ppl`; `mlx` on macOS) |
| | `notebooks` | `ipykernel` |
| | `full` | all of the above |
| `nw-tifft` | `mesh`, `viz`, `notebooks` | as for `nw-tifem` |
| | `ml` | the PyTorch stack except `torch`, which `nw-tifft` always needs |
| | `full` | all of the above |
| `nw-tipf` | `viz` | `pyvista`, `plotly` |
| | `notebooks` | `ipykernel` |
| | `debug` | nothing at present (matplotlib is a core dependency); kept so the name stays valid |
| | `full` | all of the above |
| `nw-tiprpo` | `viz` | `vtk`, `plotly` |
| | `mesh` | `meshio` |
| | `ml` | `torch` |
| | `notebooks` | `ipykernel` |
| | `full` | all of the above |
| `nw-capabilities` | `server` | FastAPI and Uvicorn, for hosting the local capability service |

Example: `pip install "nw-tifem[mesh,viz]"`.

## PyTorch and CUDA

`nw-tifft` needs PyTorch (its production FFT backend), and the `ml` extras
pull it too. The packages ask for plain `torch>=2.6.0`, so pip installs
whatever build PyPI serves for your platform: a CUDA build on Linux, a CPU
build on Windows, a CPU + MPS build on macOS.

To choose the CUDA build yourself, install `torch` from the PyTorch index
**before** installing NumerixWeave; pip then keeps it. The development
workspace uses CUDA 12.4:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install "numerixweave[tifft]"
```

With uv:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install "numerixweave[tifft]"
```

The newest PyTorch on the `cu124` index is 2.6.0, the floor NumerixWeave
needs. For a newer PyTorch pick the index that matches your driver
(`.../whl/cu126`, `.../whl/cu128`, ...; see the PyTorch installation
selector). For a CPU-only Linux install use `.../whl/cpu`.

Taichi does not depend on PyTorch: the Taichi wheel brings its own CUDA
support and needs only the NVIDIA driver.

## Developer install

Working on NumerixWeave itself uses the uv workspace in the repository, which
installs every package in editable mode plus the test and docs tooling:

```bash
git clone https://github.com/NumerixWeave/NumerixWeave.git
cd NumerixWeave
uv sync --all-packages
uv run pytest libs/tisolvers/tests -q
```

The workspace also routes `torch` to the PyTorch `cu124` index on Linux and
the CPU index on Windows (`[tool.uv.sources]` in the root `pyproject.toml`).
That routing applies only inside the workspace; it is not part of the
published packages.

## Check the installation

```bash
python -c "import importlib.metadata as m; [print(d, m.version(d)) for d in ('nw-ticonstit', 'nw-tisolvers', 'nw-tiprpo', 'nw-tifem', 'nw-tifft', 'nw-tipf')]"
python -c "import ticonstit, tisolvers, tiprpo, tifem, tifft, tipf; print('imports ok')"
python -c "import taichi as ti; ti.init(arch=ti.cpu); print('taichi', ti.__version__)"
python -c "import torch; print(torch.__version__, 'cuda:', torch.cuda.is_available())"
numerixweave-capabilities --help
```

On Linux with an NVIDIA GPU, `ti.init(arch=ti.cuda)` should report
`Starting on arch=cuda`. Leave out the packages you did not install.
