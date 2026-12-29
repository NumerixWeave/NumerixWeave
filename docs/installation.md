# Installation

NumerixWeave is a family of Python packages. Each library and application installs under its
distribution name, `nw-` plus the import name: `nw-tifem` provides `import tifem`.
The `nw-*` packages declare no Taichi backend; the `numerixweave-engine` bundle
supplies it (NW_Engine), so install the bundle alongside them. None of the
commands below needs a checkout of the repository.

## Install the beta

The beta uses NW_Engine 0.2 (`nw-engine` on PyPI), which supplies the `taichi` import package.
Its wheels are for CPython 3.12 on Linux x86_64 and aarch64 (CPU and CUDA) and on macOS
arm64 (CPU only). There is no Windows wheel and no wheel for another Python version.

```bash
pip install numerixweave-engine
```

The bundle includes `nw-ticonstit`, `nw-tisolvers` and `nw-tiprpo`. Add
`[tifem]`, `[tifft]`, `[tipf]` or `[all]` to the bundle name in the command
to include applications. Use a fresh environment because stock Taichi and
NW_Engine supply the same `taichi` import package.

`nw-capabilities` is the import-light contract package that the applications'
capability providers depend on and that a client such as NumerixWeave Studio
talks to; its status is alpha. It also holds the case tools for AI assistants and
the command line, see [AI assistants and the case tools](capabilities/assistant.md).
`nw-flowtrace`, the execution-flow tracer, is a workspace member for
development and is not published: it is not on PyPI and no extra installs it.

`uv pip install` accepts the same arguments.

Between NumerixWeave packages the requirements are pinned to one minor
version (`nw-ticonstit>=0.20.0,<0.21`): under 0.x versioning a minor release
may change the API, so upgrade the packages together. The bundle does the same for the engine:
`numerixweave-engine` 0.2 takes `nw-engine>=0.2,<0.3`. To upgrade an environment, name the bundle
with its extras:

```bash
pip install --upgrade "numerixweave-engine[all]"
```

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
| `nw-tisolvers` | `scipy` | `scipy` (two-level Schwarz preconditioner, sparse A1 assembly, and the L-BFGS-B reference solver) |
| `nw-tiprpo` | `viz` | `vtk`, `plotly` |
| | `mesh` | `meshio` |
| | `ml` | `torch` |
| | `notebooks` | `ipykernel` |
| | `full` | all of the above |
| `nw-tidist` (experimental) | `mpi` | `mpi4py` (the `host` transport under MPI, and the control channel of `nccl_native`) |
| | `torch` | `torch` (the `host` transport over gloo, and the `nccl` transport) |
| | `full` | both of the above |
| `nw-capabilities` | `server` | FastAPI and Uvicorn, for hosting the local capability service |
| | `mcp` | the MCP SDK, for the server that offers the [case tools](capabilities/assistant.md) to an AI assistant |

Example: `pip install "numerixweave-engine[tifem]" "nw-tifem[mesh,viz]"`.

`full` installs all feature extras for that member. The bundle supplies the backend.

## PyTorch and CUDA

`nw-tifft` needs PyTorch (its production FFT backend), and the `ml` extras
pull it too. The packages ask for plain `torch>=2.6.0`, so pip installs
the build available for your Python version and platform.

To choose the CUDA build yourself, install `torch` from the PyTorch index
**before** installing NumerixWeave; pip then keeps it. The development
workspace uses CUDA 12.4:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install "numerixweave-engine[tifft]"
```

With uv:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install "numerixweave-engine[tifft]"
```

The newest PyTorch on the `cu124` index is 2.6.0, the floor NumerixWeave
needs. For a newer PyTorch pick the index that matches your driver
(`.../whl/cu126`, `.../whl/cu128`, ...; see the PyTorch installation
selector). For a CPU-only Linux install use `.../whl/cpu`.

## Developer install

Working on NumerixWeave itself uses the uv workspace in the repository, which
installs every package in editable mode plus the test and docs tooling:

```bash
git clone https://github.com/NumerixWeave/NumerixWeave.git
cd NumerixWeave
uv sync --all-packages
uv run pytest libs/tisolvers/tests -q
```

The workspace root installs `nw-engine` 0.2 from PyPI. Engine wheels exist only for
CPython 3.12 on Linux x86_64, Linux aarch64 and macOS arm64, so the workspace
requires Python 3.12; `uv sync` selects or downloads it.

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
