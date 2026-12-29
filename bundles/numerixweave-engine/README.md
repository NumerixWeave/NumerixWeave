# numerixweave-engine

The beta uses NW_Engine 0.2 (`nw-engine` on PyPI), which supplies the `taichi` import package.
Its wheels are for CPython 3.12 on Linux x86_64 and aarch64 (CPU and CUDA) and on macOS
arm64 (CPU only). There is no Windows wheel and no wheel for another Python version.

```bash
pip install numerixweave-engine
```

The base bundle installs the engine, `nw-ticonstit`, `nw-tisolvers` and
`nw-tiprpo`. Add the `tifem`, `tifft` or `tipf` extra for an application,
or `all` for all three. Use a fresh environment because the engine and stock
Taichi install the same `taichi` import package.
