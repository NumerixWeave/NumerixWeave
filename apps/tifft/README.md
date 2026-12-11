# tifft — Taichi FFT-Galerkin application

`tifft` is NumerixWeave's FFT-Galerkin micromechanics and homogenization
application.

## Runtime entry point

```python
from tifft.Sim_managers.config import ConfigLoader
from tifft.Sim_managers.unified_manager import UnifiedSimManager

config = ConfigLoader.load("case.yaml")
manager = UnifiedSimManager(config=config)
results = manager.run()
```

The canonical manual is
[`docs/apps/tifft/document.md`](https://github.com/NumerixWeave/NumerixWeave/blob/main/docs/apps/tifft/document.md).

## Installation and tests

```bash
uv sync --all-packages
uv run pytest apps/tifft/tests -q
```

## FFT backend status

`solver.fft.backend` takes these values:

| Backend | Status | Contract |
|---|---|---|
| `auto` | Default | Direct cuFFT on eligible FP64 CUDA field routes (CUDA tensors, loadable cuFFT and driver libraries); PyTorch otherwise, with the fallback reason logged |
| `cufft` | Supported on CUDA | Direct cuFFT transforms on CUDA tensors; fails instead of falling back when CUDA or the library is missing. FP32 needs `allow_experimental: true` |
| `pytorch` | Supported production backend | Uses `torch.fft`; validated for even/odd and non-cubic grids |
| `taichi_f64` | Reference/factory-only, being retired | Radix-2/power-of-two constraints; not supported by the current end-to-end unified-manager Torch tensor path |

`FFTBackendFactory` can still construct the Taichi implementation for
isolated validation and tests. Do not select it for a production
`UnifiedSimManager` workflow.

The field storage is chosen separately by `solver.fft.mechanical_backend` and
`solver.fft.phase_backend` (`auto` by default, `legacy` or `cufft_fields`); with
`auto`, eligible FP64 CUDA routes use `cufft_fields`. See the
[configuration reference](https://github.com/NumerixWeave/NumerixWeave/blob/main/docs/apps/tifft/api/config-reference.md).

## Provider overrides

The unified manager accepts eleven optional override callables (loading,
mechanical step and re-equilibration, phase-field state, operator, RHS and
Lipschitz bound, output fields, and the load-step begin, rollback and commit
hooks). On a damage-enabled run nine of them, all but `loading_fn` and
`pff_lipschitz_provider`, must be supplied together; `pff_lipschitz_provider`
joins them for FISTA with `lipschitz_mode: analytic`.

See the canonical
[provider reference](https://github.com/NumerixWeave/NumerixWeave/blob/main/docs/apps/tifft/workflows/providers.md).

## Examples

List the maintained FFT demos:

```bash
uv run python tools/run_all_demos.py --list --filter fft/
```

Run them on CPU:

```bash
TI_BACKEND=cpu     uv run python tools/run_all_demos.py --filter fft/
```

Each canonical demo uses a co-located `config.yaml` and `run.py`. Keep
generated VTI/NPZ output outside tracked source paths.
