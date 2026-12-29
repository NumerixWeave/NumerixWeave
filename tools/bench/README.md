# Benches

Timing scripts for GPU paths. Run them from the workspace root with the member
sources on `PYTHONPATH` and an engine venv that has Taichi with CUDA:

```bash
export PYTHONPATH=$(ls -d "$PWD"/libs/*/src "$PWD"/apps/*/src | tr '\n' ':')
python tools/bench/cufft_bench.py cuda --grids 32,64,128 --steps 5
```

## `cufft_bench.py`

Whole TiFFT load increments of the elastic random-spheres demo (with and without
frozen damage) on three FFT routes: Torch, fenced cuFFT fields and unfenced cuFFT
fields. Each case runs in its own process; the first half of the increments warms up
(the script fails if Taichi compiles a kernel in the timed half), the second half is
timed. One line per case: microseconds per step, Krylov and Newton iterations per
step, the fence mode, device memory (base, steady, peak), and for the cuFFT routes
the largest difference of the final strain and stress from the Torch run
(`check=pass` within sqrt(eps) of the field maximum). Needs Torch with CUDA. On
`cpu` only the Torch route runs.

Device memory comes from `torch.cuda.mem_get_info`, so it is device-wide: the GPU
must be otherwise idle, and on a GPU whose memory is unified with the host (GB10)
the reading is only indicative.

## `prod_cfg/`

A production-sized TiFEM stand-in (Yld2004 block) run with Taichi's
`cfg_optimization` off and on, and a comparison of the two runs; see its README
for the known flaws.
