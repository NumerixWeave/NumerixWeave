# Four-phase composite-boxel homogenization

YAML-driven example. Pair files are the committed ComBoNormal
HDF5s for the `four_phase_slabs` fixture (geometry class
**`four_phase_slabs`**). `combo_normal_torch.py` is not run here and
must not be edited. Frozen sha256:

```
42efdb317d242e5005b0c3830e2e0c6767ef1ce64cc0af0e013b7cca81d4bd67
```

The deck assembles a four-phase pairwise bundle (six pair families),
stores compact `C_eff` once (Route A / Keshav 2023), and drives the six
independent symmetric macro-strain states. The printed report is the L6
six-load homogenization: Pattern-1 and Mandel `C_eff`, Mandel
eigenvalues, four **physical** phase averages (IDs `0–3` only), pair /
fallback populations, and CPU timings.

Runtime IDs `4–10` are never reported as phases.

## Run

From the repository root:

```bash
TI_BACKEND=cpu uv run python examples/fft/composite_boxel_4phase/run.py --help
TI_BACKEND=cpu uv run python examples/fft/composite_boxel_4phase/run.py
TI_BACKEND=cpu uv run python examples/fft/composite_boxel_4phase/run.py \
    --out results/composite_boxel_4phase/report.json
```

`config.yaml` paths are relative to that file. `run.py` passes
`config_dir` into `UnifiedSimManager` so the pair HDF5s resolve from any
CWD.

## What the YAML owns

| Block | Role |
|---|---|
| `materials` ids `0–3` | Physical isotropic linear-elastic phases |
| `microstructure.type: composite_boxel_bundle` | Fine labels + block shape + six pair HDF5s |
| `grid.dims: [4, 3, 2]` | Must match the assembled coarse shape |
| `output.fields` | `stress` / `strain` plus combo diagnostics |

The six-load campaign is driven by `run_six_load_cases` after the
manager is built. The YAML `loading` block is the unused single-step
placeholder required by `SimConfig`.

## Related

- Workflow: `docs/apps/tifft/workflows/four_phase_composite_boxels.md`
- Condensation: `docs/libs/ticonstit/composite_boxel.md`
- Library six-load driver reused here: `examples/fft/composite_boxel_homogenization/`
