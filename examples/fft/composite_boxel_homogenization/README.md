# Composite-boxel six-load-case homogenization

Drives the six independent symmetric macro-strain states on an L2
composite-boxel fixture and prints:

- effective 6×6 stiffness (Pattern-1 and Mandel)
- Mandel symmetry error (f64 house bar `1e-10`)
- Mandel eigenvalues (not Pattern-2)
- four **physical** phase-average stresses (IDs `0–3` only)
- pair / fallback populations
- solver iterations and wall time

Synthetic runtime IDs `4–10` are never reported as phases.

## Run

From the repository root, with the workspace venv on `PATH` / `PYTHONPATH`:

```bash
TI_BACKEND=cpu python examples/fft/composite_boxel_homogenization/run.py
TI_BACKEND=cpu python examples/fft/composite_boxel_homogenization/run.py \
    --fixture multiphase_junction \
    --out results/combo_l6_multiphase_junction.json
```

Fixtures (already assembled L2 pair files):

- `four_phase_slabs` (default) — all six pairs, four physical phases
- `multiphase_junction` — includes Voigt fallback (runtime ID 10)
- `planar_x` — pair `0|1` only; phases 2 and 3 have zero mass
