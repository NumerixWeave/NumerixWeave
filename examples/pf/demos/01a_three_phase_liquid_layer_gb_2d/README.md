# Demo 01a — Three-phase liquid layer at grain boundary (2D)

> **The `config_binary_ac.yaml` variant is retired from the current release.** It is not validated: mobility x dt is ~1e-21, so the field never changes. `tools/run_all_demos.py` skips it unless `--include-retired` is passed; see `examples/retired_demos.toml`. The default three-phase configuration is unaffected.

## What this demo does

Simulates a thin liquid film (phase 3) at the grain boundary between two
solid grains (phases 1 and 2) using the three-phase KKS phase-field model.
All three pairs have equal interface energies (γ₁₂ = γ₁₃ = γ₂₃ = 1.0), so
the liquid layer is stable by symmetry.  Antitrapping currents are active on
the solid-liquid pairs (1–3 and 2–3); no antitrapping on the solid-solid pair
(1–2).

Qualitative result: the liquid layer equilibrates at a uniform thickness
proportional to the interface width parameter (`n_cells_interface × dx`).

## Upstream case

`examples/pf/legacy_analysis/cases/Case_1.yaml` — `Initialization_case: CASE_2` (now `physics.initial_condition: CASE_2` in `config.yaml`; `physics.temperature: 900.0` is the isothermal KKS temperature).

Physics parameters (γ_ij, M_ij, D_ij, slopes, correction flags) are
**identical** to the upstream case.  Only the domain size and step count
change: the upstream used a 1000×100 nm box for 10⁹ steps; this demo uses a
60×30 nm box for 5 000 steps to stay within the CI smoke budget (<30 s on CPU).

## Running

```bash
TI_BACKEND=cpu uv run python run.py
# or with a custom config:
TI_BACKEND=cpu uv run python run.py path/to/config.yaml
```

## Alternate configs in this folder

- `config_binary_ac.yaml` — the single-order-parameter BinaryAllenCahn
  variant; registered as its own `tools/run_all_demos.py` slot
  (`pf/01a_three_phase_liquid_layer_gb_2d_binary_ac`).
- `config_binary_ac_periodic.yaml` — the periodic 32×32 binary config
  consumed by the strategy-comparison harness (`python -m tipf.compare`,
  explicit-FD vs IMEX-FD). **Intentionally not** a `run_all_demos.py`
  variant — it is harness input, not a standalone demo.

## Expected runtime

- CPU (f64): ~20–30 s for 5 000 steps on a 60×30 grid.
- CUDA, or Metal (experimental, f32): < 10 s.

## Expected qualitative result

The `results/01a_three_phase_liquid_layer_gb_2d/` directory will contain NPZ
handoff files (`handoff_label.npz`, `handoff_continuous.npz`) after the run.
The `phis` array should show a thin band of φ₃ ≈ 1 running horizontally
across the centre of the domain, flanked by φ₁ ≈ 1 (top) and φ₂ ≈ 1
(bottom).
