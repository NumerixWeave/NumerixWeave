# Demo 01a — Three-phase liquid layer at grain boundary (2D)

This folder holds three configurations: the three-phase KKS liquid-layer demo
(`config.yaml`), a single-order-parameter Allen-Cahn reference on the same grid
(`config_binary_ac.yaml`) and the periodic input of the strategy-comparison
harness (`config_binary_ac_periodic.yaml`). What each one is checked against is
listed under "What is validated" below.

## What the default demo does

Simulates a thin liquid film (phase 3) at the grain boundary between two
solid grains (phases 1 and 2) using the three-phase KKS phase-field model
(`multiphase_kks`: three phases, one solute, binary-dilute thermodynamics).
All three pairs have equal interface energies (γ₁₂ = γ₁₃ = γ₂₃ = 1.0), so
the liquid layer is stable by symmetry. Antitrapping currents and the
mobility correction are active on the solid-liquid pairs (1–3 and 2–3), not on
the solid-solid pair (1–2).

The initial condition (`CASE_2`) places a liquid band of integrated thickness
about 3 nm along the horizontal mid-line, from the left face to 95 % of the
domain length, with grain 1 above and grain 2 below; the right 5 % is a plain
grain boundary. The solute starts slightly off the phase equilibria
(liquid +0.002, solids −0.001), so it redistributes during the run.

## Upstream case

`examples/pf/legacy_analysis/cases/Case_1.yaml` — `Initialization_case: CASE_2` (now `physics.initial_condition: CASE_2` in `config.yaml`; `physics.temperature: 900.0` is the isothermal KKS temperature).

Physics parameters (γ_ij, M_ij, D_ij, slopes, correction flags) are
**identical** to the upstream case. Only the domain size and step count
change: the upstream used a 1000×100 nm box for 10⁹ steps; this demo uses a
60×30 nm box for 5 000 steps of 1 ns (5 µs) to stay within a CPU smoke budget.

## Running

```bash
TI_BACKEND=cpu uv run python run.py
# or another config in this folder:
TI_BACKEND=cpu uv run python run.py config_binary_ac.yaml
```

## Alternate configs in this folder

- `config_binary_ac.yaml` — the single-order-parameter `binary_allen_cahn`
  model on the same 61×31 grid with the same Neumann faces. The model seeds
  the analytic equilibrium front φ = (1 + tanh((x − 30)/(2δ)))/2 normal to x,
  with half-width δ = 7 dx, γ = 1, W = 3γ/δ and κ = 6γδ, and relaxes it to the
  discrete steady state: 10 000 steps of dt = 2·10⁹ (the relaxation time is
  1/(2LW) ≈ 1.2·10¹²; the model clamps dt at dx²/(4·dims·L·κ) ≈ 3.0·10⁹, the
  forward-Euler limit of the 9-point Laplacian is 8.9·10⁹). Registered as its
  own `tools/run_all_demos.py` slot
  (`pf/01a_three_phase_liquid_layer_gb_2d_binary_ac`).
- `config_binary_ac_periodic.yaml` — a periodic 32×32 binary config consumed
  by the strategy-comparison harness (`python -m tipf.compare`, explicit FD
  against IMEX FD over 40 steps). It is harness input, not a standalone demo,
  and has no `run_all_demos.py` slot.

## What is validated

`config.yaml` (three-phase KKS), CPU f64, full 5 000-step run:

- The phase fractions sum to 1 to 2·10⁻¹⁶ and stay in [0, 1].
- Total solute is conserved to 3·10⁻¹⁶ relative (Neumann faces).
- Every partition Newton solve converges.
- The liquid band persists with a uniform integrated thickness along x
  (2.93 nm in every column of the band; 3.00 nm at the start) while the solute
  redistributes. The run is not long enough to reach equilibrium, and the
  thickness is not compared with an analytic value.

The numbers above come from a manual run of this config. The automated tests
cover the same physics on a shrunk 24×12 copy (same parameters and `CASE_2`
start): its trajectory is pinned to the golden `kks_2d_neumann_golden_01a.npz`
(see `docs/apps/tipf/validation/verification-map.md`); the 3-D sibling 01b
checks the simplex and solute invariants in
`apps/tipf/tests/e2e/test_3d_demo_smokes.py`.

`config_binary_ac.yaml` (Allen-Cahn reference), CPU f64, final state:

| Check | Expected | Measured |
|---|---|---|
| ∫φ dx (front stays centred) | constant | relative change 0 |
| max\|φ − analytic tanh\| | O(dx²/δ²) = 2·10⁻² | 1.3·10⁻² at the Neumann faces, 2.3·10⁻³ within 2δ of the front |
| interface energy per unit length in y | γ = 1 | 0.9973 |
| ∫φ(1 − φ) dx | δ = 7 | 7.025 |
| bounds | 0 ≤ φ ≤ 1 | [0.0265, 0.9735] |
| y invariance | exact | exact |

The deviation from the infinite-domain tanh is largest at the x faces: the box
is only ±4.3δ wide, and the Neumann faces flatten the tails. The energy uses
W·g(φ) + κ/2·φₓ² with central differences.

`config_binary_ac_periodic.yaml` is checked by `apps/tipf/tests/e2e/test_compare.py`
(the explicit and IMEX trajectories agree within the harness tolerance).

## Expected runtime

- `config.yaml`, CPU (f64): about 30 s for 5 000 steps on the 61×31 grid.
- `config_binary_ac.yaml`, CPU (f64): about 10–25 s for 10 000 steps.
- CUDA, or Metal (experimental, f32): < 10 s. The checks above were run on
  CPU in f64 only.

## Expected qualitative result

The `results/<name>/` directory will contain per-step NPZ snapshots and the
handoff files (`handoff_label.npz`, `handoff_continuous.npz`) after the run.
For `config.yaml` the `phis` array shows a thin band of φ₃ ≈ 1 running
horizontally across the centre of the domain, flanked by φ₁ ≈ 1 (top) and
φ₂ ≈ 1 (bottom). For `config_binary_ac.yaml` it shows a straight front at
x = 30 nm, φ ≈ 0 on the left and φ ≈ 1 on the right.
