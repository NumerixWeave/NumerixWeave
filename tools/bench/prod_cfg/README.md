# cfg on/off at production size (stand-in)

Runs one production-sized TiFEM deck twice, with Taichi's `cfg_optimization`
forced off and on, and compares compile cost, step time, memory and results. A
stand-in until a production deck is named: the repository has no production-sized
Yld2004 deck.

## Files

- `deck_yld2004_block.yaml`: deck template. The problem and solver path of demo 10
  (`examples/fem/demos/10_qs_tl_powerlaw_plastic`: 25 mm HEX8 block,
  total-Lagrangian quasi-static, displacement ramp on `top`, Newton-Krylov with CG,
  diagonal preconditioner and Armijo line search) with the Yld2004-18p card of
  `apps/tifem/tests/integration/elements/test_tl_finite_strain_behaviour_assembly.py`.
  Changes from demo 10: bottom clamped in x, y and z (heterogeneous field), ramp to
  10 % nominal strain (yield at about 4 %), output only at step 0.
- `run_prod.py`: forces the cfg setting, writes the mesh (`gen_mesh.build(n)` of demo
  00, n^3 HEX8) and the deck, runs the product's own path (`ti.init`,
  `ConfigLoader.load`, `UnifiedSimManager`, `run()`) cold (offline cache off), and
  writes `ktimes.tsv` (each compile and first launch), `steps.csv` (wall time per
  step, compile and first-launch time inside it, Newton iterations), the product's
  `solver_iterations.csv` and `step_diagnostics.csv`, `final_fields.npz` and
  `run_info.json` (effective Taichi config, memory). With `--cfg on` it replaces
  the integrator's `_require_safe_cfg_optimization` refusal with a no-op; with
  `--cfg off` the refusal stays live. Exits 3 if the effective cfg is not the one
  requested.
- `compare.py OFF_DIR ON_DIR [--json OUT]`: verdict SAME when both runs converged on
  every step with the same deck and step count, Newton iterations differ by at most
  1 per step and 5 % in total, and the top reaction curve and the final
  `Displacement`, `Stress`, `ep_t` (and `PEEQ`, `Force` when saved) agree within
  1e-5 relative to the largest value. Also reports bitwise and rounding-level
  (1e-10) agreement. NumPy and the standard library only.

```bash
python tools/bench/prod_cfg/run_prod.py --cfg off --n 12 --steps 20 --out runs/pilot-off
python tools/bench/prod_cfg/run_prod.py --cfg on  --n 12 --steps 20 --out runs/pilot-on
python tools/bench/prod_cfg/compare.py runs/pilot-off runs/pilot-on
```

Sizes: pilot n = 12 (1,728 elements, 6,591 DOF, 20 steps); full n = 24 (13,824
elements, 46,875 DOF, 100 steps). Calibrate the full size on the pilot's steady
time per step; CG iterations grow with n. Needs CUDA (`TI_BACKEND` defaults to
`cuda`), meshio and PyYAML; the cfg-on cold compile of the Yld2004 kernels can take
hours and tens of GB of host memory.

## Known flaws

- The top reaction force is recorded as 0: `run_prod.py` sums `Force` over the top
  nodes, and on this route that field does not hold the reaction, so the reaction
  curve in `steps.csv` and check T1 of `compare.py` say nothing.
- `compare.py` compares the `Force` field relatively, but at convergence it is a
  residual near zero, so its relative difference is noise (it can fail two equal
  runs or pass different ones). Read the `Displacement`, `Stress` and `ep_t` lines.
