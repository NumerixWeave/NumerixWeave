# Demo 31 — a law with its own state: Chaboche on one HEX8 (experimental)

One 1 mm HEX8 cube on a cyclic strain path, small strain, with a `type: Law` card: the registered `Chaboche` law (Voce isotropic hardening and two
Armstrong-Frederick backstresses), which carries its own state `p`, `X1` and `X2` at every
Gauss point. The `Law` block is experimental and needs `allow_experimental: true`.

Two configurations of the same card and the same cube:

- `config.yaml`: explicit dynamics, uniaxial strain. Every node is prescribed, so the strain
  is homogeneous and known exactly; `run.py` compares the run with the ticonstit
  material-point driver (`ticonstit.user_law.driver.run_strain_path`) on the same path.
- `config_quasi_static.yaml`: implicit quasi-statics, uniaxial stress with the axial strain
  prescribed. Three faces are symmetry planes, one face follows the strain table and two
  are free, so Newton solves the lateral contraction at every step with the law's
  consistent tangent; `run.py` compares the run with the driver under uniaxial stress
  (`run_uniaxial_stress`), the lateral strains included.

Both are verification runs.

## What it shows

- **A `type: Law` card** with `Law: {name: Chaboche, params: {...}}`, beside `Physical.rho`
  and an isotropic `Elastic` block. No `Plastic` block: the law owns its return map.
- **The law's own route.** The card is built from its registered spec and runs on its own
  explicit integrator; it never reaches the J2 (`EVP_Uni`) or elastic integrators.
- **State output by name.** `output.fields` lists `p`, `X1` and `X2`, the names the law
  declares; they are written beside `stress` and `strain`. The equivalent plastic strain is
  `p` only: there is no `peeq` output on this route.
- **The quasi-static route.** `newton_krylov` with `linear_solver: gmres` (the tangent of
  a kinematic-hardening law is not symmetric; `cg` and `minres` are refused) and the
  `diagonal` preconditioner. The element tangent is assembled from `C_alg` at every
  Newton iteration; a step is committed only when Newton converges, and a failed step is
  cut back (`solver.time.cutback`).
- **Run metadata.** `fields/run_metadata.json` lists the experimental option and the law's
  name, version, contract and resolved parameters.

## Material

| Parameter | Value | Units |
|---|---|---|
| E, ν, ρ | 200, 0.3, 7850 | GPa, —, kg/m³ |
| `sigma0` (initial yield radius) | 200 | MPa |
| `Q`, `b` (Voce saturation, rate) | 100 MPa, 10 | — |
| `backstress` 1: `C`, `gamma` | 60 GPa, 600 | — |
| `backstress` 2: `C`, `gamma` | 2 GPa, 10 | — |

Synthetic constants for the demonstration, not a calibrated steel.

## Loading

Bottom face held; top face held in x and y and moved in z by the table in `config.yaml`:
`e_zz` goes 0 → +0.5 % → −0.5 % → +0.5 % → −0.5 % → 0 over 0.8 µs (800 steps of 1 ns,
far below the cube's stable step of about 0.11 µs). Four reversals, each yielding again.
Every node is prescribed, so inertia plays no part; the dynamics route is exercised step by
step exactly as in a free problem.

`config_quasi_static.yaml`: faces x = 0, y = 0 and z = 0 held normal to themselves, the face
x = 1 mm moved in x by the same table as `e_xx` (time is a load parameter, 0 to 8 in 80
steps of 0.1, ten per quarter cycle), the faces y = 1 mm and z = 1 mm free.

## Run

```bash
uv run python examples/fem/demos/31_chaboche_cyclic_cube/run.py            # results/config/
uv run python examples/fem/demos/31_chaboche_cyclic_cube/run.py \
    examples/fem/demos/31_chaboche_cyclic_cube/config_quasi_static.yaml    # results/config_quasi_static/
uv run python examples/fem/demos/31_chaboche_cyclic_cube/run.py --output /tmp/demo31
```

Each config writes to its own folder, `results/<config name>/` next to `run.py`, unless
`--output` names one. `run.py` writes the mesh `cube.inp` there, runs the simulation (fields
under `fields/` every tenth of a quarter cycle, the final step included: `output.mode:
time_interval`), then writes:

- `summary.json`: the largest errors of stress, `p`, `X1`/`X2` and strain over the written
  steps against the driver, the last step written and compared (`steps`, which must equal
  `final_step`), the number of step files left by an earlier run and ignored, and
  `accepted`;
- `loop.csv`: axial strain, axial stress and `p` at the written steps (the hysteresis
  loop; `e_zz`, `s_zz` explicit, `e_xx`, `s_xx` quasi-static).

Only the step files this run wrote are compared (by their modification time): a folder
used before, by either config, may keep older step files, which are ignored and never
deleted.

It exits nonzero when an error exceeds 1e-9 (stress and backstress relative to the largest
stress, `p` relative to its final value, strain relative to the largest strain) or when the
final step was not compared. On a Mac's CPU (f64), relative as above: explicit run (800 steps,
80 written) stress 6.0e-14, `p` 3.4e-14, backstress 8.6e-15, strain 5.1e-14; quasi-static
run (80 steps, 40 written, about a minute with the compile) stress 1.3e-12, `p` 3.0e-14,
backstress 2.6e-14, strain 2.6e-13, lateral contraction included. The errors come from
the strain the element computes from the nodal displacements, which differs from the
prescribed one by round-off, and for the quasi-static run from Newton's tolerance
(`rtol = 1e-10`).

## Limits

The `Law` routes run full-integration HEX8, or the HEX8 or 6-node wedge of an installed
element table (`mesh.table_element`), f64, isothermal, small strain, one Law card per run, on
explicit dynamics or (for a rate-independent law with a consistent tangent) on implicit
quasi-statics. Everything else (other elements, f32, total or updated Lagrangian,
implicit dynamics, thermal coupling, damage, EOS, erosion, eigenstrains, orientation,
contact, several cards and multi-GPU) is refused at validation, by name. See `docs/libs/ticonstit/user_laws.md`.

Checkpoints work on both routes: `restart.checkpoint_frequency` writes them and
`restart.restart_from` (with `restart_step`, else the latest) continues from one. The
checkpoint holds the law's state at every point, and on the explicit route the top face's
table is evaluated again at the checkpoint's time, so a continued run ends with the bits of
an uninterrupted one (tested in `apps/tifem/tests/integration/manager/test_user_law_restart.py`;
`run.py` itself does not restart). A checkpoint of another law, another version of it,
other parameters or a node set with other members is refused by name. A run restarted into
the same `output.directory` keeps the earlier steps and writes those after the checkpoint
again. Keep `solver.time` as it was; see
`docs/libs/ticonstit/user_laws.md` for what a changed `dt`, `n_steps` or `total` does.
