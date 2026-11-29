# Damage-Seeding Examples

Standalone demos for `tiprpo.pre.damage_seeding`: planting cracks or
distributed defects directly into the phase-field damage variable before a
simulation begins.

Run each from the repo root:

```bash
uv run python examples/damage_seeding/01_gaussian_blobs/run.py
uv run python examples/damage_seeding/02_pf_czm_penny_crack/run.py
uv run python examples/damage_seeding/03_pf_czm_curved_band/run.py
```

Each example writes a `damage.vti` (VTK ImageData) into its own folder.
Open the file in ParaView (or any VTK viewer) to inspect the seeded
damage field.

## Config-driven explicit<->implicit equilibrium swap (examples 02, 03)

Examples `02_pf_czm_penny_crack` and `03_pf_czm_curved_band` are
config-driven, mirroring the `examples/fem|fft/demos` house style: a
`run.py` shim loads a `config.yaml` into
`tiprpo.pre.damage_seeding.schema.DamageSeedingConfig` and builds the
seeder through `SeederFactory.create`, the one config-driven
construction path. `config.yaml`'s `seeding.equilibrium.method` selects the
engine that equilibrates the analytic seed cap against the PF-CZM balance
`div(q) + Q(d) = 0` — exactly like `analysis_type` selects a strategy in
`apps/tifem`:

| `equilibrium.method` | Engine | Config file | Extra dependency |
|---|---|---|---|
| `explicit_fft` (default) | `ExplicitSpectralRelaxation` — the seeder's intrinsic NumPy/FFT relaxation | `config.yaml` | none |
| `implicit` | `ImplicitRelaxation`, driving an injected `tisolvers.damage.FISTASolver` via a matrix-free 7-point FD operator | `config_implicit.yaml` | `tisolvers` |

Run either variant explicitly:

```bash
uv run python examples/damage_seeding/02_pf_czm_penny_crack/run.py                       # config.yaml (explicit_fft)
uv run python examples/damage_seeding/02_pf_czm_penny_crack/run.py config_implicit.yaml   # implicit
uv run python examples/damage_seeding/03_pf_czm_curved_band/run.py
uv run python examples/damage_seeding/03_pf_czm_curved_band/run.py config_implicit.yaml
```

Both variants of both demos are CPU-only and complete in well under two
minutes (explicit: a few seconds; implicit: roughly 10-15 seconds, the
`config_implicit.yaml` grids are intentionally smaller — see below).

**Where the injection lives.** `equilibrium.method: implicit` requires an
injected `ConstrainedRelaxationSolver`; `tiprpo` never imports `tisolvers`
(`INV-DG-1`). `run.py` constructs that solver itself, from
[`_tisolvers_bridge.py`](_tisolvers_bridge.py)'s `TisolversFistaBridge` — a
small app-layer class that bridges tiprpo's NumPy matrix-free driver to the
real `tisolvers.damage.FISTASolver` through
`tiprpo.pre.damage_seeding.contracts.NumpyGridAdapter`. This is the same
wiring `tests/cross_package/test_tiprpo_tisolvers_seeding.py` uses, trimmed
for demo use (no diagnostic probe fields).

**Interpreting the equilibrium diagnostics.** These demos use real
(concrete-like) material constants (`Gf=100 J/m^2`, `ft=3 MPa`,
`E0=30 GPa`). At that scale the CZM history `H` is strongly saturated near
the crack/ring (`H` can reach `~1e9`-`~1e10` locally), so the seed's active
support saturates at the seed cap almost everywhere
(`constraint_stats['upper_active_fraction']` is typically `>0.9`). Both
engines report `converged=False` in this regime: the linearization of `Q(d)`
around the seed converges slowly for sharp CZM softening, and the engines stop
with a quality warning instead of iterating without bound. The emitted damage field
always stays admissible (bounded by the seed cap `d_seed`) regardless of
the reported convergence flag, matching the existing PF-CZM `ok`-flag
doctrine documented below.

Numerically, this is also the demos' best argument *for* the implicit
engine: the explicit engine's FFT-preconditioned fixed-point relaxation is
tuned for gentle, well-conditioned updates and only takes a handful of
small damped steps here (`explicit_fft.max_iterations: 5`,
`explicit_fft.step: 0.01`) to avoid diverging; the implicit engine's
box-constrained SPD linearization stays stable and monotonically improves
the residual over many more inner FISTA iterations at the same wall-clock
budget, and its `RelaxationResult.constraint_stats` cleanly reports the
saturated (capped-core) state as an honest KKT-adjacent safe-fail rather
than a runaway residual.

See each demo's `config.yaml` / `config_implicit.yaml` for the full
commented configuration (schema fields vs. this demo's own loader
convention), and
[`docs/libs/tiprpo/damage_seeding/DOCS.md`](../../docs/libs/tiprpo/damage_seeding/DOCS.md)
for the underlying PF-CZM equations.

## Seeding families

| Example                   | Seeder                                               | Best for                                                  |
|---------------------------|------------------------------------------------------|-----------------------------------------------------------|
| `01_gaussian_blobs`       | `DamageSeeder` + `seed_damage_with_gaussians`        | Stochastic populations of small defects (porosity / inclusions). Taichi GPU kernels with anisotropic Gaussians + Poisson-disk-sampled centres. |
| `02_pf_czm_penny_crack`   | `PF_PatternSeeder.run_penny`                         | Single sharp penny-shaped crack relaxed against the PF-CZM equilibrium balance so the seed is statically admissible. |
| `03_pf_czm_curved_band`   | `PF_PatternSeeder.run_curved_band`                   | Ring-shaped surface defect (e.g. machined groove) with anisotropic thickness; same PF-CZM relaxation. |

Examples 02 and 03 produce a ParaView-friendly snapshot of the seeded
field on the local FFT grid that the seeder itself uses internally; this
is exactly what gets handed back to a consuming simulator at its query
points.

## Interpreting the PF-CZM diagnostics (examples 02, 03)

`PFCZMSeederFFT.run` reports a residual of the PF-CZM equilibrium
balance ``div(q) + Q(d) = 0`` in physical units (energy density per
length). The ``ok`` flag is set to ``False`` whenever:

* The analytic damage profile leaks above tolerance into the edge band
  of the FFT grid — *increase the grid extent or shrink the seed*; or
* The clamped inf-norm of the residual exceeds ``residual_tol`` —
  typically driven by a thin rim of voxels at the active-set boundary
  (see ``frac_need_clamp``).

For visualization and consumption by an FE / FFT solver the emitted
damage field is still usable: the seeder always returns ``d_points``
and the optional ``H_points`` history floor. Acceptance in production
should be driven by the ``p99`` residual metric and
``frac_need_clamp``, not by the raw inf-norm.
