# Demo 11: Implicit Dynamic TL + EVP + Adiabatic Heating + Radiation

## What it demonstrates

- 3D implicit dynamic analysis with a consistent start, in two variants: a smooth boundary
  ramp from rest (`config.yaml`) and a body that starts with the matching velocity field
  (`config_initial_velocity.yaml`), each with average acceleration (beta = 1/4, gamma = 1/2)
  and with dissipative Newmark (beta = 0.3025, gamma = 0.6: `config_dissipative.yaml`,
  `config_initial_velocity_dissipative.yaml`)
- Total-Lagrangian kinematics (small-strain + large-rotation)
- Rate- and temperature-dependent EVP power law (ticonstit `PowerLawModel`):
  `sigma_y = sigma0 * (1 + eps_p/eps0)^n * (edot/edot0)^m * (1 - (T/T_melt)^k)`, T absolute
- Adiabatic heating via Taylor-Quinney plastic work: the return map heats the Gauss-point
  `El_Temp` and the integrator publishes the same heat as the thermal `Heat_Source`
  (`chi sigma : d eps_p / dt`); each accepted step resets `El_Temp` to the interpolated
  nodal temperature
- Fourier conduction (backward Euler) staggered with mechanics
- Stefan-Boltzmann radiation BC (attached in `run.py`, not wired from YAML)

## Physics

A symmetry-reduced 25 mm block is pulled uniaxially (5 mm over 0.5 s, ~0.4 /s). Plastic work heats the block; conduction equilibrates
temperature; Stefan-Boltzmann radiation sheds heat to 293.15 K ambient on the
outer surface.

The radiation BC is wired outside the YAML schema because
`src/tifem/Sim_managers/factories/bc_factory.py` does not expose radiation as
a declarative load. `run.py` locates the thermal FE operator via
`manager.components.fe_operators["thermal"]` and attaches a `RadiationBC` to its
`BCContext` after the manager is built.

## Starting from rest

Average acceleration has no numerical dissipation, so the first step must be consistent. On a
prescribed DOF its velocity update is `v_{n+1} = 2 (u_{n+1} - u_n) / dt - v_n`. If the pulled
face moves at `v` from `t = 0` (a linear `ramp`) while the block starts at rest, the face
velocity alternates `0, 2v, 0, 2v, ...` and its acceleration alternates in sign and grows like
`4 v n / dt`. Nothing damps that, the interior answers it every step, and Newton eventually
stalls; this was the cause of the demo's failures with gamma = 1/2 (issue #944). tifem warns at
setup (`InconsistentImplicitStartWarning`) when an implicit run with gamma = 1/2 has a
displacement BC already moving at `t = 0` and no `initial_velocity`.

The two shipped configs start consistently:

| Config | Pulled face | Initial body velocity |
|---|---|---|
| `config.yaml` | `tabular`: accelerates from rest over the first 10 steps (0.02 s), then 10.2 mm/s to 5 mm at 0.5 s | at rest |
| `config_initial_velocity.yaml` | linear `ramp`: 10 mm/s from `t = 0` to 5 mm at 0.5 s | `v_z = 0.4 z`, `v_x = -0.12 x`, `v_y = -0.12 y` [m/s, X in m] |

The `tabular` rows sample `u = v t^2 / (2 T_r)` at the step times, so the face's Newmark velocity
rises linearly and its acceleration stays at `v / T_r`. A table must be sampled at the step times
for this to hold; a `cosine_ramp` starts from rest at any `dt` but changes the pull speed over
its whole duration. The initial-velocity field is the homogeneous uniaxial stretching rate
`edot = v / L = 0.4 /s` with elastic lateral contraction `nu * edot`; it is zero on the symmetry
planes and equals the face velocity on `top_face` (`boundary_conditions.initial_velocity` with
a `gradient`, documented on `InitialVelocityConfig` in
`apps/tifem/src/tifem/Sim_managers/config/schema.py`).
The implicit start also computes `a_0 = M^-1 (f_ext(0) - f_int(u_0))` and gives the prescribed
face the start acceleration of its BC.

The dissipative alternative (gamma > 1/2 with beta = (gamma + 1/2)^2 / 4, e.g. 0.6 / 0.3025)
damps the alternation instead of avoiding it, at the price of first-order accuracy. With
gamma > 1/2 the prescribed-DOF velocity update carries the factor `1 - gamma / beta` (about
-0.98 here) on `v_n` together with damping terms that make the high-frequency amplification
factor smaller than one, so a start mismatch decays over a few steps instead of persisting.
That is why `InconsistentImplicitStartWarning` fires only for gamma = 1/2, and neither
dissipative config warns (both start consistently anyway).

## Choosing the Newmark scheme

All four configs run the full 250 steps on CPU in f64 (2026-11-13, radiation BC attached as in
`run.py`, no cutback configured, every step converged, no warning). `max |a_x|` is the largest
lateral nodal acceleration at that step; the stress column compares the mean axial stress
`sigma_zz` of the dissipative run with its average-acceleration counterpart.

| Config | Newmark (beta, gamma) | Newton its / step (mean, max) | Cutbacks | max \|a_x\| step 20 [m/s^2] | step 100 | step 250 | sigma_zz vs average acceleration |
|---|---|---|---|---|---|---|---|
| `config.yaml` | 0.25, 0.5 | 6.60, 11 | 0 | 23.4 | 153 | 352 | reference (1.3401 GPa at 0.5 s) |
| `config_dissipative.yaml` | 0.3025, 0.6 | 5.00, 5 | 0 | 1.44 | 2.4e-3 | 1.9e-3 | +1.4e-5 at the end, 1.2e-5 relative L2 over the run |
| `config_initial_velocity.yaml` | 0.25, 0.5 | 7.09, 11 | 0 | 33.7 | 181 | 403 | reference (1.3401 GPa at 0.5 s) |
| `config_initial_velocity_dissipative.yaml` | 0.3025, 0.6 | 5.00, 5 | 0 | 0.96 | 2.3e-3 | 1.9e-3 | +1.6e-5 at the end, 1.3e-5 relative L2 over the run |

With average acceleration the lateral acceleration starts to grow when the block yields (step
~7 with the ramp, ~3 with the initial velocity) and keeps growing by about 1.5 to 1.9 m/s^2 a
step to the end; Newton still converges, with one to two more iterations a step. The
dissipative step damps it to about 1e-2 m/s^2 by step 50 and 2e-3 m/s^2 by step 100, and the
stress-strain response moves by about 1e-5 relative, well below anything the demo reads.

When to use which:

- Dissipative Newmark (`config_dissipative.yaml`, `config_initial_velocity_dissipative.yaml`)
  for this slow pull: the quantities of interest (stress, temperature, PEEQ) are unchanged to
  about 1e-5, Newton needs fewer iterations, and the free lateral DOFs do not ring.
- Average acceleration (`config.yaml`, `config_initial_velocity.yaml`) when second-order
  accuracy and no artificial damping matter, e.g. for wave or vibration content resolved by
  `dt`, or as the undamped reference. Its high-frequency ringing after a velocity jump on free
  DOFs is expected; a generalized-alpha integrator that damps only the unresolved modes while
  keeping second order is tracked in issue #1005.

## Mesh requirements

| Property       | Value                                                |
|----------------|------------------------------------------------------|
| Element type   | HEX8                                                 |
| Geometry       | Symmetry-reduced block                               |
| Point sets     | `sym_x`, `sym_y`, `sym_z`, `top_face`                |
| Surface groups | `outer_surface` (for the radiation BC)               |

`meshes/block.inp` (and `refined_block.inp` for `refined_config.yaml`) is generated, not committed: `run.py` builds it on first use, or run `python tools/gen_all_meshes.py --only fem11_block` from the repository root (needs gmsh, the `mesh` extra).

## Runtime status

> **All four configs run to the end, converged** (CPU, f64, 250 steps of dt = 2 ms, no cut,
> no warning; see "Choosing the Newmark scheme" for the 2026-11-13 comparison). The
> average-acceleration runs, 2026-11-12: 2.5 to 7.5 min wall on a heavily loaded 24-core Mac.
>
> - `config.yaml`: 6.6 Newton iterations a step on average (at most 11).
> - `config_initial_velocity.yaml`: 7.1 a step on average (at most 12).
> - The first ten steps of all four are pinned by
>   `apps/tifem/tests/regression/test_demo11_implicit_start.py`: the face velocity follows
>   the prescribed one, the axial acceleration stays bounded and no velocity grows. For the
>   two dissipative configs it also runs 30 steps and checks that the lateral acceleration
>   peak after the plastic onset stays at or below its peak around the onset.
> - Known limitation of the undamped step: when the block yields (step ~3 with the initial
>   velocity, ~7 with the ramp) its lateral contraction rate jumps from `nu edot` towards
>   `edot / 2`. Average acceleration cannot follow a velocity jump on DOFs whose periods are
>   far below `dt`: the lateral velocity alternates around the new rate with a bounded
>   amplitude (~1e-3 m/s) and the lateral acceleration alternates with an amplitude growing by
>   about 1.9 m/s^2 a step. Newton still converges on every step of both runs;
>   the dissipative configs damp it (issue #1005 tracks generalized-alpha).
>
> With the dissipative step (beta = 0.3025, gamma = 0.6) and the linear ramp the run converged
> on all 250 steps (2026-11-08, 5.2 Newton iterations a step on average): the nodal
> temperature follows the plastic work, 295.51 K at step 25 (PEEQ 0.017), 307.78 K at step 100,
> 333.22 K at step 225 (PEEQ 0.160, von Mises 1.28 GPa). Between steps 25 and 225 it rises
> 37.71 K against 37.60 K for chi * integral(sigma d eps_p) / (rho c_p). The block is nearly
> homogeneous; radiation (eps = 0.8 on 1.875e-3 m^2) takes off about 0.02 K at the surface.
>
> History (issue #944). Earlier versions did not write `Heat_Source`, so the nodal temperature stayed
> at 293.15 K, `El_Temp` started from 0 K, and `RadiationBC` entered the residual with the wrong
> sign and a 1 m^2 default face area. With average acceleration and the linear ramp from rest,
> Newton failed from step ~44 and the run cascaded. That was first put down to the power-law
> onset discontinuity (corrected in commit `221025c0f`) and to undamped elastic ringing; the
> ringing was the inconsistent start described above.

## Running

```bash
uv run python run.py                 # uses ./config.yaml
uv run python run.py config_initial_velocity.yaml   # body starts moving
uv run python run.py config_dissipative.yaml        # smooth start, dissipative Newmark
uv run python run.py config_initial_velocity_dissipative.yaml
uv run python run.py path/to/cfg.yaml
TI_BACKEND=cuda uv run python run.py  # override Taichi backend
```

## Checking the Newton tangent

From the repository root, replay the current configuration to converged states and compare
both tangent variants against centered differences of the constrained Newmark residual:

```bash
uv run python tools/check_demo11_tangent.py --steps 1 60 --output /tmp/demo11-tangent.json
```

The diagnostic stops at the first unconverged step. Each probe holds the start-of-step
constitutive history, Newmark predictor, mass and Dirichlet constraints fixed, and restores
the converged state before the thermal solve and history archival. It reports both the
effective-tangent error and the error after removing inertia from the normalization.
Use `--trajectory exact` or `--trajectory consistent` to replay with that `tl_tangent`, GMRES
and diagonal preconditioning; all variants (`symmetric`, `exact`, `consistent`) are still
compared at each sampled state on that trajectory. `--start smooth` replaces the displacement
ramp from rest by a table that reaches the same rate from zero rate, so the Newmark start is
consistent; use it whenever the result is read as tangent evidence. `--local-tol 1e-13`
tightens the return-map tolerance, which shows how much of a remaining error is the local
residual rather than a missing derivative.

For the corotational route, `exact` retains the unsymmetric stretch pull-back term but
still omits the full Hughes–Winget rotation and midpoint-kinematic derivatives. The
`geometric_stiffness` switch controls both the geometric term and the stress pull-back
modulus. Neither setting alone establishes consistency with the full discrete residual.

`tl_tangent: consistent` is the Jacobian of the full discrete residual on this route. This
demo gains almost nothing from it: the block is pulled along one axis with no rotation and a
strain increment of about 2e-4 a step, so the older tangents are already close: against central differences
of the constrained Newmark residual at step 20 (maximum PEEQ 9e-3) `symmetric` is off by
3e-4 to 5e-4, `exact` by 1e-6 to 3e-6 and `consistent` by 5e-9 to 1e-8, the residual the
return map stops at. Measured on
`config.debug_short.yaml` (20 steps, CPU, f64, GMRES with diagonal preconditioning for every
tangent so the linear solves are comparable; wall time per mechanical solve on a loaded
machine, steps 2 to 20):

| `tl_tangent` | Krylov forcing, Newton `rtol` | Newton its / step (mean, max) | Krylov its / step | wall / step [s] |
|---|---|---|---|---|
| `symmetric` (CG, block Jacobi, as shipped) | Eisenstat-Walker, 1e-7 | 5.00, 5 | 120 | 0.38 |
| `symmetric` | Eisenstat-Walker, 1e-7 | 5.00, 5 | 132 | 0.53 |
| `exact` | Eisenstat-Walker, 1e-7 | 5.00, 5 | 131 | 0.54 |
| `consistent` | Eisenstat-Walker, 1e-7 | 5.00, 5 | 131 | 0.46 |
| `symmetric` | constant 1e-8, 1e-10 | 3.05, 4 | 305 | 0.78 |
| `consistent` | constant 1e-8, 1e-10 | 2.75, 3 | 275 | 0.77 |

With the shipped Eisenstat-Walker forcing the iteration count is set by the loose early linear
solves, not by the tangent. With tight linear solves the consistent tangent saves 0.3 Newton
iterations a step. All six runs end at the same state (maximum PEEQ equal to seven digits).

The four configs over their full 250 steps (same machine and settings, GMRES with diagonal
preconditioning, shipped forcing and tolerances, no cutback, every step converged):

| Config | `tl_tangent` | Newton its / step (mean, max) | Krylov its / step | wall / step [s] (median) |
|---|---|---|---|---|
| `config.yaml` | `symmetric` | 6.60, 8 | 331 | 1.32 |
| | `consistent` | 6.21, 7 | 298 | 1.04 |
| `config_dissipative.yaml` | `symmetric` | 5.16, 7 | 164 | 0.50 |
| | `consistent` | 5.01, 7 | 159 | 0.53 |
| `config_initial_velocity.yaml` | `symmetric` | 6.68, 8 | 338 | 1.13 |
| | `consistent` | 6.22, 7 | 302 | 0.86 |
| `config_initial_velocity_dissipative.yaml` | `symmetric` | 5.00, 5 | 130 | 0.51 |
| | `consistent` | 5.00, 5 | 130 | 0.38 |

The consistent tangent saves 6 to 7 % of the Newton iterations and about 10 % of the Krylov
iterations on the two average-acceleration configs, whose lateral ringing adds iterations
after yield, and nothing measurable on the dissipative ones. Final maximum PEEQ agrees to
seven digits within each config. The wall times were taken while other jobs ran on the
machine and are indicative only; the tangent assembly itself is not slower. Problems with
rotation or shear in the step are where the consistent tangent pays (see
`docs/apps/tifem/workflows/fem-demos.md`).
