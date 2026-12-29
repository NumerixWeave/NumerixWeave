# Forward-Euler damage subcycling

The explicit forward-Euler phase-field route (`physics.damage.solver_approach: explicit`,
`ExplicitForwardEulerPFFStrategy`) advances the damage with one nodal sweep per step,

$$
\phi \leftarrow \operatorname{clamp}_{[0,1]}\big(\max(\phi - \Delta t\, R(\phi)/m_\phi,\ \phi)\big),
$$

and by default sizes the whole step by the stability limits of that sweep: the diffusion
limit of each damage driver and the reaction limit set by the largest local reaction tangent
`K2` of the last `PF_R`. When those limits are far below the mechanical (P-wave) limit, the
stress update over every Gauss point runs many times more often than the mechanics needs. On
demo fem/26 in 3-D (2.95 M HEX8) the spall reaction limit was 9.9e-12 s against a P-wave
limit of 7.9e-11 s.

`solver.time.damage_subcycling` lets the mechanics take its own step and advances the damage
in sub-sweeps inside it. It is off by default; off, the route runs bit-identically to a run
without the block.

```yaml
solver:
  time:
    dt: auto
    cfl_factor: 0.5
    damage_subcycling:
      enabled: true
      max_substeps: 32            # dt <= 32 x the stable damage step
      max_damage_increment: 0.05  # largest nodal damage rise per mechanical step
```

## Step

With the block on:

1. The base step carries the mechanical limits only: the P-wave CFL, the hourglass limit,
   the deformed-mesh rescale and a numeric `solver.time.dt`. The spall diffusion limit is no
   longer part of it, so the dt floor (`min_dt_ratio`) is taken from the mechanical step.
   Each driver's stable damage sub-step times `max_substeps`, the step it allows, is checked
   against that floor: a sub-step far below the mechanical step is what subcycling is for.
   `cfl_factor` sets this step at the start and after each deformed-mesh rescale. The
   rescale check runs every 10 steps and cuts the step only once its Courant number on the
   smallest current element, `dt * c / h`, would exceed 0.9; between cuts the Courant number
   rises from `cfl_factor` up to 0.9 as elements shrink. Both values are lower on a mesh that is
   not stable up to them (`architecture/overview.md`, `solver.time.cfl_factor`). Since the mechanical limit sets the
   step here, the progress line shows this directly (below).
2. The stable damage step `dt_damage` is the smallest driver bound at the tangents of the last
   step: `dt_diff / (1 + lambda_reac dt_diff / (2 cfl))`, the bound that caps the whole step
   when the block is off (stability number `cfl_factor`).
3. The step is the smallest of the mechanical limit, `max_substeps * dt_damage` and the
   damage-increment cap (below). Ramp windows and the end time clip it as usual.
4. The mechanics, then the drive histories, are advanced once over the step.
5. Both damage fields are advanced in `N = ceil(dt / dt_damage)` sub-sweeps of `dt / N`, with
   the displacement, the stress and the drive histories frozen at their values for the step.
   Each sub-sweep runs the drivers in the order of one unsubcycled step: spall `PF_R` and
   sweep, then shear `PF_R` (which reads the updated spall field) and sweep. Prescribed
   phase values and crack pins are applied after every sweep; irreversibility holds in every
   sub-sweep because each starts from the last.
6. The run stops if the internal force or a damage residual is NaN or infinite (one scalar read
   per mechanical step). The drives are frozen over the step, so the residuals of the last
   sub-sweep show a nonfinite drive of any of them.
7. Erosion, the state swap, output and checkpoints follow once per mechanical step.

## Stability inside the step

The tangent `K2` depends on the state: it jumps when the drive grows (e.g. at impact onset)
and changes as the damage grows. `PF_R` max-reduces the tangent of the state it assembles at
into the driver's device maximum, which the strategy clears once per attempt and not between
sub-sweeps. After the sub-sweeps it therefore holds the largest tangent any sub-sweep used, and
the host reads it once per mechanical step (no host read inside the sweeps). If the stability
number of the sub-step at that tangent exceeds 1, the damage fields are copied back from their
start-of-sweep device copies and the sweeps are redone with `N' = ceil(N r / cfl_factor)`
sub-sweeps. Only the damage is redone; the mechanics is frozen over the step anyway. The
largest tangent of the accepted sweeps sizes the next step. `N` may exceed `max_substeps` in a
redone step; `max_substeps` caps the step size, not the sub-sweep count. A step still unstable
after 8 redos stops the run.

## Damage-increment cap

The drives and the degraded stress are frozen over the step exactly when the damage grows
fastest. After the sweeps the strategy measures the largest nodal damage rise of either field
over the step (the same single read). If it exceeds `max_damage_increment`, the next step is
capped at `dt * max_damage_increment / increase`. While the cap is active and the rise stays
below the limit, the cap follows the same proportional prediction but grows by at most a
factor of 2 per step, and it is dropped once it exceeds the mechanical limit. There is no
rollback: the step that exceeded the limit keeps its increment. A mechanical step much longer
than the damage localisation time (a coarse mesh with a large P-wave limit) can therefore
overshoot once at onset; on the coarse demo fem/21 plate the mechanical step is ~2e-7 s against
a spall band that forms in tens of ns, and the run should cap `solver.time.dt`.

## Diagnostics and restart

The once-a-minute progress line keeps the P-wave and driver bounds and adds the cap, the last
damage rise, the bound that set the step, the sub-sweep count and the Courant number of the
step:

```text
step 2554 dt bounds: P-wave 4.9763e-10 s (h/h0 0.3284); Phi: reference diffusion 6.3060e-10 s,
damage step 1.8754e-11 s, K2 7.4854e+09; Phi_shear: reference diffusion 1.2612e-09 s, damage
step 9.7743e-11 s, K2 6.5208e+10; damage-increment cap off (last increase 0.00402, limit 0.05);
dt 6.0014e-10 s set by max_substeps x damage step (32 x 1.8754e-11 s); 32 damage sub-sweeps of
1.8754e-11 s (0 redos so far); Courant number 0.603 on the smallest element at the last
deformed-mesh check (limit 1; dt rescaled to cfl_factor 0.5 when above 0.9 at a check every 10
steps)
```

(demo fem/26 quick config, wrapped here.) The P-wave bound already carries `cfl_factor`, so a
step above it is not unstable: the closing Courant number, `cfl_factor * dt / P-wave bound`, is
the step against the bare stability length on the smallest element at the last check. Values
between `cfl_factor` and 0.9 are the expected drift between rescales.

The cap and the driver tangents are checkpoint controls, so a restart steps as the
uninterrupted run (verified bitwise on the plate-impact column). A checkpoint written with the
block on restarts only with it on, and vice versa. Without the block the driver tangents are
checkpointed too; one written before they were loads with a warning, and its first step is
sized by the tangent of the restored state.

## Cost

A sub-sweep assembles both phase residuals over every element, recomputing the frozen drives,
so it is not cheap next to the mechanics. Measured on one CPU (24-core arm64, f64, demo fem/26
meshes, medians over 25-40 steps after JIT):

| mesh | HEX8 | mechanics (stress update + force) | one sweep of both fields | ratio |
|---|---|---|---|---|
| 2-D, h = 10 µm | 29,475 | 7.1 ms | 8.4 ms | 1.18 |
| 3-D, h = 25 µm, 0.25 mm high | 47,400 | 11.2 ms | 12.7 ms | 1.14 |

A subcycled sub-sweep costs the same as an unsubcycled sweep. With `r` the ratio of the
mechanical to the damage limit, the speed-up per simulated time is about
`(M + S) / (M / r + S)`: 1.7 at `r = 8` (demo fem/26 3-D at 3.2 µs) and at most
`(M + S) / S`, about 1.9, on this CPU. On the GPU the ratio `S / M` was not measured. The
quick 2-D demo fem/26 config (4,740 HEX8, to 4.5 µs) ran 137,684 unsubcycled steps in 1064 s
against 5,495 subcycled steps with 118,148 sub-sweeps in 310 s; on that small mesh per-step
overhead dominates, so the gain (3.4x) is above the per-element estimate.

## Scope

- The grouped per-material explicit spall route (two Johnson–Cook spall owners sharing one
  phase capacity) is refused with the block on.
- No new solver or constitutive law: the sub-sweeps reuse `PF_R` and the forward-Euler kernel.

## Verification

`apps/tifem/tests/e2e/test_forward_euler_subcycling_spall_column.py` (demo fem/25 column, h =
8 um, spall viscosity x10) and `test_forward_euler_subcycling_coupled.py` (demo fem/21 coarse
plate, coupled spall + shear, with and without spall erosion); host controller logic in
`apps/tifem/tests/unit/pff/test_damage_subcycling_controller.py`.

| Check (spall column, to 0.45 us) | Result |
|---|---|
| block present with `enabled: false` against no block | bitwise identical |
| `max_substeps: 1` against unsubcycled | bitwise identical |
| subcycled (mechanical step ~1e-9 s) against unsubcycled | onset (d = 0.5) 2.8 ns later, final max damage 3e-3 lower, free-surface velocity RMS 2.2 m/s of ~250 m/s |
| both at `dt` capped at 2.5e-10 s | onset 0.2 ns, max damage 4e-4, velocity RMS 0.19 m/s |

The subcycling error shrinks with the mechanical step, and it is smaller than the change of the
unsubcycled run itself when its own mechanical step changes from ~1e-9 s to 2.5e-10 s
(velocity RMS 4.2 m/s): the central-difference mechanics at very small Courant numbers is not a
converged reference either.
