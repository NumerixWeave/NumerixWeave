# Demo 30 — Curved laminate (elbow), 4-point bending

A unidirectional laminate bent through 90 degrees is opened by four rigid rollers, in the
style of ASTM D6415, until its plies delaminate in the bend. Between the loading rollers
the bend is in pure bending; the moment that opens it pulls the plies apart radially. The
rollers are frictionless penalty contacts (`contact.rollers`), every ply interface is a
zero-thickness cohesive interface (`mesh.cohesive_block`), and the load path is followed by
arc length (`solver.path: arc_length`). The intact decks trace the first load drop.
The pre-cracked deck refines the support tracks to follow contact transfers.
The shipped route is dissipation control (`control.type: dissipation`) with the sparse
direct solve (`linear_solver: direct`). The earlier GMRES settings fail at zero load, in
the first predictor solve; see Cost for the cause.

```
     load_left ( )          ( ) load_right     loading rollers on the outer face, span 36 mm,
                  .-''''-.                     driven along -z by lambda
   z ^          .' .-''-. '.
     |         /  /      \  \                  bend: r_i = 6.4 mm, t = 4 mm, 8 plies
     +-> x    /  /        \  \
             /  /          \  \                legs: 44 mm, at 45 degrees
            /  / ( )    ( ) \  \
        support_left    support_right          supports under the inner face, span 56 mm
```

Three configs:

| Config | Interfaces | Path control |
|---|---|---|
| `config.yaml` | all intact | dissipation control, direct solve |
| `config_indirect.yaml` | all intact | indirect control only (the alternative), direct solve |
| `config_precrack.yaml` | the third interface from the inner face (r = 7.9 mm) starts delaminated over 16.875° on either side of the apex (`mesh.precrack_block`) | dissipation control, direct solve |

All three set `allow_experimental: true`: rollers, arc-length path following, dissipation
control, the direct solve and the pre-crack block are experimental options.

## Run

```bash
TI_CPU_MAX_NUM_THREADS=1 uv run python run.py  # intact regression, CPU
uv run python run.py config_indirect.yaml   # the same with indirect control only
TI_CPU_MAX_NUM_THREADS=2 uv run python run.py config_precrack.yaml   # pre-existing delamination
uv run python run.py --no-checks            # skip the checks at the end
uv run python run.py --control roller_travel   # roller displacement control (see below)
uv run python run.py --control point --max-steps 5
uv run python postprocess.py                # checks of the last config.yaml run
uv run python postprocess.py results/sim30_curved_beam_precrack
uv run python postprocess.py results/sim30_curved_beam_intact_indirect
```

On CUDA (`TI_BACKEND=cuda`) the direct solve is NW_Engine's cuDSS solver
(`sparse.direct_solver`, f64, with `TI_CUDSS_LIBRARY` naming `libcudss.so.1`); with an engine
that lacks it tifem refuses the config when the solvers are built. GMRES, the alternative,
does not get past zero load on this specimen (see Cost).

`run.py` builds the mesh with `gen_mesh.py` on the first run (`meshes/`, not committed) and
again whenever `gen_mesh.py` has changed its node sets (`MESH_VERSION`). It checks that the
orientation palette of the config matches the fibre directions of the mesh, runs the path
and then calls `postprocess.py`, whose exit code it returns. If a step fails, the accepted
part of the path is still written and checked, and the exit code is 1. Output in
`results/<name>/`:

| File | Content |
|---|---|
| `roller_history.csv` | written by tifem: per accepted step lambda, the actuator load `P`, and for each roller its axis point, force and number of active nodes; under dissipation control also the energy balance: `constraint` (`linear` for an indirect step, `trial` for an energy step), `constraint_measure`, `step_work`, `step_dissipation`, `ratio`, `work_total`, `dissipation_total` [J]. With viscosity, `step_relaxation` and `step_driven` split the step dissipation [J] |
| `path_history.npz` | written by `run.py`: per accepted step lambda, `P`, the nodal displacement, the interface damage, the reactions of the Dirichlet node sets, and the work of the step (`step_ds`, `step_attempt_dt`, `step_residual_norm`, `step_cutbacks`, `step_corrector_iters`, the running count of tangent products `step_jvp_calls`, `step_wall_time_s`) |
| `run_info.json` | config and mesh paths, the control and the `solver.arc_length` block as run, wall time, number of accepted steps, the solver residual evaluation count, every failed attempt and the error if a step failed |
| `checks.json` | the table `postprocess.py` prints |
| `load_travel.png` | written by `postprocess.py` (with matplotlib): the load against the roller travel λ · 5 mm, first damage and the intact peak or pre-cracked growth window marked |
| `energy_balance.csv`, `precrack.json` | Pre-cracked deck only. Per-step stored energy and balance errors, and a summary of the growth checks |
| `step_*` | displacement, stress and strain every 10 steps |

## Model

| Item | Value |
|---|---|
| Geometry | inner radius r_i = 6.4 mm, thickness t = 4 mm (r_o = 10.4 mm), width w = 8 mm, bend of 90°, two legs of 44 mm |
| Frame | bend centre at the origin, symmetry plane x = 0, apex along +z, y across the width; SI units, mesh in metres |
| Intact mesh | 1664 HEX8 (104 along the length × 2 × 8, full integration), 5040 nodes: one element per ply (0.5 mm), 16 along the bend (5.625°, 0.8 mm at mid-thickness), 1 mm along the legs |
| Pre-cracked mesh | 1952 HEX8, 5904 nodes, same bend with 0.25 mm support pitch |
| Interfaces | Seven ply interfaces along the whole beam, 1456 cohesive faces on the intact mesh or 1708 on the refined mesh (12 pre-cracked) |
| Bulk | one orthotropic elastic card, total-Lagrangian: E1 = 140 GPa, E2 = E3 = 9 GPa, G12 = G13 = 4.5 GPa, G23 = 3.10 GPa, ν12 = ν13 = 0.30, ν23 = 0.45 |
| Fibre direction | along the length: one material frame per mesh region (left leg, right leg, 16 sectors of the bend), each a rotation about +y in `orientation.palette` |
| Interface | `law: bk`, σ_n = 30 MPa, σ_s = 60 MPa, G_Ic = 280 J/m², G_IIc = 800 J/m², η = 1.45 |
| Interface penalty | K_n = K_s = 1.0e15 Pa/m (the seven interfaces add under 2 % to the through-thickness compliance) |
| Rollers | four of radius 5 mm, axes along y, frictionless; loading span 36 mm (centres at x = ±18 mm, z = 3.779 mm), support span 56 mm (centres at x = ±28 mm, z = −26.020 mm) |
| Roller penalty | 5.0e13 Pa/m (pressure per unit penetration) on all four; under 1 µm of penetration at the first damage |
| Roller travel | 5 mm along −z at lambda = 1 for the two loading rollers |
| Constraints | u_x = 0 on all nodes of the plane x = 0 (`sym_plane`), u_y = 0 on the nodes with x = 0 and y = 0 (`mid_line`) |
| Control | `dissipation`: until the interfaces dissipate, the start control (`control.start`), as written the indirect `interface_mean`: mean opening of all ply interfaces over the bend (`open_plus` − `open_minus` along z) plus `lambda_weight = 1.0e-6 m`, initial and maximum lengths of 2.5 and 20 nm for the intact decks or 1.25 and 10 nm for the pre-cracked deck; then the energy the interfaces dissipate in a step (`enter_ratio` 0.05, `exit_ratio` 0.01). `run.py --control` replaces the start control, see below. `config_indirect.yaml`: the indirect control alone |
| Linear solves | sparse LU of the assembled tangent (`linear_solver: direct`, `preconditioner: none`); on CUDA NW_Engine's cuDSS solver |

The roller centres are those of rollers tangent to the undeformed legs: a roller of radius
R at the distance d along a leg from the end of the bend has its centre at
x = ±(s sin 45° + d cos 45°), z = s cos 45° − d sin 45°, with s = r_o + R on the outer face
and s = r_i − R on the inner face (d = 10.06 mm for the loading rollers, 38.20 mm for the
supports). `seat: true` then closes the remaining gap to the nearest node line.

The whole specimen is modelled. The plane x = 0 is held along x on both sides of every
interface, which removes the sliding along x and the rotations about y and z of the
specimen and of each sub-laminate after a delamination; the rollers hold the rest.

### Checking roller contact resolution

The seated supports have fixed centres. Travel is the downward motion of the loading
centres from their seated positions. Each penetrating surface node receives a radial
force. A straight edge between two such nodes can cut into the cylinder by about
`h²/(8R)`, where `h` is the distance between the nodes. At the default 1 mm pitch and
5 mm radius this is 25 µm. Two rows in contact can temporarily impede sliding because
their normals differ. A steep rise during load transfer can therefore be mesh dependent
even when work balances and the friction coefficient is zero.

To check sensitivity without refining the bend or changing the number of elements per ply,
generate a separate mesh and point a copy of the corresponding config at it.

```bash
uv run python gen_mesh.py --precrack 16.875 --support-subdivisions 4 --out meshes/support4.inp
```

`config_precrack.yaml` generates its own `elbow_precrack_s4.inp` with four
subdivisions. A change of active rows is permitted inside the refined track.
The automatic builder keeps at least the 2 mm design stroke when sizing
this mesh so shortening the regression to 0.65 mm preserves the geometry.
The generator projects the roller centres and relative stroke onto each
leg. Half a base pitch of margin and rounding out to complete cells give
36–39 mm for the supports and 9–12 mm for the loading rollers at 2 mm
travel. Use `--config` to derive these windows for other centres or travel
limits. `--load-subdivisions` refines the loading track. Postprocessing
checks each seating shift against the local pitch and fails if any active
row reaches or leaves a refined track boundary. Both factors
default to one and multiply the longitudinal resolution set by `--refine`. Omit
`--precrack` for the intact deck. Check contact counts and horizontal and vertical
forces in `roller_history.csv` alongside the load curve. A regression match on one mesh
does not establish a mesh-converged peak.

### Three controls

`run.py --control NAME` replaces `solver.arc_length.control`, `dlam0` and `ds_max_factor` of
the config by one block of `controls.yaml`; nothing else changes. On the shipped
dissipation configs the block becomes the start control (`control.start`) and the
dissipation keys stay: the path starts with the block's control and switches to the
dissipated energy, so the "Cannot follow" column below holds only until energy control
enters (`config_indirect.yaml` takes the block as its control). A run with another control
than `interface_mean` writes to `results/<name>_<control>/`. `gen_mesh.py` writes the node
sets of all three, so no set name is edited by hand.

| `--control` | Constraint of one step | Can follow | Cannot follow |
|---|---|---|---|
| `roller_travel` | `type: load_factor`, Δλ = ds: displacement control of the two loading rollers, as a test machine's crosshead | the rising branch up to the peak load | anything past the peak: λ only grows, so the step after the peak is cut back until it fails with `ds_below_min`, and the error says so |
| `point` | `type: indirect` on the thickness change at the apex (`apex_outer` − `apex_inner` along z, the outer and inner face nodes at x = 0) plus `lambda_weight = 1.0e-4 m` | the drop while a delamination opens at the apex, which is where the radial stress peaks | an opening away from x = 0 until it reaches the apex; the elastic through-thickness strain of the plies is in the measure too |
| `interface_mean` (default) | `type: indirect` on the mean opening of all ply interfaces over the bend (`open_plus` − `open_minus`, 357 nodes each) plus `lambda_weight = 1.0e-6 m` | the drop from the first damage on, wherever in the bend an interface opens, while the mean opening grows | a branch on which the mean opening goes back (none is expected here) |

Measured on `config.yaml` (CPU, 2026-12-20, one run each): neither start enters energy
control. `--control roller_travel` fails at step 48, λ = 0.2023, at the peak (the error names
the load-control limit and says to start from `indirect`: the peak is the damage onset, so
load control accepts no dissipating step); `--control point` fails at step 55 at the same λ
(`ds_below_min`, last attempt refused by `max_residual_growth`). Use the default
`interface_mean` start on this specimen.

On the intact deck all three start with a nominal Δλ of 0.0025 (12.5 µm of roller travel,
about 1 % of the onset load) and at most 8 times that. tifem takes each node set through its
mean, so `lambda_weight` means the same for the apex lines and for the whole bend. With the earlier GMRES settings all three
failed at the first tangent solve. The measurements above use sparse LU.

### Control measure of `interface_mean`

One path step has the arc length `lambda_weight · Δλ + Δm`, where `m` is the mean over the
bend of the opening of all seven ply interfaces, projected on z (`open_plus`, `open_minus`:
the outer-side and the inner-side nodes of every interface face in the bend, 357 nodes
each).

- `m` grows whichever interface opens and wherever in the bend it does, so it keeps growing
  where the load and the roller displacement both go back. It holds interface openings
  only: the elastic strain of the plies, which is the larger part of the thickness change
  before damage, is not in it. The measure is projected on z because the control takes one
  direction; the ply normal is within 45° of z everywhere in the bend, so an opening always
  counts with a positive sign.
- While the interfaces are elastic `m` is σ_r/K_n, about 0.02 µm when damage starts, and it
  grows by about 2.4 µm when one interface fails over the whole bend
  (2 G_Ic/σ_n = 19 µm on one of seven interfaces). The lambda term is `1.0e-6 m × 0.2` ≈
  0.2 µm at the first damage. So the lambda term leads before damage, where the constraint
  acts as a roller-displacement control with load steps of at most 9 % of the onset load,
  and the opening leads after. `postprocess.py` prints the share of the opening in the arc
  length before and after the first damage; if the share after the first damage is not
  close to 1, lower `lambda_weight`.

### Dissipation control

With `control.type: dissipation` the solver measures, after every accepted step, the energy
the interfaces dissipated in it against the external work. Once the ratio reaches
`enter_ratio` (default 0.05) and the forward probe confirms
dissipation, the step targets an increment of that energy [J]. It grows along any
path that damages an interface, also where the load and the roller displacement both go
back. It returns to the opening measure if the ratio falls below `exit_ratio` (0.01).
`roller_history.csv` marks each step (`constraint`) and carries the work and the
dissipation of the step and their running totals. On the intact specimen, indirect control
alone also reaches the stop. Dissipation control can continue as long as the crack
dissipates energy, even if the opening measure falls.

### Symmetric and one-sided growth

The specimen, the rollers and the constraints are symmetric about x = 0, and the solver
follows the symmetric path: a delamination grows to both sides of the apex alike. Growth
to one side is a branch that a symmetric model does not select. `postprocess.py` prints the
mean opening of each half of the bend; the two are equal as long as the run is on the
symmetric path.

## Checks for the intact decks

`postprocess.py` prints, for each check, the reference, the computed value, the relative
difference and the tolerance. P is the actuator load of `roller_history.csv` (the sum over
both loading rollers); CBS is the bending moment per unit width in the bend.

| Check | Reference | Tolerance |
|---|---|---|
| The coded closed form at κ = 2, ρ = 0.5 | r_m/r_o = 0.680375, σ_r,max r_o²/CBS = 4.24554 | 1e-5 |
| Shift of each roller centre by the seating | one element along the leg (1 mm) | must be smaller |
| CBS from the roller forces and centres (moment about the apex section of the forces on one half) | ASTM D6415: CBS = P/(2 w cos φ) · (d_x/cos φ + (D + t) tan φ), φ from the roller centre offsets d_x, d_y | reported |
| Peak of the radial stress through the thickness at the apex, mid-width, half way to the first damage; from the normal tractions of the seven interfaces (parabola through the largest three) | Lekhnitskii, pure bending of a cylindrically orthotropic curved beam, plane stress, κ = √(E_θ/E_r) = 3.944: σ_r,max = 45.4e3 m⁻² · CBS | 5 % |
| Radius of that peak | r_m = 8.01 mm | one element (0.5 mm) |
| The same peak from the element centroids next to the apex | the same | reported |
| CBS at the first step with interface damage | σ_n over the largest Lekhnitskii σ_r/CBS on a ply interface: 662 N at r = 7.9 mm (P ≈ 266 N) | 10 %: the reference must lie between the CBS of that step and of the step before |
| Radius of the first damaged interface | r = 7.9 mm | that interface or one next to it |
| CBS at the peak load; Lekhnitskii σ_r,max at the peak load against σ_n | — | reported |
| Leg shear stress 1.5 P_b/(w t) at the peak load | must stay below σ_s | reported |
| Load at the end over the peak load | `stop_load_drop` = 0.8: the run must reach it without a failed step | pass / fail |
| Reactions of the two constraints at the peak load | — | reported |
| Under dissipation control: first step under energy control, external work and interface dissipation up to the end (from `roller_history.csv`) | — | reported |
| The control used (and the start control under dissipation); mean opening over the bend and thickness change at the apex at the first damage, the peak and the end; for an indirect (start) control its measure there, the share of the measure in the arc length before and after the first damage (steps of the start control only) and its smallest increment after the first damage; lambda at the end over its largest value; mean opening of each half of the bend | — | reported |
| Solver work per step before and after the first damage: tangent products, cut-backs, corrector iterations, wall time; smallest arc length over the first | — | reported |

The Lekhnitskii solution, with ρ = r_i/r_o:

```
σ_r(r) = −CBS/(r_o² g) · [1 − c1 (r/r_o)^(κ−1) − c2 (r_o/r)^(κ+1)]
c1 = (1 − ρ^(κ+1))/(1 − ρ^(2κ))        c2 = (1 − ρ^(κ−1))/(1 − ρ^(2κ)) · ρ^(κ+1)
g  = (1 − ρ²)/2 − κ/(κ+1) · (1 − ρ^(κ+1))²/(1 − ρ^(2κ)) + κ ρ²/(κ−1) · (1 − ρ^(κ−1))²/(1 − ρ^(2κ))
r_m = r_o [ρ^(κ+1) (1 − ρ^(κ−1)) (κ+1) / ((1 − ρ^(κ+1)) (κ−1))]^(1/(2κ))
```

The comparison uses the plane-stress κ (the specimen is narrow, w = 2 t, and its edges are
free). The plane-strain value (κ = 3.53, from the compliances reduced for zero strain across
the width) and the approximation σ_r,max ≈ 1.5 CBS/(t √(r_i r_o)) that ASTM D6415 quotes are
printed beside it. The reference holds for a unidirectional bend with the fibres along the
hoop direction, which is what the mesh and the palette build.

The intact postprocessor reports the maximum load. The regression suite checks
it against a saved value. The radial stress is uniform along the bend, so the
peak is expected close to the first damage, but there is no closed form for it. After the
first damage the delamination can run along the bend while the load and the roller
displacement both go back; the control measure keeps growing through that.

The run stops at 80 % of the peak load, not lower, because the load may not fall much
further: the legs give most of the bending compliance between the rollers, so a
delamination that stays in the bend takes a limited share of the load at a given roller
position. This is an estimate.

The intact load maximum is a regression value of the 1 mm mesh.
It follows a support transfer and has no demonstrated convergence at
the maximum. The pre-cracked beam has separate numerical checks below.

Measured (CPU, f64, `linear_solver: direct`; all asserted checks pass for `config.yaml`
and `config_indirect.yaml`):

| Run | Result |
|---|---|
| `config.yaml` | radial-stress peak at the apex +2.2 % against Lekhnitskii (5 %), at r = 8.03 mm (8.01 mm); first damage at step 40 on the interface at r = 7.9 mm, CBS 643 N against 662 N (10 %); the peak load is the load of that step, 295.7 N at λ = 0.2001; energy control from step 41; snap-back: at 0.8 of the peak load λ = 0.16129, external work 0.08404 J and interface dissipation 0.002537 J. The run stops at the first state below that load, after 52 steps (234.2 N, λ = 0.1599) or 53 (231.3 N, λ = 0.1581), see below. Symmetric to the end |
| `config_indirect.yaml` | the same path to the peak (295.7 N at step 40); stops at 226.8 N = 0.767 of the peak, λ = 0.1553 (50 steps) |
| `config_precrack.yaml` | Viscous damage and energy control through the growth plateau. See below. |

The intact path has 52 or 53 accepted states, also on one CPU thread. An energy step converges
when the dissipated energy meets its target to `tol_constraint` = 1e-12, about the rounding of
that sum. At step 49 one run meets it after four iterations and another needs a fifth; fewer
than `target_iters` = 5 make the next energy step 1.5 times longer. The states then differ but
lie on the same path. Compare runs at a fixed load, as `tools/demo_vv.py` does at 0.9 and 0.8
of the peak, not at the last state: the totals there differ by up to 4 %.

## Pre-cracked beam with viscous damage

The experimental `Cohesive.eta_visc` relaxes damage toward the rate-independent
target by a fraction `dt / (dt + eta_visc)` of the remaining gap. The initial
indirect length is 1.25 nm. Each attempt takes its length divided by 1.25 nm
as pseudo-time. A 10 nm attempt therefore takes `dt = 8`. The V06a double
cantilever beam used viscosity 0.000125 for a load increment of 1/400.
Its ratio of 0.05 corresponds to `eta_visc: 0.4` here. In V06a doubling that
ratio changed the load maximum from 94.21 to 94.45 N. The curved beam has
different loading and contact conditions. In these units viscosity 0.05 is
only 0.00625 of a full start step. It passed first point damage slowly with cut-backs
on the original 1 mm mesh.

A retry halves both the attempted length and its pseudo-time. Under energy
control the damage weight is ΔD / (ΔD + η_E), where ΔD is the target
dissipation in joules. The probe and first attempt use the same target.
The deck specifies `eta_energy` (η_E) directly. This equals η divided by
`time_per_energy` in older decks. Choose a reference energy increment
and multiply by the desired viscosity ratio at that increment. For this
comparison the retained η_E of 10.67 µJ corresponds to 5% of 213.33 µJ,
within the roughly 200–290 µJ dissipated per 0.01 mm step in the coarse
stepped solution. The scale was originally selected for agreement with
that viscous solution. It remains a calibration to a finite-viscosity result.

Driven work is the interface dissipation less the work of relaxing at
fixed opening and area. If external work is nonpositive a trial must be
at least half driven. The guard did not fire on the six archived
coarse-mesh reversals with 15–39% held work. Each rollback logs the reason, step, constraint,
target, dt, iterations and residuals. `run_info.json` preserves the list
even if a later attempt or another control succeeds. The iteration target
of 12 and maximum of 45 can permit slow steps. Check the accepted iteration
counts in `path_history.npz` alongside the failures.

### Regression checks

The first damaged integration point is mesh dependent. For example, it
moved from 55.5 N to 39.0 N under global refinement. It is reported as
`first_point_N` for information only. For crack advance, find initially
intact faces sharing a complete edge with the pre-crack. `onset_N` is
the actuator load at the first accepted step where **all** integration
points on any one such face have damage ≥ 1 − 10⁻¹². The CSV records
the largest of the front faces' minimum damage values at each step.
This criterion avoids selecting the first point in a singular field.
Mesh convergence of the resulting load still needs to be demonstrated.

The pre-cracked regression stops at the first crossing of 0.65 mm
(`lam_max: 0.13`). Stopping at the 600-step safety limit before that
travel fails the check. The short path ends before a front face fails.
The checked event is absence of full-face failure through the crossing.
The onset load stays null when the event is unobserved.

A separate CPU run on the same mesh extended the travel limit to 2 mm
and stopped at the first fully damaged front face. It reached that event
at 166.030 N and 0.835943 mm (step 260, counting from zero). On one such
face, the largest remaining fraction of stiffness among its four points
fell from 6.89 × 10⁻¹² to 4.90 × 10⁻¹³ in the last step. This observation
is sensitive to the failure threshold and is outside the regression window.

The plateau is a **regression value for this mesh and route** at
η_E = 10.67 µJ and 0.25 mm support pitch. It is the equally weighted
mean load at the first outward crossings of 0.600, 0.610 and 0.620 mm,
interpolated between accepted states. The reference remains 136.993 N
with a ±3% band. It does not validate a growth load.

| Independent comparison | Support pitch | Plateau |
|---|---:|---:|
| Stepped | 0.25 mm | 140.2 N |
| Stepped | 0.125 mm | 137.7 N |
| GPU cuDSS | 0.25 mm | 137.1 N |
| GPU cuDSS with global refinement | 0.25 mm | 135.1 N |

At each accepted step compare cumulative external work minus dissipation
with the sum of full HEX8 Green-strain energy in the material frame,
recoverable interface energy on the current area including compression,
and roller penalties. The maximum relative imbalance must stay within
0.5%. The CSV includes the cumulative mismatch and its increment. The
½Pu columns are informational. Finite rotations and moving contact points
invalidate that estimate of stored energy across a transfer.

A 40-minute run at 0.25 mm support pitch with the original 20 nm
indirect limit reached 0.732 mm at 148.06 N after 113 steps. Its first
transfer at 0.075 mm gave a 6.14 µJ mismatch against 634 µJ stored
(0.969%). The demo halves the initial and maximum indirect lengths
to resolve that transfer while retaining the full-step viscosity ratio.
This changes the indirect clock per metre. η_E remains fixed.

Without a travel bound, the default 5% energy entry allowed the first
energy step to move from 0.255 to 0.334 mm and add 98.76 µJ of
imbalance. The largest relative error was 0.896%. Later entry at 15%
gave the original 136.993 N regression value. The deck now uses the
default 5% and limits energy steps with `control.max_energy_dlam: 0.002`.
At 5 mm per unit λ this is 10 µm in either direction. The solver rolls
back a longer attempt and retries with a smaller dissipation target.
Opening control retains its own length bounds.

One two-thread CPU run reached 0.650024 mm at 141.33 N. Its three
plateau samples were 139.334, 134.963 and 136.623 N, averaging 136.973 N.
The maximum imbalance was 0.272%. The first point damaged at 56.05 N.
At the stop the largest minimum damage among the four front faces was
0.83866, so no face had fully failed.

Of 157 accepted steps, 52 used energy control. The first accepted energy
step moved 9.158 µm and the longest moved 9.449 µm. There were 35 retries
or rejections (23 over the travel limit, 11 at the Newton limit and one
for residual growth). At steps 39, 41 and 43 the energy target reached
its lower bound and the solver resumed opening control. The exact step
sequence can vary across runs.

### Coarse support mesh sensitivity

The seven runs below used 1 mm pitch. They share one monotone trend when
ordered by η_E. The indirect clock still depends on η before entry.

| η_E [µJ] | 1.333 | 2.667 | 3.077 | 5.333 | 6.154 | 10.667 | 21.333 |
|---|---:|---:|---:|---:|---:|---:|---:|
| η | 0.4 | 0.8 | 0.4 | 0.2 | 0.8 | 0.4 | 0.8 |
| Plateau [N] | 113.79 | 113.94 | 114.08 | 114.73 | 114.82 | 116.09 | 120.60 |

![Coarse plateau versus viscous energy scale](plateau.svg)

Halving the selected η_E from 10.67 to 5.33 µJ lowers the mean by
1.37 N (1.18%, a secant slope of 0.256 N/µJ). This comparison also
changes η. The selected scale retains measurable sensitivity. The low
energy limit on the 1 mm track is about 113.4–113.6 N. It has not been
measured on the 0.25 mm track. A line through the lowest three
eligible points gives 113.43 N at zero. All η = 0.8 runs are excluded
from fits because the first damaged point shifted to 58.44 N and the largest scale had
six relaxation rejections and two fallbacks.

The coarse stepped mean of 118.03 N is also viscous. Separate stepped
runs gave 117.4 N at 1 mm, 140.2 N at 0.25 mm and 137.7 N at 0.125 mm.
This contact sensitivity exceeds the viscosity effect. A refined viscosity
sweep and finer tracks beyond 0.80 mm remain open.

## Mesh size

The references need one element per ply through the thickness (0.5 mm), so that an
interface lies within a quarter of a millimetre of the stress peak, and 16 elements along
the bend, which gives about three elements in the mode-I cohesive zone
(E3 G_Ic / σ_n² ≈ 2.8 mm). The 16 sectors also set how well the piecewise constant fibre
direction follows the bend (2.8° at most off the hoop direction).
`gen_mesh.py --refine 2` halves the element size along the length and through the
thickness (four times the elements, the same seven interfaces and 18 regions, so the
config needs only the new `mesh.file`) for a convergence check of the first damage and the
peak load.

## Cost

| Run | Elements | Steps | CPU time |
|---|---|---|---|
| `config.yaml` | 1664 HEX8 + 1456 cohesive | 52 or 53 (stops at 80 % of the peak load) | 245 s |
| `config_indirect.yaml` | 1664 HEX8 + 1456 cohesive | 50 | 131 s |
| `config_precrack.yaml` | 1952 HEX8 + 1696 intact and 12 pre-cracked cohesive | 157 (first crossing of 0.65 mm) | 2252 s |

Wall times on Apple silicon depend on concurrent work. The intact regression
uses one CPU thread and the pre-cracked regression uses two. To continue
past 0.65 mm on the pre-cracked mesh, raise `lam_max`. Use `--max-steps`
if the longer path needs a larger safety limit.

The shipped linear solve is the sparse direct LU of the assembled tangent (bulk, cohesive
and roller terms), factorised once per tangent assembly. It solves exactly, so it is not
affected by the conditioning below or by an indefinite tangent past the peak; a
factorisation or solve that fails cuts the step back. On CUDA it is NW_Engine's cuDSS
solver; an engine without it is refused when the solvers are built.

Why GMRES fails at zero load. At λ = 0 the loading rollers touch no node (0 active nodes),
the supports touch the inner face at 3 nodes, and the legs are held laterally only at the
symmetry section. The tangent then has six soft, nearly rigid modes of the legs: the
diagonally scaled tangent has eigenvalues from 3.5e-8 to 5.3e-6 against a largest one of
4.68, a condition number of about 1.3e8. GMRES with a basis of 300 and the diagonal
preconditioner stagnates at a relative residual of 1.35e-4 after 10000 iterations (102 s)
against the tolerance 1e-8, the first predictor solve fails (`predictor_failed:inner_solve`)
and the run stops at step 0. A cut-back does not change the matrix, so it does not help.

GMRES variant (to compare): set `solver.mechanical.linear_solver: gmres` and
`preconditioner: diagonal`, and add to `solver.arc_length` `krylov_rtol: 1.0e-8`,
`krylov_maxiter: 10000` and `krylov_restart: 300`. From the shipped start it fails as
described above; whether another start (rollers that hold the legs at λ = 0) or another
preconditioner gets it past zero load has not been tested.
