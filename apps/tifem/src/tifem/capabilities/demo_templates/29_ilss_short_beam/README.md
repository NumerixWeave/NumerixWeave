# Demo 29 — Short-beam interlaminar shear, 3-point bending

A unidirectional laminate in ASTM D2344 proportions (span to thickness 4) is pressed by a
rigid loading nose onto two rigid supports until the midplane delaminates in shear. The
rollers are frictionless penalty contacts (`contact.rollers`), the midplane is a
zero-thickness cohesive interface (`mesh.cohesive_block`), and the load path is followed by
arc length (`solver.path: arc_length`) so the drop after the peak is traced. The shipped
route past the peak is dissipation control (`control.type: dissipation`) with the sparse
direct solve (`linear_solver: direct`): it follows the snap-back down to the stop at 80 % of
the peak load, where the indirect control alone stalls at the peak.

```
                       nose  R = 3 mm, driven along -z by lambda
                        ( )
   z ^   +---------------v---------------+   h = 4 mm, 8 plies, fibres along x
     |   |- - - - - - - -:- - - - - - - -|   cohesive interface at the midplane z = 0
     +-> +-------^---------------^-------+   width b = 8 mm (y)
       x        ( )             ( )          supports R = 1.5 mm at x = -8 mm, +8 mm
         |<----------- 24 mm ----------->|   span L = 16 mm
```

Three configs:

| Config | Midplane | Path control |
|---|---|---|
| `config.yaml` | intact | dissipation control, direct solve |
| `config_indirect.yaml` | intact | indirect control only (the alternative), direct solve |
| `config_precrack.yaml` | delaminated from the left end (x = −12 mm) to x = −4 mm (`mesh.precrack_block`) | dissipation control, direct solve |

All three set `allow_experimental: true`: rollers, arc-length path following, dissipation
control, the direct solve and the pre-crack block are experimental options.

## Run

```bash
uv run python run.py                        # intact midplane, CPU
uv run python run.py config_indirect.yaml   # the same with indirect control only
uv run python run.py config_precrack.yaml   # pre-existing delamination
uv run python run.py --no-checks            # skip the checks at the end
uv run python run.py --control roller_travel   # nose displacement control (see below)
uv run python run.py --control point --max-steps 5
uv run python postprocess.py                # checks of the last config.yaml run
uv run python postprocess.py results/sim29_ilss_short_beam_precrack
uv run python postprocess.py results/sim29_ilss_short_beam_intact_indirect
```

On CUDA (`TI_BACKEND=cuda`) the direct solve is NW_Engine's cuDSS solver
(`sparse.direct_solver`, f64, with `TI_CUDSS_LIBRARY` naming `libcudss.so.1`); with an engine
that lacks it tifem refuses the config when the solvers are built. Without it, switch a copy of the
config to GMRES as described under Cost.

`run.py` builds the mesh with `gen_mesh.py` on the first run (`meshes/`, not committed) and
again whenever `gen_mesh.py` has changed its node sets (`MESH_VERSION`). It runs the path
and then calls `postprocess.py`, whose exit code it returns. If a step fails, the accepted
part of the path is still written and checked, and the exit code is 1. Output in
`results/<name>/`:

| File | Content |
|---|---|
| `roller_history.csv` | written by tifem: per accepted step lambda, the actuator load `P`, and for each roller its axis point, force and number of active nodes; under dissipation control also the energy balance: `constraint` (`linear` for an indirect step, `trial` for an energy step), `constraint_measure`, `step_work`, `step_dissipation`, `ratio`, `work_total`, `dissipation_total` [J] |
| `path_history.npz` | written by `run.py`: per accepted step lambda, `P`, the nodal displacement, the interface damage, the reactions of the Dirichlet node sets, and the work of the step (`step_ds`, `step_cutbacks`, `step_corrector_iters`, the running count of tangent products `step_jvp_calls`, `step_wall_time_s`) |
| `run_info.json` | config and mesh paths, the control and the `solver.arc_length` block as run, wall time, number of accepted steps, and the error if a step failed |
| `checks.json` | the table `postprocess.py` prints |
| `load_travel.png` | written by `postprocess.py` (with matplotlib): the load against the nose travel λ · 1 mm, first damage and peak marked |
| `*.vtu` | displacement, stress and strain every 10 steps |

## Contact resolution

The nodal penalty samples each 1.5 mm radius support at 0.5 mm pitch.
Adjacent normals differ by about 19° (pitch divided by radius in radians),
larger than the 11.5° on demo 30's 1 mm support mesh. The chord can intrude
by about 21 µm. A transfer between rows may therefore change the load
artificially. The references are mesh regressions. In a single-thread
CPU replay of `config.yaml`, the active support nodes stayed on their
initial rows at x = ±8 mm throughout all 52 accepted states. Other
loading paths can change rows.

## Model

| Item | Value |
|---|---|
| Geometry | h = 4 mm, L = 4 h = 16 mm, length 6 h = 24 mm, b = 2 h = 8 mm |
| Frame | x along the span (midspan at 0), y across the width, z through the thickness (midplane at 0); SI units, mesh in metres |
| Mesh | 768 HEX8 (48 × 2 × 8, full integration), 0.5 mm elements in x and z, one element per ply, 1470 nodes, 96 cohesive faces (32 of them pre-cracked in `config_precrack.yaml`) |
| Bulk | one orthotropic elastic card, total-Lagrangian: E1 = 140 GPa, E2 = E3 = 9 GPa, G12 = G13 = 4.5 GPa, G23 = 3.10 GPa, ν12 = ν13 = 0.30, ν23 = 0.45 |
| Interface | `law: bk`, σ_n = 30 MPa, σ_s = 60 MPa, G_Ic = 280 J/m², G_IIc = 800 J/m², η = 1.45 |
| Interface penalty | K_n = K_s = 1.0e14 Pa/m (K_s h / G13 = 89; the interface adds about 1 % to the shear compliance) |
| Rollers | nose R = 3 mm on the top face, supports R = 1.5 mm under the bottom face, axes along y, frictionless |
| Roller penalty | 1.0e14 Pa/m (pressure per unit penetration) on all three; about 6 µm of penetration at 2.5 kN on one node line |
| Nose travel | 1 mm along −z at lambda = 1 |
| Constraints | u_x = 0 on the midspan node line on each side of the midplane (`pin_lower`, `pin_upper`), u_y = 0 on the plane y = 0 (`mid_width`) |
| Control | `dissipation`: until the interface dissipates, the start control (`control.start`), as written the indirect `interface_mean`: mean slip of the two halves over the whole midplane (`slip_plus` − `slip_minus` along x) plus `lambda_weight = 1.0e-5 m`, first arc length 2.5e-8 m, at most 2.0e-7 m; then the energy the interface dissipates in a step (default `enter_ratio` 0.05, `exit_ratio` 0.01). `run.py --control` replaces the start control, see below. `config_indirect.yaml`: the indirect control alone |
| Linear solves | sparse LU of the assembled tangent (`linear_solver: direct`, `preconditioner: none`); on CUDA NW_Engine's cuDSS solver |

There is no symmetry plane: the whole beam is modelled, so a delamination is free to grow on
one side only. The rollers leave the beam free to slide along x and to spin about y; the two
pin lines remove these modes without carrying load while the beam is intact and symmetric.
They sit on the two sides of the interface, so each half stays held after the midplane has
failed. Their reactions are recorded and checked.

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
| `roller_travel` | `type: load_factor`, Δλ = ds: nose displacement control, as a test machine's crosshead | the rising branch up to the peak load | anything past the peak: λ only grows, so the step after the peak is cut back until it fails with `ds_below_min`, and the error says so |
| `point` | `type: indirect` on the mean slip at the two beam ends (`end_slip_plus` − `end_slip_minus` along x, 6 nodes each) plus `lambda_weight = 2.0e-4 m` | the drop once a delamination has run out to a beam end | the part before that: the end slip stays near zero, the λ term leads, and the run acts like `roller_travel` |
| `interface_mean` (default) | `type: indirect` on the mean slip over the whole midplane (`slip_plus` − `slip_minus`, 144 nodes each) plus `lambda_weight = 1.0e-5 m` | the drop from the first damage on, snap-backs included, while the mean slip grows | a branch on which the mean slip goes back (none is expected here) |

Measured on `config.yaml` (CPU, 2026-12-20, one run each): with `--control roller_travel`
energy control enters at step 14 and the run stops at 0.715 of the peak load after 15 steps
(7.7 s); with `--control point` it enters at step 15 and stops at 0.708 of the peak after
23 steps (31.1 s). Both pass the checks. Here the first damage comes before the peak, so a
load-control start can still enter.

All three keep the same steps before damage: a first Δλ of 0.0025 (2.5 µm of nose travel,
about 1 % of the onset load) and at most 8 times that. tifem takes each node set through its
mean, so `lambda_weight` means the same for a set of 6 nodes and one of 144. The
`roller_travel` and `point` blocks have been started for a few steps only, not run to the
end (see below).

### Control measure of `interface_mean`

One path step has the arc length `lambda_weight · Δλ + Δm`, where `m` is the mean slip of
the upper half against the lower half over the whole midplane, counted with the sign of the
shear on each side of midspan (`slip_plus`, `slip_minus`: 144 nodes each).

- `m` grows wherever the interface softens, so it keeps growing where the load and the nose
  displacement both go back. The slip at the beam ends alone does not: the ends lie outside
  the supports, where the midplane carries no shear, and they stay bonded until a
  delamination has run all the way out. A control on the end slip is a nose-displacement
  control in all but name and cannot follow a snap-back.
- While the interface is elastic `m` is τ/K_s, about 0.4 µm when damage starts, and it grows
  by 10 µm or more while the midplane fails (the failed part slips by more than
  2 G_IIc/σ_s = 27 µm). The lambda term is `1.0e-5 m × 0.21` ≈ 2 µm at the first damage. So
  the lambda term leads before damage, where the constraint acts as a nose-displacement
  control with load steps of at most 8 % of the onset load, and the slip leads after.
  `postprocess.py` prints the share of the slip in the arc length before and after the
  first damage; if the share after the first damage is not close to 1, lower
  `lambda_weight`.

### Dissipation control

Near the peak the slip measure stops parametrising the path: in `config_indirect.yaml` the
step after the peak converges only on another branch, the acceptance guard `step_growth`
refuses it, and the run ends at the peak with `ds_below_min` (measured below). With
`control.type: dissipation` the solver measures, after every accepted step, the energy the
interface dissipated in it against the external work. Once the ratio reaches `enter_ratio`
(0.05) the arc length of a step becomes that energy [J]. Dissipation grows monotonically
along any path that damages the interface, also where the load and the nose displacement
both go back, so the solver follows the snap-back. It returns to the slip measure if the
ratio falls below `exit_ratio` (0.01), for example while the interface unloads elastically.
`roller_history.csv` marks each step (`constraint`) and carries the work and the
dissipation of the step and their running totals.

### Symmetric and one-sided failure

The intact beam, the rollers and the constraints are symmetric about midspan, and the
solver follows the symmetric path: both sides of the midplane soften together. A real
specimen fails on one side. That path branches off near the peak and is not reached here,
because a symmetric model gives the solver nothing that selects a side, and the interface
has one strength for all faces, so no weak side can be set. `postprocess.py` prints the
mean slip of each half; the two are equal as long as the run is on the symmetric path.
`config_precrack.yaml` is the one-sided case: its delamination grows on the left only. The
measured `config.yaml` run stays symmetric to the end (equal mean slips on the two halves;
the failed zone reaches |x| = 9.5 mm on both sides). An earlier trial run of the same
settings with the interface of the half x < 0 weakened by 0.1 % stayed symmetric too: a
0.1 % weakness does not select a side on this path.

## Checks

`postprocess.py` prints, for each check, the reference, the computed value, the relative
difference and the tolerance. P is the actuator load of `roller_history.csv`.

| Check | Reference | Tolerance |
|---|---|---|
| Initial compliance δ/P at the first step; δ is the deflection of the midplane at midspan against the midplane above the supports | Timoshenko beam with the laminate shear modulus: L³/(48 E1 I) + L/(4 κ G13 A), κ = 5/6, E1 and G13 from the card's `C_voigt` (4.76e-8 m/N, 70 % of it shear) | 10 % |
| Shear force carried by the midplane over the half x < 0, first step | beam theory, 3 P L / (8 h) | reported |
| Onset load: load of the first step with interface damage | load of the step before, divided by the largest value on the interface of √((⟨T_n⟩/σ_n)² + (τ/σ_s)²); the interface law starts to damage where this measure reaches 1 | 5 %: the reference must lie between the loads of the two steps |
| Onset position: nearest point of a face that is damaged in the first damaged step | position of the node with the largest onset measure in the step before | one element |
| Onset load from the shear traction alone, σ_s P / max τ | — | reported; equal to the onset reference where the interface is closed |
| Short-beam strength 0.75 P_max / (b h) | σ_s = 60 MPa (P_max = 2560 N if the beam-theory parabola held up to the peak) | reported |
| Load at the end over the peak load | `stop_load_drop` = 0.8: the run must reach it without a failed step | pass / fail |
| Pin reactions over P before the first damage | 0 (symmetry) | 1e-4 |
| Pin shear Q = (R_upper − R_lower)/2 and the two support forces at the peak and at the end | — | reported |
| Under dissipation control: first step under energy control, external work and interface dissipation up to the end (from `roller_history.csv`) | — | reported |

| The control used (and the start control under dissipation); mean midplane slip at the first damage, the peak and the end; for an indirect (start) control its measure there, the share of the measure in the arc length before and after the first damage (steps of the start control only) and its smallest increment after the first damage; lambda at the end over its largest value; mean slip of each half | — | reported |
| Solver work per step before and after the first damage: tangent products, cut-backs, corrector iterations, wall time; smallest arc length over the first | — | reported |

The beam-theory references hold for a slender beam, and this one has L/h = 4 and
E1/G13 = 31. The parabolic shear stress needs a length of about (h/2π)·√(E1/G13) = 3.5 mm
to build up away from a roller and from midspan, where the section cannot warp, and nose
and support are only 8 mm apart. The computed values therefore lie on one side of the
references:

| Quantity | Computed against the reference (0.5 mm mesh, CPU, f64) |
|---|---|
| Initial compliance | −9.7 % (stiffer than Timoshenko: 70 % of the reference is the shear term) |
| Midplane shear force over one half | −16.5 % |
| Largest midplane shear stress at the onset | 0.69 P/(b h) instead of 0.75 P/(b h): damage starts at 2785 N, not at 2560 N |

The three agree with each other: less shear reaches the midplane than beam theory says, so
the beam is stiffer and damages later. The first one is asserted at 10 %, which the
shipped mesh meets with little room. The onset happens in a zone, not at a point: the
shear traction is nearly constant between nose and support, so the first damaged step
damages most faces there at once, and the position check asks only that the node with the
largest onset measure lies in that zone or within one element of it.

The short-beam strength is reported, not asserted: for the reason above the shear stress is
not the beam-theory parabola, and the peak load depends on G_IIc as well as on σ_s.

For `config_precrack.yaml` there is no closed-form reference. All values are printed, and
only the load drop is asserted.

The run stops at 80 % of the peak load, not lower, because the load may not fall much
further: two separate half-laminates have four times the bending compliance and the same
shear compliance, which leaves about 60 % of the load of the intact beam at the same nose
displacement, and the midplane takes more energy to fail completely (G_IIc times its area,
0.15 J) than the beam releases at a fixed nose displacement (about 0.10 J). These are
estimates.

Measured (CPU, f64, `linear_solver: direct`; all asserted checks pass for `config.yaml` and
`config_precrack.yaml`):

| Run | Result |
|---|---|
| `config.yaml` | first damage at step 15 (2822 N, onset check +1.3 %); energy control from step 18 (λ = 0.2175, 2884 N; the ratio of step 17 was 0.056); peak 3027 N at λ = 0.26266 (step 46); snap-back: λ falls to 0.2101 while the load falls to 2274 N = 0.751 of the peak, where the run stops (step 51, 52 steps). External work 0.3007 J, interface dissipation 0.0609 J. Energy balance against the exact stored energy (bulk St Venant–Kirchhoff, cohesive and roller penalty), computed outside the demo on a run with the same path to all printed digits: residual at most 3.5e-4 of the work at any step, 1.9e-4 at the end. Symmetric to the end |
| `config_indirect.yaml` | same path up to the peak; peak 3037 N at λ = 0.26395 (step 90); stalls at λ = 0.264339 (step 104): `ds_below_min`, last attempt refused by `step_growth`. Exit code 1, the load-drop check fails |
| `config_precrack.yaml` | energy control from step 33 (1160 N), back to the slip measure at step 57, energy control again from step 100; peak 3712 N at λ = 0.37059 (step 105); stops at 2633 N = 0.709 of the peak (step 115, 116 steps). Work 0.4143 J, dissipation 0.0507 J. One-sided: the mean slip of the half x < 0 is 24 times that of x > 0 at the peak |

The energy-control run reports the peak between two of its steps (3027 N); the indirect run,
with smaller steps there, comes closer to it (3037 N).

## Mesh size

The references need the ply thickness as element size (0.5 mm): eight elements through the
thickness for the shear-dominated compliance, and about four elements in the mode-II
cohesive zone (E3 G_IIc / σ_s² ≈ 2 mm). `gen_mesh.py --he 0.25e-3` halves the element size
in x and z for a convergence check of the compliance and of the peak load; the element size
must divide the ply thickness (0.5 mm), half the span and half the length. Point `mesh.file`
of a copy of `config.yaml` at the finer mesh. The differences from beam theory listed above
are expected to stay: they come from the references, not from the element size. This has
not yet been confirmed by a run on the finer mesh.

## Cohesive interfaces at every ply interface

```bash
uv run python gen_mesh.py --interfaces all --out meshes/short_beam_all_plies.inp
```

writes the same laminate with cohesive faces at all seven ply interfaces, all in the one
face-set pair `COH` / `COH_top`. Point `mesh.file` of a copy of `config.yaml` at it; nothing
else in the config changes. For other choices call `gen_mesh.write(path, interfaces=(2, 4,
6))`: interface `k` lies between ply `k − 1` and ply `k`, and the midplane (4) must be in
the list. Three things to know:

- Seven interfaces at K_s = 1.0e14 Pa/m add about 8 % to the through-thickness shear
  compliance. Raise `K_n` and `K_s` to 1.0e15 Pa/m to keep the stiffness check as tight.
- The pin lines and the control sets stay on the midplane. A sub-laminate that separates
  completely along another interface is then held along x by nothing, and the solve fails
  at that point.
- The checks of `postprocess.py` take the onset over all interfaces and the shear force
  over the midplane only.

## Cost

| Run | Elements | Steps | CPU time |
|---|---|---|---|
| `config.yaml` | 768 HEX8 + 96 cohesive | 52 (stops at 80 % of the peak load) | 44 s (0.8 s per step; the first step about 6 s with compilation) |
| `config_indirect.yaml` | 768 HEX8 + 96 cohesive | 104 (stalls at the peak) | 203 s |
| `config_precrack.yaml` | 768 HEX8 + 64 intact and 32 pre-cracked cohesive | 116 | 78 s |

Wall times of single runs on one Apple-silicon CPU, two to four runs at a time.

The shipped linear solve is the sparse direct LU. It factorises the assembled tangent (bulk,
cohesive and roller terms) once per tangent assembly and solves exactly, so it does not
stall where the tangent is indefinite; a factorisation or solve that fails cuts the step
back. On CUDA it is NW_Engine's cuDSS solver; an engine without it is refused when the
solvers are built.

GMRES variant (also for a GPU without the engine's cuDSS solver): set `solver.mechanical.linear_solver: gmres` and
`preconditioner: diagonal`, and add to `solver.arc_length` `krylov_rtol: 1.0e-8`,
`krylov_maxiter: 5000` and `krylov_restart: 300` (past the load peak the tangent is
indefinite; a cycle of 100 or less stalls there). The `nk_krylov_*` settings of the config
are then used for the Newton solves. The measured runs above did not use this variant.

With GMRES, block Jacobi (`block_jacobi`) and smoothed-aggregation multigrid
(`hp_multigrid`, with `fgmres`) are admitted beside rollers too, but on this mesh block
Jacobi gives the same iterations as the diagonal, and multigrid, with 5-10 times fewer
tangent products before damage, is slower per step on a CPU and stalls in its inner solves
once the interface softens. The solves are capped at 5000 iterations per solve
(`arc_length.krylov_maxiter`); a solve that reaches the cap fails the step attempt and the
step is cut back. Once the interface softens the tangent is no longer positive definite and
the solves take most of the time. A cut-back
does not help a solve that fails because of the state it starts from: if the run ends with
`ds_below_min` and `inner_solve_failed`, look at the tangent products and cut-backs per
step that `postprocess.py` prints. Many products in every step up to the end point at the
linear solver; a path whose slip share stays small points at `lambda_weight`.
