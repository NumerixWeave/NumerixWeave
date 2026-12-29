# Phase-field element erosion (explicit dynamics)

A fully damaged element keeps only its residual stiffness (`kappa`, often 0), so in an
explicit impact run it inverts and the step goes NaN once spall or an adiabatic shear band has
localised. `damage.erosion` removes such elements from the run. It is off by default; with it
off, no erosion code is compiled and existing configurations run bitwise as before.

```yaml
physics:
  damage:
    enabled: true
    model: phase_field
    erosion:
      enabled: true
      phi_threshold: 0.99      # damage at which an element erodes (0.95-0.99; null: no damage erosion)
      field: combined          # combined | spall | shear | either
      require: all_gp          # all_gp | element_mean
      min_jacobian: 0.1        # optional: also erode when a GP's det F < 0.1 (null: off)
      min_cfl_ratio: 0.1       # optional: delete an element whose CFL length < 0.1 x its reference (null: off)
      log_interval: 100        # steps between rows of <output>/erosion_log.csv
      mode: delete             # delete | compression_only (see below)
      delete_jacobian: 0.1     # compression_only only: inversion guard
```

Route: explicit dynamics, total-Lagrangian, phase field (the `MechanicalVPFIntegrator` route)
with every volumetric mode: fully integrated HEX8, F-bar (`mesh.volumetric: fbar`), one-point
HEX8 with hourglass control, and HEX20. `SimConfig` refuses erosion on implicit or
quasi-static runs (an implicit solve has no lumped mass to remove, and a deleted element
leaves its stiffness singular), without a phase field, and on small strain.
Erosion checkpointing and restart are available only for the grouped route below.

## Grouped explicit spall

Two non-EOS constant-strength Johnson–Cook materials with a common elastic
matrix and Zhang spall laws can use shared erosion with full standard TL HEX8,
global f64 fields and forward-Euler spall. Both `delete` and
`compression_only` use one original-element erosion state. The grouped route
allows held prescribed displacements or one ramp-to-contact velocity wall with
held transverse displacements. External loads and collapse-triggered erosion
are unavailable on this grouped route.

In `compression_only`, the pressure-only element retains mechanical mass and
wall support. Mechanical deletion removes orphaned candidates and adds surviving
nodes at the existing wall plane. The deformed seed nodes must form a plane
normal to the contact component at activation. The strategy refuses an event
that would remove a seed before wall activation. Accepted changes to mass, phase support,
wall candidates and the energy ledger are restored together if a diagnostic
CSV write fails.

Grouped erosion checkpoints use layout version 2. The restart validates the
same original mesh and material ownership, resolved boundary nodes, erosion and
phase support, and accepted wall state before restoring fields. Material-card
order and element permutation may change. The cumulative energy ledger,
diagnostic cadence, and active wall are restored from the accepted step. The
wall ramp is not replayed.

Other erosion routes still write checkpoints when `checkpoint_frequency > 0`,
with a warning: those checkpoints do not hold the erosion latch, the reduced
lumped mass or the energy ledger, so `restart_from` is refused on them. Without exactly two
material cards the configuration is refused at validation; with two, when the checkpoint is read.

When the continuation first earns a diagnostic row, it appends rows to
`erosion_log.restart-step-<N>.csv` in the configured output directory, where `<N>`
is the restart step number, zero-padded to eight digits. The original erosion log
is left untouched. The segment begins with a header and holds continuation rows
only. Restarting twice from the same step appends to the same segment, so its rows
repeat.

## Criterion

Each accepted step, after the damage update, every live element is tested:

| key | meaning |
|---|---|
| `field: spall` | `d_t` (`Phi`) |
| `field: shear` | `d_s` (`Phi_shear`; `pf_type: coupled` only) |
| `field: either` | `max(d_t, d_s)` |
| `field: combined` | `d = 1 - (1 - d_t)(1 - d_s)` (Zhang 2023 eq. 1) |
| `require: all_gp` | every Gauss point's interpolated damage `>= phi_threshold` |
| `require: element_mean` | the mean over the element's Gauss points `>= phi_threshold` |
| `phi_threshold: null` | no element is eroded for its damage; `field` and `require` have no effect |
| `min_jacobian` | the smallest Gauss-point `det F` (element mean `F` on the one-point HEX8) `< min_jacobian` |
| `min_cfl_ratio` | the element's CFL length `V / A_max` on the current mesh (the length the explicit dt follows) `< min_cfl_ratio` x its reference length; deleted under either `mode` |

With a single phase field every choice but `shear` tests that field. The latch is permanent.
`erosion_log.csv` and the strategy's `events` record, per erosion step, the time, the new and
total counts, and how many were set off by the distortion trigger alone.

`min_cfl_ratio` is the collapse trigger (the analogue of an erosion on a minimum element time
step). On the total-Lagrangian route the explicit dt follows the smallest current element length
(the deformed-mesh CFL). An element squeezed flat at a finite speed then makes dt shrink
geometrically, and the time never reaches the collapse. The fem/12 `hex20_contact` variant is an
example (seen with ASB `Gc = 1.6e4`): HEX20 elements next to the eroded impact face were 98-99.8 % shear-damaged and pressed
onto the wall at constant volume (`det F ~ 1`), so neither `phi_threshold` nor `min_jacobian`
fired. Deleting such an element lets dt grow back to the limit of the remaining mesh, never above
the initial dt. The events record `n_collapsed`. Without the trigger, the run stops with
`ExplicitDtCollapse` once a stability bound falls below `solver.time.min_dt_ratio` (default
`5e-4`) of the initial dt. The error names the governing bound (`P-wave`, `Phi reaction` or
`Phi_shear reaction`, the latter two with their reaction tangent `K2`) and the element or
driver that set it. The default sits an order of magnitude below the smallest ratio sound
explicit phase-field runs reach (`5e-3` in the test suites, `3e-2` in the demo 26 3-D runs;
with damage subcycling a damage bound counts as `max_substeps` times the bound); a run known
to need a smaller step sets a lower value.

The collapse trigger can run without damage erosion: `phi_threshold: null` turns the damage test
off (it is compiled out of the criterion kernel), so a fully damaged element stays in the mesh, the
phase-field operators and the force, as without erosion, and only `min_jacobian` and
`min_cfl_ratio` remove elements. This suits a model without damage erosion whose run would
otherwise stop at a collapsing element (fem/26, Zhang 2023 shell). An enabled block with
`phi_threshold: null` needs `min_jacobian` or `min_cfl_ratio`, else `SimConfig` refuses it.
`mode: compression_only` then needs `min_jacobian`: a collapsed element is deleted under either
mode, so with the collapse trigger alone no element would become pressure-only.

## What erosion does to an element

* **Stress and force.** `Calc_Inner_Force` skips it: no internal force, no state update.
  Its `Stress`, `Stress_eff` (and their archives), PF drive history (`History`,
  `History_shear`, their committed copies `History0`, `History0_shear`, `W_p_dev`, `W_p_vol_tensile`, `psi_vol_eos_full`) and, on the one-point
  HEX8, its hourglass state are zero from then on. `PEEQ`, `El_Temp` and `E_int_eos` keep their
  values at erosion (frozen, for output).
* **Mass.** The lumped mass is rebuilt without the eroded elements. A node still attached to a
  live element keeps a positive mass (its live elements' HRZ share). A node with no live
  element left (an orphan) is frozen: `v = a = 0` from then on, a placeholder mass of 1 in the
  corrector (its force is zero) and zero kinetic mass in the ledger. A prescribed displacement
  or velocity no longer moves it. The acceleration of the
  remaining nodes is restated as `a = -F / m_new`, so the next step starts from a consistent
  state.
* **Time step.** tifem's explicit `dt` starts at `initialize` from the reference mesh (the
  P-wave CFL, the hourglass element bound and the damage limit). On the total-Lagrangian route
  the P-wave part then follows the deformed mesh: every `_CFL_REFRESH_INTERVAL` steps the
  smallest current element length rescales it, and dt is cut once the running step would exceed
  `_courant_max` of that length (`_refresh_deformed_cfl`; at most 0.97 of what one free element
  allows, see the architecture overview). When the elements change shape, that value is taken again
  from the live elements of the deformed mesh. Deleted elements (every eroded
  one under `delete`) are left out of that length, and `_estimate_min_element_length` skips
  eroded elements, so a removed element never sets dt; after a collapse erosion
  (`min_cfl_ratio`) `_regrow_deformed_cfl` raises dt back to the limit of the remaining mesh,
  never above the initial dt.
* **Phase field.** The element drops out of `PF_R`, `PF_K`, the damage lump and the drive
  output. A node it shares with live elements therefore sees the natural condition
  `grad(phi) . n = 0` of a new free surface: the gradient term no longer couples it to the eroded
  element, and no damage diffuses from the eroded element into its neighbours. The shared nodes
  keep their damage (irreversibility); they are not reset to 1, because pinning a shared node to
  1 would degrade the live neighbours, which is exactly the spurious spreading to avoid. The
  eroded element counts as fully damaged through the `eroded` flag, and its orphaned nodes are
  pinned to `phi = 1` (both fields) and leave the damage update (zero residual, placeholder lump).

* **Loads.** A follower `pressure` load (HEX8 faces only) ends with the element that owns its
  face: the first force evaluation after the deletion leaves that face out. A pressure-only
  element (`compression_only`, state 1) carries compression, so its face keeps the load until the
  element is deleted (state 2). The other faces of the region keep their load, also on the nodes
  they share with the deleted one, and the faces a deletion opens carry none. The test reads the
  erosion state on the device; a run without erosion does not compile it. In a decomposed run the
  rank that holds a face holds its element, so nothing is exchanged for it.
  `traction` and `body_force` are forces on nodes, not on an element: they go on for the whole
  run. On an orphaned node they do no work, since the node is frozen; on a node that keeps a live
  element they move the smaller remaining mass.

* **Contact.** HEX8 retains its existing extension to live nodes and per-node release test.
  HEX20 refreshes the exposed quad8 surface after mechanical mass rebuilding. A cached
  element-neighbor table identifies faces with exactly one mechanically present owner:
  state 1 is absent in `delete` mode but remains present in `compression_only`; state 2
  is always absent. Eligible faces point toward the wall (within 80 degrees), using current
  geometry and the surviving element centroid to orient their normal. Their reference
  quadrature still defines the pressure projection and face-resultant release test.
  Deleted faces and orphan nodes leave the contact system. Newly exposed nodes retain their
  velocity and become touching only when their gap closes. The wall plane is fixed at
  activation; impulses use current `sim.Mass`.

  `topology_version` changes only when eligible faces change. Mass-only updates reuse the
  pressure operator. `Quad8FaceMass` keeps fixed-capacity device fields and one tisolvers PCG
  workspace, repacks incidence in place, pads inactive rows with a positive area-scaled
  diagonal, and resets pressure warm starts on topology changes. Empty surfaces skip solves.
  `RigidWallContact` accepts optional `face_capacity` and `node_capacity` constructor arguments;
  defaults match the initial surface. Overflow logs a warning and uses a cached SciPy LU
  factorization without allocating more Taichi fields. `face_backend`, `max_active_faces`,
  and `max_active_nodes` expose the active backend and observed capacity requirements.

  Classification is erosion-triggered. Large rotations between erosion events, partial-face
  mortar contact, and GPU direct-solver benchmarking remain outside this correction.

## Compression-only mode

`mode: compression_only` keeps an eroded element as a pressure-only filler, so a crack whose
elements erode can still close and transmit compression. `mode: delete` (the default) is the
treatment above and is bitwise unchanged by the mode's existence
(`apps/tifem/tests/regression/test_erosion_delete_digest.py`).

* **Stress.** The element carries `sigma = -p I` with `p >= 0`, no deviator and no tension:
  ticonstit's `EVP_Uni.compression_only_pressure(J, E)` returns `max(p_eos(1/J - 1, E), 0)`
  with the material's Mie-Grueneisen EOS, else `max(-K ln J, 0)` with the elastic bulk modulus
  (the pressure of the hypoelastic rate law). `E` is the EOS internal energy, frozen at erosion,
  so `p` depends on `J` alone and the element is hyperelastic in volume: it stores its
  compressive work and returns it on unloading. The phase field never degrades compression, so
  this is the compressive response the element had while live.
* **Which J.** The absolute `J = det F`, not `J / J_erosion`. A spall element erodes dilated
  (`J > 1`, the opening of the crack it contains), and it must close that opening before it
  pushes back; `J / J_erosion` would make it stiff while the crack is still open. A shear-band
  element that erodes under compression (`J < 1`) keeps its pressure without a jump. With an EOS
  and `E > 0`, "compressed" means `p_eos > 0`, i.e. `J` below the thermal expansion
  `1 / (1 - Gamma0 E / (rho0 C0^2))`; the pressure is continuous through zero there.
* **Volumetric modes.** Fully integrated HEX8 and HEX20: per Gauss point, `f_a = int p cof(F)
  grad_X N_a dV0`. F-bar: `J = J_bar`, and the force is F-bar's dilatation term of a
  deviator-free stress, `-(sum_g w J0 J_bar p_g) g_bar_a`. One-point HEX8: the mean-gradient `F`
  and the element volume, with **no hourglass force** (its state is zeroed as under `delete`):
  the hourglass stiffness scale is the deviatoric tangent times the deviator's damage factor,
  which is already zero for the fully damaged deviator of a live element with `kappa = 0`.
  The pressure-only element is soft in every isochoric mode, so where all its nodes are shared
  with live elements those hold it; a node it shares with no live element (HEX20 mid-edge nodes
  in a one-element column, interior nodes of a thick eroded band) can drift isochorically.
* **Mass, CFL.** The element keeps its mass and its nodes stay free (none is orphaned or frozen);
  the lumped mass is not rebuilt, and the element keeps counting in the CFL length (it carries
  the bulk wave, slower than the P wave the reference `dt` was set for).
* **Phase field.** As under `delete`: the element leaves `PF_R`, `PF_K`, the drive and the damage
  lump. Nodes left with no live element (phase-field orphans, e.g. inside a thick eroded band)
  are pinned to `phi = 1` and get the placeholder lump; they keep moving mechanically.
* **Guard (inversion and stability).** The pressure-only element resists volume change only, so
  it can flatten or invert at constant volume. Each erosion check deletes (`delete` treatment,
  `eroded = 2`) a pressure-only element, or an element as it erodes, when
  1. its smallest Gauss-point `det F` is below `delete_jacobian` (inversion), or
  2. its bulk wave would cross it in less than a step: `h / (c dt) < 1`, with
     `h = V / A_max` of its current corner hexahedron (the face-to-face height, as in the
     explicit CFL length; `0.45 / 2` of it on HEX20) and `c = sqrt(K_t J / rho0)`,
     `K_t = -J dp/dJ` from ticonstit's `compression_only_bulk_tangent` (at `min(J, 1)`).
     tifem's `dt` is fixed from the reference mesh, so a flattened pressure-only element is
     otherwise the one place the step goes unstable.

  Between checks the pressure is evaluated at `max(J, delete_jacobian)`. The deletion is
  booked like a `delete` erosion (its mass leaves, kinetic energy into `E_kin_eroded`, orphans
  frozen, the element's work frozen in `E_int_eroded`); the strategy's `events` count it in
  `n_inverted`, the log in `n_deleted`. Without the stability test fem/12 (F-bar, coupled)
  blew up at 24 us: pressure-only elements crushed against the wall flattened to
  `h / h0 = 0.01` and injected ~700 J into a 93 J impact.
* **Output.** The `eroded` cell field holds the latch: 0 live, 1 eroded (pressure-only), 2
  deleted. `Stress` of a pressure-only element is its `-p I`.

## Energy ledger

The driver accumulates, over all nodes, the trapezoidal works
`W_F = sum 1/2 (F_n + F_n+1) . du` (`F = sim.Force`, internal minus external loads) and
`W_R = sum 1/2 (R_n + R_n+1) . du` with `R = M a + F` the constraint and contact reactions
(zero at free nodes). Central difference (`beta = 0`, `gamma = 1/2`) satisfies, at every free
node and for any internal force,

```
KE_n+1 - KE_n + 1/2 (F_n + F_n+1) . du = dt^2/8 (a_n+1 . M a_n+1 - a_n . M a_n)
```

so with `C = sum dt^2/8 d(a . M a)` the balance

```
KE + E_kin_eroded + E_wall + E_bc_kin + W_F - W_R - C - KE_0 = 0
```

is round-off (the bar test closes to 1e-16 through erosion). `E_wall` and `E_bc_kin` book what
a kinematic constraint does beyond `R . du`: a rigid wall or a velocity / displacement BC
overwrites the state, so the two update relations `u_n+1 = u_n + dt v_n + dt^2/2 a_n` and
`v_n+1 = v*_n+1 = v_n + dt/2 (a_n + a_n+1)` no longer hold at its dofs. With
`du~ = u_n+1 - (u_n + dt v_n + dt^2/2 a_n)` (the predictor's projection onto the wall) the
step's balance increment at a dof is exactly

```
m [ 1/2 (v_n+1^2 - v*_n+1^2) - 1/2 (a_n + a_n+1) du~ ]
```

the kinetic energy the velocity overwrite removes (a node held on the wall loses its normal
velocity: the impact loss of a perfectly plastic rigid wall) plus the inertial work over the
displacement correction. `E_wall` is minus its sum over the dofs that touch an active wall in
that step, `E_bc_kin` over the Dirichlet dofs (positive = energy removed); the log's
`E_kin_other` sums the remaining dofs and is the check: the corrector and the ledger form
`v*` with the same exact halvings, so it is zero. Without `E_wall` the fem/12 balance would
miss 7.1 % of the 196 J impact energy at 99 us (`E_wall` = 13.9 J); with it the balance is
2e-12 J (measured 2026-12-25, the ledger table is in the fem/12 README). Erosion books into `E_kin_eroded` the change
of the modified kinetic energy `sum m (|v|^2/2 - dt^2/8 |a|^2)` when the mass drops and the
orphans freeze. The internal energy splits as `E_int_live = sum_live W_e` and
`E_int_eroded = sum_eroded W_e`, with `W_e` the trapezoidal work of each element's internal force
(hourglass and F-bar terms included); an eroded element adds the release work of its last force
over one step, then stays constant. `W_loads = sum_e W_e - W_F` is the work of the external
loads. The pressure on a deleted element leaves the same way: it is part of the `F_n+1` that the
erosion event restates the acceleration with, `a_n+1 = -F_n+1 / m_new`, and that the ledger
keeps, and it is absent from `F_n+2`. `W_loads` so gets the release work of its last force over
one step, and the identity above, which holds for any `F`, still closes. Under
`compression_only` a pressure-only element's `W_e` keeps accruing its pressure work, so `E_int_eroded` holds the eroded elements' compressive (stored, recoverable) energy;
the central-difference identity is unchanged, so the balance still closes to round-off on a free
body (`test_element_erosion_compression_only.py`).

The ledger runs on the device: the previous-step nodal copies (`u`, `v`, `a`, `F`, `R`) are
device fields, each step's increments are one device reduction and a log row's kinetic and
element energies another, and the collapse trigger compares each element's `V / A_max` with its
reference length per element on the device. A step without an erosion event reads only these
scalars back. An erosion event finds its new elements and its orphans on the device (the new
elements with their reasons are compacted into a fixed buffer; the orphans come from integer
live-element counts per node, exact in any order) and reads back only that short list and the
new orphan nodes; an event too large for the buffers takes the full-array path. Freezing the
orphans, restating the previous-step copies, rebuilding the damage lumps and pinning the phase
fields are device kernels, and so is the mass restatement: the integrator rebuilds the lump,
the nodes no new element touches keep their previous mass exactly (on a parallel backend the
atomic reassembly could otherwise move their last bits), and the acceleration and the masses
are restated elementwise, bitwise as the numpy form on one CPU thread. The host copies of the
masses and frozen dofs are patched from the compacted list of touched nodes, so neither the
corrector nor the ledger uploads anything afterwards; only the HEX8 wall extension reads the
positions, when a wall is active. The event's booked kinetic work is a device sum like the
ledger's. The sums are atomic f64 adds, so the ledger's last
bits depend on the thread schedule; which elements erode does not. On a contact route the
touching-wall dof mask is built on the host (the wall keeps its state there) and uploaded when
it changes.

## Output

`eroded` (NELM, int8: 1 eroded; 2 deleted by the `compression_only` guard) is added to the
written fields (VTU cell data, npz) whenever erosion is on.
`<output.directory>/erosion_log.csv` has one row per erosion step and every `log_interval`
steps: `step, time, n_eroded, n_new, n_frozen_nodes, KE, E_int_live, E_int_eroded,
E_kin_eroded, E_wall, E_bc_kin, E_kin_other, W_F, W_R, W_loads, C, balance, balance_rel` (`compression_only` adds
`n_deleted` before `n_frozen_nodes`). `step` counts from 1; the output frame of step `n` is
number `n - 1`.

## Limits

* **Compression-only results.** fem/26 (Zhang 2023 shell, quick mesh, `field: combined` 0.95,
  `min_jacobian: 0.1`): the run reaches 6 us with 342 elements eroded (52 of them deleted by the
  guard, none frozen), R_i = 3.20 mm at 3.7 us (3.20 mm without erosion, 3.24 mm in the paper;
  3.96 mm under `delete`) and the ledger closes to 6e-15. fem/12 (coupled, F-bar, ASB `Gc = 1.1e4`; measured on
  2026-12-25) reaches 100 us with the same shear-band and spall onsets as under `delete`, and
  both modes close the ledger to round-off. But it takes 165509 steps against 12256, 13.5 times
  as many: the guard deletes 1181 of the 1300 eroded elements (crushed against the wall), and
  the ones that stay flatten and shorten the stable step, down to 9.9e-11 s against 8.2e-10 s.
  On a rigid-wall impact the mode costs much and buys little.

* **Under `mode: delete` an eroded element carries no compression.** tifem has no
  fragment-to-fragment contact, so a crack whose elements erode can no longer close: whatever
  closes it later passes through (`compression_only` is the remedy). The
  phase-field model itself keeps the compressive volumetric response of a damaged element
  undegraded, so without erosion a closed crack transmits load. On fem/26 (Zhang 2023 shell)
  `field: combined` erodes the one-element spall band at 0.34 us; the main body, still driven
  until 2 us and no longer pushing the spall layer, then overruns it (inner radius 3.96 mm at
  3.7 us against 3.20 mm without erosion and 3.24 mm in the paper). Erode a field whose cracks
  stay open (fem/12: the impact-face shear band, removed against the wall), or keep `field`
  narrow and use `min_jacobian` as the safety trigger.

* The load of a deleted face is not moved to the face the deletion opens, as a gas or a fluid
  would move it (issue 1486). A run whose loaded surface erodes therefore loses load.
* A decomposed run (`parallel.decomposition`) erodes on the coupled `JohnsonCook` route only, in
  either mode, without contact and without checkpoints. A node is frozen when no rank holds an
  element with mass at it, and its damage is pinned to 1 when no rank holds one with a phase
  field. The lumped masses are summed over the ranks after an erosion that
  changes them: under `compression_only` the nodal mass only when an element is deleted, on
  whichever rank. The guard and the pressure of a pressure-only element are evaluated on the rank
  that holds it, with the time step all ranks share. The ledger is that of the whole mesh: rank 0
  writes one `erosion_log.csv` (`n_deleted` included) in the run's output directory, and each rank
  writes `eroded` of its own elements.
* A wall that is armed but not yet active when an element erodes is not extended (its plane is
  only known at activation); fem/12 releases its wall at 5 us, before any erosion.

Code: `tifem.FE_integrators._erosion.ErosionMixin` (latch, criterion, zeroing, element work),
`tifem.Sim_managers.strategies._erosion.ErosionDriver` (mass, damage lumps, ledger, log),
`tifem.Sim_managers.strategies._erosion_kernels` (device ledger sums, collapse latch, erosion
event kernels), `tifem.Sim_managers.strategies._erosion_distributed` (what the ranks of a
decomposed run agree on).
Tests: `apps/tifem/tests/integration/time_integration/test_parallel_explicit_erosion.py`,
`apps/tifem/tests/integration/pff/test_element_erosion.py`,
`apps/tifem/tests/integration/pff/test_element_erosion_compression_only.py`,
`apps/tifem/tests/integration/pff/test_element_erosion_loads.py`,
`apps/tifem/tests/integration/pff/test_element_erosion_collapse.py`,
`apps/tifem/tests/integration/pff/test_element_erosion_device_pass.py`,
`apps/tifem/tests/integration/pff/test_element_erosion_device_events.py`,
`apps/tifem/tests/integration/pff/test_element_erosion_damage_trigger_off.py`,
`apps/tifem/tests/regression/test_erosion_delete_digest.py`,
`apps/tifem/tests/unit/config/test_erosion_schema.py`,
`libs/ticonstit/tests/integration/evp/test_compression_only_pressure.py`.
