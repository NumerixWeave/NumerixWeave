# Changelog

All notable changes to the NumerixWeave monorepo are documented in this file.

The format is based on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/).
Each workspace member follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
independently — packages release when ready, not in lockstep. See
[MONOREPO_LAYOUT.md §8–§9](./MONOREPO_LAYOUT.md#8-versions-and-releases)
for the release mechanics.

---

## [Unreleased]

Nothing yet.

## 2026-12-30: second public beta (`public-beta-2026.12.2`)

The first public beta is the section "2026-12-12" below. This release needs NW_Engine 0.2.

| Package | Version | Before |
|---|---|---|
| `numerixweave-engine` | 0.2.0 | 0.1.0 |
| `nw-tifem` | 0.9.0 | 0.8.0 |
| `nw-tifft` | 0.4.0 | 0.3.1 |
| `nw-tipf` | 0.2.0 | 0.1.3 |
| `nw-ticonstit` | 0.20.0 | 0.18.0 |
| `nw-tisolvers` | 0.5.0 | 0.3.0 |
| `nw-tiprpo` | 0.7.0 | 0.6.0 |
| `nw-tidist` | 0.2.0 | 0.1.0 |
| `nw-capabilities` | 0.3.0 | 0.2.1 |

### Upgrading

Upgrade all packages together: each application requires the libraries at the minor versions of this
table (`nw-ticonstit>=0.20.0,<0.21`, for example). Options marked "Experimental:" need
`allow_experimental: true` in the case file.

**Repeat runs of these kinds; their results were wrong.** The entries below say how much.

| Application | Runs |
|---|---|
| tifem | explicit or implicit dynamics without the thermal PDE, with `HyperElastic.model` `log_strain_j2`, `log_strain_hill` or `log_strain_associative` (the plastic history was lost) |
| tifem | several cards, one of them `log_strain_j2` or `log_strain_hill`, with different laws or parameters (one law was used everywhere) |
| tifem | several cards of one `log_strain_hill`, `log_strain_associative` or `hgo` law whose palettes hold one rotation in all, not the identity: every element without an assignment got it, also in the regions of the other cards. Decks with these laws in which an orientation assignment names a region of another card |
| tifem | several cards, where a card whose palette does not start with the identity leaves some of its elements without an assignment: except in the case above they ran with the identity, and now take entry 0 of their card |
| tifem | a cohesive block with several active bulk cards, if the run went through: one bulk law was used everywhere. Cards that differ in their elastic constants, hyperelastic law or plastic law stopped with an error before |
| tifem | explicit dynamics with one GTN card, `update_flag: implicit` or `rate_tangent`, in which the return map failed at a point: the point kept its old stress and the run went on. This version stops such a run |
| tifem | `Elastic.model: anisotropic` with phase-field damage (the damage never grew), and quasi-static mechanics with `solver.thermal.type: implicit_mcv` (`tau_relaxation` was ignored) |
| tifem, tifft | phase-field damage in which a drive, a residual or a solve gave NaN or infinity: the step could count as converged, with a damage of 1 everywhere or no growth. In tifem the box solvers (`phi_solver.type` other than `cg`) and explicit runs, in tifft runs with `solver.damage.kkt_tol`. Runs with finite fields are not affected |
| tifem | decks whose first material card owns no elements, and decks in which a card names a region that the mesh does not have (that part of the card had no effect) |
| tifem | one classical GTN card with `GTN.palette`, `per_gp_f_N_strain: true` or `per_gp_f_N_stress: true`: no value per region or point was used, only the single values of the `GTN` block |
| tifem | GTN with `update_flag: implicit` (stress too low, by an error proportional to the step), and GTN with `rate_tangent` outside explicit dynamics |
| tifem | explicit dynamics with a ramped, tabular or cyclic velocity condition, or with a displacement that is not zero at the start |
| tifem | explicit dynamics that ran above the stable step: meshes one element thick, and elements that change shape strongly |
| tifem | runs without `n_steps` whose last step does not end on `solver.time.total` |
| tifem | element erosion under a `pressure` load that was not zero when a loaded element was deleted, or with eroded nodes that a displacement or velocity condition moves |
| tifem | cohesive interfaces with the thermal PDE, or with `eta_visc` above 0, or loaded in changing mode mixity |
| tifem | quasi-static runs with the thermal PDE in which a mechanical or phase-field solve failed (counted as converged) |
| tifem | Abaqus `.inp` files with comments inside blocks, several sets, instances or `*NODE` blocks (see the list in the tifem section) |
| tifem | mesh files with volume cells of a second type |
| tifft | small strain, `Elastic` with `orientation`: the strain was right, the written `stress` was not |
| tifft | finite strain, `type: Elastic` or a plastic card with an anisotropic `Elastic` block (`C_voigt` was ignored) |
| tifft | `linear_solver: fgmres` with Newton steps |
| tifft | finite strain with `stress` or `strain` in `output.fields`, which was the default: the written `stress` was zero and `strain` held `F`. The solve was right |
| tipf | KKS with `concentration_update: subcycled`, in steps whose sub-cycle was retried |
| tipf | case files with two keys for one entry of `materials.interactions` or `materials.phase_species` (one of them was read) |
| tiprpo | VTU files written with SPR recovery from fields without `_gp` in their name, and point clouds `*_gp.vtu`: convert the dump again, the run is right |
| tiprpo, tifem | every VTU file written with SPR recovery of order `Quadratic`, the former default of `tifem-to-vtu` and `VTUAssembler`: the smoothed values (`*_cell_spr`) were wrong at the surface, and with 8-point HEX20 elements also inside. Convert the dump again, the run is right |
| tisolvers, called from Python | `PDASCGSolver` and `PDASVISolver` on vector layouts; damage solvers whose input or gradient was not finite; `FGMRESSolver` on singular systems; `NewtonKrylov.solve_linearized` with `fgmres` and the built-in difference product |
| all | case files that give a key twice |

**Case files that need an edit.**

| What | Do this |
|---|---|
| a key given twice | delete one of the two |
| tifft: `displacement` in `output.fields` | delete the name; the default is now `stress`, `strain` |
| tifem: `GTN.update_flag: rate_tangent` in quasi-static or implicit-dynamic runs | `update_flag: implicit` |
| tifem: a `log_strain_j2` or `log_strain_hill` card beside a card with another law or other parameters | use one law; the run stops and names the cards. `log_strain_associative` cards with different parameters need no edit |
| tifem: a material card that names a region the mesh does not have | correct the name; the error lists the regions of the mesh and the closest one |
| tifem: `GTN.palette` | delete the key: the deck then runs as before, with the single values of the `GTN` block. For values per region write one material card per group of regions, where the limits of several GTN cards allow it (see the GTN entry in the tifem section); explicit decks with `rate_tangent` cannot |
| tifem: `GTN.per_gp_f_N_strain: true`, `GTN.per_gp_f_N_stress: true` | delete the key; `f_N` and `stress_nucleation.f_N` hold one value per card |
| tifem: an orientation assignment that names a region of another card | assign it in the card that owns the region |
| tifem: several cards, where the assignments of a card cover only a part of its elements and its palette does not start with the identity | the rest now takes entry 0 of the card's palette. To keep these elements unrotated, assign them to an identity entry, or put the identity first and raise every `orient_id` by one |
| tifem: `Cohesive.eta_visc` above 0 | add `allow_experimental: true` in a quasi-static run without the thermal PDE; elsewhere set it to 0. It had no effect before, so 0 gives the former behaviour |
| tifem: `solver.thermal.type: implicit_mcv` with quasi-static mechanics | `analysis_type: implicit_dynamic`, or another thermal solver |
| tifem: `Elastic.model: anisotropic` with phase-field damage; `log_strain_*` with `formulation: small_strain`; a cohesive block with more than one active bulk card; a blank `mesh.cohesive_block` | refused; no result of such a case was right |
| tifem: a numeric `solver.time.dt` that is zero, negative or not finite, in explicit runs or without `n_steps`; `n_steps` below 1 | give a valid value |
| tifem: `n_steps` and a numeric `dt` in implicit dynamics | `n_steps` now decides, as documented |
| tifem: `hp_multigrid.smoother_steps` | set 3 for the former default |
| tifft: an anisotropic `Elastic` block on a card with a `Plastic` hardening law | write an isotropic `Elastic` block (`E` and `nu`, or `K` and `G`); the card needs one |
| tifft: an anisotropic `Elastic` block on a card of `type` `LogStrainHill`, `ElasticAnisotropic`, `HyperElasticHGO` or `HyperElasticNeoHookeanLogJ` | delete the block; these types take their constants from their own block and always did |
| tifft: `phi_solver.type: lbfgs_b` with `kkt_rms_tol` | both tolerances are now met, so expect more iterations |
| tipf: `materials.interactions` or `materials.phase_species` with two keys for one entry (`12` and `21`, `1_1` and `1_01`) | keep one |

**Meshes.** A mesh that is on the disk is used as it is. The notch of the round bar of demos fem/04
and fem/04b was in the wrong place, so build that mesh again before you repeat them (needs gmsh):
`python tools/gen_all_meshes.py --only fem04_round_bar_quarter --force`.

**Restart.** A checkpoint of a tifem run with cohesive elements from an earlier version does not
load; start the run again. Checkpoints of composite-boxel runs written by the first public beta do
not load either: they lack the state of the interface. The others load when mesh, materials and
boundary conditions are the same, some with a warning, as far as the kind of run can restart at all.
As before, these cannot: element erosion except with two material cards, rigid-wall contact
(`after_ramp: contact`) except with such erosion, and explicit phase-field runs with hourglass
control. Checkpoints written by source versions between the two releases may be refused.

**Python code that uses the packages.**

| Before | Now |
|---|---|
| `CohesiveLaw.update`, `delta_max_out` as the history | keep `damage_out` and pass it back as `damage_in`; pass `delta_max_out` back as `delta_max_in` too if you use the largest opening in your results |
| `tifem.fe_operators.BlockOperator`, `BlockLayout`, `CouplingOperatorBase` | `tisolvers.nonlinear.BlockOperator` and `BlockLayout`; the coupling terms are its off-diagonal `blocks` |
| `tifem.parallel.local_mesh.pressure_faces`; `LocalMesh.write_abaqus`; `local_config(mesh_file=...)` | `surface_faces`, which returns a dictionary by face type instead of one array: for HEX8 write `surface_faces(local, rows)["quad4"]`; removed; the argument is removed. A rank no longer writes `rank<k>/mesh.inp` |
| `tifem.Mesh.partition.hex8_exterior_faces` | `exterior_faces` |
| `tifem.parallel.decomposition.CentroidSlab` | `Decomposition` |
| `tifem.parallel.admission.refusal_message(x)` | needs the name of the decomposition as second argument |
| `tiprpo.post.VTUAssembler` on a dump without `nGP` whose cells are not 8-node hexahedra | raises, where it assumed 8 points; write the dump with this version |
| `NewtonKrylov`, `ArcLengthSolver` called from their own callbacks | raises `RuntimeError` |
| `NewtonKrylov.solve_linearized` with `rhs is F` and the built-in difference product, with any Krylov method | raises `ValueError`; pass the right-hand side in another field |
| `PDASCGSolver.solve` without `tol_pdas`, `HybridDamageSolver.solve` without `pdas_tol` | the default is relative to the load; pass `1e-6` for the former absolute one |
| `tipf.integrators.SubcycledConcentrationStage` for a model with `D_phi_i` | needs `restore_coefficient` |
| tipf `ImplicitFDStrategy` with a model on a slab grid | needs `context`, `halo_exchange` and `step_boundary` |
| file functions of `tipf.parallel.shard_io` (`atomic_file`, `read_npy_member`, ...) | `tidist.files` |
| a constituent law of your own for the local solve of composite boxels (`response`, `linearize`, `apply`) | these take the parameter `slot` |

### All packages

- Wrong results repaired: a mapping key given twice in a configuration file of tifem, tifft or tipf
  is refused. YAML and JSON parsers keep the last value and say nothing, so a leftover second
  `value: 0.01` below `value: 0.0005` ran at the wrong strain. `ConfigLoader.load` and the
  capability service name the key, and in YAML both lines; for JSON no line is known. A key that
  overrides a merged one (`<<: *anchor`) is not a repetition. The `run.py` scripts of demos that
  read their YAML themselves still use the plain parser.
- Changed: a configuration that is nested deeper than 100 levels, holds a number, date or text that
  cannot be read, or in YAML contains an alias of itself or more than two million values once its
  aliases are written out, is refused as an unusable file. Such a file raised Python's own errors or
  kept the reader busy until its time was up.
- Changed: `__version__` of tifem, tifft and tipf, and the version that the capability service
  reports, are read from the installed package metadata. A source tree that is only on the path
  reports `0+unknown`.
- Changed: a run whose options name a backend, or take the service's `TI_BACKEND`, fails when Taichi
  cannot start it. A start without options still falls back to the CPU.
- New: every configuration field has a readable name, the `title` of the exported schema. Forms show
  "First load factor increment" instead of "Dlam0". Input files do not change. The titles of the
  tifft and tipf setups say what the case is; their ids stay.
- New: capability templates are read from the demonstration cases shipped in the wheel when the
  process is not running in a checkout, so an installed wheel can list and start them without a
  clone. The description of a template is the opening comment of its case file.
- Performance: on NW_Engine its native operations are the default where the engine provides them, on
  x86-64, arm64 and CUDA. Results change at rounding level. They are, by package:
    - ticonstit: the spectral helpers and the spectral damage split, the 6x6 LU of the composite
      local cohesive solve, the composite-boxel tensor helpers, `R4_contract_R2`, the Hencky tangent
      chain and the local-energy Cholesky in f64; the Yld eigenvalue solver and gap, the 9x9 LU of
      the generalized GTN laws, the 7x7 `dense7` LU and the four-leg tensor transform in f32 and
      f64. The Yld solver is the default although it ran 1.03 to 1.43 times slower than the
      reference on one GB10. The tifem switch `native_gtn_tangent_store` therefore changes nothing
      on these backends.
    - ticonstit and tifem: 3x3 inverses and determinants of the element Jacobian, the `Kinematics`
      pull-backs, F-bar, the consistent total-Lagrangian tangent and the composite-boxel finite
      local solve, in f32 and f64. A failed inverse is NaN. In f32 a determinant that overflows
      (entries above about 7e12) gave a zero inverse before.
    - tisolvers: the 3x3 eigen helpers of the block smoothers (f64), the field operations `axpy`,
      `dot_into`, `copy`, `fill` and `scale` and the Cholesky of the projected block-diagonal
      preconditioner (f32 and f64). Copy, fill and scale give the bits of the reference.
    - tiprpo: the patch solves of SPR (f32); results change at f32 rounding scaled by the condition
      number of the patch.
    - `_nw_engine.set_path_override("reference")` of each package still selects the reference;
      upstream Taichi, Metal, Vulkan and differentiated kernels use it. The new
      `_nw_engine.path_override()` returns the forced path.

### tifem 0.9.0

#### Wrong results repaired

- **Logarithmic-strain plasticity in dynamics.** The laws `log_strain_j2`, `log_strain_hill` and
  `log_strain_associative` lost their history on implicit and explicit dynamics: every step started
  from no plastic strain, answered only its own increment and still reported convergence. Two HEX8
  stretched along z with `log_strain_j2` gave a von Mises stress of 16 MPa instead of 251 MPa at 0.6
  % strain (explicit) and 156 MPa instead of 253 MPa at 1.0 % (implicit). Quasi-static runs and runs
  with the thermal PDE were right.
- **One law for several logarithmic-strain cards.** In a total-Lagrangian deck with a
  `log_strain_j2` or `log_strain_hill` card beside an `Elastic` card, beside a card of the other of
  these two models, or beside a card of the same model with other parameters, every element silently
  ran the law of the first `HyperElastic` card in the file. Density was still taken per card. This
  affects quasi-static, `implicit_dynamic` and `explicit_dynamic` runs, with or without the thermal
  PDE, in every region that belongs to another card. Not affected are decks with one such card, and
  cards that differ in regions or density only. Such a deck now stops, naming the cards, when the
  elements of each card are known, for both values of `element_tangent`. `log_strain_associative`
  cards with different parameters keep their grouped route.
- **Orientation taken from another card.** In a deck with several cards of one `log_strain_hill`,
  `log_strain_associative` (criteria other than `j2`) or `hgo` law, whose palettes held one rotation
  in all, other than the identity, every element that no assignment covered got that rotation. (With
  more rotations a palette that did not start with the identity was refused.) So the regions of a
  card without `orientation` ran with the material axes of another card, and an orthotropic thermal
  expansion (`Thermal.thermal_expansion_principal`) was turned in the same way. An assignment that
  named a region of another card turned that card's elements. In the other decks with several cards
  an element without an assignment got the identity, whatever its card's palette started with. Not
  affected are decks with one bulk card, and decks whose palettes all start with the identity and
  whose assignments stay in the regions of their card. Now an element takes its orientation from its
  own card only: the assigned entry, entry 0 of that card's palette where no assignment covers it,
  or the identity for a card without `orientation`. An assignment into another card's region is
  refused, as it was for anisotropic `Elastic` and generalized GTN cards.
- **First card without elements** (for example because its region name was not in the mesh, which
  was accepted; see the next entry). The routes with one law took it from that card: its hardening
  and moduli were used for the whole mesh, and with equal hardening and moduli its density still
  divided the plastic heat, so the adiabatic temperature rise was wrong by the ratio of the two
  densities, for rate-form plastic and classical GTN cards alike. Not affected are decks in which
  every card owns elements. The law is now that of the first card that owns elements, and cards
  without elements no longer cause a refusal of `log_strain_*` decks.
- **Unknown region names.** A material card that names a region the mesh does not have is refused at
  set-up, before any kernel compiles. The error names the card, the region, the regions of the mesh
  and the closest one. The name was dropped without a message: where other cards or regions covered
  every element the run went on, and the card or that part of it had no effect. A region of the mesh
  file that holds no elements is no wrong name; a card that has only such regions gets a warning. In
  a decomposed run the names are those of the whole mesh. A cohesive card needs a region number that
  the mesh does not have, as in demos 24, 29 and 30, because its faces come from
  `mesh.cohesive_block` and `mesh.precrack_block`; one that names a region with bulk elements was
  always refused, and the error now says what to write.
- A boundary condition on a node set without nodes gives a warning. In some thermal runs a
  prescribed temperature on such a set is an error, and in a decomposed run a load on it, both as
  before.
- **GTN values per region or point that had no effect.** `GTN.palette`, `GTN.per_gp_f_N_strain:
  true` and `GTN.per_gp_f_N_stress: true` passed validation, but no classical GTN route read them:
  the run used the single values of the `GTN` block everywhere (for the two flags `GTN.f_N` and
  `GTN.stress_nucleation.f_N`). They are refused by name now, and the forms no longer show them.
  Values per region need one material card per group of regions, and that is possible in part only.
  Several classical GTN cards run in explicit dynamics and quasi-static analyses with `update_flag:
  implicit`, `PowerLawModel` cards with isotropic `Elastic` blocks, f64, HEX8, a numeric `dt`
  without adaptive steps (explicit: without `n_steps`), held displacements and tractions as the only
  conditions, and no thermal PDE or cohesive interface; the error of a deck outside these limits
  names them. Several generalized GTN cards run in explicit dynamics. Generalized GTN cards refused
  these keys before, and so did decks with several GTN cards for the two flags.
- **GTN.** Results with `GTN.update_flag: implicit` change on every route: the return map takes the
  hardening at the end of the step. See ticonstit below for the size of the error. `GTN.update_flag:
  rate_tangent` is refused with `analysis_type: quasi_static` or `implicit_dynamic`; it ran there
  with a warning. It is an explicit update: on a quasi-static notched bar it gave equivalent plastic
  strains above 1 at hundreds of Gauss points (largest 67) where the implicit update gives 0.027,
  and a void fraction that did not converge with the load step (0.00314, 0.00161 and 0.00109 with
  30, 60 and 120 increments, against 0.00217, 0.00199 and 0.00191). Explicit decks with
  `rate_tangent` change only where a return failed; see the next entry (#1438).
- **Failed GTN returns.** A quasi-static or implicit step whose accepted state holds a failed return
  is cut, or stops the run where there is no cut-back; with a single GTN material such a step was
  accepted. An explicit run with one GTN card stops when a return fails in all its sub-steps, with
  an error that names the element, the Gauss point, the reason and the step; the point kept its old
  stress before and the run went on. Coalesced points are no failure. The host looks every 10 steps
  and before it writes output or a checkpoint, so that no step waits for the device. Points of a
  deleted GTN element take no more updates; where the law rejected one of them later, at melt for
  example, it could stop the run.
- **Explicit dynamics, moving boundaries.** A boundary with a prescribed velocity moves by the
  integral of that velocity. Every step added `dt (V_n+1 - V_n)` too much travel, in total `dt`
  times the net change of the velocity: 7.5 nm instead of 4.5 nm after a ramp from 0 to 3 m/s in
  three steps of 1 ns. Every explicit run with a ramped, tabular or cyclic velocity changes by one
  step of travel (demos fem/01, 12, 14, 17 and 19 by at most 10 um, fem/21 by 0.5 um; a wall
  released into contact by `after_ramp` keeps the new position). Constant velocities do not change.
  The GTN strategy used the rate of the step before; it follows the same rule now. A displacement
  that is not zero at `t = 0` now acts on the start acceleration; before, the free nodes next to it
  started with zero acceleration and their velocity stayed behind by `dt a_0 / 2`.
- **Explicit dynamics, stable step.** `dt = cfl_factor h / c` was used on every mesh, but a free
  HEX8 cube is stable only up to 0.73 `h / c` at `nu = 0.3` and 0.62 at 0.45, and bars and plates
  one element thick only a little further, so the default `cfl_factor` 0.8 could diverge there; on a
  deforming mesh the step could rise to 0.9 on any mesh. A run now measures the largest stable value
  `r` of the start mesh and uses `min(cfl_factor, 0.9 r)`, and `min(0.9, 0.97 r)` as the limit while
  the mesh deforms. Explicit total-Lagrangian runs measure `r` again when the element shapes have
  changed enough: flat elements that are squeezed into cubes lose stability without getting shorter,
  and a bar one element wide at `nu = 0.45` falls from 0.95 to 0.69, which left the default step 16
  % above its limit. No limit is higher than before. Affected with the default 0.8: HEX8 meshes one
  element wide (step 2 to 31 % smaller), thick HEX8 meshes at `nu = 0.45` (4 %), and
  total-Lagrangian runs whose elements change shape strongly. Runs with erosion cut the step earlier
  as elements shrink (HEX8 at 0.71 instead of 0.9 at `nu = 0.3`), because erosion can leave single
  elements, and earlier still with strongly sheared elements. Unchanged are a fixed `dt` below the
  limit, the start steps of the fem demos, and runs with hourglass control. Small-strain runs
  measure once, at the start. The start costs 64 stiffness products (22 s for 8 million HEX8
  elements on a GB10) and 49 bytes per node of temporary device memory; each later measurement costs
  the same products (with erosion one pass over the elements), and the first of them takes 73 bytes
  per node for the rest of the run. Restarts continue the measurements.
- **End of the run.** A run with a fixed step ends on `solver.time.total`. Without `n_steps` the
  step count was `int(total / dt)`: `total: 0.3` with `dt: 0.1` ran 2 steps and ended at 0.2, `0.7`
  with `0.1` ran 6, and `1.0` with `0.4` ended at 0.8. A `dt` above `total` ran one full step past
  the end, and `dt: auto` (`total / 100`) ran 101 steps for about half of the end times. Now a whole
  number of steps, to `1e-6` of a step, runs exactly that number; otherwise one more, shorter step
  follows. Affected are earlier quasi-static, implicit-dynamic, thermal-only and staggered results,
  GTN and phase field included, without `n_steps`: the last state may belong to another time and
  load than configured. Compare the time of the last step with `total`. The steps before the last
  are unchanged, and so are runs with `n_steps`, path following and explicit mechanics. A restart
  from the last checkpoint takes the missing steps.
- **Pressure on eroded elements.** When erosion deleted an element, its pressure went on pushing the
  nodes that other elements kept. The face now drops out of the next force evaluation, in serial and
  in decomposed runs. Under `mode: compression_only` a pressure-only element keeps the load until it
  is deleted. The face behind a deleted element carries no load (issue 1486), and nodal loads
  (`traction`, `body_force`) stay on their nodes. Only runs that deleted an element of the loaded
  surface while the pressure was not zero change, from that deletion on. Of the demos only fem/26
  combines the two, and its pressure ends at 2.001 us: the 3-D runs of `config_3d.yaml` and
  `config_3d_subcycled.yaml` deleted their first element after 3.1 us and the quick
  `compression_only` run after 4.0 us, so their documented numbers stand. The stalled F-bar run
  (`config_3d_fbar.yaml`) and the quick `mode: delete` run lost elements under pressure; whether one
  of those was on the inner surface was not recorded.
- **Cohesive interfaces.**
    - The history of an interface is committed at every accepted step of runs with the thermal PDE
      under quasi-static and implicit-dynamic mechanics. It was never committed there, so an
      interface forgot its damage between steps. Explicit dynamics without phase-field damage
      already committed it.
    - `Cohesive.eta_visc` had no effect, because the time step did not reach the law. It acts now
      (see "Experimental").
    - Damage, not the largest opening, is the history variable; see ticonstit below.
    - Block Jacobi and the matrix of `hp_multigrid` contain the stiffness of the interface; they
      left it out. They take a positive definite stand-in for the cohesive tangent, described below.
- **Abaqus `.inp` files** are read by tifem's own reader (`tifem.Mesh.abaqus`) instead of meshio.
  These valid files gave wrong meshes without an error: a `**` comment inside a node, element or set
  block (the block ended there and the rest was lost), a set named on `*ELEMENT, ELSET=` after an
  unnamed block or on two `*ELEMENT` lines (the set landed on the wrong elements), `*ELSET,
  INSTANCE=` in a file of several part instances (one copy of the part, with the set of another
  instance), an instance with a translation (ignored), numbers written `<instance>.<number>` and
  element sets inside an included file (lost), a set that names two sets on one line (the second
  lost), a repeated set definition and a second `*NODE` block (each replaced the earlier one). The
  reader refuses by file and line what it cannot read exactly, and a file meshio could not read no
  longer ends the process. "Abaqus input files" in the tifem manual describes what is read. On files
  of one part and one instance that meshio read right, region IDs are the same or the file is
  refused, except:
    - an element set whose name is in quotes gets the region of its name: `ELSET="region_1"` is
      region 1. meshio gave it the region of its place, so a file with `"region_1"` before
      `"region_0"` had its two materials swapped. Names in quotes keep their case and blanks; other
      names are compared without them.
    - `B33` and `B33H` beams are two-node lines. An `UNSORTED` set keeps its repeated members; a set
      defined with and without `UNSORTED` is sorted without repeats. Nodes of the assembly outside
      the instance, the node sets that hold only them, and a part that no instance uses are left out
      with a warning. A relative `*INCLUDE` is looked up first in the folder of the file given to
      tifem.
    - refused by file and line: abbreviated keywords and parameters of those the reader reads or
      refuses (`*INCLUD`, `*SYSTE`, `NS=`); keywords that move nodes or add elements (`*ADJUST`,
      `*IMPERFECTION`, `*CONTACT INITIALIZATION DATA`, `*MATRIX ASSEMBLE`, `*TIE` without
      `ADJUST=NO`, `*CONTACT PAIR` with `ADJUST=`, `*CLEARANCE, ADJUST=YES`, `*INITIAL CONDITIONS,
      TYPE=NODE REF COORDINATE`), which meshio ignored; a `GENERATE` step that misses the last
      number or a range with more numbers than the mesh defines there; numbers of 2\*\*53 or more;
      elements of the assembly; an `UNSORTED` element set that goes back to an earlier element
      block; a plain name in the assembly for a set of the part (write `<instance>.<name>`); a set
      of the part defined again in its instance; an element set of the part with a region number in
      its name that differs from the assembly's set of that name; an include name found as two
      files; several parts and no instance; two sets that would be kept under one name.
- **Other mesh files.** A file with volume cells of a type the run cannot use, for example wedges
  beside the hexahedra of an `element_type: hex8` run, is refused with each such type and its count;
  the run finished with that part of the body missing. A Gmsh `.msh` file no longer adds a region
  made of the tags of its faces. A cohesive or pre-crack block whose bottom set or `_top` set is in
  the file but cannot be read as faces is refused by name; a missing `_top` set let an 8-node bottom
  set pass as a paired interface. Face sets spread over several blocks of one type pick the right
  faces; they raised `IndexError` or picked others.
- **Thermal stagger, quasi-static.** A pass whose mechanical or phase-field CG solve failed counted
  as converged, and such a step was accepted without a message. Such a pass is never committed now.
  With `solver.time.cutback` on, the step is cut and tried again. Without it,
  `solver.thermal.on_stagger_failure: raise` (default) stops the run and `accept_last` goes on
  without this step. A last pass that is finite and whose solves worked, but that did not meet the
  stagger tolerance, is still kept and committed under `accept_last`; under `raise` it is cut or
  stops the run. `solver.mechanical.preconditioner`, `nk_krylov_maxiter` and `atol` and
  `solver.thermal.preconditioner`, `rtol` and `maxiter` had no effect: the mechanical solve ran
  without a preconditioner (only `fgmres` with `diagonal` had one), to 1e-8 of the right-hand side
  or 1e-12, for at most 500 iterations. They act now; the preconditioner is `diagonal` when the deck
  names none and is refreshed on every pass. Results move within the solver tolerance. A deck that
  sets one of the iteration limits below 500, or a large model that reaches 500, can now stop where
  it ran before; the message names the key to raise. `additive_schwarz` is refused at validation on
  this route. The implicit-dynamic route reports a step with a failed phase-field solve as not
  converged.
- `solver.thermal.type: implicit_mcv` is refused with quasi-static mechanics, which stepped backward
  Euler and ignored `Thermal.tau_relaxation`. Thermal-only runs and dynamics keep it.
- `Elastic.model: anisotropic` is refused with phase-field damage: the spall drive read a bulk
  modulus of zero, so its damage never grew, and the degraded stress ignored the orientation.
- Explicit dynamics with phase-field damage stops when the internal force or a damage residual is
  NaN or infinite, on every rank of a decomposed run. The damage update keeps the larger of two
  values, which drops a NaN, so a failed point read as "no damage growth". The check is one device
  reduction and one scalar read per step.
- `PowerLawSimp` cards take `p0` (default 1e-4), and the documented hardening is what the code
  computes: `sigma0 + K ((p + p0)^n - p0^n)`.
- A stiffness field (`Elastic.model: field`) refilled between the steps of a small-strain implicit
  dynamic run is used by the next step; the tangent of the first step was kept.
- A node that lost its last element to erosion keeps no prescribed displacement or velocity on the
  ungrouped explicit routes. A driven node went on moving and changed the area of a pressure face.
  Runs whose eroded nodes were free or held at zero are unchanged.
- `step` in `erosion_log.csv` was one too high on the ungrouped explicit routes; it is counted from
  1 now, as on the grouped route, and so are the step numbers in the log messages of the damage
  sub-sweeps, the damage-increment cap, the reaction limit and an inverted Gauss point.
- On an integrated GPU (DGX Spark, Jetson) memory held by the file cache counts as free. After large
  files had been read, an explicit run skipped the measurement of its stable step and took a smaller
  limit, so an automatic step could differ between two equal runs.
- The CUDA run of a service with a `CUDA_VISIBLE_DEVICES` mask stays on the first GPU of the mask.
- `build_grouped_mechanical_operator` refuses groups that leave an element uncovered when the
  simulation has no domain bindings; its tangent kept earlier values. Configured runs were not
  affected.

#### Behaviour changes

- Installed from PyPI, outside a checkout, tifem offers its catalogs, workflows and form layout to
  the capability service, with the same content as in a checkout. The service answered these calls
  with an error, so NW Studio and other clients could not show them. 0.8.0 had the same fault.
- The `n_steps` rules. Explicit runs, also with the thermal equation, end at `total` or after
  `n_steps`, whichever comes first; those whose `n_steps` reached past `total` went on before.
  `n_steps` overrides a numeric `dt` in implicit dynamics too, so runs that set both with `n_steps *
  dt` other than `total` change: they end on `total`.
- A restart follows the current step settings, on every route. Quasi-static, implicit-dynamic and
  thermo-mechanical runs take the steps left from the checkpoint's time with the current `total`,
  `dt` and `n_steps`; a changed `n_steps` or `dt` ran past the end or kept the old step before. An
  explicit run restarted with a smaller `dt` cap or `cfl_factor` lowers the checkpoint's step to it;
  a looser setting does not raise it, and a limit of the deformed mesh below `min_dt_ratio` stops
  the restart with `ExplicitDtCollapse`. With unchanged settings a restart takes the steps of the
  uninterrupted run and ends with its bits, as tested on small HEX8 bars on the CPU with fast math
  off.
- A restart that is refused, or an unreadable diagnostics file, changes none of the files of the
  earlier run. A resumed run appends to `step_diagnostics_csv`, `solver_iteration_csv` and
  `roller_history.csv`, drops the rows after its checkpoint, keeps the VTU output in its folder and
  replaces only the steps it writes again. Before, its first output cleared the folder. `step_count`
  and the step numbers of the diagnostics count the accepted steps from 1 on every route; on some
  they were one too high, and `step_count` one too low after a restart with no step left. Rows an
  earlier version wrote keep their numbers, so a continued file can hold the number at the restart
  twice.
- Checkpoints that no longer belong to the run are renamed, with a warning: all that a new run finds
  in its folder, and the later ones when a run restarts from an earlier checkpoint. Those of a
  serial run become `superseded_<step>`, those of a decomposed run
  `step_<step>.abandoned_<token>.json`. Before, the next restart could take the latest one of the
  other run, and `keep_last` could delete the new ones first.
- Checkpoints of every route record the nodes, components and pressure faces of the boundary
  conditions and loads, the nodes of contact rollers and initial velocities, and which step controls
  they hold. A node set with other members under the same name, or a lost control, is refused by
  name. Older checkpoints load with one warning that the nodes are not compared.
- Checkpoints of explicit phase-field runs with `solver_approach: explicit` hold the damage reaction
  tangent that limits the next step. A restart without damage subcycling could take too long a first
  step before. An older checkpoint loads with a warning, and its first step may differ.
- Checkpoints of a run with cohesive elements hold the interface history (damage, largest opening,
  and the opening at the last accepted step), so such a run can restart. A restart checks the block
  names and roles, the ordered connectivity, `mesh.cohesive_quadrature` and the cohesive card, and
  refuses an interface that differs. A deck with more than one cohesive card runs with the first
  one, now with a warning, and cannot restart. Neither can runs with `solver.path: arc_length`.
- Checkpoints of implicit GTN runs hold one more state; older ones load with a warning.
- A run always writes its last accepted step, whatever the output frequency. A run restarted with
  `output.mode: time_interval` writes at the times the uninterrupted run writes. A run with VTU
  output into the directory of an earlier one keeps its diagnostics CSV files, `roller_history.csv`,
  `run_metadata.json` and the folder `restart.checkpoint_directory`; its first output deleted those
  in the directory with the old dump. `roller_history.csv` is complete up to each checkpoint.
- A coalesced GTN point keeps flowing on quasi-static and implicit runs and loses its remaining
  strength over the plastic strain `GTN.coalescence_drop_strain` (default 0.05), down to a shear
  strength of 1e-6 of the flow stress in f64 and 1e-4 in f32. It became elastic before, and the load
  rose again. The new output field `gtn_strength` is the share left; it ends at 1e-5 in f64 and 1e-3
  in f32. Explicit dynamics and materials with a phase field are unchanged.
- A quasi-static step with heat conduction is cut by `solver.time.cutback`, as on the other implicit
  routes, when a field solve or a local return fails, a field is not finite, or, under
  `on_stagger_failure: raise`, its stagger does not converge. Such a step stopped the run. Implicit
  dynamics with heat conduction also cuts a step whose thermal or phase-field solve fails. A NaN
  phase field no longer counts as converged.
- A failed last sub-step that differs from the carried step by rounding cuts the carried step; the
  rounding grew down to steps of almost no length. All messages about a failed step name the same
  step.
- A failed solve is never committed, on any implicit route. Results of current configurations do not
  change.
- Every mechanical route that evaluates one law on all elements checks that the cards that own
  elements have the same law and parameters, and otherwise stops and names them. Values that state a
  default count as equal to absent ones. The same law written with two models, such as
  `log_strain_j2` beside `log_strain_hill` with the coefficients of J2, is refused; write both cards
  with one model.
- Refused at validation, with the field in the error, are configurations that failed later: a
  `PF_model` without `params`; `mesh.element_type: mesh` with damage; a `restart_from` with element
  erosion unless there are two material cards; `log_strain_*` cards with `formulation:
  small_strain`; a load value that is not finite, for every load type and element type;
  `solver.time.n_steps` below 1; a numeric `solver.time.dt` that is zero, negative or not finite, in
  explicit runs (where it replaced the limit of the stable step, and the first step jumped to the
  next ramp event or over the whole run) and in the others when `n_steps` is absent.
- An empty `physics.damage.initial_damage` list means no seeding; the operators asked for fields
  that were not allocated.
- A cohesive block with more than one active bulk card is refused by name instead of running with
  one bulk law. A blank `mesh.cohesive_block` or `mesh.precrack_block` is refused instead of being
  read as "no block".
- A phase-field stagger that does not end under `solver.damage.on_stagger_failure: raise` raises
  `PhaseFieldSolveError`, a `RuntimeError`, in quasi-static runs. The phase-field box solve raises
  it when a bound, the start or the right-hand side is not finite, without a retry, and restores the
  field.
- A tangent that is not finite in `hp_multigrid` is a failed solve that `solver.time.cutback`
  retries.
- `hp_multigrid`: `smoother_steps` defaults to 1 instead of 3; one sweep per level gave the shortest
  solve on the cohesive DCB meshes measured. With a cohesive interface, block Jacobi and
  `hp_multigrid` are built from a positive definite stand-in for the tangent, the secant stiffness
  `max(1 - d, 1e-3) K`; the Krylov operator is still the tangent, so solutions do not change.
- A requested output field that the analysis does not have is named in a warning at the first
  output; it was left out silently. The dump raises when the mesh gives no point count (it assumed
  8), and the run summary raises for VTK cell types whose volume it does not know.
- The canonical text of a case leaves out `nk_krylov_maxiter` and `atol` of `solver.mechanical`, and
  `gp_failure_fraction` and `ramp_window` of `physics.damage`, when the case does not set them. An
  implicit GTN case without them was refused when the capability service started it.
- The evaluation of a document reports a material without the block that the chosen physics needs
  (`PF_model`, `GTN`, `Thermal`, or a `Cohesive` card for a cohesive mesh block) at the material;
  the run was refused only when it started.
- Removed: `fe_operators.BlockOperator`, `CouplingOperatorBase` and `BlockLayout`, which no route
  used.

#### New

- Ungrouped explicit runs with a prescribed velocity or displacement that varies in time restart.
- A mesh file may give the elements of one type in several blocks, for example one `*ELEMENT` block
  per part.
- `fstar` is written on the implicit GTN route. tifem logs at the end of a run how many GTN returns
  the bracketing search solved.
- `traction` and `body_force` entries share their fields, so a config with hundreds of them, as
  consistent nodal forces are written, no longer ends in a segmentation fault. The nodal forces are
  the same bit for bit.
- The dump records for each field whether it lives at the nodes, the elements or the points
  (`location` in the step's `meta.json`), and `tifem-to-vtu` and the run summary place a field by
  it. A field whose place cannot be told is written without it, with a warning; old dumps read as
  before.
- A failed run of any strategy that writes `run_metadata.json` records its counters there and, under
  `failure`, the step and the error. An interrupted write leaves the earlier file.
- `CohesiveInterface.energy_defect` measures the energy imbalance of a step at the interface. No
  solver option uses it.
- The check of the reference geometry of quadratic elements reports a Jacobian with a non-finite
  entry as `nan` on every platform.
- `solver.arc_length.max_step_growth`, `max_measure_reversal` and `max_residual_growth` set the
  acceptance guards of the path solver (see tisolvers). A path step that fails after a guard refused
  it says which guard and which key. An accepted path step is committed as a whole or not at all: a
  read that raised could leave cohesive damage of a step that was never accepted.
- For the case tools (see nw-capabilities): `case_new` builds a block of hexahedra from its size,
  elastic or with power-law plasticity, pulled or pressed along one axis with free or held sides; a
  block of unidirectional plies from the ply constants and the angles, with one element set per ply;
  and open-hole specimens with elements that become finer towards the hole. A check compares the
  case with its mesh (node sets, element sets, element type; a mesh above 200 MB or one that takes
  longer than 25 s to read is reported as not compared), gives the total of a `traction` or
  `body_force`, which tifem puts on every node as a force, and warns when nothing holds a
  quasi-static model in one direction or when a requested output field does not exist. The
  inspection of a mesh gives the number of nodes and elements, the extent, the size and place of
  every node set, and the region IDs the solver gives. A run summary gives displacements with the
  place of the largest, volume averages of stress and strain, also per element set, the movement of
  the node sets in the boundary conditions, and extremes. A run through the service writes
  `diagnostics/run_status.json` with the steps whose solve did not converge.
- The description of `C_voigt` gives the order of its rows, and the help of `tifem-to-vtu
  --no-deformed` says that only a nodal field `U` moves the points.
- The guided setup asks for the materials before the physics.

#### Experimental

- Experimental: runs on several processes or GPUs, `python -m tifem.parallel <config.yaml>` with
  `parallel.decomposition`, started by `torchrun`, `srun`, `mpiexec` or, without a GPU, `python -m
  tidist.loopback`. What has run on GPUs is in "What has run on several GPUs" of the tifem entry
  points page.
    - `centroid_slab` cuts the mesh into slabs, `recursive_bisection` halves it repeatedly across
      the longest extent. The element counts of the ranks differ by at most one; eight pieces of a
      cube of 8 x 8 x 8 elements share 217 nodes instead of 567 with bisection.
    - Explicit dynamics, f64 and total Lagrangian: one isotropic `Elastic` card, or `PowerLawModel`
      with spall damage, on HEX8, HEX20, TET4 and TET10; on HEX8 also `JohnsonCook` with a Gruneisen
      `EOS`, coupled spall and shear damage, yield scatter with a seed and element erosion in both
      modes, the model of demo fem/26. Pressure loads are on HEX8 only. Every rank takes the same
      step and sub-steps.
    - Quasi-static and Newmark runs in f64: HEX8, HEX20, TET4 and TET10, with one isotropic
      `Elastic` card, one `HyperElastic` card without history, one plastic card (J2 with any
      hardening law) or, quasi-static, one classical GTN card; HEX8 also with the one-point rule and
      hourglass control, where a plastic card must be `PowerLawSimp` or `PowerLawModel` in a
      quasi-static small-strain run and GTN is not available; any Krylov method; the preconditioners
      `none`, `diagonal`, `block_jacobi` (`minres` takes `none`). Every rank takes the same Newton,
      line-search and cut-back decisions, and one rank gives the bits of the serial run. A return
      map that fails on one rank rejects the step on all.
    - Quasi-static phase-field fracture with one isotropic `Elastic` card and one phase field,
      staggered: `damage_solver` and `history`, every `phi_solver.type`, AT1, AT2 and PF-CZM cards;
      the `spectral` and `modal_amor` splits at small strain. In the tests three CPU ranks take the
      Newton iterations, passes and cut-backs of the serial run and agree with its fields to 1e-10.
    - `solver.mechanical.preconditioner: block_jacobi_coarse` adds a coarse correction with the
      rigid-body modes of every rank's piece. It needs a symmetric tangent; no time has been
      measured.
    - Checkpoints and restart on every one of these routes except with erosion, one file per rank
      and a manifest, on the same number of ranks. Another number of ranks, mesh or partition, other
      materials, physics or boundary conditions, and a missing or damaged file are refused by name
      before any file or field changes. A restarted run ends with the bits of the uninterrupted one,
      as tested on CPU ranks of one thread.
    - The rest is refused by name before a run starts, a mechanical solver or time integrator other
      than `explicit_central_diff` with `central_difference` in explicit runs included.
      `parallel.refresh_every` is a debugging fallback. `UnifiedSimManager(context=...)` takes an
      open `tidist` context.
- Experimental: `physics.mechanics.element_tangent: quadrature` applies the tangent of an implicit
  solve at the quadrature points and stores no element matrix. It covers `Elastic`, `HyperElastic`,
  `log_strain_*`, rate-form plastic and classical GTN cards, quasi-static and implicit dynamic, on
  HEX8, HEX20, TET4 and TET10, with hourglass control and the preconditioners `none`, `diagonal` and
  `block_jacobi`. A full HEX8 element needs 0 bytes with a constant stiffness, 1728 with 27 values
  per point and 2688 with 42, against 4608 stored. Per point it keeps 27 values (small strain,
  `symmetric`), 42 (plastic cards with `exact`, `log_strain_*`) or 81 (`consistent`, and `exact`
  with `log_strain_j2` and `log_strain_hill`; refused on full HEX8, where they exceed the matrix). A
  cohesive interface may stand beside a `log_strain_*` card. Results agree with the stored tangent
  to round-off. Phase-field damage, `Behaviour` and `Law` cards are refused by name. The default
  stays `stored`.
- Experimental: `solver.mechanical.linear_solver: direct`, a sparse LU of the assembled tangent
  (Taichi's solver on the CPU; cuDSS through NW_Engine on CUDA, where the matrix is built on the
  device and `TI_CUDSS_LIBRARY` names the library). It serves Newton, `solver.path: arc_length`,
  runs with the thermal PDE (`sequential` and `staggered`) and with one implicit phase field on one
  elastic card, with cohesive interfaces, viscous ones included, and rollers. f64, one process,
  stateless elastic bulk cards. It keeps its factors while the tangent is unchanged, so small-strain
  linear elasticity on one card without cohesive elements or rollers is factorised once per run.
  GTN, explicit and coupled phase fields, plastic cards, several bulk cards with damage and
  `mesh.element_type: mesh` are refused by name.
- Experimental: `physics.coupling_mode: monolithic` solves displacement and phase-field damage
  together, with the damage held between its last accepted value and one: quasi-static, small
  strain, HEX8 (full integration) and HEX20, one isotropic elastic card, AT1 and AT2, with
  `linear_solver: direct`. `solver.monolithic` holds its Newton settings. The force balance stops at
  `solver.mechanical.rtol` of the load increment, or at `solver.monolithic.force_atol`;
  `solver.mechanical.atol` is not read and refused unless it is the default. A step that fails
  leaves every field as the last accepted step left it and is cut. `solver.monolithic.fallback` goes
  on with staggered passes when the coupled solve fails, for example when a crack jumps through a
  part in one load step; `run_metadata.json` counts its work. Every other combination and
  `restart.restart_from` are refused.
- Experimental: `contact.rollers`, rigid cylindrical rollers with a frictionless node-to-surface
  penalty on HEX8 surfaces, for 3-D quasi-static and explicit runs. Implicit runs take `gmres`,
  `fgmres` or `bicgstab` with no, `diagonal`, `block_jacobi` or (with `fgmres`) `hp_multigrid`
  preconditioning, or `direct`. The explicit stable step accounts for the contact stiffness.
- Experimental: `solver.path: arc_length` follows a load path that drives the ramped displacements
  and the roller travel, for stateless elastic bulk cards with a cohesive card.
    - `solver.arc_length.control.type` is `indirect`, `load_factor`, `spherical` or `dissipation`.
      `load_factor` is plain load control and stops at a limit point. `dissipation` switches between
      a start control (`start`) and the energy the interface dissipates per step (`enter_ratio`
      0.05, `exit_ratio` 0.01, `energy_floor_factor` 1e-8; the floor is that factor times the sum of
      `G_Ic dA` over the points that are not failed at the start). A step in which any driven
      roller's load is not positive is refused. `roller_history.csv` then adds the energy balance.
    - Viscous cohesive damage is admitted: `solver.arc_length.time_per_length` and `eta_energy`
      define the start clock and the dissipation scale in joules, `time_per_energy` serves distinct
      viscosities. The entry probe uses the first proposed energy increment, roller histories split
      dissipation into held and driven work, and energy steps with nonpositive work must be at least
      half driven.
    - `solver.arc_length.line_search` (`off` by default, `armijo`, `armijo_on_cycle`),
      `krylov_restart` and `krylov_restart_max` (without them the restart is `nk_krylov_restart`
      clamped to [2, 100], with a warning), `max_energy_dlam` (limits the change of the load factor
      per energy step), and `control.max_driven_damage` (below).
- Experimental: `Cohesive.eta_visc`, the Duvaut-Lions viscosity of the cohesive damage, a relaxation
  time in the unit of `solver.time`. Quasi-static runs without the thermal PDE only. Each step uses
  its load interval, that of a cut-back retry included. Three bounds on a step, all off by default:
  `solver.time.cutback.max_cohesive_damage_fraction` (loss of remaining stiffness at a point),
  `solver.time.cutback.max_cohesive_driven_damage` and `solver.arc_length.control.max_driven_damage`
  (driven damage increment, relaxation excluded). `run_metadata.json` counts the rejected steps. On
  the stepped viscous drop of demo 30 (1.00 to 1.20 mm, `eta_visc` 1e-4) bounds of 0.3, 0.15 and
  0.08 give an energy imbalance of 9.21, 3.67 and 1.94 % of the dissipation in 56, 99 and 157
  accepted steps (22, 45 and 73 rejected), against 21.50 % without the bound (27 steps) and 10.11 %
  with a quarter of the step (83). Uniform steps are more accurate at equal cost: the opening error
  at 900 residual evaluations is about 16 % with the bound and 8.5 % without.
- Experimental: `mesh.precrack_block` names a cohesive block whose faces start fully failed: no
  shear and no tension, the normal penalty in compression. It stands beside `mesh.cohesive_block` or
  alone; a face pair in both blocks is refused. `CohesiveInterface.seed_failed` does the same from
  Python.
- Experimental: `mesh.cohesive_regions`, parts of one cohesive interface with properties or a start
  state of their own, for delaminations and interface defects. A region has a name, a selector
  (`element_set`, `node_set`, or the element centroid in a `box` or `sphere`) and one effect:
  `scale` factors, a replacement `law` card of the same kind, `eta_visc`, or `initial_damage` in [0,
  1]. Two parameter regions, or two damage regions, may not share an element.
  `CohesiveInterface.seed_damage` seeds from Python. Results without the key are unchanged bit for
  bit.
- Experimental: `mesh.cohesive_tangent_variant: exact` uses the unsymmetric derivative of the
  cohesive law instead of its symmetric part (`symmetric`, the default). In one mixed-mode case
  Newton took about 2.5 instead of 72 iterations per step over the softening part, with the tangent
  rebuilt at every iteration. The change of the interface's frame and area is left out in both.
  Quasi-static runs with `direct` and preconditioner `none`, or with `gmres`, `gmres_fused` (not
  with arc length or implicit rollers), `fgmres` or `bicgstab` and `none`, `diagonal` or
  `block_jacobi`.
- Experimental: `type: Law` material cards (`Law: {name, params}`) run a law with its own state from
  the ticonstit registry or from an installed package: small strain, full-integration HEX8, f64, one
  card, isothermal, on explicit dynamics, and on quasi-statics for a rate-independent law with a
  consistent tangent (`newton_krylov`, `gmres`, preconditioner `none` or `diagonal`). A failed point
  stops the run or cuts the step before anything is committed, with its element, point and status;
  an explicit step whose failed points all report status 1 is repeated with a smaller `dt` when
  `solver.time.cutback.enabled` is set. The state is written by its declared names, and
  `run_metadata.json` lists the law, its package, versions, licence and file hashes. Checkpoints
  hold the law's state and name the law, its version, contract, precision, layout and file hashes;
  one that does not fit is refused by name. A shipped law is identified by name and version: change
  the version when a change of the law changes results. `set_rows` may not raise the bulk or shear
  modulus after the start, and a checkpoint is neither written nor loaded while it holds rows other
  than the configuration's. The rest is refused at validation.
- Experimental: `mesh.table_element` runs a `type: Law` card on an element from an installed
  `numerixweave-target/1` package, chosen by name. The table is checked before the run, also by its
  hash. It gives the points, the lumped mass and the order of stress, strain and state; the example
  HEX8 table equals the built-in HEX8 to round-off. VTU output records the table's rule, and
  `tifem-to-vtu` uses it.
- Experimental: `mesh.element_type: wedge6`, meshes of 6-node wedges with a wedge table and `type:
  Law` cards, explicit or quasi-static. `.inp` and `.msh` (Gmsh 2.2 and 4.1) files are read with
  their sets; `.vtk` and `.vtu` files are refused. The physical volumes of a `.msh` file are its
  element sets. Inverted and degenerate elements are refused by number. The explicit step comes from
  each free element's own mass and stiffness; an element whose node count has no known length raises
  instead of taking the smallest node distance. Pressure acts on a face set (triangles,
  quadrilaterals or both) or on a node set, where every boundary face whose nodes are all in the set
  is loaded; it follows the deformation, and quasi-statics get the load tangent. VTU output uses VTK
  cell type 13, with the node order of VTK 9.7, which is Abaqus's (`vtk.permutation: [0, 1, 2, 3, 4,
  5]`; the older `[0, 2, 1, 3, 5, 4]` is refused). Programs built on VTK 9.6 or older show such
  wedges turned inside out. Side sets that mix triangles and quadrilaterals serve a pressure load on
  wedges only.
- Experimental: composite boxels read body-labelled geometry of tiprpo (format version 2), so a
  laminate can have any number of materials and two touching plies of one material carry an
  interface. Phase cards may be anisotropic with one fixed `orientation` each.
  `composite_boxel.interface` takes one Chen (2021) card or a list of cards keyed by `pair` (phase
  ids), `bodies` (a body pair) or `default`; an interface takes the card of its body pair, else of
  its phase pair, else the default, and a pair without a card, or a listed pair that no element
  joins, is refused. The pair and multiphase regions come from the geometry file, and a card that
  claims one is refused when the route is built. The outputs `interface_body_plus` and
  `interface_body_minus` name the two bodies. Runs restart from checkpoints bit for bit; one with
  another pair law, geometry, phase stiffness or orientation is refused.
- Experimental: refused at validation instead of when the run is built: `deviatoric_spall_closure:
  crack_normal` off the explicit phase-field route, with the thermal PDE, hourglass control or an
  EOS; dissipation control and the `max_cohesive_*` bounds without a cohesive interface; a roller or
  an arc-length measure on the whole body (`all`); under `solver.path: arc_length`, a prescribed
  displacement with `after_ramp: release` or a time curve other than a ramp or a two-row table; and
  an infinite or NaN `Cohesive.eta_visc`, `solver.mechanical.residual_floor_factor` or
  `PF_model.params.dev_degradation_beta`.
- Experimental: a decomposed config runs from the capability service on several processes, on the
  CPU or with one GPU per process. The run shows the log of rank 0 and the warnings and errors of
  every rank; the rest is in `diagnostics/`. `torchrun` is offered only where the service can stop
  all ranks.

#### Performance

- Element tangents are summed over the quadrature points in a local matrix before each entry is
  stored once, for small strain, cohesive interfaces and both total-Lagrangian forms. With fast
  math, entries changed by up to 2.6 rounding units of the largest entry of a block in the TET4 and
  HEX8 checks and 3.2 in a HEX20 probe.
- Element tangents in f64 on CUDA use NW_Engine's `stiffness_column`, and the element loop no longer
  copies the gradient matrix for every node pair. A step of demo fem/05 took 22 % less time and one
  of fem/18 16 % less on a GB10, with the same iterations. Small-strain tangents that are computed
  as one triangle and mirrored keep the reference loop, which is faster there.
- Total-Lagrangian f64 tangents of HEX20 on CUDA are assembled in two loops with a workspace of 40
  MB. On a GB10, 4,096 elements with 8 points took 4.9 ms against 13.4 ms for tangents of the first
  Piola stress and 4.7 ms against 32 to 35 ms for those of the second, and the first call 1.1 and
  1.9 s against about 10 and 20 s. It was faster at every size measured, from 8 elements to 16,384.
- The force of the total-Lagrangian St. Venant-Kirchhoff law on HEX8, HEX20, TET4 and TET10 (no
  hourglass control, eigenstrain, orientation, history or per-point law) uses the engine's element
  operations, in f32 and f64. Forces, stresses and strains agree with the reference to rounding. A
  Gauss point with `0 < |det J| <= 64 eps` times the product of the column norms of `J` counts as
  singular now. Time of a force call on a GB10 with about 1,000,000 elements, reference and native,
  in ms: HEX8 31.4 and 18.8 in f64 (7.72 and 7.29 in f32), TET4 2.35 and 1.77 (0.74 and 0.67), TET10
  20.1 and 13.7 (4.24 and 4.02), HEX20 with 8 points 180.6 and 132 (41.7 and 15.4). The first call
  takes 0.9 to 4.9 s instead of 2.8 to 30 s. On 20 arm64 cores the call is about 1.6 times as fast
  for HEX8 and TET10 and about 1.5 times for HEX20. It was not timed on x86-64.
  `MechanicalIntegrator.native_svk_force = False`, set before the first force pass, keeps the
  reference.
- `hp_multigrid` assembles the tangent on the device and refreshes the coarse operators there on
  CUDA in f64 when the model is supported (one element type; rollers included), else it uses the
  host and logs why. On one GB10 a refresh took 1.73 s instead of 22.5 s, with the same results.
  `hp_multigrid.refresh_route: host` forces the host. Opening and damage of an interface refresh the
  hierarchy instead of rebuilding it.
- Experimental: composite boxels compile their kernels once, whatever the number of phases and
  interface cards. On a laminate of 12 plies with 11 interface groups the cold first launch takes
  100 s instead of 910 s with kernels per group, a step 0.41 s instead of 1.28 s and the memory is
  796 MB instead of 1296. Results move in the last bits. The checkpoint format is unchanged.

### tifft 0.4.0

#### Wrong results repaired

- A finite-strain run writes `P` and `F` by default, and refuses `stress` and `strain` in
  `output.fields`. It accepted both, and they were the default; the written `stress` was zero and
  `strain` was the deformation gradient. The solve was right. The Cauchy stress is `P Fᵀ / det F`.
- The stress that a small-strain run writes for an elastic phase with a local `orientation` includes
  the orientation. The solve applied the angle, but the written field, and the average stress taken
  from it, were those of the unturned material. Such runs have the right strain and the wrong
  `stress`. A shear-band phase field (`pf_type: asb`) on such a phase was driven by the same stress.
  Finite-strain runs and plastic phases were not affected.
- At finite strain, `type: Elastic` with an anisotropic `Elastic` block uses its `C_voigt`, the same
  law as `type: ElasticAnisotropic`. The run took the calibration values `E` and `nu` as an
  isotropic material without a warning, or stopped when they were missing. Plastic materials take
  isotropic elasticity only and refuse an anisotropic `Elastic` block; at finite strain they ignored
  its `C_voigt`. Cards of the types with a block of their own (HGO, Neo-Hookean,
  `ElasticAnisotropic`) took that block and refuse an anisotropic `Elastic` block too.
- `linear_solver: fgmres` with Newton steps gave strain fields that are not compatible, and wrong
  plastic strain: in a small two-phase cell the largest plastic strain was 0.0098 to 0.0117 instead
  of 0.0090. The cause and the repair are in tisolvers (FGMRES). The default `linear_solver` is not
  affected.
- The phase-field KKT certificate accepts no state whose residual, iterate, bounds or load is NaN or
  infinite. With `solver.damage.kkt_tol` set, such a solve could stop as `kkt_converged` after 0
  iterations. The solve now ends as `nonfinite`, and the load step is refused under
  `on_stagger_failure: raise`. The composite bulk and fiber-rupture maps had the same fault, and no
  longer call a finite value above 1e300 non-finite. The error "non-finite damage after the solve"
  of a fiber channel fires on a NaN too. Results on finite data do not change.
- `phi_solver.type: lbfgs_b` stops only when the RMS of the residual is below `kkt_rms_tol` too,
  serially and on several ranks. It ignored that tolerance without a message.

#### Behaviour changes

- A case that leaves out `output.fields` runs: the default is `stress` and `strain`. It named
  `displacement`, which tifft does not have, so every such case failed at its first output. A field
  that no case has is refused when the file is loaded, and so are `P` and `F` in a small-strain
  case.
- `grid.spacing` must be positive and finite, and every entry of `grid.dims` at least 1.
  `PF_model.params` and `composite_boxel.pf` refuse an infinite or NaN `Gc`, `ell` or
  `dev_degradation_beta`.
- Refused at validation instead of when the run is built: a split law (`mechanical_degradation:
  spectral` or `modal_amor`) with `formulation: finite_strain`, and `solver.fft.backend: cufft` with
  `torch_device: cpu` or `mps`. The capability provider refuses an explicit cuFFT backend before the
  start when the run is not on `cuda`.
- A run and the case check warn when an even grid cannot resolve layers that fill the cell and have
  an odd number of voxels, with the estimated error of the elastic stiffness and what helps. The
  case check reads phase maps up to 256³ voxels. Results do not change.
- With the same `reduced_fiber.max_evaluations` a coupled correction can go further, because a
  Jacobian product costs one residual evaluation (see tisolvers).
- `nw-tidist` is now a dependency of `nw-tifft`.

#### New

- Yarns with crack planes (`yarn_cohesive`) may share `(Gc, ell)` with each other and with the
  matrix, and may be the only phase-field materials. Such a deck was refused at construction.
- For the case tools: `case_new` builds a cell (a laminate, or a plain, twill or satin fabric with
  the fibre direction following the tows; the fabric needs the optional package `nw-microgen`) and a
  stiffness case around a voxel file that exists. The laminate uses `nyquist: native` with the
  `rotated` scheme for an odd `voxels_per_ply` on an even grid, where 0/90 cells would be up to 3.2
  % too stiff in shear across the plies for a typical carbon ply. The inspection of a voxel file
  names the axes along which the phases do not change. `result_summarize` gives average stress and
  strain for every step and phase, extremes, and notes on what went wrong; for linear elastic phases
  under six independent strains also the effective stiffness and the engineering constants.
- A run started by the capability service writes its full error to `failure.txt` in the run folder.
- The workflow of a demo that sets `allow_experimental` has the maturity `experimental`. The
  description of `C_voigt` gives the order of its rows.

#### Experimental

- Experimental: `parallel.decomposition: x_slab` runs tifft on several processes or GPUs, one x slab
  of the grid each, with `python -m tifft.parallel config.yaml`; `python -m tifft.parallel.export
  <directory>` writes the files of a serial run from the pieces. In f64 it takes
    - small-strain isotropic elasticity under prescribed macroscopic strain, with CG, MINRES,
      BiCGSTAB, GMRES or FGMRES and no preconditioner or, except for MINRES, `reference_green`;
    - plasticity and finite strain with Newton steps: `PowerLawSimp` at small strain with the J2 or
      the Hill48 criterion, `Elastic` and `J2FiniteStrain` under a prescribed deformation gradient,
      with `gmres` or `fgmres` without a preconditioner. A finite-strain case must set
      `output.fields` to `F`, `P` or `phase_indicator`, because the default fields are refused
      there. A return map that fails on one rank rejects the increment on every rank;
    - staggered fracture at small strain with `pf_type: spall` and isotropic degradation: AT2 with
      `phi_solver.type: cg`, and AT1, AT2 and Wu's law with `fista`, `pdas_cg`, `pdas_vi`, `hybrid`
      or `lbfgs_b`, with `kkt_tol`, `kkt_rms_tol`, `line_search`, `pff_lhs_mode: newton`,
      `tangent_floor_over_a0` and `enable_energy_diagnostics`;
    - yarns with crack planes and fiber-rupture channels, with the bounded solvers. The damage of a
      channel can be written (`damage_fiber_m<id>_full`).

  Bounds, residuals, energies and increments cover the whole grid, so the ranks take the passes of
  the serial run; `lbfgs_b` can take a few iterations more or less. When the line search rejects a
  direction, the linear system is solved again with the tangent of the last accepted iterate, where
  a serial run takes that of the last trial. `parallel.transport` is `host`, `nccl` or
  `nccl_native`; over the last two the transform blocks and the sums of the solvers stay on the
  GPUs. `auto` does not choose them. Everything else is refused by name before anything is
  allocated. What has run on GPUs, and how fast, is on the stability page and in the configuration
  reference. The stability page also lists the Python parts: the slab transform with NumPy or cuFFT,
  and the Green, phase-field and compact-gradient operators on slabs.
- Experimental: checkpoints and restart, serially and with `x_slab` (`restart.checkpoint_frequency`,
  `restart.restart_from`), for small and finite strain, J2 and Hill48 plasticity, and staggered AT2
  fracture with `phi_solver.type: cg`; not with a bounded phase solver, yarns,
  `tangent_floor_over_a0` or `enable_energy_diagnostics`. A restarted run gives the bits of the
  uninterrupted one on the same number of ranks, as tested on the CPU. A config that cannot restart
  is refused at validation; another number of ranks, other materials, loading or solver settings, a
  missing or damaged file, and the output folder of another run are refused before anything changes.
  Another device or transform is allowed and logged; the result then differs by round-off.
- Experimental: `composite_boxel.interface` takes a list of Chen (2021) cards keyed by `pair` (phase
  ids) or `default`. A missing pair, or a listed pair that no boxel joins, is refused. The key
  `bodies` of tifem is reserved and refused at validation.
- Experimental: a normalized document with `composite_boxel.bulk_pf` and `coupling: picard` can be
  read again. Such runs could not start from the capability service, and neither could runs with
  `solver.route: variational_energy`, which need `fast_math=False`; the service sets it now.
- Experimental: the errors of `composite_boxel.pf.yarn_cohesive` and `composite_boxel.pf.ell_axes`
  point at these fields.

### tipf 0.2.0

#### Wrong results repaired

- A rejected sub-cycle of the KKS concentration (`concentration_update: subcycled`) no longer leaves
  its diffusion coefficients to the retry. The first sub-step of a retry used `D_phi_i` of the
  projected phase; it now uses that of the solved phase. Results change only for steps in which a
  sub-cycle was retried. `SubcycledConcentrationStage` takes `restore_coefficient` and requires it
  for a model with `D_phi_i`.
- `materials.interactions` and `materials.phase_species` refuse two keys for one entry, such as `12`
  and `21`, or `1_1` and `1_01`. The model read one of them without notice.

#### Behaviour changes

- `solver.implicit.concentration_update` other than `explicit` is refused at validation for a model
  without species.
- An `implicit_fd` run in f32 changes: its finite-difference products are f64 differences now (see
  tisolvers).

#### New

- A serial run writes `dumps_manifest.json` beside its dumps, which records the run that the dumps
  are of. The `shards_manifest.json` of an `x_slab` run has the new key `identity` for the same
  purpose. A run restarted into the output folder of another run is refused by name.
- `result_summarize` reads tipf runs: phase fractions, the share of interface points, concentrations
  and their drift, a warning when a phase field leaves the range 0 to 1, when the phase fields
  hardly changed, and when the last step was not written.

#### Experimental

- Experimental: `physics.anisotropy.kind: cubic` runs `multiphase_kks` with a fourfold interface
  energy, with the keys `zeta` (strength, below 1/15) and `angle_deg` (crystal angle), one value
  each for all phases. It needs a 2-D grid and `solver.kind: explicit_fd`; every config with `cubic`
  was refused before. The fields of the law are checked against an independent NumPy form; growth
  shapes are not validated. A Neumann face of `phis` lets no orientation-dependent flux through and
  mirrors the crystal, so half a domain equals the symmetric whole one when the angle is a multiple
  of 45 degrees. On a Dirichlet face the law uses the one-sided gradient. An interface wider than 1
  um is refused, because a fixed cut-off in the law would remove part of its driving term.
- Experimental: `parallel.decomposition: x_slab` also runs KKS with cubic anisotropy, `imex_fd` with
  GMRES and FGMRES beside MINRES (`binary_allen_cahn` only, as before), and `implicit_fd` in f64
  with GMRES or FGMRES for both models, KKS with every `concentration_update`. A failed solve, a
  value that is not finite or a `dt` that differs on one rank raises the same error on every rank,
  and a sub-cycle that goes bad on one rank is repeated on all. `phi_gate: live`, `lagged_prefactor:
  false`, `cg`, `bicgstab`, f32, and cubic anisotropy with `implicit_fd` are refused by name. A
  GMRES basis too large for 32-bit indices is refused before anything is allocated. A run record
  that cannot be written stops every rank with the same error.
- Experimental: checkpoints and restart, serially and with `x_slab`, for both models and every time
  integration (`restart.checkpoint_frequency`, `restart.restart_from`). A restarted run gives the
  bits of the uninterrupted one on the same number of ranks, with the same dumps, handoff and
  iteration counts, as tested on the CPU; on a GPU the fields agree to round-off. Another number of
  ranks, other physics, solver or `time.dt` settings, and a missing or damaged file are refused by
  name. A case started through the capability service may restart from a checkpoint folder in the
  allowed folders.
- Experimental: `python -m tipf.parallel` no longer falls back to the CPU when the backend in
  `TI_BACKEND` does not start. Runs on several processes start from the capability service too.
- Experimental: `ImplicitFDStrategy` refuses a model built on a slab grid without `context`,
  `halo_exchange` and `step_boundary`; it ran the serial step on the padded storage.
  `ExplicitFDStepPlan` gains `halo_depths`, the ghost depth at which each exchanged field is read,
  and `IMEXIntegrator` the keyword arguments `step_ops`, `space` and `on_nonconvergence`.

#### Performance

- A residual evaluation of `implicit_fd` computes the phase rates only. The energy density, and for
  KKS the antitrapping current, `D_phi_i` and the stored mobility, are computed once per step for
  the accepted state; isotropic models also skip the phase gradients in the residual. Results are
  equal bit for bit without fast math and change by round-off with it. The step-start state is put
  back once per Newton solve instead of after every evaluation. If the phase Newton solve raises,
  those fields hold the values of the step before. `ExplicitFDStepPlan` has the optional field
  `residual_stages`.
- A serial `implicit_fd` run copies only the fields in `output.fields` from the device at a dump.

### ticonstit 0.20.0

#### Wrong results repaired

- **Implicit GTN return.** It takes the matrix flow stress at the end of the step, in the yield
  function, the work closure, the Newton matrix and the consistent tangent. Before, a step did not
  contain its own hardening, and the stress of a hardening material was too low by an error
  proportional to the step. For a steel hardening as `900 (e0 + e)^0.15` MPa and a bar stretched to
  3.25 % without voids, 8 steps gave a nominal stress of 508.5 MPa, 32 steps 516.2 MPa and 128 steps
  518.0 MPa; the J2 value, which the return now follows, is 518.6 MPa. The first of the 8 steps gave
  348.8 MPa instead of 390.9 MPa. `rate_tangent` and the generalized GTN laws keep their results.
- The implicit GTN return is converged only if its residuals are small, and gives back one
  consistent state; a root with falling matrix strain is refused. Large steps could return stresses
  far outside the yield surface as converged. The return also reports failure where the matrix has
  no strength (at melt) or loses it within the step, and where the porosity of the step would pass
  `ff`; before, that porosity was cut to `ff` and the step accepted. The output `failure` holds the
  reason. The flow-rule residual is judged relative to its own terms and the line search has no
  units, so models in MPa and in Pa take the same iterates.
- Where a steeply falling table, a very small initial strength or a hardening law of your own leaves
  Newton without a solution or with a wrong root, a bracketing search finds the first state that a
  growing load reaches. Behind a table piece that falls more steeply than the stress unloads
  elastically (`3 mu` in shear) no state is connected to the start of the step; the return then
  takes the first one behind the drop. Such points take longer. `state_search` of the law compiles
  the search in or out.
- In f32 the GTN law treats a point as coalesced only at its limit (`coalesced_response:
  limit_surface`); with `ff - fc` below about 1e-3 it could return a stress far too low. An `ff`
  that exceeds `fc` by less than 4 units in the last place is refused. The cosh argument is limited
  to 39.9 in f32, so a yielding point under very high pressure is not taken as elastic.
- **Cohesive damage.** Damage is the history variable of `CohesiveLaw`. The law kept an opening
  history, floored by the onset opening of the current mode mixity; read later at another mixity,
  that history could lie past onset. A point in compression with round-off shear could have damage
  at any opening in mode I, real shear below onset did the same, and after damage a change of mixity
  could lower the damage. Now damage never decreases, and a point below onset at every mixity it has
  seen keeps `d = 0`. Pure-mode and proportional loading, unloading and reloading are as before.
    - `delta_max_out` is the largest effective opening seen, for post-processing. `delta_max_in`
      enters this output only, not the damage: pass both `damage_out` and, if you use it,
      `delta_max_out` back at the next step.
    - The update has no absolute tolerances, and results no longer depend on Taichi's `default_fp`.
      The former tangent lost most of its mixity coupling at openings of a few nanometres. Both
      tangents use the B-K power law down to tiny positive mixity.
    - A mixity whose toughness is below the elastic energy at onset (`2 G_c K < sigma^2`, usually a
      penalty stiffness too low for the strength) is brittle: elastic up to onset, fully damaged
      past it. The law warns at construction when a sampled mixity has no softening branch, and when
      the ratio of final to onset opening (`softening_ratio(B)`) is above 8.4e3 in f32 or 4.5e12 in
      f64, where rounding makes the traction near the final opening inaccurate. Use f64 for stiff,
      tough interfaces.
    - Strengths, toughnesses and stiffnesses that are not positive and finite, a `bk_eta` that is
      not positive, and a negative `eta_visc` raise `ValueError`. At pure mode I the slip column of
      the tangent is the one-sided derivative for `bk_eta > 0.5` only.
- **Viscous cohesive damage** (`eta_visc > 0`) is backward Euler: `d = d_n + w (d_ri - d_n)` with `w
  = dt / (eta + dt)`. The law weighted the rate-independent damage by `eta / (eta + dt)`, so shorter
  steps relaxed more (from `d_n = 0` toward 0.5 at `dt = 0.1 eta` it returned 0.4545 instead of
  0.0455), and its tangent blended in the undamaged stiffness. The tangent is now the exact
  derivative of the traction. `eta_visc = 0` gives the same bits. An f32 law refuses an `eta_visc`
  that is not a positive finite f32, and steps with `dt / eta` below about 1e-7 leave the damage
  unchanged there.
- The second derivative of the phase-field degradation is finite in f32 at a fully cracked point. It
  was NaN, and a tifem run in f32 whose elements were fully cracked at every point stopped in the
  first steps (demo fem/14).
- f64 calculations under `default_fp=ti.f32` keep f64: `sym_eig3` (eigenvalues were off by 6e-8
  relative, zero below 1e-45 and NaN above 3e38), `spd_log`, `spd_exp` and `dlog_spd` (errors of
  5e-10 in the logarithm and 1e-7 in the exponential), and the factors of the modal-Amor split.
  Results under an f64 default are the same bit for bit.

#### Behaviour changes

- The certificate of `LogStrainJ2` and `LogStrainHill` no longer refuses a converged point because
  of round-off, which stopped tifem runs at random points (residual 2.0002e-12 against a tolerance
  of 2e-12). `certify_returned_pk2_stress` reuses the trial state of the return map (`with_trial` of
  the `*_diagnostics` entries) and allows the solver tolerance plus the measured round-off of
  recovering the stress: together about 2.01e-12 in f64 and 6e-6 to 1e-5 of the yield stress in f32
  for steps of up to 1 %, and never more than 1e-3 above the tolerance.
  `certify_pk2_stress_diagnostics` takes any state and allows more. The solver tolerance is
  unchanged.

#### New

- `CohesiveLaw.dissipation(inp, start_n, start_s)` returns the energy per area that the damage of a
  trial opening dissipates, its derivatives with the opening and with the opening at the start of
  the step, and the trial damage. For a rate-independent law it is exact for any step at fixed
  mixity: complete separation in one mode gives `G_Ic` or `G_IIc` to rounding in 1 to 640 steps. For
  a viscous law it is second order in the discrete work balance and first order against the
  continuous integral, because the damage update is; steps in which a point crosses onset or failure
  stay first order. Use the time increment of the traction update; a zero increment freezes viscous
  damage. `dissipation_split` separates the relaxation at a held opening from the work of the
  opening change. `require_incremental_dissipation` refuses the laws without such an energy
  (`Chen2021Law`, `VariationalInterfaceLaw`, `PlaneLaw`) and a B-K law with `bk_eta <= 0.5` and
  `G_Ic != G_IIc`; `dissipation_point_problem` gives the reason for one parameter set.
- `update_at`, `secant_stiffness_at`, `dissipation_at` and `dissipation_split_at` evaluate the law
  with the parameters of one point; `point_params` builds a set, `check_point_params` checks one and
  `host_params` returns those of the law. `secant_stiffness(damage, delta_n, floor)` gives the
  secant.
- `CompositeLocalCZM_ti.LocalCZMDeviceSolver` runs any number of parameter slots with one set of
  kernels: `C_yarn` and `C_matrix` may be stacks, with one `Chen2021HostParams` per slot, and a
  voxel takes the slot of `LocalCZMDeviceInputs.slot`. The one-pair constructor is unchanged. Split
  constituent laws take one slot.
- JSON schemas of `numerixweave-target/1`, the file format in which a generator such as MechDSL
  hands laws and element tables to NumerixWeave, ship in `ticonstit/user_law/schemas/`.
  `ticonstit.user_law.target_package.check_package` checks a package without running it: schemas,
  hashes, entry points, names, parameters, reference files, element tables, and the device code
  (constants that would lose precision, names outside an allowed list, results and indices that do
  not fit). Element tables are rebuilt from their basis and compared with the known cells. The
  15-node wedge is not supported yet. The check finds generator mistakes; it is no security
  boundary.

#### Experimental

- Experimental: `ticonstit.user_law`, laws with their own state under the contract `UserLaw_v1`
  (state variables with frame and transport, capabilities, runtime parameter rows, status codes),
  with a registry of their own (`register_law`, `get_law`, `list_law_names`). `Chaboche` ships: J2,
  Voce radius, zero to four backstresses (`gamma = 0` allowed), backward Euler, f64, small strain,
  isothermal, with a consistent tangent. A converged step without a derivative asks for a retry in
  the tangent functions and is unchanged in the others. `J2KinematicLaw(..., radius=, n_radius=)`
  takes any object with `radius(p, row)`; its value is tested at every evaluated point (`R <= 0`,
  `dR < 0`, a falling `R`, or `p` above `p_max` is a domain error). `ticonstit.user_law.ops` holds
  tensor operations for device code. A material-point driver runs strain, mixed and uniaxial-stress
  paths; `MaterialPoints.commit_row` refuses a trial that is not current and converged. The
  `Chaboche` carrier of the `plasticity` registry is unchanged.
- Experimental: these J2 laws run at large strain on the material point on the Hencky route
  (`ticonstit.user_law.hencky`), with `HenckyPoints`, `run_deformation_path`,
  `run_mixed_deformation_path` and `run_uniaxial_stress_hencky`. Backstresses turn with the relative
  rotation of the polar frames; the small-strain return map is unchanged in Kirchhoff stress. Laws
  declare it with the kinematics value `"hencky"`; `kinematics` must always contain `"small"`. The
  route refuses a step whose spectral decompositions lost the smallest eigenvalue (stretch ratios
  beyond about 4e3) or whose rebuilt state could not start the next step. No consistent tangent and
  no tifem route yet.
- Experimental: laws and elements from installed packages. A distribution that names a `hardening/1`
  or `local_residual/1` item in the entry-point group `numerixweave.laws`, or an `element/1` item in
  `numerixweave.elements`, adds a law or an element that tifem finds by name. A `hardening/1` law
  has 0 to 4 backstresses. `LocalResidualLaw` solves the equations of a `local_residual/1` item by
  Newton inside their bounds to 1e-12 and forms the consistent tangent (with two or more unknowns
  NW_Engine solves them); `stiffer_than_elastic: true` is refused on explicit dynamics and
  `rate_dependent: true` on quasi-statics. A package is checked before its code runs; one with a
  fault, a name offered twice and a reserved name are refused with the distribution and all
  problems, and stop no other law. `python -m ticonstit.user_law.check` checks an installed
  distribution or a folder: values, derivatives, tangent, random inputs, rotation and default
  precision; `--list` shows what is installed. It does not check that the Jacobian of a
  `local_residual/1` law is regular, nor `delta_p` and `d_eps_p`. `ElementTable` holds a checked
  element table; its arrays are read-only. Template to copy: `examples/constit/05_law_package`.
- Experimental: `PFF.elastic_damage_point.ElasticDamagePoint` returns the stress and the crack drive
  of a damaged elastic point with their derivatives.
- Experimental: `ElasticAnisotropic` takes one fixed orientation on small strain; the rotated
  stiffness serves tifem's composite boxels.

#### Performance

- Experimental: the Newton kernel, the tangent and the block kernels of the local solve of composite
  boxels are smaller, so they compile faster. The cold first launch of a composite-boxel case on a
  CPU fell from 90 to 57 s with one interface group, from 92 to 58 s with 11, and from 118 to 78 s
  for a laminate of eight materials; the two scalar block kernels take about 4 s instead of 35 s per
  local solver. Results are equal bit for bit without fast math and move in the last bits with it
  (at most about 1e-14 of the peak).

### tisolvers 0.5.0

#### Wrong results repaired

- `FGMRESSolver` stops its basis when the estimated residual meets the tolerance, as `GMRESSolver`
  does; the true residual still decides. A restart block always ran to its end, and on a singular
  consistent system the solution took an arbitrary part in the null space that no residual shows.
- `FRNCGOptimizer` computes the gradient norm on a restart step too. The step after the first one
  always had `beta = 0`, and the step after a periodic restart divided by an older gradient norm.
  `beta` is also no longer set to 0 for a squared gradient norm below `1e-14`, a cutoff that
  depended on the units of the energy. Iterates and iteration counts change, on one rank and on
  several; with the exact step on a quadratic function they are now those of the linear conjugate
  gradient method. The last digits change for f32 fields. A restart needs one reduction less.
- `PDASCGSolver` no longer depends on the units of stiffness and load. tifem runs with
  `phi_solver.type: pdas_cg` stopped with "Phi box solve did not converge", some at their first load
  step: a fixed bound ended the inner CG early when the numbers were small, and nodes with a drive
  below 1e-8 were held at the lower bound and freed about one layer per iteration. The default outer
  tolerance (`tol_pdas=None`) is relative to the load; it was 1e-6 in the units of the load, and a
  given `tol_pdas` stays absolute. The accepted field is inside its bounds exactly.
  `HybridDamageSolver` has the same default `pdas_tol`.
- `PDASCGSolver` and `PDASVISolver` decide per component on a vector layout which entries are on a
  bound. One active component held the whole point back, and the solve could report convergence away
  from the solution. Scalar layouts, which all applications use, are not affected.
- `FISTASolver`, `PDASCGSolver`, `PDASVISolver` and the hybrid end with `nonfinite` when the start,
  a bound, the right-hand side, the gradient or the residual is not finite. One NaN in the FISTA
  start gave `d = 1` everywhere with `converged=True`, a NaN in the lower bound was dropped, and a
  NaN gradient at a bound counted as a satisfied bound. FISTA also refuses a Lipschitz constant that
  is not finite. The step norm of the reduced-Schur and block Newton solvers is NaN when the step
  holds a NaN. Finite inputs give the same bits.
- The hybrid no longer skips its PDAS stage when its warm-up measured no residual. `kkt_diagnostics`
  reports NaN for the projected residuals when the gradient is not finite.
- `NewtonKrylov.solve_linearized` with the built-in finite-difference product refuses `rhs is F`
  with every Krylov method, because the product overwrites `F`. With `method="fgmres"` it evaluates
  `F(x)` at entry, where it differenced against whatever `F` held; the restart after a rejected line
  search uses `F(x)` and not the last trial residual, and a failed solve returns `F = F(x)`.
- GMRES applies every nonzero coefficient of its solution update; it skipped those of magnitude up
  to `1e-30`, and such a solve ran to `maxiter`.
- `ArcLengthSolver.step` with a first `ds` below `ds_min` returns `ds_below_min` before anything is
  written; it restored an older load factor, so the pair no longer lay on the path.
- `CoarseSpace` decides which columns are dependent on columns of unit norm. Columns in a stiff and
  in a very soft part of a body could be dropped.
- f64 fields under `default_fp=ti.f32` keep f64 in every kernel argument and local value: the
  coefficients and norms of the Krylov, nonlinear and damage solvers, the finite-difference
  coefficients of `NewtonKrylov` (products were off by about 1e-8), the small QR of FGMRES (entries
  near 1e80 overflowed), the multi-lane sums of GMRES and FGMRES, `sym_eig3` (eigenvalues 3e-8
  instead of 1e-15), the weight of `AndersonMixer`, the 6x6 block inverse and the `sqrt(2)` scaling
  of `ProjectedBlockDiagonalPreconditioner`. Results under an f64 default are the same bit for bit,
  and so are f32 fields under an f32 default, with two exceptions on CPU and CUDA: the scalars of
  the arc-length continuation and the signed compensated reduction are f64 now.

#### Behaviour changes

- `ArcLengthSolver` has acceptance guards against a corrector that converges on another branch. A
  converged attempt is refused and cut back when `|Δu| / ds` exceeds `max_step_growth` (1e2) times
  that of the previous step, and an attempt fails once `|R|` exceeds `max_residual_growth` (1e3)
  times its predictor value. A third guard, `max_measure_reversal`, is off by default because it can
  refuse steps in equilibrium. `None` switches a guard off. The largest ratios of accepted steps in
  the tests were 1.91 and 1.17; results are the same bit for bit where no guard fires.
- `krylov_restart` of `ArcLengthSolver` is no longer cut to 100, and `GMRESSolver` and
  `FGMRESSolver` accept `max_restart` above 100 (the warning above 40 stays).
- `NewtonKrylov` and `ArcLengthSolver` raise `RuntimeError` when a callback of a running solve calls
  the same solver again, before any field changes.
- `NewtonKrylov`, after a finite-difference product, leaves the state that the residual writes at
  the perturbed point; `x` and `F` are restored, also when the residual raises.
- `FGMRESSolver.solve` returns `info=2` for a NaN or infinite `rtol` or `atol`, as `GMRESSolver`
  does. A negative one is still a `ValueError`.
- `PDASCGSolver` reports `nonfinite` instead of convergence when its final residual is not finite.
  `active_frac_cap` of `FISTASolver` is a fraction of the components, not of the points. An
  iteration budget that is not an integer is refused. `finalize()` of the PDAS solvers allocates all
  fields.
- `LBFGSAdapter.solve` with `max_iters=0` returns the energy and the gradient norm of the start; it
  raised `UnboundLocalError`.
- The smoothed-aggregation hierarchy of vector operators aggregates by node on every level, with one
  coarse unknown per near-null-space mode; coarsening by scalar unknown stalled below the fine
  level. Nodes without a strong neighbour get no coarse unknowns. Iteration counts of vector
  problems change. Coarsening that stops above `max_coarse` logs the reason, and the dense coarse
  solve raises above 4000 unknowns. A V-cycle that cannot be built leaves nothing allocated.
- `galerkin_rap` and `constrain_coo` keep entries that come out zero, so an operator whose values
  change refreshes the hierarchy instead of rebuilding it; `operator_complexity` counts them. A
  tangent or product that is not finite raises `NonfiniteOperator`, which `NewtonKrylov` turns into
  a failed solve; another nonzero engine status raises `RuntimeError` instead of returning the host
  result.
- Documented as single-rank only: `LOBPCGSolver`, `BatchedLOBPCGSolver`, `ProjectedJacobi`,
  `BatchedProjectedJacobi`, `BlockOrthogonalizer`, `MixedProjectedLBFGS`, `ReducedSchurNewton`,
  `BorderedReducedSchurNewton` and `MonolithicBlockNewton`. On fields split between ranks they
  return the results of one rank without refusing.

#### New

- Whole-field operations `copy`, `fill` and `scale` in `tisolvers.utils.native_field`. A sparse
  source of `copy` leaves the other cells of the destination as they are on the reference path; the
  native path takes dense fields only and raises.
- `FISTASolver.solve` accepts `max_iter=0` and an upper bound field on a vector layout;
  `PDASCGSolver.solve` accepts `max_pdas_iter=0` and `max_cg_iter=0`. `LBFGSBoxAdapter.solve` takes
  `kkt_l2_tol` and returns the 2-norm of the residual.
- `NewtonKrylov.set_residual_failure_flags(flags, retry_flagged_trials=True)` makes the line search
  shorten a step whose trial raises a flag; the default still raises.
- `ArcLengthSolver.set_trial_constraint` takes a constraint `M(u, λ) = ds` supplied by the caller,
  for example the energy dissipated in the step, and `secant_state(x)` puts the predicted state into
  the fields for the duration of a `with` block. Spherical and linear constraints are unchanged bit
  for bit.

#### Experimental

- Experimental: `tisolvers.utils.collective.CollectiveSpace(layout, owned_mask_or_bounds, provider)`
  lets a solver run on several ranks (`space=`): sums, norms and decisions count the entries that
  each rank owns, so every rank takes the same path. `Layout.from_components` and
  `utils.layout.float_dtype` describe a field for it. A rank that passes other options, another
  method or a wrong argument, or fails before the solve, makes every rank raise the same
  `CollectiveFailure`. Solves without a space keep their bits. It is taken by
    - CG, PCG, BiCGSTAB, MINRES, GMRES, `GMRESSolverFused`, `GMRESSolverFusedV2` and `FGMRESSolver`,
      with a preconditioner whose apply is pointwise (identity, diagonal, block Jacobi) or that
      declares `COLLECTIVE_APPLY` (and, with ghosts, `EXCHANGES_GHOSTS`); MINRES takes none;
    - `NewtonKrylov` in f64, with every inner Krylov method; no preconditioner, a pointwise one, or
      one that declares both `COLLECTIVE_APPLY` and `EXCHANGES_GHOSTS` (none with MINRES); and
      `solve_linearized` with a user product; a direct `step()`, another inner solver,
      `masked_apply`, a nonmonotone window and adaptive `c1` are refused by name.
      `reevaluate_before_retry=True` evaluates the residual at the base iterate before a retry;
    - `FISTASolver`, `PDASCGSolver`, `PDASVISolver` and `HybridDamageSolver`; with `global_index`
      their pseudo-random vectors are those of the serial solve;
    - `FRNCGOptimizer`, `LBFGSAdapter` and `LBFGSBoxAdapter`, with the history on the host;
    - `AndersonMixer`, `TensorAndersonMixer`, `SafeguardedAndersonFixedPoint`, and
      `BoundTrustRegion` on `TaichiEnergyBlockVector`s built with `collective=`; no application uses
      these yet. On one rank too, the mixers refuse an argument that is not a Taichi field of their
      shape, and the trust region stops with `energy_resolution_limit` when the energy resolution is
      NaN.

  On a space, a field whose float type is not the solver's is refused, and direct calls of the
  diagnostics and masked products start with an agreement of the ranks.
- Experimental: `PieceCoarseSpace` with `PieceDeflatedPreconditioner`, a coarse correction for
  several ranks with the six rigid-body modes of each rank's piece on top of block Jacobi or the
  diagonal. On a clamped elastic cube of 36 x 36 x 36 HEX8 elements PCG needs 291, 232 and 188
  iterations on 2, 4 and 8 emulated ranks instead of 406. While the operator is not positive on the
  coarse space it applies its base alone, with a warning.
- Experimental: `SparseDirectSolver`, a sparse LU of an assembled matrix on one rank: Taichi's
  solver on the CPU, and cuDSS through NW_Engine on CUDA, where the values can stay on the device
  (`set_device_source`). It analyses the pattern once, never uses factors that may not match the
  matrix, and by default checks the stored solution against the operator; an uncertified solution is
  `info = 5`. `solve(b, x)` refuses `b is x`. `NewtonKrylov` and `ArcLengthSolver` take it through
  `linear_solver=` (`method="direct"`).
- Experimental: `ArcLengthSolver(line_search=CorrectorLineSearch(...))` backtracks the bordered
  corrector, with a detector of cycles (`engage="on_cycle"` takes full steps until a cycle shows),
  and `krylov_restart_max` doubles the restart of a tangent solve that stops at its iteration limit.
- Experimental: `StepTransaction` (`begin`, `begin_attempt(ds)`, `check`, `commit`, `rollback`) lets
  an application undo its own state with a refused step of `ArcLengthSolver`, and `PathRecorder`
  finds limit and turning points.
- Experimental: `BlockLayout`, `BlockVector`, `BlockOperator` and `BoundedBlockNewton` solve systems
  of several fields of which some have bounds. A state is accepted by its residual alone, relative
  to the residual at the start with the new prescribed values; `residual_norms` measures the result
  of any method in the same way. `BlockFallback` goes on with staggered passes when the coupled
  solve fails, and `field_solver=` factorises one field in such a pass.

#### Performance

- A finite-difference Jacobian product of `NewtonKrylov` costs one residual evaluation with every
  Krylov method; all but FGMRES evaluated `F(x)` again in each product. The iterates do not change
  when the residual is reproducible bit for bit. The solver holds one work vector less.

### tiprpo 0.7.0

#### Wrong results repaired

- SPR recovery: the cell array of a field is `<name>_cell_spr`, without the ending `_gp` of the
  field's name (`stress_gp` gives `stress_cell_spr`). Where that name is taken, the whole name is
  used (`stress_gp_cell_spr`), then a number is added. For a field whose name has no `_gp`, such as
  `stress` or `p`, the recovered value replaced the cell average under the same name. SPR on a mesh
  of one element no longer writes past the end of an array.
- SPR recovery of order `Quadratic`, the default of `VTUAssembler` and `tifem-to-vtu` since the
  first release: the `*_cell_spr` arrays were wrong in elements at the surface of the mesh, and with
  8-point HEX20 elements also inside it. The integration points around such a node do not determine
  a quadratic fit, and the result was round-off noise: on a regular HEX8 mesh a field that is 1
  everywhere came back wrong by up to 0.56 at nodes and 0.10 in `*_cell_spr` on the CPU, 1.15 and
  0.23 on CUDA. Such a node now gets the linear fit, or the weighted mean of its points where these
  do not determine a linear fit. The default order is now `Linear`; `--spr-order Quadratic` or
  `SPR_order="Quadratic"` selects the other. Convert the dumps again. In files of the first public
  beta the array of a field without `_gp` in its name, such as `stress`, holds the smoothed value
  and is wrong in the same way (see the entry above). The simulations and the plain cell averages
  are not affected.
- `FastDumpManager`: a failed write, for example on a full disk, stops the run, and `manifest.json`
  lists a step only when all its files are written; a new run printed the error and listed the step.
- The point cloud `*_gp.vtu` puts every value at its own integration point (all points of an element
  were at its centre) and writes element and point numbers as integers (they were declared as
  floating-point numbers and read back as nonsense).

#### Behaviour changes

- `VTUAssembler` reads `nverts` and `nGP` from the dump and raises when one is missing. Only `nGP`
  may be missing, in an old dump of 8-node hexahedra, which converts with 8 points and a warning.
  `FastDumpManager.write_mesh_once` without cell types assumes a hexahedron for 8 and 20 nodes only.
- A composite-boxel pair element whose side falls in two pieces (a ply thinner than the element, or
  two boundaries in one element) is refused with the block named; it was fitted with one plane.

#### New

- `FastDumpManager(keep=...)` keeps folders of the given names when it clears an old dump, and a
  resumed run keeps the dump in its folder.

#### Experimental

- Experimental: composite-boxel geometry from body labels with any number of phases (format version
  2): `composite_boxel_geometry(..., body_phase=[...])` takes an image of body (ply) ids and the
  phase of each body, so a laminate can have more than four materials and two touching plies of one
  material meet at a pair element. The file stores the pair table of the phases that occur and the
  two bodies of every pair element. Limits, refused by name: `MAX_PHASES` 32767 and body ids up to
  `2**31 - 2`. Two bodies that touch on an element face without a pair element between them are
  refused unless `allow_face_bonds=` names them. New methods `pair_region`, `multiphase_region`,
  `phase_pair`, `pair_code_of_region` and `phase_fraction_matrix` answer for both versions. Without
  `body_phase` the file is version 1, byte for byte as before.

### tidist 0.2.0

The whole package is experimental.

- Experimental: `tidist.layout` and `tidist.field.DistributedField` describe a field on one rank and
  refresh its ghosts or sum them into their owners. A layout that would pass 32-bit indices is
  refused when it is made. `prepare_assembly` promises an exchange before local work that can fail,
  so that a rank that fails can let its peers finish and every rank raises the same error; an
  exception inside an exchange ends the job. `check_host` checks a host array without communicating.
  `tidist.requirements.CapabilityRequirements` compares what the ranks declare before anything is
  allocated.
- Experimental: `ctx.schedules.redistribution` (`tidist.redistribution`) moves a whole grid between
  two box decompositions, for example from x slabs to y slabs and back, with bounded staging.
- Experimental: `allreduce_device` reduces up to 128 lanes in place on every transport. On `nccl`,
  and on `nccl_native` with NW_Engine 0.2, they stay on the GPU; `order="rank"` gives the bits of
  the host fold on every rank, except for lanes with a subnormal value. Contexts on these transports
  keep `reduce_lanes` and `reduce_scalars` on the device. `python -m tidist.selftest --suite
  allreduce` checks it.
- Experimental: the run records of tifem, tifft and tipf have a key `reductions`, `device` or
  `host`: where the sums of the solvers run.
- Experimental: `tidist.checkpoint`, a checkpoint format for runs on several ranks: one file per
  rank with checksums, and a manifest written after every rank has written its file. A stopped
  writer leaves the earlier checkpoints usable. A run that goes on writing in the folder it
  restarted from, and a new run in a used folder, set the checkpoints they find aside under another
  name.
- Experimental: the `nccl` transport refuses at its start, on every rank, two ranks on one GPU and
  an engine whose stream it cannot follow. The `host` transport no longer takes ranks of `torchrun`
  inside `srun` for an MPI launch; the start failed with "MPI size is 1 but the environment says 2".
  A rank without room for its staging buffers makes every rank fail; the others waited before.
- Closing the gloo transport no longer hangs now and then on a busy host. A gloo thread that lagged
  behind could free the arrays of an earlier collective while the transport was being closed, and
  both waited for each other. The arrays now stay referenced until gloo has released them.
- Experimental: faster exchanges. Host collectives over gloo send small objects in one gather
  instead of two (all ranks need the same version of tidist); the MPI transport sleeps at most a
  tenth of the time it has waited and at most 10 ms, where a late rank cost its peers up to 10 ms;
  `nccl_native` notices the end of a transfer without a sleep and reads the lanes of its host route
  once.

### nw-capabilities 0.3.0

#### Behaviour changes

- A document that an application refuses is no longer reported as a broken installation. A missing
  input file, an invalid field or an unsupported backend made `normalize`, `render`, run preparation
  and `POST /api/runs` answer HTTP 503, dropped the reason and marked the application as degraded
  until the service restarted. The answer is HTTP 422 `document_refused` or `run_refused` with the
  field and the provider's diagnostics, and the application stays available. Providers raise
  `nw_capabilities.provider.DocumentRefusedError`. A NaN or infinity in a document is refused at
  parsing. A failure of an application no longer stays on record: the next call that succeeds clears
  it.
- Run preparation reads the mesh and every other file a case names, next to the case file, and has a
  limit of its own, 120 s. The voxel files of `physics.damage.initial_damage` in tifem and tifft,
  and the label image and pair files of a composite-boxel microstructure in tifft, were skipped: a
  missing one was found by the run, and a relative path was looked up in the run's directory.
  `normalize` lists all of them in `resource_resolutions`.
- Stopping a run always ends. The guard process of a run (Linux, macOS) died on the first SIGTERM, a
  service killed during a cancellation left the run behind, and the service could wait for output
  without a bound. A run whose output stays open after the kill ends as failed with the reason
  `cleanup_incomplete`. The exit code of a run is that of the program: a program killed by signal 9
  reports -9, not 247. A run does not start when its client has gone while it was prepared.
- An artifact path with a NUL, or one that is a loop of symbolic links, is rejected like any other
  bad path; it stopped the reading of the output. With allowed folders, a path with `..` is accepted
  when it leads to a place inside them.
- A malformed body of `POST /api/runs` answers an `ErrorEnvelope` with pointers into the options or
  the document.

#### New

- Service protocol 1.4.0. Clients and services of 1.0 keep working; NumerixWeave Studio needs a new
  copy of `openapi-v1.json` to use the new parts, which are:
    - `GET /api/apps/{app_id}/run-options` and `options` of `POST /api/runs`: the backend, the
      number of processes, the launcher and the GPUs, with a reason for each one that is not
      available (tifem `cpu`, `cuda`, `vulkan`; tipf also `metal`, experimental). A start on a GPU
      that another run of the same service uses answers 422 `run_option_unavailable`; a run that
      does not say which GPUs it uses counts as using all of them, and programs outside the service
      are not seen. A provider opts in with `run_options()`; without options everything works as
      before. A log event can carry the `rank` that wrote it;
    - questions on an authoring page, the answers that lead to a workflow, and the groups `identity`
      and `starting_values` that turn an existing document into a workflow; `GET
      /api/apps/{app_id}/workflows`;
    - `POST /api/apps/{app_id}/documents/check`, which says whether a case can run: structure,
      support states, input files and run preparation. It warns about studies that are not in
      `supported_studies.json`, which lists the verified setups of the demonstration cases;
    - a `label` for each application in `GET /api/apps`, and `allowed_roots` in `GET /api/system`.
- An AI assistant can look up what the applications offer, check a case, write one and read its
  results; a person runs it. `numerixweave-capabilities mcp --root <folder>` (extra `mcp`) serves
  the tools over MCP, and the same tools are commands: `apps`, `describe`, `check`, `inspect`,
  `new`, `patch`, `workflow`, `freeze`, `results`. They read only from the folders that the user
  lists in `~/.config/numerixweave/case-folders.txt` and from the demonstration cases, and write
  only below `--root`. `freeze` writes the canonical case with a lock file that holds the hash of
  every input and the version and file hash of every NumerixWeave package, and `start_folder`, the
  folder of `--start-in` when the case has input files. `numerixweave-capabilities run <lock file>`
  looks for the inputs in the same folders, compares, names differences, and starts after a
  confirmation typed in a terminal. `workflow` sets the physics of a case from the answers of the
  guided setup. Only the engineer adds `allow_experimental`. `guard` is a Claude Code hook that
  keeps an assistant with a shell from starting runs; `guide` prints the working rules. `--start-in
  FOLDER` names the folder in which input files are looked up that are not beside the case, with a
  warning that names both places. SIGTERM and SIGHUP end the server together with its processes. See
  `docs/capabilities/assistant.md`.
- `serve --allowed-root FOLDER` lets a client open cases by absolute path in the named folders;
  inputs that lead outside are refused as `path_outside_allowed_root`.
- `serve --exit-on-stdin-eof` ties the service to its client: when the pipe ends, also by a crash,
  the service stops its runs and exits, and a lost event stream no longer cancels a run. After
  SIGTERM the service waits at most 1 s for open requests.
- `RunSpec.lifeline` and `python -m nw_capabilities.rank_guard` end every rank of a launcher that
  starts sessions of its own, on Linux and macOS. `ResourceLimits.terminate_grace_seconds` sets the
  time between SIGTERM and SIGKILL (at most 30 s, default 1 s).

#### Performance

- Each application runs in one long-lived process, so its import is paid once. On a 4-core Linux
  machine, parsing and evaluating a document takes about 0.02 s after the first call; it took 7.2 s
  for tifft, 3.9 s for tifem and 0.8 s for tipf. An idle process keeps its memory: about 590, 290
  and 50 MB. The import has a limit of its own, 120 s; the 10 s limit covers the call alone. The
  service reads the environment (`TI_BACKEND`) and working directory when a process starts. A slow
  application no longer holds up requests to the others.
- Runs of the service and of `numerixweave-capabilities run` keep their compiled kernels in the
  user's cache folder, so a later run of the same case starts faster. The `TI_OFFLINE_CACHE*`
  variables of the service apply to its runs; `NW_KEEP_KERNELS=0` switches this off.

### Demos and tools

- fem/04 and fem/04b: the round-bar mesh has the semicircular notch at z = 10 that its generator
  describes: radius 2.5 mm there, continuous at z = 7.5 and 12.5. It had the full radius of 5 mm in
  the notch plane and two grooves beside it down to 3.40 mm. The layer count is a multiple of 8, and
  the mesh goes from 60 to 64 layers (44,480 HEX8). `h_mm` caps the element size, and a
  cross-section that gmsh leaves with triangles is refused. The READMEs of these demos now give the load
  curve, the failure sequence and the void fractions on the new mesh with the present code (#1439). fem/04b now uses `update_flag: implicit`.
  `gmsh_options` of one generator call no longer carry over to the next.
- `tools/gen_all_meshes.py` no longer reports the meshes of fem/02 and fem/04 as failed on x86-64.
  gmsh builds their unstructured cross-sections differently on different processors, with other
  elements and node numbers. `examples/meshes.json` marks the two with `processor_dependent`: outside
  arm64 the tool keeps such a mesh, says that it is not the reference mesh and exits with 0. The
  results in the READMEs come from the reference mesh, so expect small differences.
- fem/04: `output.frequency` is 3000 instead of 20. The run takes about 276,000 steps, not 3000 as
  its README said, and would have written about 250 GB; it writes about 140 dumps.
- fem/12: the shear fracture energy `Gc` is 1.1e4 instead of 1.6e4 J/m². The demo aims at a shear
  band at an equivalent plastic strain of about 0.31. The old value was chosen with a phase-field
  tangent that was zero at a damage of 1; with the exact tangent it gave 0.42 to 0.44. The new one
  gives 0.29 to 0.31, at 5.55 us instead of 6.65 us, from runs at seven values of `Gc` (table in the
  README). Every result of the demo changes: the run to 100 us takes 12256 steps and erodes 1475
  elements by 99 us. `variants/hex20_contact` takes the same `Gc` without a calibration of its own.
  `refined_config.yaml` keeps 4e3: there damage jumps to full in the step in which it starts, so
  `Gc` cannot place the band. With `mode: compression_only` the demo takes 13.5 times as many steps,
  because eroded elements that stay flatten against the wall and shorten the stable step.
- fem/22: the ply stiffness follows from the ply constants that the demo lists. G12 and G23 were in
  each other's row (the rows of `C_voigt` run 11, 22, 33, 12, 13, 23), so the plies sheared in their
  plane with 3.0 GPa and not with 4.5 GPa, and the other terms belonged to a ply with E1 = 141.5
  GPa, E2 = 9.5 GPa, nu12 = 0.25 and nu23 = 0.40, not to the listed 140, 9, 0.30 and 0.45. The
  stress along the load at the end changes from 142.1 to 140.8 MPa in the 0° ply, from 26.9 to 27.4
  in the 45° ply, from 9.1 to 8.6 in the 90° ply and from 19.5 to 21.5 in the -45° ply. The README
  gave the strain and two ply stresses a hundred times too small: they are 0.1 %, 140 MPa and 9 MPa.
- fem/26 has a config for several GPUs, `config_3d_ranks.yaml`.
- Experimental: new demos fem/29 (short-beam shear) and fem/30 (curved beam in four-point bending),
  delamination between rollers with `control.type: dissipation` and `linear_solver: direct`.
  `config_indirect.yaml` keeps the indirect control. Demo 29 snaps back from its peak of 3027 N to
  0.75 of it; with the indirect control it stalls at the peak. Demo 30 goes from 295.7 N to 0.79 of
  it, and its pre-cracked case, with a support pitch of 0.25 mm, to a travel of 0.65 mm with viscous
  damage; its 136.993 N at 10.67 µJ is a regression value of this mesh and route, not a reference.
  `run.py --control roller_travel|point|interface_mean` picks the control; `--support-subdivisions`
  and `--load-subdivisions` of the mesh generator of demo 30 refine the roller tracks.
  `run_info.json` lists every failed attempt with its reason.
- Experimental: new demo fem/31, a cube under cyclic load with the `Chaboche` law, explicit and
  quasi-static.
- `tools/demo_vv.py` runs fem/29 and fem/30 on the CPU and on CUDA. A CUDA run whose solver is
  missing is recorded as `blocked` with the reason, and a demo that runs on fewer hosts must say
  why.

## 2026-12-12: first public beta (`public-beta-2026.12`)

- Licence: every NumerixWeave package (the libraries, the applications and the
  `numerixweave-engine` bundle) is now released under the GNU Lesser General
  Public License, version 3 only (LGPL-3.0-only), instead of MIT. Programs that
  use the packages, open or closed, may do so under their own terms; changes to
  the packages themselves that are distributed must stay under the LGPL. Each
  LICENSE file holds the LGPL text followed by the GPL version 3 text it builds
  on. Contributions are accepted under the same terms.
- Experimental: tifem `optimization.native_gtn_tangent_store` and
  `optimization.native_generalized_gtn_lu` (each needs `allow_experimental: true`), both off by
  default and independent. The first makes the classical GTN integrators' total-Lagrangian
  tangent store (rotation and pull-back of the 6x6 tangent) use the NW_Engine Mandel transform
  on every backend and dtype the engine provides, not only on CUDA f64; the Plastic and
  PF_Plastic stores are unaffected. The second makes the generalized GTN return's 9x9 LU (the
  local Newton and the exact tangent's solves) use the engine `solvers.lu_factor` and
  `solvers.lu_solve` (capabilities version 7 or later); the generalized tangent store has no
  engine path and is unchanged. The `_nw_engine` path override takes precedence over both; an
  engine without the operation falls back to the reference. Results agree with the reference
  to rounding, not bit for bit. Measured on one GB10, f64, native over reference: classical
  GTN 0.83 on CUDA and 0.81 on the CPU at 262,144 points, first launch 0.9 s against 2.5 s;
  generalized GTN 0.82 on CUDA at 262,144 points but 1.16 at 4,096 points and 1.09 on the CPU,
  so the generalized path is slower on small fields and on the CPU. Neither has run on an A100
  or on x86_64. ticonstit: `native_tensor.selected_path` and `tensor4_transform_mandel` take
  a user opt-in; `GeneralizedGTNReturn` takes `native_lu9` (default `False`), and
  `lu9_factor` / `lu9_solve` an `opt_in` argument.
- Experimental: tifft `optimization.cache_cohesive_jump_inverses` (needs
  `allow_experimental: true`; `SimData(cache_cohesive_jump_inverses=True)`), off by default.
  The smeared-cohesive tangents of composite pair boxels and yarn planes can read stored
  jump-solve inverses (six values per symmetric inverse; 48 bytes per cohesive voxel in f64,
  96 with a fiber plane) instead of inverting a 3 by 3 system per voxel in every Krylov
  application. The values are rebuilt at the first application after each residual
  evaluation or cohesive history update. It is not qualified as a default: a nine-value
  layout was measured slower than recomputation on a GB10 in f64 (1.2 to 2.2 times the time
  at one application per build, 0.9 to 1.65 at fifty), and the six-value layout has not been
  timed. ticonstit adds the module `CompositeCohesiveJumpInverse` with the packed inverses
  and their application.
- Experimental: tifem `mesh.hourglass_tangent: factored` (needs `allow_experimental: true`) applies the tangent of the one-point HEX8 hourglass
  stabilisation matrix-free, as `H (A (H^T u))`, instead of folding `K_h` into the stored
  element tangent. The default `assembled` is unchanged. It covers small-strain
  elasticity with an implicit analysis: the scalar and block Jacobi diagonals and the
  `hp_multigrid` matrix take their `K_h` part from the factors, and the operator equals the
  assembled one to round-off. Total Lagrangian, plastic materials and explicit dynamics are
  refused. It is not qualified as a default: on a GB10 in f64 it was faster than the assembled
  form when a tangent is applied a few times (0.25 to 0.54 of its time at one application per
  assembly on CUDA) and slower at many (0.77 to 1.04 at 50 on CUDA, 1.17 to 1.26 on the CPU),
  and its first launch is slower. The small-strain operator assembles its tangent once and
  reuses it, so the factored form is expected to be slower on this route. It still needs the measured number of Krylov applications
  per tangent assembly on real decks, and the total-Lagrangian route.
- tifem removed the deprecated, unreachable `SinglePhysicsStrategy`.
- tifem and ticonstit use the engine’s native Mandel transform for CUDA f64 TL tangent stores.
- ticonstit: `utils.math_utils.R4_contract_R2`, `CompositeBoxelMandel.acoustic_mandel_ti` and
  `mandel_to_pattern2_ti` can run the NW_Engine inline tensor helpers
  (`tensors.flat81_to_t4` + `tensor4_apply`, `tensors.acoustic`, `tensors.mandel_to_voigt`,
  capabilities version 10 or later). The path is chosen when the kernel is compiled; no
  (dtype, backend) pair is qualified, so results and compiled code stay those of the Taichi
  reference unless the native path is forced for tests or measurements.
- ticonstit: `utils.tensor_spectral` adds `spd_log_nw`, `spd_exp_nw`, `dlog_spd_nw` and
  `spd_log_dlog_nw`, which use the NW_Engine `ti.nw.spectral` helpers (capabilities version 18
  or later). They have the layouts of `spd_log`, `spd_exp` and `dlog_spd`. The
  `HenckyAssociativePlasticity` brick can use them, and its tangent entries then take
  `ln be^tr` and its derivative from a single eigen-decomposition. No (dtype, backend) pair
  is qualified, so the Taichi reference stays the default.
- ticonstit, experimental: the `HenckyAssociativePlasticity` brick can compute its PK1
  tangent chain (from the converged 6x6 operator through the log derivative, the geometric
  term and the push by `F^-1` to `dP/dF`) with the NW_Engine inline tensor helpers
  (`ti.nw.tensors`, capabilities version 19 or later), behind the switch
  `use_native_tangent_chain` of `ticonstit.bricks.hencky_anisotropic`, independent of the
  spectral switch above. The path is chosen when the kernel is compiled; older engines keep
  the reference. Opt-in and off by default: the set `HENCKY_TANGENT_CHAIN_QUALIFIED` is
  empty, so results and compiled code stay those of the reference. On, stress and tangent
  agree with the reference to rounding. Measured on one GB10 in f64 only: warm time 0.63 to
  0.79 of the reference on CUDA and 0.66 to 0.74 on the CPU, first launch slightly shorter
  on both; not yet run on an A100 or on x86_64.
- ticonstit: `utils.tensor_spectral` adds `positive_part_split_nw` and `principal_values_nw`
  on `ti.nw.spectral` (capabilities version 18 or later), with their own switch
  `use_native_spectral_damage`. `PFF.ElasticSpectralDamage` can take the positive strain,
  its tangent and the energies from one decomposition, with the reference's coefficient
  rule; `PFF.StrainEnergyDecomposition` can take its principal strains from the engine. No
  (dtype, backend) pair is qualified, so the Taichi reference stays the default.
- ticonstit: in f32, `MechBase.calculate_principal_strains` and `calculate_principal_stresses`
  take the principal values and directions from the engine's symmetric eigen-solver
  (`ti.nw.spectral.sym_eig3`, capabilities version 18 or later), because upstream `ti.sym_eig`
  can return non-finite values near isotropy in f32; on that path non-finite input gives NaN.
  In f64 they keep `ti.sym_eig`, which is accurate there and faster; setting
  the flag `PRINCIPAL_EIG_ENGINE_IN_F64 = True` of the module `ticonstit.MechBase` selects the engine solver in f64
  too. Older engines use `ti.sym_eig` throughout. The values-only forms
  `calculate_principal_strain_values` and `calculate_principal_stress_values` follow the same
  rule and return the principal values alone; the spectral split of `SEdecomposition` uses
  them.
- ticonstit: `CompositeLocalCZM_ti` adds the opt-in module flag `FACTOR_REUSE` (default
  `False`), read when a `LocalCZMDeviceSolver` is constructed and reported by its
  `factor_reuse` attribute. With scalar constituent laws, a `solve` that requests the tangent
  or the drive derivative has its Newton kernel store the LU of the 6x6 `g_q` at the state it
  returns, and the drive derivative and the condensed tangent of that same `solve`
  back-substitute with that factor instead of assembling and eliminating `g_q` again. A
  `solve` that requests neither compiles and runs the flag-off Newton kernel and stores no
  factor. `schur_sensitivity` factors `g_q` once for its two solves (it still assembles `g_q`
  from the current inputs). The pivot rule, the zero-pivot test and the status
  codes are those of the reference elimination; results agree to round-off. Solvers with a
  split law ignore the flag. `allocate_device_blocks` takes `factor_reuse` and
  `LocalCZMDeviceBlocks` gains the optional factor fields. With the flag off, results are
  unchanged.
- ticonstit: `bricks.dense7` adds `lu7_factor`, `lu7_solve` and `lu7_solve_multi6`, the
  factor and the solves of `solve7` as separate inline functions with the same equilibration,
  pivot rule and acceptance test. The knot-aware return of `AssociativeAnisotropicPlasticity`
  can use them: with the flag `KNOT_TANGENT_FACTOR_REUSE = True` of the module
  `ticonstit.bricks.anisotropic_plasticity`, set before the kernel is compiled, the final
  plastic sub-step solves its six tangent columns with the factor of the fraction-slope solve
  instead of factoring the same matrix again. Off by default, and then results and compiled
  code are unchanged. On, results agree to rounding. It is not qualified as a default: on a
  GB10 in f64 it runs in the same time as the default on CUDA and on CPU, because the 7x7
  solves are a few percent of the kernel; it still needs a caller where the tangent solves
  are a larger share, and checks on an A100 and on x86_64.
- tisolvers: `utils.eig3` adds `sym_eig3_nw` (the layout of `sym_eig3`) and
  `sym_invsqrt3_nw`, which use the NW_Engine `ti.nw.spectral` helpers (capabilities version
  18 or later). The 3x3 f64 block scaling of `ChebyshevJacobi` and the block-Gershgorin
  bound of the V-cycle's block smoother can form `G^-1/2` from one engine decomposition,
  with the same regularisation and eigenvalue floor. The path is chosen when the kernel is
  compiled; no (dtype, backend) pair is qualified, so the Taichi reference stays the
  default.
- ticonstit: `criteria.yld_common` can take the eigenvalues and the eigenvalue gap of Yld2004
  and Yld2011 from the NW_Engine ports of its own solver and gap rule
  (`ti.nw.spectral.sym_eigvals3_scaled_jacobi`, `eig3_min_normalized_gap`, capabilities
  version 18 or later), behind the switch `use_native_yld_spectral`. Opt-in and off by
  default: on a GB10 in f64 the results are bit-identical to the reference and the first
  launch is shorter, but the warm running time is 1.23 to 1.33 times the reference on CUDA
  and 1.03 to 1.43 times on the CPU. It becomes a default only once it runs no slower than the
  reference and the same checks pass on an A100 and on x86_64.

- Experimental: tifem `mesh.cohesive_tangent: matrix_free` keeps the cohesive interface
  tangent as one 3x3 modulus per integration point (`9*nGP` values per element instead of
  the `(6*nface)^2` of the dense element matrix), refreshed at every operator update.
  `MechanicalOperatorPartial` applies it to a vector and forms the preconditioner diagonal
  from it; results agree with the assembled form to round-off. `CohesiveInterface` takes
  `tangent="matrix_free"`; its `Ktangent` and `Calc_Element_Stiffness_Cohesive` then raise.
  The default `assembled` is unchanged.

- tisolvers merged the restarted left-preconditioned GMRES implementations.
  `GMRESSolver` adds `reorth_policy` to select a conditional (`dgks`) or unconditional
  (`always`) second pass when reorthogonalization is enabled.
  `GMRESSolverFused` and `GMRESSolverFusedV2` keep restart 30 and unconditional
  reorthogonalization. Their small-solve backends default to `host` and `auto`,
  respectively. Both now honor compensated Arnoldi reductions in Kahan mode
  and scale the inner absolute tolerance to the preconditioned residual.
  `GMRESSolverFused(use_two_phase=True)` now forces Kahan for every reduction,
  overriding an explicit `reduction_mode="pairwise"` that previously selected
  pairwise `norm2`. The transfer guard reports `GMRESSolverFused` solves under
  `gmres_fused`.
  The default GMRES path retains its CPU arithmetic and transfer counts.
  The presets can round differently, especially for f32 device solves using f64
  Givens rotations. With the device small solve, FusedV2 now returns one status
  per Arnoldi step, down from two scalar reads, plus the restart correction.
- tisolvers removed the experimental `tisolvers.linear.gmres_fast.GMRESSolverFast`.
  Use `tisolvers.linear.GMRESSolver` for restarted GMRES.

- The beta uses NW_Engine (`nw-engine`) through `numerixweave-engine`. The stock
  `numerixweave` bundle and the members’ `taichi` extras have been removed.

- Docs: tifem F-bar page states that `fbar_jbar: centroid` (the default) passes the patch test only on parallelepiped cells (residual 4.8e-3 on a distorted 3x3x3 block, against 7e-16 for `volume_average`); the hourglass-control page no longer calls the explicit phase-field EOS route open and states why total-Lagrangian plasticity stays refused. Text only.
- ticonstit: removed `UniPF_Frac.phase_coeffs_viscous`. It never compiled (a return inside a runtime `if`) and nothing called it. The viscous phase-field route of tifft (`solver.damage.viscosity`, through `phase_tangent_coeffs_visc`) is unchanged.
- Docs: the `eta_d` phase-field parameter is described as what it does. No solver applies it as a
  viscous regularization (tifem route admission only, tifft nothing); damage viscosity is
  `physics.damage.pf_viscosity` in tifem and `solver.damage.viscosity` in tifft. Description text
  only: keys, defaults, validation and results are unchanged.
### Changed: a failed implicit step with cut-back off stops the run (apps/tifem)

- With `solver.time.cutback.enabled: false`, a quasi-static, implicit-dynamic or transient
  thermo-mechanical (implicit-dynamic mechanics) step whose Newton solve failed used to be
  logged and the run went on from its uncommitted trial state. It now raises a `RuntimeError`
  that names the step, its time and dt, the Newton status and reason (the local return failure
  of a single-material step, the phase-field failure of a strict history step), and says that
  cut-back can be enabled. Nothing of the
  step is committed. A 'stagnated' Newton solve is unchanged: kept and committed. With
  cut-back on, a failed step is cut back as before.

### Fixed: the phase-field box solve on main's routes (apps/tifem, libs/tisolvers)

- The `damage_solver` approach of `PFFSubSolver` (the phase-field-only route and the coupled
  staggered route) handed the box solver the load `-R(Phi)`, which is right only at `Phi = 0`.
  It now runs the constrained path of `solve_phase_field` with `b = A Phi - R(Phi)`, the load the
  quasi-static and single-mode staggered routes already used. From a damaged start field the
  result changes; from `Phi = 0` it does not. The operator is now assembled before the solve on
  this route too.
- Prescribed phase values (`phase_field` Dirichlet conditions) are held in `Phi` before the
  phase operator is assembled, so the first tangent and residual are formed at the values the
  solve keeps there.
- A phase-field solve that fails (the box solve and its retry, the history CG, the change
  check) restores `Phi` to its entry value, undoing the seed and the prescribed hold. The box
  solve's retry starts from the same seeded field as the first attempt, not from the unseeded
  entry field. `PFFSubSolver.step` restores the live `Phi` and `History` when the history update,
  the solve or the irreversibility projection fails.
- `PFFSubSolver.swap_state` commits `History` into `History0` with `Phi` on the history route.
  On the phase-field-only route `History0` stayed at its initial value, so `H = max(H0, drive)`
  could fall between steps.
- The phase-field sub-solver reports the box solver's actual iterations: the hybrid's
  `fista_iterations + pdas_iterations`, both attempts when the solve is retried, and zero when
  the solver did none. `HybridDamageSolver.solve` resets its stage counts and times at the start
  of every solve; a solve that skipped the PDAS stage reported the PDAS iterations of the call
  before it.
- Bounded L-BFGS (`LBFGSBoxAdapter`) reports `nonfinite`, not `budget`, when the energy or
  gradient at the last iterate is not finite at the iteration cap. With
  `stop_on_nonfinite_trial=True` a non-finite trial energy ends the solve `nonfinite` instead of
  halving the step. The default (off) leaves existing callers unchanged.

### Changed: automatic cuFFT selection for qualified FP64 CUDA runs (apps/tifft)

- The tensor FFT backend default changes from `pytorch` to `auto`. The mechanical
  and phase-field backend defaults change from `legacy` to `auto`. Dumped configs
  show `auto` for all three defaults. The shipped demos explicitly set
  `backend: pytorch` and keep using Torch.
- Qualified FP64 CUDA runs use direct cuFFT for the tensor FFT and eligible field
  routes, including strain-Galerkin mechanical RHS and Krylov actions, reference
  Green and variational energy projections, displacement J-FFT stencils and Green
  preconditioners, and phase-field operators. Results can differ from Torch at
  round-off level. The manifest reports `fft_backend: cufft` in place of
  `fft_backend: pytorch` and records the selection reason. When a field projector
  runs, it also records stream ordering. `NW_TIFFT_CUFFT_FENCE=1` forces fences.
- When CUDA or its libraries are unavailable, automatic selection falls back to
  Torch and explicit cuFFT requests fail. FP32 defaults to Torch and explicit
  FP32 cuFFT tensor or field routes require experimental opt-in.
- All 61 reference cases passed on NW Engine on GB10 and A100 with and without
  fences. Across the qualified workloads, whole steps ran 1.7–2.8× faster than
  Torch. At 128³ on A100, device memory was about 9% higher (3,580 versus
  3,286 MiB above baseline).

### Fixed: tipf refuses a KKS concentration outside [0, 1] (apps/tipf)

- Experimental: tipf `solver.implicit.concentration_update: linearly_implicit` is demoted from
  stable to experimental and now needs `allow_experimental: true`. Measured on the 2-D KKS test
  case it is reliable up to about 20 times the explicit limit `dt_c`; above that the
  concentration leaves `[0, 1]` within a few steps, which the new range check stops (see the
  entry below). `explicit` and `subcycled` are unchanged.
- The state check that `ExplicitFDStrategy` and `ImplicitFDStrategy` run after every KKS step
  (and the x-slab step boundary) now also refuses a finite `c` outside `[0, 1]`, naming it
  `c outside [0, 1]`; the concentration sub-cycle retries such a sub-cycle. The bounded
  partition Newton keeps the state finite past the explicit limit, so before this a run could
  continue with meaningless concentrations: `concentration_update: linearly_implicit` at
  `100·dt_c` on the test fixture reached `c = -0.019` after five steps without an error.
  Runs whose `c` stays in `[0, 1]` are unchanged bit for bit. `KKSModel.dt_c` is now
  documented as a sufficient bound (the compact stencils are stable to `1.5·dt_c` in 2-D and
  `2.25·dt_c` in 3-D); its value is unchanged.

### Fixed: rate-dependent local returns converge at explicit time steps (libs/ticonstit)

- The implicit `GTN_Uni` return with a rate-dependent matrix lagged the matrix rate one
  iterate and left `d sigma_bar/d(dEp, dEq)` out of its Newton matrix. That fixed-point
  iteration contracts only while `(d sigma_bar/d edot) / (3 mu dt)` stays below about 1, so at
  `dt <= 1e-6 s` it failed for every rate law, even at `C = 1e-3`: in a sweep over overstress
  (1e-5 to 3 times yield) and `dt` (1e-9 to 1 s), 150 to 380 of 480 points per law stayed
  unconverged in f64, at every `dt` up to `1e-4 s` (`1e-2 s` for `edot0 = 1e-3`). The
  return now solves the closure `(1 - f0) d eps_M sigma_bar(d eps_M / dt) = p dEp + q dEq` at
  every iterate and uses the exact Jacobian that the consistent tangent already used; the
  same sweep converges everywhere in f64 and f32 from 1e-9 s to 1 s, within the stop
  tolerance of a 40-digit reference. Its increment stop now needs a step that is not larger
  than the previous one, because Newton crosses the rate layer with growing steps far below
  the error. At ordinary steps the result moves within the stop tolerance. With a
  rate-independent matrix it moves by a few ulps, except where the increment stop fired on
  the first step: there the return kept the trial stress next to a nonzero `dEq` (16 of 480
  sweep points just past yield in f32, a 6.6e-5 relative error in the von Mises stress) and
  now takes the second iterate (issue #1016).
- The J2 bricks (`radial_return_residual`, `J2MisesFlow.hardening_rate`) left the `1/Dt` of the
  rate term out of their Newton slope and documented driving rate laws at `Dt = 1`, but tifft
  passes its physical step and the substepper `Dt / n`. Newton then ran with a slope near `3 mu`
  against a true slope up to `R H'(0) / Dt`, and at `Dt = 5e-9 s` 80 to 90 % of flowed points
  failed (Johnson-Cook with `C = 0.05`, power law, Voce), with failures up to `Dt = 1e-2 s`
  for `edot0 = 1e-3`. The slope is now exact; results at `Dt = 1` are bitwise unchanged, and the
  same sweep converges everywhere in f64 and f32.

### Breaking: rate factors are smooth below the reference rate (libs/ticonstit)

- With `x = edot/edot0`, the Johnson-Cook rate factor is `1 + C ln(1 + x)` (was
  `1 + C ln x` with a `1e-12` floor on `x`), and the power-law factors of `PowerLawModel`,
  `VoceHardeningModel` and the generated `SwiftVoce` are `(1 + x)^m` (was `x^m` with the same
  floor). The generated `JohnsonCookGenerated` and its law spec `laws/plasticity/johnson_cook.yaml`
  follow the hand-written law. Each factor is 1 at zero rate, never below 1, smooth for
  `edot >= 0`, and `get_dH` is its exact derivative, finite at zero rate.
- The constitutive response changes near the reference rate: at `edot = edot0` the
  Johnson-Cook flow stress is `C ln 2` higher (1.7 % for `C = 0.025`, 3.5 % for `C = 0.05`) and a
  power-law one `2^m - 1` higher; the difference falls as `C/x` above it. The static
  strength `R(p) Q(T)` of `EVP_Uni` is unchanged. tifem's quasi-static strategy evaluates the
  rate with `dt = 1 s`, so its factor is now `1 + C ln(1 + dp)` per step instead of 1: about
  `C dp`, 2e-5 for `C = 0.02` and `dp = 1e-3`.
- The porous (generalized GTN) hardening adapters follow the same rule.
  `GeneralizedPowerLawHardening` uses `(1 + max(rate, floor)/edot0)^m` (was
  `(max(rate, floor)/edot0)^m` with a default floor `1e-12 edot0`, 0.575 at zero rate for
  `m = 0.02`), and the porous Johnson-Cook adapter no longer floors the rate at `edot0`.
  Both default to a zero floor, so `static_rate_factor` is 1 and the static strength is
  `R Q`. `GeneralizedCarrierHardening` loses its `floor_at_reference_rate` option, and
  `Behaviour.options.rate_floor` is accepted for Johnson-Cook (it was refused unless equal
  to `edot0`). A strongly rate-sensitive card (`m = 0.05`, `dt edot0 = 1e-3`, 10 %
  overstress) that the generalized return reached only from a second seed now converges
  from the first.
- Why: `EVP_Uni` floors the factor at 1, which put a kink at `dlambda = edot0 dt`. At a point
  that had already flowed, the radial return's first Newton step from a zero increment used
  the slope left of the kink and overshot the root by orders of magnitude, and six
  line-search halvings could not come back: at time steps up to about 1e-6 s the return left
  points of an overstress sweep unconverged (three quarters of them at 5e-9 s), and the
  cut-plane return failed up to 1e-5 s. The explicit phase-field demos returned the trial stress at those points without
  stopping (5.1e7 failed returns in fem demo 01, 4.2e5 in demo 21).
- `EVP_Uni._rate_factor` keeps its `[1, 1e8]` clamp as a guard for laws that do not follow the
  rule (Nixon's power law, user laws) and now passes the carrier's slope at `H = 1`, so the
  first Newton step from a zero increment sees the rate term.
- `GTN_Uni` uses the factor without a clamp; its Johnson-Cook matrix flow stress at zero rate
  was `1 + C ln(1e-12)` times the static one, negative for `C > 0.036`, and a point loaded
  below yield lost plastic strain. It is now the static strength.

### Changed: an unconverged phase-field solve fails the TiFFT stagger pass (apps/tifft)

- Breaking: a phase-field solve that stops without meeting its own tolerance now fails its
  stagger pass, and by default the run stops there. Before, the stagger went on from the
  unconverged iterate. This covers the primary field and every fiber channel, every
  `phi_solver.type`, and the `pff_lhs_mode: newton` loop when it uses all of its
  `newton_inner_maxiter` builds (more than one). The new key
  `solver.damage.on_stagger_failure` takes `raise` (default) or `accept_last`. `raise` rolls
  the load step back, so nothing of it is committed or written. Its error names the step, the
  macro strain, the pass, the solver, its iterations and its residual against its tolerance,
  and lists the remedies. `accept_last` keeps the iterate as before, warns, and lists the
  failures in the step's `pff` diagnostics as `phase_solve_failures`. A solve that meets its
  tolerance on its last iteration counts as converged. The relief exits a deck opts into
  (`active_frac_cap`, and `dtol` / `atol_state` under `kkt_tol`) do not fail a pass.
  Reaching `max_stagger` keeps its old behaviour.
- FFT demo 02 sets `solver.damage.phi_solver.maxiter: 2000` (was 300), twice the iteration
  count of its slowest pass (978), so every phase solve converges. At 300 the solve at the
  last load step (step 9, `eps_xx = 0.030`, stagger pass 1) stopped with an outer residual of
  1.98e-3 against `rtol` 1e-3 and failed the step.
- The config reference describes the policy, and what the onset-convexity override costs on
  this route. With the former canonical default `a1 = 1, a2 = 0` and AT1, FISTA stops at
  `maxiter` in the first pass past `H_c`, which now fails the step at once. Under
  `accept_last` the kept patch at `d = 1` gives the next CG solve a `1/kappa` stiffness
  contrast; the page gives the measured iteration counts.

### Fixed: PDAS phase solvers report why they stopped (libs/tisolvers)

- `PDASVISolver` tested its outer criterion before each solve but not after the last one, so
  a solve that met its tolerance on its final iteration reported `max_iters`. It now tests
  the iterate the last solve leaves. Every return also carries `pg_thresh` next to
  `pg_metric`.
- `PDASCGSolver` reports `stop_reason` (`converged` or `maxiter`) and its last outer test:
  `outer_residual` against `outer_tolerance`, plus `outer_active_set_changes` and
  `outer_violations`.

### Fixed: the phase-field residual is the gradient of one energy on HEX20, and its tangent the Hessian (apps/tifem)

- HEX20 evaluated the phase-field reaction `a0 + s0` at the Gauss-point damage and shared it
  out with the HRZ weights `N_i^2 / sum_j N_j^2`, so `dR_i/dphi_j` was not symmetric and `R`
  was the gradient of no energy. HEX20 now evaluates the reaction at the nodes with the same
  positive weights, `R_i = m_i a0(phi_i) + s0(phi_i; Hbar_i)`: the exact gradient of a lumped
  energy whose reaction Hessian is the diagonal `PF_K` now assembles. This changes the
  results of every HEX20 phase-field run; the corner nodes still see a positive reaction at
  zero drive. The HEX20 erosion digest is re-recorded (phase field moves by 3.2e-4). In the
  `hex20_contact` variant of demo 12 the first 6 us no longer put spall damage of 1 on the
  impact-face nodes in compression (162 nodes before, none now) and miss the phase-field
  stagger on 1 step instead of 71; shear damage stays within [0, 1].
- `PF_K` takes the reaction tangent from the law's `alpha''` and `omega''` instead of a
  forward difference with `h = 1e-4`, so on every element it is the Hessian to round-off.
  Below a damage of 1 the tangent changes by at most about `1e-4` relative, and the residual
  does not change on HEX8, Tet4 and Tet10. **At a damage of 1 results change on every
  element**: the forward difference stepped out of the damage range there and gave no
  reaction stiffness for the rational degradation functions, so a node that overshot to 1
  stayed at 1. In the first 3 us of demo fem/12 that held 242 nodes at 1 whose converged
  damage is 0.93 to 0.97, and moved the stress by up to 20 % of its maximum.

### Added: Newton recognises a residual at its round-off floor (libs/tisolvers, apps/tifem)

- `NewtonKrylov.set_residual_scale(callback)` registers `S = ||sum |assembled terms| ||` of
  the residual. `solve()` then ends with the new status `converged_at_floor` when an
  iteration with a converged inner solve fails to halve `||F||` and
  `||F|| <= C * eps * S` (`residual_floor_factor = C`, default 64). Without a scale the
  solver behaves as before.
- Experimental: tifem `solver.mechanical.residual_floor_factor` (needs
  `allow_experimental: true`) makes the quasi-static mechanical operator assemble
  `sum_e |f^e| + |f_ext|` with the residual and pass it to Newton-Krylov; a step that ends
  at the floor is converged and committed, with the status and `residual_floor` in
  `StepResult.metadata['newton']`. On a stiff HEX8 column with `atol = rtol = 1e-20` every
  step used to end `stagnated` (kept, unconverged); with `C = 64` every step ends
  `converged_at_floor` at the same displacement, in f64 and f32.
### Changed: Taichi runtime and kernel cache in the test suites (tests only)

- Local test runs get an offline kernel cache of their own when the environment sets
  neither `TI_OFFLINE_CACHE` nor `TI_OFFLINE_CACHE_FILE_PATH`: a locked persistent
  directory per checkout, Taichi engine (distribution, version, build commit, a digest
  of the core library, Python minor version, platform) and member under `~/.cache/numerixweave/test-ticache/`, or
  a temporary one when another run holds the lock (repository-root `conftest.py`).
  Concurrent runs no longer share `~/.cache/taichi`, and the tifem and tifft files
  that turned the cache off locally now use it. `NW_TEST_TI_CACHE=clear` empties the
  directory first; `=session` or `=0` selects a temporary directory or the old behaviour. Cluster jobs are unchanged.
  Each pytest-xdist worker uses its own subdirectory of the inherited cache directory.
- tifem tests: a per-test guard restores the shared runtime when an earlier test left
  none, and starts a new program before a test once the shared one holds 384 SNode
  trees, below Taichi's 512-tree limit.
- `docs/testing_strategy.md` states which runtime each member's tests get and when a
  test must ask for its own.

### Deprecated: the hand-written Johnson-Cook law is an alias of the generated one (libs/ticonstit)

- The generated Johnson-Cook law `JohnsonCookGenerated` (`ticonstit.generated.plasticity.JohnsonCook`,
  keys `A, B, n_JC, C_JC, edot_ref, m_JC, T_ref, T_melt`) now owns the formulas.
  `ticonstit.Stress_models.PlasticityModels.JohnsonCook` (registry name `JohnsonCook`, keys
  `n, C, edot0, m`) is a subclass that only renames those four keys, and warns with
  `DeprecationWarning` when built; it will be removed after one minor release. Every
  `JohnsonCook` card keeps running with bitwise-identical results.
- `JohnsonCookGenerated` gains the typed parameter rows of the hand-written law (`PARAM_NAMES`,
  `make_params`, `default_param_row`, `default_params`, `eval_components_params`), so GTN
  palettes, the generalized GTN adapters and the anisotropic blocks accept it, and it now
  refuses non-finite parameters (a NaN `A` used to be accepted when it was built directly).
  The row helpers live in the new module `ticonstit.param_rows`.

### Removed: unused ticonstit helpers (libs/ticonstit)

- Methods with no caller in any member, example, doc or tool are gone:
  `UniPF_Frac.domega_dev`, `MechBase.get_rotation_GN`,
  `FourierConduction.get_conductivity_table`, `FourierConduction.get_heat_capacity_table`
  and `RadiationProperties.estimate_characteristic_flux`. Use `dev_drive_ratio(d) * domega(d)`
  and `ti.polar_decompose(F)` directly where the first two were wanted. Also gone, for the
  same reason: `EVP_Uni.constitutive_model.get_dsigma_dT_eos`, `GTN_Uni.constitutive_model.Stress_Update_GTN`,
  `GeneralizedGTNPalette.integrate_material` and
  `AssociativeAnisotropicPlasticityBlock.update_with_knot_diagnostics`
  (`update_with_tangent_and_knot_diagnostics` stays).
- Public functions used only by their own tests are gone together with those tests: the
  module `ticonstit.utils.spectral_split` (`sym_spectral_split`),
  `ticonstit.utils.math_utils.R_to_quat` and its return type `Quat`, and
  `ticonstit.PFF.pf_drive.gtn_plastic_work_increments`. `quat_to_R` stays.
- Three exports used only by tests are gone: `ticonstit.utils.strain_energy` (write
  `np.einsum("ij,ij->", eps, contract_C4(C4, eps))`), `ticonstit.utils.modal_amor_basis_from_voigt_pattern2`
  (use `modal_amor_basis_from_c4(voigt_pattern2_to_tensor4(C6))`) and
  `ticonstit.PFF.surface_energy_per_area` (`Gc * sqrt(ell_gradient / ell_local)`).
- The Chen-2021 cohesive law has one device implementation,
  `ticonstit.CohesiveChen2021.chen2021_trial`. The composite-boxel solver of tifem and tifft
  runs it with bitwise-unchanged results, and `Chen2021Law` is now a wrapper over it. The
  wrapper drops its own `1e-30` term in the tangent denominators: its tangent is unchanged
  up to rounding for practical parameters, and differs by up to `2e-6 K` relative when the
  onset openings are tiny (`s0 = 1e-12`), where it now equals the solver's tangent. The
  scalar host trial calls the NumPy batch oracle, again with bitwise-unchanged results.
- Duplicated helpers have one definition each, with bitwise-identical results: the PK2
  pull-back of `LogStrainJ2` and `LogStrainHill` is `ticonstit.utils.tensor_spectral.pk2_pullback`,
  the host `sym(v ⊗ n)` of the composite-boxel energies is `ticonstit.utils.elastic_tensor.sym_outer`,
  `HyperElasticNeoHookean`, `HyperElasticHGO` and `StVenantKirchhoff` share one `eval` (and the
  first two one `eval_pk1`), and six private copies of the Voigt index table now use
  `ticonstit.utils.elastic_tensor.VOIGT_INDICES`. Compiled kernels that use them are rebuilt once.
  Likewise the phase-field degradation pair, deviatoric weight and `set_deviatoric_spall_closure`
  of `EVP_Uni` and `GTN_Uni` (now `bricks.damage_coupling.PFDegradationMixin`), the power-law rate
  factor `get_H`/`get_dH` of `PowerLawModel` and `VoceHardeningModel`, and the criterion-name
  helper of the anisotropic, Hencky and factory bricks (`bricks.behaviour_contracts.component_name`).
- `Yld2004Criterion` and `Yld2011Criterion` inherit their identical device finiteness guards
  and stress perturbation step from `ticonstit.criteria.yld_common.YldDeviceGuards`.

### Changed: TiFEM capability sources read only the public tree (apps/tifem)

- The authoring source inventory no longer looks for agent guidance files or an app-local
  `sim-setup` skill folder, none of which ships. Its root guidance documents are now
  `INVARIANTS.md` and `MONOREPO_LAYOUT.md`, and the combo-audit payload drops the
  `legacy_hints` list, which was always empty. The lesson catalog
  (`tifem.capabilities.support.lessons`) reads no file and stays empty, as before.

### Changed: the block orthogonalizer refuses a column whose scale is subnormal, on every platform (libs/tisolvers)

- `BlockOrthogonalizer` divides each column by its largest `|value|`. Taichi's CPU runtime
  sets flush-to-zero on the thread that calls `ti.init`, and on Linux arm64 its worker
  threads inherit it; there the float maximum of a subnormal is zero, so a column of
  subnormals was skipped as a zero column, while on macOS arm64 the same column raised
  `invalid` or, for scales just below `2**-1022`, was accepted. The scale is now an
  integer maximum over the value bits, which the flush cannot change and which equals the
  float maximum for every other input. A column whose scale is a non-zero subnormal now
  raises `invalid` in every schedule and on every platform, before it can be accepted.
- Behaviour change: scales in `(2**-1024, 2**-1022)` were accepted where arithmetic is
  IEEE and are now refused; scales up to `2**-1024` were already refused there. Under
  flush-to-zero every non-zero subnormal scale moves from "zero column" to `invalid`.
  Zero columns, NaN and infinity behave as before, and results for blocks of normal
  numbers are bitwise unchanged. The per-column and reference schedules refuse the
  column at the scale step, so it is no longer counted in `rank` before `invalid` is
  raised. No field is added: the per-column and reference schedules now take the scale
  from integer chunk maxima, as the fused schedule does, instead of a float atomic maximum.

### Changed: eigen solvers handle a subnormal scale the same way on every platform (libs/tisolvers)

- `BatchedLOBPCGSolver` scales each trial column, and `BatchedProjectedJacobi` each projected
  matrix, by the largest `|value|`, in parallel loops. On Linux arm64 those threads flush
  subnormals to zero, so a subnormal column was dropped as a zero column (status 3 at the
  rank check) and a subnormal matrix decomposed as the zero matrix; on macOS arm64 the
  column was accepted, with an infinite entry in the transform for scales below `2**-1024`,
  and the matrix decomposed exactly. Both scales are now integer maxima over the value
  bits, as in `BlockOrthogonalizer`. A non-zero subnormal column scale sets the field's
  status to 4 (invalid data); a non-zero subnormal matrix scale gives projected status 3,
  which the batched solver reports as status 5. Zero, NaN and infinite inputs behave as
  before, and results for normal inputs are bitwise unchanged.
- The serial `ProjectedJacobi` now takes its matrix scale from the value bits too and gives
  status 3 for a non-zero subnormal scale, as `BatchedProjectedJacobi` does; before, such a
  matrix decomposed as the zero matrix (status 1, eigenvalues 0) on every platform.
  `LOBPCGSolver` reports it as status 5 (`PROJECTED_FAILURE`). NaN entries stay out of the
  scale, so the reported `asymmetry` is unchanged.
- The `BatchedLOBPCGSolver` certificate scales (largest `|r|`, `|A x|` and `|x|` per column)
  come from the value bits, and a non-zero subnormal scale counts as zero. This is not an
  error: the column certifies with a zero residual, and a subnormal `|x|` scale is never
  converged. That is what the single-vector `LOBPCGSolver` certificate and Linux arm64
  already gave on CPU; on macOS arm64 the residual was tiny but non-zero and a subnormal
  `|x|` column could be reported converged.
- The single-vector `LOBPCGSolver` certificate (standard and generalized) applies the same
  rule. On CPU it already reported a zero residual and an unconverged subnormal `|x|`
  column, because its serial decision step flushes; on CUDA, which does not flush, it kept
  the subnormal scale, so the residual was tiny but non-zero and a subnormal `|x|` column
  could be reported converged. Its reported residuals, normalized residuals, converged
  flags and status on CPU are bitwise unchanged; only the internal `scales` and
  `norm_sums` rows of such a column are now zero on every platform.

### Fixed: batched LOBPCG keeps its Kahan compensation under fast math (libs/tisolvers)

- `BatchedLOBPCGSolver` took the zero for its fast-math guard from `status[f] < 0`. In the
  carried-image transform and in the reused search-image update, the sum runs under
  `if status[f] == 0`, so the compiler knew the zero, dropped the guard and fast math then
  removed the compensation: both sums came out as plain sums. The zero now comes from a
  per-field `i32` that is always 0, which adds 4 bytes per field to the workspace count.
  Eigenvalues of a small reused-image test solve are unchanged; residuals move in the
  last digits.

### Fixed: the quasi-static thermo-mechanical stagger commits the stress of the committed displacement (apps/tifem)

- Each stagger pass evaluates the residual before its linear correction, so after the last
  pass `Stress`, `Strain`, `PEEQ` and `EigTemp` belonged to the displacement before that
  correction and to the temperature before the last thermal solve, and were archived that
  way. The committed stress was off by about the stagger tolerance and depended on the Newton
  path: evaluating the residual before the tangent in the stagger (the `geometric_stiffness`
  load-step fix below) moved the lateral stress of a uniaxially clamped, heated
  total-Lagrangian bar from 0 to 0.036 Pa. A converged (or `accept_last`) step now evaluates
  the residual once more at its final displacement and temperature before the archive swap.
  The phase-field route is unchanged: its pass already ends with a residual at the solved
  displacement.

### tipf: explicit Dirichlet runs drop the lifting state; reproducible KKS diagnostics (apps/tipf)

- A field with a Dirichlet face no longer allocates its full-size lifting state when the
  boundary plan is bound. That state is the prescribed field `g`, the int32 free mask and the
  lift scratch: 20 B per storage point for a scalar f64 field. The writeback now reads the
  per-face values from a small device array, so explicit runs hold no lifting state. Binary
  explicit with Dirichlet faces drops from 80 to 60 B per storage point (36 for the
  neighbor map, 24 for the model fields), serial and on x-slabs.
- Lifted solves (`imex_fd`, `implicit_fd`, the linearly implicit KKS concentration update)
  allocate the state on first use, in one SNode tree: the first call to `prescribed_field`,
  `free_mask`, `lift_scratch`, `project_free`, `recover` or `lifted_operator` while the
  strategy is built. New `BoundBoundaryPlan.has_dirichlet` and `.lift_state_allocated` ask
  without allocating, and `DirichletApplicator.ensure_lift_state` allocates explicitly.
  `floating_fields()` and the x-slab rank records list the lifting state only once it
  exists.
- Explicit and IMEX results are bit for bit unchanged on one CPU thread, serial and on two
  loopback ranks: the binary, IMEX and KKS x-slab-vs-serial scenarios, and the bin1280 case
  scaled down, explicit and IMEX. With several threads IMEX already varied in its last bits,
  from the atomic adds of its reductions.
- `KKSModel.owned_diagnostics` sums each owned line along the last axis in one thread and
  adds the line sums with `math.fsum`. It used to accumulate into a `ti.Vector`, which
  Taichi's thread-local reduction does not cover, so every cell added atomically into one
  f64. The old sums were biased (an estimated -4.6e-10 relative per rank at 640³ on 4 ranks) and
  varied with the thread schedule. Inventory and energy are now within a few ulps of
  `math.fsum` over the cells and repeat exactly, so the `diagnostics` of the x-slab shard
  manifest and the `kks_diagnostics` of `parallel.json` change in their last digits. The
  6-species limit of `owned_diagnostics` is gone.
- Tests: `apps/tipf/tests/integration/parallel/test_x_slab_storage_bytes.py` (SNode tree
  bytes per storage point, explicit and IMEX, serial and R = 2),
  `apps/tipf/tests/unit/models/test_kks_owned_diagnostics.py`, and lazy-allocation checks in
  `apps/tipf/tests/unit/bcs/`.

### tisolvers: structure-of-arrays work vectors, register fold, leaner MINRES (libs/tisolvers)

- Every solver base's work vectors (linear, nonlinear and damage bases, and fields callers
  place through `place_fields`) now sit in their own dense SNode instead of sharing one, so a
  pass over one vector no longer streams the others' bytes. Same memory, still one SNode tree
  per solver, except that a `place_fields` call after `finalize` opens a new tree. The one
  exception is `nonlinear/safeguarded_anderson.py`, which keeps its own placement. New
  helper `tisolvers.utils.snode_trees.place_each`.
- The phase-2 Kahan fold (`utils.reductions.kahan_fold_into`, used by every `_reduce_lane`,
  FGMRES's column finish and the energy block) keeps its running sum in registers and stores
  once, instead of a global load and store per step.
- `MINRESSolver`: with the identity preconditioner the two per-iteration copies are skipped;
  `v`/`v_old` and the `w` chain rotate by reference; `x += phi w` is fused into the direction
  update. After a solve the names `v`, `w`, ... no longer say which buffer holds which vector.
- Results are bit for bit unchanged on CPU (fast math on and off, kahan and pairwise, identity
  and diagonal preconditioners, f32 fields under f64 `default_fp`, serial and two emulated
  ranks). MINRES on TiPF's slab IMEX
  operator at 128³ is about 2.5x faster per iteration on CPU (4 threads, local measurement).
- Tests: `libs/tisolvers/tests/unit/utils/test_solver_workspace_layout.py`,
  `libs/tisolvers/tests/regression/workspace/test_workspace_bitwise.py` (against frozen copies
  of the previous layout, fold and MINRES iteration in `tests/_helpers/legacy_layout.py`).

### Fixed: a linear mechanical step that meets its residual gate is accepted at the Krylov cap (apps/tifft)

- The linear (`implicit_stag`) mechanical step accepts a state whose true projected residual is
  below its threshold, `max(atol, rtol * ||stress||)`, even when the Krylov solver stopped at
  `maxiter`. The solver stops on its own residual against `rtol * ||b_mech||`, which is stricter
  whenever the right-hand side is smaller than the stress norm; on a strongly damaged field CG
  could reach its cap on a state that already passed the gate, and the run aborted with
  "mechanical step N did not converge" (for example 0.011 against a threshold of 0.056 after 250
  iterations). A Krylov breakdown or a true residual above the threshold is still rejected; runs
  whose solves converged before are unchanged.

### Fixed: a failed local return fails the step on single-material implicit routes (apps/tifem, libs/ticonstit)

- A single-material implicit run (quasi-static Newton, implicit dynamics, the staggered pass
  with implicit-dynamic mechanics) never read the law's `simulation_failed_flag`: a point whose
  `EVP_Uni` radial return ran out of iterations or stalled kept its unconverged stress and the
  step was accepted as converged. Grouped runs already rejected the residual.
- The single-material operator now reports the flag like a grouped one. It is reset at the
  start of every attempt and read with each residual norm (no extra device read); a set flag
  cuts the step back like an unconverged Newton solve, and with cut-back off the step is
  reported unconverged from its restored start state, as an unconverged Newton solve is.
- `EVP_Uni` counts its failed returns (`failed_point_count`) and keeps their largest relative
  residual `|g| / flow` (`failed_point_residual`); `reset_failed_flag` clears both. The
  cut-back warning, `CutbackBudgetExhausted` and the step's `material_failure` metadata quote
  them on the single-material route; grouped messages still name the failed material ID only.
- The staggered strategy with quasi-static mechanics resets the flag at the start of each
  step and reads it after each mechanical pass (one scalar read); a failed return ends the
  stagger, and the step is reported unconverged and not archived.
- An ungrouped explicit step resets the law's flag before its stress update and reads it
  once after it; a failed return stops the run, as invalid kinematics do on that route (it
  has no snapshot to retry from). For a `GTN_Uni` law the step reads
  `rate_tangent_nonconv_flag` instead, since its `simulation_failed_flag` also marks
  coalesced points.
- `GTN_Uni`'s rate-tangent update reports `converged = 0` when its Picard or `newton_sbar`
  corrector ends above `tol_res` (before only `rate_tangent_nonconv_flag` was set), so the
  grouped explicit trial and the substepped update reject it. `simulation_failed_flag` is
  still not set for it.
- `LogStrainJ2` and `LogStrainHill` gain `eval_pk1_converged` (the values of `eval_pk1` plus
  the brick's `converged`). tifft's finite-strain cache uses it, so a failed point of these
  laws sets `local_constitutive_failed` and the step is rolled back and stops, as on tifft's
  other routes; before it kept the trial stress silently.
- Runs that used to finish with failed points now cut back, stop, or report unconverged steps.

### Fixed: the GMRES and FGMRES Hessenberg folds keep their Kahan compensation under fast math on LLVM 22 (libs/tisolvers)

- The fast-math guard of a compensated sum ORs a run-time zero into its intermediates.
  `TwoPhasePartialsMixin._reduce_lanes_into` took that zero from its own loop bound `n`.
  LLVM 22 (the NW_Engine build) proves `n > 0` inside `for lane in range(n)`, makes the zero
  a constant and drops the guard; fast math then removes the compensation. The fold returned
  a plain sum: for 512 terms `[1, eps/4, ...]` it lost 1/8 of the compensation in f32 and 1/4
  in f64 on the CPU (the vectorised plain sum) and all of it on CUDA. Upstream Taichi 1.7.4
  (LLVM 15) kept the guard, so results there are unchanged.
- The zero now comes from a dedicated kernel argument that is always 0 and feeds only the
  guard. Measured on NW_Engine with LLVM 22.1.8, CPU and CUDA, f32 and f64: the fold is exact
  with fast math on and off. The phase-2 fold of CG, PCG, BiCGSTAB and L-BFGS
  (`kahan_fold_into`) took its zero from a lane argument and was not affected.
- `opaque_zero` documents which sources the compiler can see through: a loop index, the bound
  of an enclosing loop, a value tested by an enclosing condition.
- `test_guarded_kahan_step_survives_fast_math` takes its zero from a separate argument, as
  the library now does; its data and assertion are unchanged.

### NW_Engine native-operation adapters and transfer guard (libs/ticonstit, libs/tisolvers, tests)

- `ticonstit.utils.native_tensor.tensor4_transform_full` / `tensor4_transform_mandel`: the
  four-leg transform `C'[i,j,k,l] = A[i,a] A[j,b] A[k,c] A[l,d] C[a,b,c,d]` of a 9x9
  paired-index tensor or a 6x6 Mandel operator, as `ti.func`. On NW_Engine it can run the
  native `ti.nw.tensors.tensor4_transform`; everywhere else, in differentiated kernels and
  for every (dtype, backend) pair without native qualification evidence it runs the Taichi
  reference. No pair is qualified yet, so results are those of the reference.
- `tisolvers.utils.native_field.axpy` / `dot_into`: field update and reduction with the
  coefficient and result in 0-D fields and an optional device validity flag, so a CG-like
  step needs no host read. Same path rule (`ti.nw.linalg` on NW_Engine once qualified). The
  dot is the plain atomic sum of `reduction_mode="pairwise"`, not the compensated one.
- `tisolvers.utils.transfer_guard.TransferGuard`: counts, per call site, Python-scope field
  reads and writes (`x[None]` included), bulk and Torch copies, `copy_from`, launches of
  kernels that return a value, `ti.sync()` and `torch.cuda.synchronize()`. The tifem
  `sync_audit` counts only bulk copies.
- Both libraries carry an identical `_nw_engine.py` that detects `taichi.nw` by its
  `CAPABILITIES_VERSION` symbol, never by version numbers (#567 records the copy).

### Fixed: the J2 radial return of `EVP_Uni` no longer steps where its local stop switches (libs/ticonstit)

- The return map stopped its local Newton solve at `|g| <= tol_res * flow stress` and returned
  that iterate, and it treated trial states up to `tol_res * flow` above yield as elastic. Where
  the local iteration count changed (first yield included) the returned stress therefore
  stepped by up to `tol_res` of the flow stress: 247 Pa for the Johnson-Cook card of FEM demo 05
  at 800 K in f64, about 2.4 kPa in f32. An implicit global Newton solve sees that step as a
  residual discontinuity and its line search can fail at any time step.
- A step is now elastic exactly when the trial von Mises stress is at most the flow stress,
  and after the stop the return takes one more Newton update, so the remaining error is second
  order in `tol_res`. Swept through onset and the first 5 % of plastic flow, the returned stress
  has no downward step in f64 and none above 1-2 ulp in f32. `tol_res` keeps its defaults
  (`1e-6` f64, `1e-5` f32) and still sets `converged`; an unconverged solve is reported as
  before and gets no final update. The cut-plane update uses the same elastic test, and
  `cpp_update_jacobians` branches on it.
- Returned stresses change at the level of the old stop (about `1e-6` of the flow stress
  or less in f64); each plastic point costs one more flow-stress evaluation.

### Fixed: Johnson-Cook returns converge from zero plastic strain (libs/ticonstit)

- `JohnsonCook` floored the plastic strain at `1e-12` in `R = A + B p^n`, so `R` was flat
  below the floor while `dR/dp` stayed `B n 1e-12^(n-1)` (about 5e15 Pa). From a virgin point
  the `EVP_Uni` return's Newton steps then barely moved `R`, its line search stalled, and every
  overstress between `1e-6` and `1.4e-5` of the flow stress came back not converged (f64), which
  sets `simulation_failed_flag`: grouped and explicit routes cut the step back, the
  single-material implicit route keeps the unconverged point.
- The hardening term is now `B (p + 1e-12)^n` with its exact derivative. `R(0)` is unchanged;
  elsewhere `R` moves by at most `B 1e-12^n` (13 kPa for B = 275 MPa, n = 0.36), and by less
  than 0.01 Pa once `p > 1e-3`. Virgin points converge for every overstress from `1e-8` to
  `1e-2` of the flow stress in f64 and f32. `PowerLawModel`, `PowerLawSimp` and
  `VoceHardeningModel` already had a finite, consistent slope at `p = 0`.
- The generated `johnson_cook`, `zerilli_armstrong` and `swift_voce` carriers had the same
  floor; see the next entry.

### Fixed: generated power-law hardening carriers converge from zero plastic strain (libs/ticonstit)

- The hand-authored carriers `JohnsonCookGenerated`, `ZerilliArmstrong` (BCC `C5 p^n`, FCC
  `C2 sqrt(p)`) and `SwiftVoce` (`K (p + p0)^n`) floored the strain base at `1e-12` in `get_R`
  and in `get_dR` separately, so `R` was flat below the floor while `dR` stayed at its floor
  value. Over a virgin-point sweep of 6001 overstresses from `1e-8` to `1e-2` of the flow stress
  (f64), the `EVP_Uni` return came back not converged at 1131 points for `JohnsonCookGenerated`,
  409 (763 at 800 K) for ZA BCC and 927 for `SwiftVoce` with `p0 = 0`.
- The base is now `max(p + p0, 0) + 1e-12` (`p0 = 0` for JC and ZA) and `get_dR` is the exact
  derivative of `get_R`, the form MechDSL's generator now emits for a fractional power of the
  plastic strain; the three files were edited in place to that rule. Every sweep point
  converges in f64 and f32, and `JohnsonCookGenerated` equals the hand-written `JohnsonCook`
  to round-off. `R(0)` is unchanged for JC, ZA and `SwiftVoce` with `p0 = 0`; with `p0 > 0`
  `SwiftVoce`'s `R` moves by about `K n p0^(n-1) 1e-12` (0.06 Pa for K = 300 MPa, n = 0.3,
  p0 = 1e-4).

### Fixed: the small-strain J2 brick return is continuous and converges in f32 (libs/ticonstit, apps/tifft)

- `J2RadialReturnBehaviour` (the J2 brick tifft's small-strain plasticity uses) treated trial
  states up to its absolute `tol` (1e-4 Pa) above yield as elastic and returned the iterate that
  met the stop. It now decides elastic/plastic by the sign of `sigma_eq_tr - R Q` and takes one
  more Newton update (with the exact slope of the residual) after the stop.
- In f32 the residual cannot fall below a few epsilons of the trial stress (about 30 Pa at
  250 MPa), so no plastic f32 point reached the 1e-4 Pa stop. The stop is now
  `max(tol, 1e-5 sigma_eq_tr)` in f32; f64 keeps `tol`. `j2_newton_return` has a new optional
  argument `rel_floor` (default 0) and `j2_substep_fn(rel_floor)` builds the matching
  sub-step for `apply_substepped`.
- With a rate-active law the brick's flow stress at a small plastic rate (`H(edot) < 1`) is
  below its yield gate `R Q`, so the returned stress still drops at onset (about 19 % for the
  Johnson-Cook card at `Dt = 1`); this is the brick's rate convention, unchanged here.

### Taichi is chosen by the bundle; experimental numerixweave-engine on NW_Engine (bundles, every member that requires taichi, workspace)

- The packages no longer require `taichi` in their base dependencies. Each has a new extra
  `taichi` that requires `taichi==1.7.4`; installed on its own, a package needs it.
  The `full` extras do not include it.
  - `nw-ticonstit`: `pip install "nw-ticonstit[taichi]"`.
  - `nw-tisolvers`: `pip install "nw-tisolvers[taichi]"`.
  - `nw-tiprpo`: `pip install "nw-tiprpo[taichi]"`; `nw-tiprpo[full]` does not add Taichi.
  - `nw-tifem`: `pip install "nw-tifem[taichi]"`; extras are now `taichi`, `mesh`, `viz`,
    `ml`, `notebooks`, `full`.
  - `nw-tifft`: `pip install "nw-tifft[taichi]"`; extras as for `nw-tifem`.
  - `nw-tipf`: `pip install "nw-tipf[taichi]"`; extras are now `taichi`, `debug`, `viz`,
    `notebooks`, `full`.
  - `nw-flowtrace` (not published): the same `taichi` extra.
- `numerixweave` requires `taichi==1.7.4` itself, so `pip install numerixweave` and
  its extras `[tifem]`, `[tifft]`, `[tipf]`, `[all]` install the same packages as before.
- Experimental: new zero-code bundle `numerixweave-engine` 0.1.0, with the same packages and
  extras as `numerixweave` and `nw-engine>=0.1.0,<0.2` in place of `taichi`. `nw-engine` is
  NW_Engine, the NumerixWeave engine (a Taichi fork), released as 0.1.0; it installs the
  `taichi` import package, reports Taichi version 1.7.4 through `taichi.__version__` and its
  own version through `importlib.metadata.version("nw-engine")`. It is not on PyPI yet, so
  the bundle is not published by the release workflow; install the NW_Engine wheel from the
  project's release first. It is an install-time choice: no `allow_experimental` flag
  applies. Nothing is tested on NW_Engine yet.
- `import ticonstit` (and `tisolvers`, `tiprpo`, `tifem`, `tifft`, `tipf`) raises
  `ImportError` when neither `taichi` nor `nw-engine` is installed, naming the two bundles
  and the `[taichi]` extra, and when both are installed, because they overwrite each
  other's files; the message says how to repair the environment. `nw-capabilities` does
  not use Taichi and is unaffected.
- The workspace root requires `taichi==1.7.4`, so `uv sync --all-packages` still
  installs Taichi 1.7.4; `uv.lock` changes no package version. `numerixweave-engine` is outside
  the uv workspace and is built with `uv build bundles/numerixweave-engine --no-sources`.
- `tools/check_dependency_graph.py` enforces the backend placement and the exact Taichi pin
  (R7, `INV-DG-6`); `tools/smoke_test_wheels.py` installs the backend explicitly.

### Fixed: quasi-static stagger passes use the load-step Newton reference; Newton failures say why (apps/tifem, libs/tisolvers)

- Every phase-field stagger pass of a quasi-static load step now judges Newton against the
  load-step reference (`||R||` at the plain start of the step). A later pass used its own
  starting residual, which is already near the round-off floor, so only `atol` was left: with
  an `atol` below that floor Newton ended `stagnated` or `failed` at a converged state, and
  such steps were written `converged=False` (4 of 10 steps in a HEX20 plate run). A pass that
  starts below the tolerance is now converged in zero iterations; a start already below the
  tolerance reports 0 Newton iterations (it reported 1). Results of runs with such steps change.
- A step whose Newton solve ends `stagnated` (residual at its round-off floor) is kept
  without a cut-back, as before, and is now also committed like any kept step on the
  quasi-static (also without a phase field), implicit-dynamic and transient
  thermo-mechanical routes: it used to be continued from without advancing the phase-field
  lower bound, histories, plastic state or committed displacement. It is still reported
  `converged=False`. Archiving now follows the same test as the cut-back decision.
- The cut-back warning, the `CutbackBudgetExhausted` message and the quasi-static "Newton did
  not converge" warning give the Newton status and reason, iterations, last residual and
  tolerance, on the quasi-static, implicit-dynamic and transient thermo-mechanical routes.
- An inner Krylov solve of Newton-Krylov that stops at `solver.mechanical.nk_krylov_maxiter`
  is warned about (the first three Newton solves, then counted) and totalled at the end of the
  run, on normal completion and on abort.
- tisolvers: `NewtonKrylov.solve` returns `krylov_cap_hits` (Newton iterations whose inner
  solve stopped at its cap), `krylov_maxiter` and `krylov_method`.

### Fixed: the phase-field plastic total-Lagrangian tangent carries the full initial-stress pair (apps/tifem)

- With `geometric_stiffness: true` (the default) the default tangent of the implicit
  phase-field plastic route (`tl_tangent: symmetric`) now adds the PK2 pull-back stress
  modulus of the degraded stress to the material modulus, next to K_geo, as the plain plastic
  route does. Before, it added K_geo alone, which is no closer to the residual than neither
  term: Newton needed more iterations with `geometric_stiffness: true` than with `false`.
  On the sheared phase-field cube of the tangent tests the default tangent now converges in
  5 or 6 iterations per solve instead of 10 to 21; on a small J2 block turned 30 degrees it
  needs 30 iterations in 10 steps instead of 38, the same as with `geometric_stiffness: false`.
  Converged results agree within the Newton tolerance. `tl_tangent: consistent` is unchanged.

### Fixed: total-Lagrangian plastic load steps with `geometric_stiffness: true` no longer start badly (apps/tifem)

- The quasi-static load predictor (`load_predictor: tangent`, the default) and the quasi-static
  thermo-mechanical stagger now evaluate the residual at the displacement where they assemble
  the tangent. Before, they assembled it first. The total-Lagrangian plastic, phase-field
  plastic and GTN tangents read the stress of the last residual evaluation for their
  geometric and stress pull-back terms, so with `geometric_stiffness: true` these terms used
  the stress of another displacement. In the predictor that was the plain start, with the
  whole boundary increment in the first element layer. The predicted start was then poor,
  and Newton needed damped steps. On a small J2 block stretched 1 % while turning 30 degrees,
  the run took 92 Newton iterations instead of 30. With the fix it takes 30, the same as
  `geometric_stiffness: false`.
- Converged results agree within the Newton tolerance. They can differ more where the old
  start made a Newton solve fail: such a step was cut back (or, with `solver.time.cutback`
  off, kept unconverged), and that changes the load path.

### Fixed: small-strain plastic and phase-field-degraded tangents are rebuilt at every solve (apps/tifem)

- Each pass of the stagger is one linear solve, but with `formulation: small_strain` and a
  plastic card it reused the tangent assembled on the first pass of the run. The stagger then
  converged linearly (about 0.57 per pass on a pulled bar) or diverged on a later step. The
  tangent is now rebuilt from the current plastic state on every pass, which costs one
  stiffness assembly per pass on that combination only (elastic small-strain runs keep their
  constant tangent; other formulations already rebuilt it). On the measured bar step 1 now
  converges in 6 passes instead of 39 and step 2 in 2 instead of diverging. Results of such
  runs change: their steps used to end on the pass limit, unconverged.
- A small-strain stiffness degraded by phase-field damage also reads the current phase field.
  It was assembled once and reused on the stagger above and in the Newton iterates of the
  quasi-static strategy, so after the phase field moved those solves used the undamaged (or
  earlier) stiffness. It is now rebuilt at every solve as well; converged results do not
  change, the number of iterations can.

### Changed: the quasi-static thermo-mechanical stagger stops when it runs out of passes (apps/tifem)

- New key `solver.thermal.on_stagger_failure` (`raise` | `accept_last`, default `raise`) for
  the quasi-static stagger of mechanics, phase field and temperature (thermal PDE on,
  `analysis_type: quasi_static`). A step whose displacement, temperature or phase-field change
  was still above its tolerance after `solver.damage.max_stagger` passes used to be kept
  silently and not committed: stress, strain, plastic state, eigenstrain start temperature and
  phase-field archives stayed at the last converged step while the run went on from the
  unconverged fields.
- `raise` (default) now stops the run with the step, the pass count, each field change against
  its tolerance and the key to change. Quasi-static thermal runs that had such steps now stop;
  set `accept_last` to keep them.
- `accept_last` keeps the last pass, commits it like a converged step, logs a warning and
  reports the step as not converged. A last pass whose mechanical linear solve failed is not
  committed. Cut-back does not apply to this route. The implicit- and explicit-dynamic thermal
  routes (one pass per step, demos 05, 11 and RMT) and thermal-only runs are unchanged.

### Fixed: quasi-static steps kept after an exhausted phase-field stagger are committed (apps/tifem)

- A quasi-static step whose phase-field stagger ends without meeting `stagger_tol` while its
  mechanical solves converged is kept under `on_stagger_failure: accept_best` or `accept_last`
  (and always with `max_stagger: 1`). Such a step was kept but not committed: the phase-field
  lower bound, the crack-driving history and the plastic state stayed at the last converged
  step, so the phase field could decrease on later steps (by up to 0.28 in affected demo runs).
  The kept step is now committed like a converged one. Results of quasi-static phase-field runs
  that have such steps change; `StepResult.converged` still reports them as not converged.
  `raise`, steps with a failed mechanical solve and the strict grouped history route are
  unchanged.

### Phase-field onset-convexity floor and PF-CZM length-scale rules (libs/ticonstit, apps/tifem, apps/tifft)

- ticonstit: `PFF.normalize_pf_params` gains `pfczm_length_scale` (a `PFCZMLengthScale` with
  `a1 = 4 l_ch/(pi b)`, `l_ch`, the onset-convexity floor `a1 >= m + a2 + 1/2` and the largest
  admissible `b`, plus the floor and advisory messages), `pfczm_resolution_message`,
  `pfczm_onset_convexity_a1_min`, `pfczm_law_coefficients` and the warning class
  `PFCZMLengthScaleWarning` (a `UserWarning`). The floor is 2 for linear softening, 3.175 for
  exponential and the Zhang spall law, 3.887 for Cornelissen.
- tifem and tifft: a `wu_pfczm` (and, in tifem, `zhang_spall_pfczm`) block below the floor now
  fails validation: damage would jump from 0 at onset, so the result is not the cohesive law the
  preset names. The new top-level `allow_pfczm_nonconvex_onset: true` turns the error into a
  warning and is recorded in tifem's `run_metadata.json` and tifft's `manifest.json`.
- tifem and tifft: warnings when `b > l_ch/4` (outside the range published PF-CZM results use)
  and when the element size exceeds `b/5` (tifft: the largest voxel spacing, at validation;
  tifem: the material's smallest element, when the manager reads the mesh).
- examples: the fem demo configs below the floor carry `allow_pfczm_nonconvex_onset: true`
  with a comment giving `b`, the limit and `l_ch`; their length scales are unchanged: demo 12
  (`config.yaml`, `variants/hex20_contact/config.yaml`), 14 (`config.yaml`,
  `_spall_cfl03.yaml`), 17 (`config.yaml`), all nine of 19 (and `make_taylor_configs.py`) and
  20 (`config.yaml`).
- ticonstit: `pf_onset_convexity` returns, for a block of any model of the unified family
  (`canonical` included), the law `(xi, m, a1, a2, a3)`, the onset drive `H_c = xi c/a1`, the
  floor of its crack function (`onset_convexity_a1_min`: `m + a2` for `xi = 1`,
  `m + a2 + 1/2` for `xi = 2`, none for `xi = 0`) and the messages; for `xi = 0`,
  `homogeneous_path_jump` finds where the homogeneous local path stops being stable.
  `QUADRATIC_DEGRADATION = (2, 2, -1/2, 0)` meets the floor for every `xi`. The PF-CZM presets
  keep their messages and `b_max`.
- tifem and tifft: the floor applies to every phase-field block, each driver of a coupled card
  on its own law, and in tifft also `composite_boxel.pf`. A `canonical` card below its floor
  fails validation; the `canonical` defaults (`m = 2`, `a1 = 1`, `a2 = 0`) are below the AT1
  floor 2, so a `canonical` AT1 card that leaves `a1` out now fails unless
  `allow_pfczm_nonconvex_onset: true` is set (the key keeps its name and covers every law). An
  `xi = 0` law whose homogeneous path jumps warns.
- examples: the configs whose `canonical` law is below its floor carry the override with a
  comment; coefficients unchanged: fem demos 01, 03, 12 (`_asb_only_refined_v250.yaml`,
  `refined_config.yaml`; `config.yaml` and the HEX20 variant already had it), 13, 15, 16, 18
  (`config.yaml` and `refined_config.yaml` each) and 21, and fft demos 01, 02 and 07
  (`07_seeded_damage_npz`).

### Breaking: a `canonical` phase-field card states its coefficients (libs/ticonstit, apps/tifem, apps/tifft, examples)

- Breaking for every `canonical` card that left out `xi`, `a1` or `a2`, also one without a
  `model` key, each driver of a coupled card and tifft's `composite_boxel.pf`: it now fails
  validation. `canonical` passes coefficients through and selects no law; the defaults it used
  to fill in, `(xi, a1, a2) = (1, 1, 0)` with `m = 2`, `a3 = 0`, are not the quadratic
  degradation and match no published law. The message gives the quadratic set and names the
  presets. To keep the former numerics state `xi: 1, a1: 1, a2: 0`; AT1 as published is
  `xi: 1, m: 2, a1: 2, a2: -0.5, a3: 0` (there is no AT1 preset); AT2 is `model: at2_miehe`.
  `m = 2` and `a3 = 0` are still filled in.
- ticonstit: `PFF.normalize_pf_params` raises the same error for a `canonical` argpack without
  `xi`, `a1` or `a2`; new `CANONICAL_REQUIRED_COEFFICIENTS`, `canonical_missing_coefficients`,
  `canonical_coefficients_message` and `PF_PRESET_LAWS`. `UniPF_Frac.fill_params` keeps its
  numeric defaults for a `UniPF_Frac` constructed directly. `pf_onset_convexity(...).defaulted`
  lists only `m` and `a3`.
- examples: fem demos 01, 13, 15, 16 and 18 (`config.yaml` and `refined_config.yaml`) and fft
  demo 07 (`07_seeded_damage_npz`) mean AT1 and now state the quadratic degradation; their
  `allow_pfczm_nonconvex_onset` override is gone. Their results change: the AT1 onset drive
  halves, to `3 Gc/(16 ell)`. Demos 13 and 16 stay retired, with the onset now about 50 times
  the loading. fem demo 03 now runs the AT2 law of Miehe 2010 (`model: at2_miehe`) without the
  override. fem demos 12 and 21 (calibrated on their coefficients) state their coefficients
  unchanged and keep the override.
- examples: fft demo 01 is a frozen-crack demo: the seeded penny is held fixed
  (Experimental: `physics.damage.frozen` with `allow_experimental: true`), no phase field is
  solved, and the cards state the quadratic AT1 law, so the stress is degraded by
  `kappa + (1 - kappa)(1 - d)^2` at the seed. fft demo 02 keeps its evolving crack solved with
  the constrained PDAS-CG phase solver, now on the quadratic AT1 law stated on its cards and
  without the onset override, loaded to `eps_xx = 0.030` in 10 steps with up to five staggered
  passes and a PDAS cap of 300 iterations. It shows damage onset, a peak (597 at step 8) and a
  through-crack (final stress 227). The steps through the snap at localisation (6-9) report
  that the staggered iteration did not converge within five passes; the README explains why.

### Examples: fem/05 quench block un-retired; it applies its thermal strain (examples, tools, apps/tifem tests)

- Both configs enable `physics.mechanics.eigenstrains: [thermal]` with
  `Thermal.stress_free_temperature: 1073.15`; before, the mechanics stayed at zero.
- `config.yaml` now runs the 32^3 mesh at dt 2.5 ms (it was `refined_config.yaml`);
  the 16^3 / 10 ms config is `coarse_config.yaml`. The centre temperature at 5 s is
  0.156 K below the analytic Duhamel value (tolerance 0.194 K); 16^3 misses by 0.62 K
  (0.47 K spatial, 0.15 K backward-Euler at 10 ms). Frames are written every 0.5 s, so
  `t = 10 s` is on disk.
- `run.py` selects the Taichi backend from `TI_BACKEND` (f64) instead of forcing CPU.
- The demo is no longer retired. A CUDA run of `config.yaml` (A100, f64) reaches
  `t = 10 s` in 61 min with no cut-back. Its fields pass the README's checks: conduction
  within 0.21 K of the analytic solution, exact x/y/z symmetry, volume change equal to
  the thermal one, self-equilibrated normal forces, von Mises at most the Johnson-Cook
  yield, monotone peeq. At `t = 10 s` the centre is still at 923 K, so the README calls
  the final state a transient thermal stress, not a residual stress. The README's
  numbers are from that run.
- `examples/meshes.json` builds `refined_block_eighth.inp` (the mesh of `config.yaml`)
  in the default set. The V&V plan runs the demo in lane `vv_fem_a`: the first second
  on both hosts, the full 10 s on CUDA.
- The tifem thermal integration tests read `coarse_config.yaml`, whose mesh they use.

### Examples: binary Allen-Cahn demos un-retired (examples, apps/tipf)

- `pf/05_binary_allen_cahn_mixed_bc_3d` (issue #951) and the `config_binary_ac.yaml` variant
  of `pf/01a_three_phase_liquid_layer_gb_2d` (issue #952) are un-retired. Both used
  `dt = 1e-9` with mobility `1e-12`, so the field never changed.
- 01a binary: `dt = 2e9` for 10 001 steps (model clamp 3.0e9, forward-Euler limit 8.9e9).
  The final state keeps the front centred, matches the analytic tanh to 1.3e-2, and gives
  interface energy 0.997 (gamma = 1) and integral of phi(1 - phi) 7.02 (delta = 7).
- 05: the Dirichlet faces are now phi = 0 at `x_min` and 1 at `x_max`, matching the rising
  tanh the model seeds (they were reversed). `dt = 5e9` for 1 001 steps relaxes the field to
  the steady front: monotone, 0.5 on the mid-plane, antisymmetric to 2.4e-15. Snapshots now
  include the final step.
- New `apps/tipf/tests/e2e/test_binary_demo_acceptance.py` runs both shipped configs and
  checks these properties; `test_binary_mixed_bc_3d_smoke` expects the new face values.
- The 01a README now says what each of its three configs is checked against.

### Examples: project files of the retired TiFEM GUI removed (examples)

- `examples/fem/gui/` (three `.tifem` project files with their READMEs) is removed. Nothing in
  the repository reads `.tifem` files; guided use is provided by NumerixWeave Studio.

### Docs: measurement logs removed (docs, libs/ticonstit)

- The three tisolvers eigensolver measurement logs (`eigen-qualification.md`,
  `eigen-qualification-report.md`, `eigen-benchmark-qualification.md`) and
  `libs/ticonstit/tests/TEST_COVERAGE_SUMMARY.md` are removed; the figures the docs cite are in
  the new "Measured results" section of `docs/libs/tisolvers/device-eigensolvers.md`.

### Notes files removed from the source packages (libs/ticonstit, apps/tifem, apps/tifft)

- `ticonstit/Plasticity_updates.md`, `tifem/TODO.md`, `tifem/Time_integration/TODO.md` and
  `tifft/Sim_managers/strategies/STUBS.md` are removed; they were working notes and shipped in
  the wheels. The tifem `Mesh`, `bc_loads`, `fe_operators` and `Time_integration` READMEs no
  longer point to files that do not exist.
- tifft: the `NotImplementedError` messages for `loading.control: stress | mixed | displacement`,
  `physics.damage.model: GTN` and `physics.damage.coupling: monolithic` name
  `docs/apps/tifft/api/config-reference.md`, which now lists these values, instead of `STUBS.md`.

### Minimum Python is 3.11 (workspace, every member)

- Every package, the workspace root and the bundle declare `requires-python = ">=3.11, <3.14"`
  (was `>=3.10`). On 3.10 the lock resolved numpy 1.26, while the release gate runs against
  numpy 2.4, so a 3.10 install was never tested. `uv.lock` drops the 3.10-only resolutions
  (numpy 2.3 and later need Python 3.11); the versions locked for 3.11 and later are unchanged. The
  `tomli` fallbacks in the tools and tests are replaced by the standard-library `tomllib`.

### nw-capabilities 0.2.1: descriptor time budget default is 30 s; OpenAPI independent of the Python version (libs/nw-capabilities)

- `DEFAULT_DESCRIPTOR_TIME_BUDGET_SECONDS` and the `ProviderRegistry` default are 30 s
  (were 0.5 s). Each descriptor loads in a fresh Python process, and on a loaded machine or
  a network file system starting the interpreter alone took 0.503-0.506 s, so the service
  reported healthy providers (tifft, tipf) as broken. A provider on a slow or loaded
  machine is no longer reported as broken; the process is still killed when the budget runs
  out, so the budget now only has to catch a descriptor that hangs.
- The generated OpenAPI document no longer depends on the Python version: the descriptions
  of the 413 and 422 responses came from the standard library's `http.HTTPStatus`, which
  renamed them in Python 3.13, so 3.11 and 3.12 produced "Request Entity Too Large" and
  "Unprocessable Entity" and the artifact test failed there. They are pinned to "Content
  Too Large" and "Unprocessable Content"; the committed `openapi-v1.json` is unchanged.
- `run_events` and `process_supervisor` use `datetime.timezone.utc` (the same object as
  `datetime.UTC`), and the wall-clock and shutdown handlers catch `asyncio.TimeoutError`
  (an alias of `TimeoutError` on the supported Python versions). No behaviour change.
- The apps keep `nw-capabilities>=0.2.0,<0.3`.

### tifft 0.3.1: reference Green preconditioner shear term on the FD scheme (apps/tifft)

- `ReferenceGreenPreconditioner` built the isotropic reference acoustic tensor with the
  shear term `mu conj(xi_m) xi_k` replaced by `mu conj(xi_k) xi_m`, so `K` came out as
  `(lambda + mu) conj(xi) xi^T + mu |xi|^2 I`. Under the Standard and Rotated schemes all
  components of `xi` share one phase, the two terms are equal and nothing changes. Under
  the FD scheme (either Nyquist convention) the phases differ by direction, so mixed modes
  had a wrong `K`: `Gamma0` was not `A^-1` on a homogeneous cell (relative error about 0.5
  per mode), so `preconditioner: reference_green` on FD preconditioned with the wrong
  operator. Only the preconditioner was wrong: a solve that met its tolerance gave the
  right answer, possibly after more iterations.
- Test: `tests/unit/wiring/test_reference_green_acoustic_tensor.py` (per-mode `K` against
  the isotropic stiffness contraction, and `Gamma0(C : (u ⊗ xi)) = u ⊗ xi`, on Standard,
  Rotated and FD with both Nyquist conventions); the homogeneous-cell identity in
  `tests/integration/wiring/test_reference_green.py` also runs on FD.
- The `numerixweave` bundle's `tifft` extra stays `nw-tifft>=0.3.0,<0.4`.

### Taichi requirement pinned to 1.7.4 (workspace, every member that requires taichi)

- `nw-ticonstit`, `nw-tisolvers`, `nw-tiprpo`, `nw-tifem`, `nw-tifft`, `nw-tipf` and
  `nw-flowtrace` require `taichi==1.7.4`. NumerixWeave is tested against Taichi 1.7.4 only
  and does not claim support for a later Taichi release; the pin moves only after a new
  release passes the suites. `uv.lock` still resolves 1.7.4. Installation, backend-support
  and layout docs state the rule.

### The wheel smoke test runs the README quickstart demos (tools)

- `tools/smoke_test_wheels.py` runs the two README quickstart demos (FEM `00_elastic_smoke`,
  FFT `03_linear_elasticity_homogenization`) after its payload, in the same clean venv:
  `TI_BACKEND=cpu python run.py` in a temporary copy of each demo folder (plus the mesh tools
  the FEM demo reads), no `PYTHONPATH`. It checks that `tifem` and `tifft` import from the
  venv and that the outputs the README names exist (`manifest.json`; the `.pvd` index and a
  `.vti` snapshot). `--skip-quickstart` leaves the step out. The install adds
  `nw-tifem[mesh]`, as the README does, and the pinned export takes tifem's `mesh` extra.

### ticonstit 0.18.0: material values are runtime data on the GTN, Yld and Hill48 routes; smaller update kernels (libs/ticonstit)

- **Runtime parameters.** Material values that were compiled into the kernel are read from
  Taichi fields, so a card with new values reuses the compiled kernels (a hit in Taichi's
  offline cache) instead of compiling them again:
  - `Hill48Criterion`, `Yld2004Criterion` and `Yld2011Criterion` read their parameters from
    the `params` argument of `value`, `value_grad` and `value_grad_hess`: a vector in the
    `CRITERION_PARAM_SCHEMAS` layout (Hill48 `F, G, H, L, M, N`; Yld the exponent, then the
    coefficients in source order). `make_param_type` returns that vector type, `param_row`
    gives the host row of the constructor card and `encode_palette_row` validates a row.
    The Yld2011 normalization is derived from the row's exponent on the device.
    `make_criterion_param_field` allocates the one-row field a holder passes, and refuses a
    criterion that declares a vector type without a `param_row`.
  - `HenckyAssociativePlasticityBlock` and `AssociativeAnisotropicPlasticityBlock` own a
    one-row criterion field (`criterion_params`, `set_criterion_params`; the scalar
    placeholder `0.0` passed to an entry selects it) and read their elastic matrices from
    0-D fields (`set_elastic_constants` on the Hencky block, `elastic_operator()` on the
    small-strain block). The hardening of `JohnsonCook`, `PowerLawModel`, `PowerLawSimp` and
    `VoceHardeningModel` is evaluated through `eval_components_params` from a one-row field
    (`bricks.runtime_hardening`, `set_hardening_constants`); a carrier with `runtime_twin()`
    runs as its twin. `HillPlasticity` and `LogStrainHill` pass their block's row.
  - A classical GTN built with a `GTNParamPalette` (`GTN_Uni.constitutive_model`; every
    classical GTN built from a card) reads its GTN values, the isotropic elastic constants
    (`K`, `mu`, `lame`, `lame_2mu`), the heating values (`QT`, `Cp`, `rho`) and the
    hardening row of the four typed laws from the palette row (`param_row_names` lists the
    layout). The places that evaluated the construction-time value and then overwrote it
    with the gathered one are static if/else: under `ti.static` the evaluated constant
    stayed in the cache key. New `ff_elem(elem)`, the per-element coalescence cap;
    `_matrix_flow_stress` and `_matrix_rate_deriv` take the parameter struct as a last
    argument.
  - `GeneralizedAnisotropicGTNBehaviour` runs its core in payload mode and owns a
    `GeneralizedGTNPalette` over its own card (`palette`, read by `gather()`). `update` and
    `update_p` take the gathered `(payload, row)` instead of the criterion parameters, and
    `initial_peak` takes the payload; `make_palette(cards)` builds a palette over other
    `GeneralizedGTNCard` cards for the same compiled behaviour, `card()` returns its own.
    The GTN values, the criterion row (Hill48, Yld2004, Yld2011), the hardening values and
    rate floor of the four typed laws, the elastic matrix and the heating factor
    `QT/(rho cp)` are field data. The palette payload gains the raw Voigt elastic matrix
    `C` and `heat_factor` (constructor arguments `elastic` and `heat_factors`);
    `from_cards` builds a palette from host cards; a card that combines heating with
    stress nucleation is refused per row. `GeneralizedCarrierHardening` gives Johnson-Cook
    palette rows (with `floor_at_reference_rate`, each row's rate floor is its own `edot0`)
    and probes the rate factor through the row form, so building a card no longer compiles
    a kernel with the card's values. `GeneralizedGTNReturn.stiffness_p(params)` reads the
    payload's `C`, `_rate_floor_p` is a static if/else, and `compose_piece_tangent` and
    `material_tangent` take the parameter argument last.
  - `build_spatial_porous_behaviour` accepts Hill48 and Yld criteria outside payload mode
    and sets `criterion_params` to the criterion row (it refused a non-scalar carrier).
- **Still compiled in:** the structural switches (criterion and hardening law class,
  heating on or off, stress measure, dtype, `Behaviour.options` and loop bounds), mesh size
  and field shapes, and the values of every hardening law other than the four above (the
  generated laws and `NixonRateHardening`; `hardening_kind == "baked"` on the blocks), the
  Nixon criterion, and anisotropic or field elasticity on classical GTN.
- **Generalized GTN card structure is compiled in.** In payload mode the core keeps the
  zero entries of its constructor's elastic matrix as compile-time zeros
  (`GeneralizedGTNReturn.elastic_pattern`) and compiles strain nucleation, stress
  nucleation and Nahshon-Hutchinson shear only when the constructor card has them
  (`strain_nucleation`, `stress_nucleation`, `shear_damage`). A new `E`, `nu` or
  nucleation value reuses the kernel; switching a term on or off, or an elastic matrix
  with nonzeros where the constructor's is zero, compiles a new one, and
  `GeneralizedGTNPalette` refuses a card that does not fit its core's structure. The
  dense run-time 6x6 matrix had made the Hill48 explicit update about 21 % slower per
  launch than with the values compiled in (arm64 CPU, 100k points, median 29.6 ms against
  24.3 ms); with the structure compiled in it is 26.4 ms (minimum 22.5 against 20.9 ms),
  with bitwise identical output, and the kernel has 82,126 lowered statements instead of
  83,768.
- **Removed:** the Yld `runtime_coefficients` option and `set_coefficients`; the Hencky
  `runtime_constants` and `runtime_hardening` options, which now raise. The private helpers
  `Yld2004Criterion._hybrid_tensor_hessian` and
  `Yld2011Criterion._analytical_gradient_numeric_hessian` are replaced by
  `_hybrid_value_grad_hess(sigma)`.
- **Build after `ti.init`:** the anisotropic blocks and the generalized GTN behaviour own
  Taichi fields. Build them after `ti.init` and again after `ti.reset`.
- **Smaller kernels.** Yld2004 and Yld2011 `value_grad_hess`, `value_grad` and the
  source-numeric paths call each heavy helper once per compiled function (inlined spectral
  solves in `value_grad_hess`: Yld2004 18 to 6, Yld2011 24 to 9). The generalized GTN
  explicit core evaluates the residual and Jacobian (`_eval_system`), factors (`lu9_factor`)
  and solves (`lu9_solve`) the 9x9 system at one site each: a converged piece that a knot
  search needs factors its final Jacobian in `_piece_solve`, which solves the knot slope
  too, instead of a second evaluation, factorization and solve in `_complete_step`.
  `GeneralizedGTNTangentReturn.compose_piece_tangent` solves its six strain columns in one
  runtime loop. `_piece_solve` takes four more arguments (`knot_search`, `has_ceiling`,
  `c_deps`, `dt_beta`) and the piece struct carries `fraction_slope`; the host export of
  `integrate_steps_host` is unchanged.
- **Measured** on an arm64 CPU, f64, with other compile jobs on the machine:
  - generalized GTN explicit material-point update (Hill48, Voce, heating on, 100k points):
    lowered statements 131,837 before, 84,949 after the kernel cut, 83,768 with every
    value from the palette; cold compile and first launch 554 s, 205 s and 177 s. Yld2004
    on the same card: 136,300 to 135,029 statements for the palette step, 531 s cold. The
    implicit tangent update: 171,911 to 150,178 statements. The CPU time per launch of the
    palette update was 22 % higher at the median and 9 % at the minimum than with the
    values compiled in, within the load noise of that run;
  - criterion-level `value_grad_hess` (offline cache off): Yld2004 75.9k to 28.2k lowered
    statements and 98.7 s to 16.9 s cold after the helper cut, Yld2011 88.7k to 39.2k and
    143.8 s to 32.3 s; reading the row from `params` then adds 2 to 3 % statements
    (Yld2004 27,831 to 28,480, Yld2011 38,843 to 39,859).
- **Results:** the Yld helper cut is bitwise unchanged. The other changes keep the
  algorithm and the arithmetic of each evaluation, but the compiler no longer folds the
  values as constants, so results can move in the last bits: 1 ulp measured on the
  classical GTN palette path (the size-1 palette against scalar construction comparison is
  now a 4 ulp budget) and on Yld2004 `value_grad_hess`; Hill48 bitwise in the measured
  cases, and the generalized GTN Hill48 material-point output bitwise identical before and
  after on a card that crosses no knot. With the elastic matrix read from a field, the f32
  J2 Hencky history-fixed finite-difference tangent check measures 7.4e-3 (tolerance 6e-3
  to 8e-3).
- **Tests:** an offline-cache hit helper (`tests/_helpers/offline_cache.py`) with a positive
  and a negative control (`tests/integration/compile_cache/test_offline_cache_helper.py`);
  `tests/integration/compile_cache/test_criteria_only_parameter_cache.py` (Hill48 and Yld
  coefficients, the Yld exponent, K and a Voce value on both blocks),
  `tests/integration/compile_cache/test_generalized_gtn_parameter_cache.py` (`sigma0`,
  `q1`, Hill `F`, `edot0`, `E`, a Johnson-Cook value, Yld coefficients and exponent, `QT`,
  all at once on the full update, f32 cases) and
  `tests/integration/gtn/test_runtime_parameter_cache.py` (classical GTN `q1`, `fc`,
  `sigma0`, `E`, `QT_factor`), each with a control that recompiles; the generalized GTN
  palette tests add Johnson-Cook rows, per-card elastic matrices and per-card heating
  against the oracle. `tests/_helpers/criterion_rows.py` gives test kernels the
  constructor row.
- tifem 0.8.0, tifft 0.3.0 and tipf 0.1.3 require `nw-ticonstit>=0.18.0,<0.19`; the
  `numerixweave` bundle pin moves the same way.

### tifem 0.8.0: GTN and anisotropic card values are read at run time (apps/tifem)

- The single-card and grouped explicit generalized GTN integrators take the payload and
  GTN row from the behaviour's own palette (`constit.gather()`) instead of a 0-D criterion
  field and the compiled-in GTN row, and call the behaviour's `update_p` with them.
- A changed card value on a generalized GTN deck (`sigma0`, a Hill48 coefficient, `E`,
  `QT_factor`) reuses every compiled kernel of the run. Adding a card, heating switched on
  or off, the criterion or hardening law class, `Behaviour.options` and the mesh size
  still compile. Each card is still its own material group with its own update kernel; a
  group with several parameter rows is refused.
- Classical GTN: the porosity a vanished Gauss point is pinned to comes from
  `constit.ff_elem(row)` instead of a compiled-in `ff`. Cache reuse of a whole classical
  GTN deck is not tested.
- The finite-strain anisotropic route passes the Hencky block's `criterion_params` row
  instead of `0.0`, and `enable_finite_strain_state_route` no longer refuses Hill48 and Yld
  criteria.
- Still compiled in: the GTN element-deletion settings (`gp_failure_fraction`,
  `ramp_window`), the classical GTN local tolerances and the J2 `Plastic` cards.
- Results on these routes can move in the last bits with ticonstit 0.18.
- Test: `tests/integration/gtn/test_generalized_gtn_deck_cache.py` (slow; switching heating
  off is the control that recompiles).
- Requires `nw-ticonstit>=0.18.0,<0.19`; the bundle's `tifem` extra requires
  `nw-tifem>=0.8.0,<0.9`.

### tifft 0.3.0 and tipf 0.1.3: anisotropic kernels read the criterion row; ticonstit 0.18 (apps/tifft, apps/tipf)

- The Hencky and small-strain anisotropic stress kernels of `SimData` pass the block's
  `criterion_params` row instead of the literal `0.0`.
- On the small-strain anisotropic route (`AssociativeAnisotropicPlasticity`), the
  finite-strain Hencky route (`HenckyAssociativePlasticity`) and `LogStrainHill`, a changed
  Hill48 or Yld coefficient, Yld exponent, elastic constant, typed-law hardening value or
  orientation matrix reuses every compiled kernel. Changing the criterion or hardening law
  class, adding or removing orientation, the grid size or the number of materials still
  compiles. The small-strain J2 route (`J2RadialReturn`) still compiles its elastic
  constants and hardening values.
- Results on these routes can move in the last bits with ticonstit 0.18.
- Test: `tests/integration/aniso/test_anisotropic_parameter_cache.py` (demo 07 deck
  through `UnifiedSimManager`: Hill48 on both routes and Yld2004 on the small-strain
  route, each with a control that recompiles).
- tifft and tipf require `nw-ticonstit>=0.18.0,<0.19`; the bundle's `tifft` extra requires
  `nw-tifft>=0.3.0,<0.4`. tipf: dependency bump only, no code change.

### Docs: first run and the kernel cache (docs)

- New page `docs/performance/kernel_cache.md`: what a first run compiles, what compiles
  again (mesh or grid size, number of cards, structural switches, values still compiled
  in), what does not, and Taichi's 100 MB default cache cap with
  `TI_OFFLINE_CACHE_MAX_SIZE_OF_FILES`.

### ticonstit: the float32 Nixon criterion returns a deviatoric Hessian (libs/ticonstit)

- **Fix.** In float32, `NixonCriterion` projects its finite-difference Hessian and the
  equivalent-plastic-strain derivative of the normal onto the deviatoric subspace. The
  criterion is pressure-insensitive, but the float32 differences left a hydrostatic part of
  about 1e-5 of the Hessian, which the consistent tangent amplified through the bulk
  modulus into a 1e-4 relative error in the normal-normal block (macOS arm64 CPU exceeded
  the tangent budget of the backend-portability test). Float64 results are unchanged.

### tidist 0.1.0: new library for distributed runs (libs/tidist)

- Experimental: new workspace member `nw-tidist` (import `tidist`), a pure leaf library with
  the core dependency `numpy` and extras `taichi` (`taichi==1.7.4`, the backend when installed
  without a bundle), `mpi` (mpi4py), `torch` (torch.distributed) and `full` (not `taichi`).
  Like the other members it imports a private `_taichi_backend` check before Taichi.
  `nw-tifem` and `nw-tipf` depend on it for their experimental distributed runs (see their
  sections below).
- Experimental: `nw-tidist` is published to PyPI as an experimental library (tag
  `nw-tidist-v<version>`, PyPI classifier "Development Status :: 2 - Pre-Alpha"); every public
  name is in the Experimental tier of its stability page.
- Experimental: `tidist.init(transport="auto")` returns a `DistributedContext` (rank, size,
  local rank, transport), discovering the rank from torch-style, Open MPI or Slurm launcher
  variables; `tidist.serial_context()` is the one-rank identity.
- Experimental: the `tidist.transport.Transport` contract (typed NumPy buffers, tags packed
  from `(schedule_id, channel, phase)` within 32767, `(peer, tag)` ordering, post/wait
  completion, `allgather_object`, `allgather_array`, `barrier`, `abort`, timeouts on every
  blocking call) with the `serial`, `loopback` and `host` (gloo or mpi4py) transports. `nccl`
  and `cuda_mpi` are reserved names that refuse selection.
- Experimental: `tidist.testing.run_ranks(n, fn, *args)` runs a function on n spawned,
  loopback-connected ranks, each with a one-thread CPU `ti.init`, and on a failure or timeout
  stops every rank and raises with every rank's traceback or stack;
  `python -m tidist.loopback -n N` runs a program the same way.
- Experimental: `tidist.schedule.ExchangeSchedule`, built through `ctx.schedules`
  (`nodes`, `rows`, `slab`): per-peer row maps or slab plane ranges, validated once at build
  time by one collective (counts, a hash of the global-ID order, dtype, components, passes),
  never per exchange. Row schedules refresh ghosts and assemble into owners (added in
  ascending peer rank: deterministic and the same on every rank, and equal bit for bit to the
  serial rank-order sum only under `ti.init(fast_math=False)`); slab schedules refresh ghost planes, including
  the R = 2 same-peer and R = 1 local-wrap cases. Host-array `refresh_ghosts` and
  `reduce_to_owners` serve one-time setup work. An optional `check=True` adds a per-message
  sequence word and poisoned receive buffers.
- Experimental: `tidist.pack`, the Taichi kernels the schedules use: gather and overwrite
  field rows, add rows through a per-owner CSR list, copy slab planes; buffers and maps are
  `ti.types.ndarray` arguments.
- Experimental: `tidist.reductions.CommReductions` (`ctx.reductions`): host `sum_floats`,
  `max_floats`, `min_floats`, `or_bits` and `reduce_lanes`, by one `allgather_array` and a
  fold in ascending rank order (`fold_rank_order`), so every rank gets the same bits. Its
  methods match the tisolvers reduction provider protocol by name; tidist does not import
  tisolvers.
- Experimental: `tidist.status` (`ctx.status`): `StepStatus` records failures and decision
  scalars locally and `check()` at a step boundary raises the lowest failing rank's exception
  type on every rank, or returns the folded scalars; `install_abort_handler` makes an uncaught
  exception abort the whole job through `transport.abort`.
- Experimental: `tidist.partition`: `SlabPartition` (contiguous slabs along one axis, uniform
  padded storage, periodic and R = 1, 2 cases) and `NodePartition` (owned and ghost rows per
  logical label, built from element labels), with `rank_of_labels` to map labels to ranks.
- Experimental: `tidist.device`: `bind_from_environment` rotates `CUDA_VISIBLE_DEVICES` so
  each rank's GPU is ordinal 0, and `verify_binding` refuses two ranks on one device;
  `local_rank_from_environment` is the one local-rank resolver (`NW_LOCAL_RANK`, `LOCAL_RANK`,
  `OMPI_COMM_WORLD_LOCAL_RANK`, `SLURM_LOCALID`), also used by `tidist.init` and the cache.
  `cuda_memory_info()` reads the free and total device memory through `cuMemGetInfo` in the
  current (or an already active primary) context, never creating one; `None` on a host
  without a CUDA driver or context.
- Experimental: `tidist.cache.set_rank_cache_path` gives each local rank its own Taichi
  offline-cache directory (`TI_OFFLINE_CACHE_FILE_PATH` with a `rank<k>` suffix), set before
  `ti.init`.
- The CI member matrix, the workspace sources and isort first-party list include the member;
  the root pytest configuration declares an `mpi` marker for tests that need `mpiexec`.
- Tests: `libs/tidist/tests/unit/{transport,context}/` and
  `libs/tidist/tests/integration/{transport,testing}/`; schedules in
  `libs/tidist/tests/unit/test_schedule.py` and `libs/tidist/tests/integration/schedule/`;
  reductions and status in `libs/tidist/tests/unit/{test_reductions,test_status}.py` and
  `libs/tidist/tests/integration/collectives/`; partition, device and cache in
  `libs/tidist/tests/unit/{test_partition,test_device,test_cache}.py`.

### tipf: binary Allen-Cahn on x-slabs over tidist (apps/tipf)

- Experimental: `parallel.decomposition: x_slab` (new `parallel` block, marked
  `experimental_field()`, needs `allow_experimental: true`) runs `binary_allen_cahn` with
  `explicit_fd`, 2-D and 3-D, f32 and f64, cut along x into one slab per rank (isotropic
  KKS, VTI output and binary MINRES `imex_fd` are admitted too; see the KKS, output and IMEX
  sections below). Every other combination (`imex_fd` with GMRES or FGMRES or for KKS,
  `implicit_fd`, a mechanical driving force, cubic anisotropy) is refused while the config validates and again on every rank before any allocation. `parallel.transport` (`auto` | `host`; the reserved `nccl` and `cuda_mpi` are
  refused while the config validates) and `parallel.check_halos` are valid only with it. The
  rank count and device binding come from the launcher.
- Experimental: `UnifiedSimManager(config, context=ctx)` takes a `tidist.DistributedContext`;
  `python -m tipf.parallel <config.yaml>` (`tipf.parallel.launch.run_x_slab`) binds the
  device, sets the per-rank kernel cache, initialises Taichi and creates the context from
  `parallel.transport` before the manager allocates anything. When an exception escapes the
  manager on a run of more than one rank, that rank writes its traceback and ends the job
  through `transport.abort()` instead of leaving its peers waiting in an exchange. An x_slab
  config without a context, and a multi-rank context without a decomposition, are refused.
  A rank-local setup failure is raised on every rank with the nearest standard exception
  type of the failure (`ValueError`, `TypeError`, `KeyError`, `OSError`, ...; else
  `RuntimeError`) and its message.
- Experimental: `tipf.grid.SlabGrid` keeps global, owned and storage indices apart; fields
  use the padded storage shape `(ceil(Nx/R) + 2, ny[, nz])` on every rank and the owned range
  is a runtime kernel argument. The neighbor-map builder compiles the global face policy into
  slab storage indices (a cut indexes the neighbour's ghost plane, periodic wraps through the
  ghost plane, Neumann keeps the centre index, Dirichlet reflects, through a ghost plane on a
  one-plane slab), and `SlabDirichletApplicator` writes the exact Dirichlet slabs on owned
  planes only.
- Experimental: `ExplicitFDStepPlan` gains `pre_advance_halos` / `post_advance_halos`, the
  fields each stage reads at a neighbour. `ExplicitFDStrategy` takes `halo_exchange`, which
  refreshes those ghost planes (one x-plane per side, full transverse planes, so the face
  diagonals are included) right before the stage, and `step_boundary`, one collective
  `tidist` status check at the end of every step. `BinaryAllenCahn` declares its `phis` read,
  seeds the tanh front from global x indices (f64, then cast, staging only the owned 1-D
  profile) and gains owned-range kernels `compute_phi_rate_owned` / `advance_phi_owned`; the
  serial kernels are unchanged.
- Experimental: x-slab output is rank-safe: field shards and handoff shards of the owned
  planes only, under `shards/` (see the output section below), the shard and handoff
  manifests from rank 0 after a collective success check, `run_metadata.json` from rank 0
  when the run starts, and the run records `parallel.json` / `parallel_rank<r>.json` (owned
  ranges, exchange bytes, allocation records of every storage-shaped field, the Dirichlet
  state and each neighbor-map member included, with int32 checks). Every per-rank file name
  ends in `rank<r>` with four digits.
- `nw-tipf` depends on `nw-tidist>=0.1.0,<0.2`.
- Tests: `apps/tipf/tests/integration/parallel/` compares x_slab with serial on 1, 2 and 3
  loopback ranks (IC, perturbed state, first rate and energy, one and several steps) for eight
  2-D/3-D, f32/f64, periodic/mixed scenarios, and checks that a missing cross-cut diagonal or
  a stale halo fails the comparison by at least 1e3 times the tolerance and that a skipped
  exchange in check mode raises the same `FloatingPointError` on every rank; the periodic 2-D
  binary demo config and the mixed-boundary 3-D demo config match their serial runs on two
  ranks; `apps/tipf/tests/unit/parallel/test_launch.py` checks the start-up order of
  `run_x_slab` and that a manager exception on two ranks calls `transport.abort()`;
  `apps/tipf/tests/unit/parallel/` checks the compiled slab maps and Dirichlet state against
  the serial ones for every rank; the experimental-marker inventory pins
  `/parallel/decomposition`.

### tipf: isotropic KKS on x-slabs (apps/tipf)

- Experimental: `parallel.decomposition: x_slab` also admits isotropic `multiphase_kks` with
  `explicit_fd`; KKS with `imex_fd` or `implicit_fd`, a mechanical driving force and cubic
  anisotropy stay refused.
- Experimental: `ExplicitFDStepPlan` gains `pre_advance_sends` / `post_advance_sends` (fields
  a stage produces for a later stage's neighbour reads, posted right after it) and
  `halo_fields` (each exchanged field and the boundary field whose face policy it follows).
  `KKSModel` declares its stage schedule: old `phis` under the `phis` policy before the rate
  stage; `D_phi_i` and `c_i` after the partition stage and the antitrapping current after
  the rate stage, under the `c` policy, completed before `compute_c`. `SlabHaloExchange`
  gains `start` and completes a started exchange in `refresh`.
- `KKSModel` drops the identity `grid_points` field (12 bytes per point in 3-D) and the grid
  size rebuilt from the dict: fields take the grid's storage shape, every kernel loops over
  the owned cells (the whole grid serially), the initial condition is evaluated at global
  indices, and the partition Newton never runs on a ghost cell. The public stage methods
  (`compute_primary_terms`, `compute_phi_rate`, `advance_phi`, `compute_c`, ...) are now
  Python methods over owned-range kernels; serial results are unchanged bit for bit.
- `KKSModel.initialize` evaluates `time_step / t_f`, the gradient limit, `dt_c` and the
  driving-force numerator `0.025 dx` in Python f64 and stores them in the working dtype (the
  numerator in a 0-D field, so no KKS kernel takes an f64 argument, which Metal cannot
  compile), and reduces the driving-force limit per cell in the working dtype: under
  `default_fp=f32` an f64 model previously got f32-rounded `dt` and `dt_c` (about 2.5e-8
  relative). Results under a matching `default_fp` are unchanged.
- `UnifiedSimManager` refuses, serially and on every x_slab rank, an
  `optimization.ti_type` other than Taichi's `default_fp` (`ValueError` naming both and
  pointing to `tipf.backend.init_taichi_from_env`), before it allocates anything: untyped
  kernel literals take `default_fp`, so a mismatch mixed precisions silently.
- `KKSModel` gains `nonfinite_state_mask`, `timestep_fields`, `owned_diagnostics` (species
  inventory, energy, simplex error over the owned cells) and `storage_fields`.
- Experimental: on x_slab the initial `dt` and `dt_c` are the minimum over the ranks; the
  KKS non-finite guard and a `dt` above `dt_c` on any rank raise the serial error on every
  rank at the end of the step through the one step status, with the partition Newton's
  unconverged count summed over the ranks. At every field dump
  `tipf.parallel.slab.global_kks_diagnostics` reduces the global species inventory, energy
  and largest simplex error; rank 0 logs them (`tipf.parallel` logger, INFO, sent to stderr
  by `python -m tipf.parallel`) and stores them in the dump's manifest entry and in
  `parallel.json` (`kks_diagnostics`). The run records list every KKS storage field,
  `D_phi_i` with its phase axis (`allocation_records` counts the whole field shape).
- Tests: `apps/tipf/tests/integration/parallel/test_kks_x_slab_*.py` compare `D_phi_i`,
  `c_i`, the antitrapping current, `M_field`, the rates, the energy density, `phis`, `c` and
  `T` with the serial run after one and several steps on 2 and 3 loopback ranks (shrunk
  01a/02a with antitrapping, a z-dependent 3-D state, a cut through an interface, different
  `phis` and `c` policies, an f32 Dirichlet reservoir), check the received ghost planes, the
  global inventory (1e-11 relative), that a stale or missing intermediate exchange fails by
  at least 1e3 times the tolerance, and that a non-finite value or an oversized `dt` on one
  rank raises the same error on every rank.

### tipf: bounded sharded output and handoff on x-slabs (apps/tipf)

- Experimental: x_slab writes `output.format: vti` too, which was refused before: every
  rank writes a VTK ImageData piece of its owned cells with the global extent, and rank 0 a
  `<name>_t<step>.pvti` index per dump and the `<name>.pvd` time series. The pieces keep the
  tiprpo `VTIWriter` conventions (cell data on N + 1 nodes, i-fastest order, spacing,
  origin, component order, the 2-D single z layer), so the index opens as the serial
  dataset.
- Experimental: x_slab shards move under `shards/` and are written through bounded staging
  (`tipf.parallel.staging.OwnedFieldExtractor`): whole owned planes in chunks of at most
  256 MiB (`NW_TIPF_OUTPUT_CHUNK_BYTES`), never `to_numpy()`, never a global array on any
  rank. Fields not in `output.fields` are dropped before any copy. The rank records list the
  staging buffers (`staging.*` allocation records, and `staging_allocated` after the run).
- Experimental: every dump and the handoff are collective: rank-specific temporaries renamed
  into place, a collective success check, then rank 0 publishes; a failing write raises the
  same error on every rank and publishes nothing. `shards_manifest.json` and
  `handoff_manifest.json` are versioned (`format_version: 1`) with global shape, owned
  ranges, dtypes, component shapes, epoch and time; a new run in the same directory first
  clears what an earlier, interrupted one left.
- Experimental: rank 0 streams the handoff shards into the serial `handoff_label.npz` and
  `handoff_continuous.npz` (ZIP64, bounded memory), equal to a serial run's archives in keys,
  shapes, dtypes and values; `python -m tipf.parallel.export --dumps` does the same for the
  NPZ dump shards (`tipf.parallel.export`). The export runs last, on rank 0 alone, after the
  run's last collective, so no peer waits for it under the transport timeout. Both archives
  are written as temporaries and renamed together. The handoff manifest's `export` entry
  records `pending`, `complete` or `failed` (with the error and the offline command); a
  failed export raises `HandoffExportError` on rank 0 only, and
  `python -m tipf.parallel.export <run dir> --handoff` repeats it. A new run removes any
  handoff archive an earlier one left.
- `tipf.Sim_managers.handoff` exposes `phase_labels` (the tie-tolerant label rule) and
  `SCHEMA_VERSION`. `ExplicitFDStrategy` drops fields the viz manager does not request
  before copying them.
- Tests: `apps/tipf/tests/integration/parallel/test_x_slab_output.py` runs binary 2-D/3-D
  f32/f64 and KKS cases on 2 and 3 loopback ranks and checks the exported dumps and the
  handoff archives bit for bit against serial, the VTI pieces through VTK's `.pvti` reader
  against the serial `.vti`, extents, epochs and times, label ties across seams, one-plane
  staging with no `to_numpy` from output, interrupted writes on one rank, a failed export
  (raised on rank 0 only, no archive left, recorded, then repeated offline) and an export
  slower than the transport timeout;
  `apps/tipf/tests/unit/parallel/test_shard_io.py` covers the streaming writers and the
  exporter; `tests/cross_package/test_tipf_handoff_to_tifft.py` also reads a two-rank KKS
  handoff through the tiprpo and tifft readers.

### tipf: binary Allen-Cahn MINRES IMEX on x-slabs (apps/tipf)

- Experimental: `parallel.decomposition: x_slab` admits `binary_allen_cahn` with
  `solver.kind: imex_fd` and `solver.imex.linear: minres` (the default). GMRES and FGMRES,
  and `imex_fd` for `multiphase_kks`, stay refused by name.
- Experimental: `tipf.parallel.imex.SlabHelmholtzOperator`, the matrix-free
  `H = I + dt·L·κ·(-Δ_h)` (5-point in 2-D, 7-point in 3-D) on one rank's owned planes: each
  application copies its operand into a ghosted buffer, refreshes the ghost planes over a
  `tidist` slab schedule and applies the stencil through the slab's compiled neighbour map.
  `tipf.parallel.imex.SlabIMEXIntegrator` drives tisolvers `MINRESSolver` with
  `reductions=ctx.reductions`; its vectors cover the owned planes only (padded to
  `ceil(Nx/R)` planes, identity rows on the padding), so no reduction includes a ghost.
- Experimental: lifted Dirichlet on x-slabs: every rank solves
  `[P H P + (I - P)] w = P(b - Hg)` when any face is Dirichlet, projecting each operand
  before its exchange, and recovers `u = g + P w` with the exact writeback; `Hg` (one
  exchange of `g`) is cached for an unchanged coefficient.
- Experimental: the IMEX step's status and iteration count ride the per-step collective
  status check: a non-converged solve leaves `phis` unchanged and raises the serial
  `RuntimeError` on every rank, and ranks that disagree on either number raise too. The rank
  records list the IMEX allocations and the operand exchange bytes.
- Experimental: a failure on one rank while the x-slab IMEX strategy allocates its operator
  and solver fields is raised on every rank, like the other setup failures (a second setup
  status gather closes the strategy build).
- `IMEXStepResult` documents MINRES's raw status codes and that `linear_residual` is the
  absolute true residual of the solved system; it gains `rhs_norm` (the denominator), and
  the `absolute_residual` and `relative_residual` properties (`None` for a zero right-hand
  side). With MINRES `rhs_norm` is the solver's `last_rhs_norm`, so it costs no extra
  reduction; with GMRES and FGMRES it is reduced once more after the solve.
- `StencilLaplacianOperator` and `StencilLaplacianOperator2D` take a compiled
  `neighbor_map=`; `IMEXIntegrator` passes the boundary plan's map instead of allocating a
  periodic map and replacing it (36 B per point in 3-D).
- Tests: `apps/tipf/tests/integration/parallel/test_imex_x_slab_{operator,solve,vs_serial}.py`
  compare the distributed operator with the dense 5/7-point matrix column by column; IMEX
  steps with dense elimination (`Hg`, projected right-hand side, state, true residual),
  Fourier decay, the Neumann constant mode, forcing, zero right-hand sides and a coherent
  maxiter failure; and the manager run with serial IMEX on 1, 2 and 3 ranks (bit for bit on
  one rank), a stale-halo sensitivity check, a strategy-build failure on one rank, outputs
  after `state_sync` and the allocation records.

### tidist and tipf: device record and run timers (libs/tidist, apps/tipf)

- Experimental: `tidist.device.verify_rank_devices(transport, binding, identity)`, a
  collective that gathers every rank's `(hostname, uuid)`, checks it with `verify_binding`
  when any rank has a GPU (two ranks on one GPU, or a rank without a UUID, raise
  `DeviceBindingError` on every rank) and returns the rank's device record;
  `tidist.device.cuda_device_identity()` reads the UUID, PCI bus ID, name and driver version
  of CUDA ordinal 0 through the driver library without creating a context (`None` on a host
  without one); `tidist.device.format_uuid()` writes a UUID as `nvidia-smi` does
  (`GPU-…`).
- Experimental: `python -m tipf.parallel` checks the device binding after creating the
  context and before building the manager; a failed check aborts the job on every rank. A
  CPU run checks nothing and records `verified: false`. `UnifiedSimManager` takes the record
  as `device=` and writes it into the rank record (`parallel_rank<r>.json`, key `device`).
- Experimental: `NW_TIPF_TIMING=1` switches on wall-clock timers for any tipf run, each
  timed region bracketed by `ti.sync()`: per-step seconds (first step, steady mean and
  median), the x-slab halo-exchange phases and, for x-slab `imex_fd`, the solve, matvec,
  operand exchange and reduction times with the operator-application and MINRES counters.
  `UnifiedSimManager.timings()` returns them (`None` when unset), an x-slab run writes them
  into the rank record (key `timings`), and `first_step` keeps their state after the
  compiling step. Unset, no clock is read and no synchronisation added.

### tidist and tipf: device-resident halo exchange over NCCL (libs/tidist, apps/tipf)

- Experimental: the `nccl` transport (`tidist.transport.NcclTransport`,
  `tidist.init("nccl")`) keeps halo planes and interface rows on the GPU. Exchange
  schedules allocate their staging once as Torch CUDA tensors on the rank's GPU, the Taichi
  pack and unpack kernels read and write them by device pointer, and each post is one
  `batch_isend_irecv` on a private NCCL group in `(peer, tag)` order; collectives and host
  reductions stay on a private gloo group. Two orderings, chosen by `fence=` or
  `NW_TIDIST_NCCL_FENCE`: `stream` (default; no host synchronisation, relying on Taichi and
  Torch sharing the legacy default stream; `post` and `wait` are refused inside
  `torch.cuda.stream(...)`, and closing the transport synchronises the device before the
  NCCL group is destroyed) and
  `sync` (`ti.sync()` and `torch.cuda.synchronize()` around the transfer, with a polled
  timeout). Start-up checks CUDA, NCCL, Taichi 1.7.4 on `arch=ti.cuda` and the default
  stream on every rank and refuses on all ranks alike before any device buffer exists.
  `auto` never selects it, and will not until TiPF x-slab runs over `nccl`, on two GPUs and
  on four, have matched a one-GPU run within the comparison tolerance and the `host`
  transport bit for bit; `NW_TIDIST_TRANSPORT` (`serial`, `host`, `nccl`) lets a launcher
  choose a transport for `auto`. `cuda_mpi` stays reserved. Under `stream` a stalled
  exchange raises nothing: Torch's NCCL watchdog aborts the rank at the process-group
  timeout (`NW_TIDIST_TIMEOUT`, default 600 s); the transport documentation says where the
  cause shows.
- Experimental: `TorchTensorTransport(device="cpu")` runs the `nccl` code path with CPU
  tensors over gloo (name `torch_gloo`), so the device path is tested without a GPU. The
  torch.distributed transports share `tidist.transport.torchdist.TorchDistributedTransport`.
- Experimental: `BaseTransport.allocate_buffer` and `PendingExchange.fence_seconds`;
  schedules allocate staging through the transport (`staging_bytes()`,
  `staging_location()`), take a `label=`, and `ctx.schedules.records()` lists them.
- Experimental: opt-in exchange profiling, `tidist.profile` (`NW_TIDIST_PROFILE=host` or
  `sync`): per schedule, the exchanges, messages and bytes sent, received and copied
  locally, and the seconds of the pack, post, fence, wait and unpack phases
  (`ctx.schedules.profiles()`). Under `sync` the device is synchronised before `pack` and
  `wait` start and after `pack`, `wait` and `unpack` end, so each phase holds only its own
  device work. Off by default: no clock read and no synchronisation added.
- Experimental: `python -m tidist.selftest`, run under `torchrun` on the GPUs of one node,
  compares `nccl` (both fences) with the host transport bit for bit on halo planes and
  interface rows, checks the ordering with many unsynchronised rounds, and times one refresh
  per plane size with the per-phase breakdown; `--mask isolated` repeats it with one visible
  GPU per rank. Rank 0 writes the JSON summary before the transports close
  (`tidist.selftest.run(on_summary=...)`), so a teardown that hangs keeps the result.
- Experimental: tipf `parallel.transport: nccl` is accepted (marked
  `experimental_values("nccl")`, listed in `run_metadata.json`, also when `auto` resolved
  to `nccl` through `NW_TIDIST_TRANSPORT`); `cuda_mpi` is still refused.
  `SlabHaloExchange` labels its schedules by field, and the rank record gains
  `exchange_schedules` and, when profiling, `exchange_profile`.
- Tests: `libs/tidist/tests/integration/transport/test_device_transport_cpu.py` runs the
  loopback suite's schedule programs on CPU tensors (all but `sequence_skip`, which needs a
  transport that buffers an unmatched send, and the transport-independent
  `planning_error_on_one_rank`) and requires the same bytes, both fences, R = 1 to 3, and
  pins where synchronisations and clock reads are added;
  `test_selftest_cpu.py` runs the self-test on CPU and checks that it reports a transport
  sending stale buffers and hands out its summary before any transport closes; `apps/tipf/tests/integration/parallel/test_x_slab_device_transport.py`
  requires binary explicit, KKS and MINRES IMEX x-slab runs on CPU tensors to equal the
  host-memory runs bit for bit. The R = 3 cases of these three files carry the `slow`
  marker; the default run keeps R <= 2 with both fences. The `gpu`-marked
  `test_nccl_transport_gpu.py` and `test_x_slab_nccl_gpu.py` need two GPUs and are skipped
  elsewhere.

### tisolvers: the reduction provider seam; distributed MINRES (libs/tisolvers)

- Experimental: new module `tisolvers.utils.collective` with the runtime-checkable
  `ReductionProvider` protocol (`world_size`, `sum_floats`, `max_floats`, `min_floats`,
  `or_bits`, `reduce_lanes`; every result bitwise identical on every rank), the one-rank
  identity `SERIAL_REDUCTIONS` and the `DistributedReductionsUnsupported` error.
  `tidist.reductions.CommReductions` satisfies the protocol structurally.
- Experimental: additive API. `LinearSolverBase` and every solver constructor take a
  keyword-only `reductions=` (default `None`, the serial identity). `LinearSolverBase.dot`
  and `norm2` pass the local sum through `sum_floats` when the provider spans more than one
  rank; on one rank the provider is never called, so serial results and host traffic are
  unchanged.
- Experimental: `MINRESSolver(..., reductions=ctx.reductions)` runs on owned-entry fields
  across ranks, every reduction routed and every rank taking the same branches. On more
  than one rank only the identity preconditioner is accepted.
- `MINRESSolver.last_rhs_norm` (read-only, additive): the `‖b‖` the last `solve` reduced for
  its stopping rule, global on a distributed solve; `None` before the first solve and after
  a solve that returned before reducing `b`.
- Every other solver (CG/PCG, BiCGSTAB, the GMRES variants, FGMRES, the damage solvers,
  Newton-Krylov, arc length, L-BFGS, FR-NCG) refuses a provider spanning more than one rank
  at construction, and `NewtonKrylov`, `ArcLengthSolver` and `PDASVISolver` refuse an
  injected inner solver that spans more than one rank.
- Docs: `docs/libs/tisolvers/reduction-provider.md`; Experimental tier entry in the
  tisolvers stability page.
- Tests: `libs/tisolvers/tests/unit/linear/test_reduction_provider.py`,
  `libs/tisolvers/tests/integration/linear/test_minres_split_ranks.py` (MINRES on two and
  three emulated ranks against the serial solve) and
  `tests/cross_package/test_reduction_provider_conformance.py`.

### tifem: centroid-slab config, partition, local meshes and output shards; device start guard (apps/tifem)

- Experimental: a top-level `parallel` block in the tifem config. It validates, but no tifem
  manager runs a decomposition yet: `UnifiedSimManager` refuses a `parallel.decomposition` other
  than `none` at run start, before any allocation, with `NotImplementedError` (a serial run
  would otherwise follow). `parallel.decomposition:
  centroid_slab` (whole field marked experimental, needs `allow_experimental: true`) sorts the
  elements by centroid along `parallel.axis` (`auto`: the longest extent) into one piece of
  equal element count per rank. `parallel.transport` (`auto`, `host`, `nccl`; `nccl` marked
  experimental on its own; `cuda_mpi` reserved and refused), `parallel.check_ghosts` (ghost
  check cadence in steps, 0 = off) and `parallel.debug` are valid only with it. The default,
  `none`, changes nothing.
- Experimental: the admission rule, a pure function of the config checked while it validates
  (`tifem.parallel.admission.centroid_slab_refusals`): f64 HEX8 3-D explicit dynamics with one
  material card, either `Elastic` without damage or `PowerLawModel` with forward-Euler spall
  damage (`damage.model: phase_field`, `solver_approach: explicit`, `pf_type: spall`) without
  erosion, damage subcycling or `physics.damage.initial_damage`, total-Lagrangian. f32, other
  elements, formulations and analysis types, the thermal PDE, `damage.model: auto`, initial
  damage seeds (seeding runs on each rank's piece), yield scatter, `Elastic.model: field`,
  cohesive blocks, contact walls, checkpoint/restart, element dumps, `debug.check_nan_inf` and a
  node set shared by a nodal load and another condition are refused by name.
  `assert_parallel_default_fp` refuses a decomposed run whose Taichi `default_fp` is not f64.
- Experimental: `tifem.Mesh.partition.partition_hex8_mesh` checks a HEX8 mesh and builds its
  pieces with `tidist.partition.NodePartition.from_element_labels`; `hex8_exterior_faces` marks
  the faces on the boundary of the global mesh. `tifem.parallel.decomposition.centroid_slab`
  sorts the elements deterministically and checks unique element ownership;
  `tifem.parallel.local_mesh` builds a rank's mesh in piece order (node and element sets in
  local rows, empty where the piece does not touch them; `traction` and `body_force` sets,
  which are nodal loads, only where owned; the piece's global exterior faces, from which
  `pressure_faces` takes the pressure faces so a cut face never carries pressure), scatters the
  pieces from rank 0 through files, writes the local Abaqus mesh, gives the rank's config
  (`local_config`) and checks a loaded mesh against its piece (`mesh_order_problem`);
  `tifem.parallel.output` writes the per-rank partition shards under
  `output.directory/rank<k>/`, the shard index and the run records.
- tifem depends on `nw-tidist>=0.1.0,<0.2`.
- The start-acceleration guard of the explicit routes (`StartStateGuard`) keeps its copies on
  the device: one clone per guarded field in a single SNode tree that is destroyed after the
  restore, a bitwise comparison on the device and a copy back only of the fields that
  changed. On that path no field passes through host memory or a full-size device temporary;
  the device holds the guarded fields twice while the start force is evaluated. Results are
  bitwise unchanged (pinned against the host-copy path on two explicit routes). Destroying the
  tree clears the compiled kernels, which recompile once (from the offline cache when it is
  on). The guard keeps host copies as before when no SNode tree slot is free, and on CUDA when
  the clones would leave less free device memory than the larger of 10 % of the device and
  1 GiB, or the free memory cannot be read (a `cuMemGetInfo` query of tifem's own, through
  the CUDA driver in the context current on the calling thread; the guard imports nothing
  from the experimental `tidist`); on the CPU it always clones. `StartStateGuard.record()` reports the path taken, the clone bytes and the
  free memory read, for the run records. A clone placement that fails no longer leaves an
  unfinalized `FieldsBuilder` that blocks every later kernel launch.
- Experimental: `tifem.parallel.output.write_run_metadata` writes the run's one
  `run_metadata.json` (rank 0, top of `output.directory`, serial keys), and
  `manager_writes_run_metadata(config)` is false under a decomposition, where the manager's own
  write would land in every rank directory instead.
- Docs: Experimental tier rows in `docs/apps/tifem/api/stability.md`.
- `tifem.bc_loads.pressure.HEX8_FACES` (the HEX8 face table, read-only) is public; saved
  partition pieces store its row numbers for their exterior faces.
- Tests: `apps/tifem/tests/unit/config/test_parallel_schema.py`,
  `apps/tifem/tests/integration/time_integration/test_explicit_start_acceleration.py`
  (device clones vs host copies bitwise; the clone tree freed when the start evaluation
  raises), `apps/tifem/tests/unit/mesh/test_hex8_partition.py`, `apps/tifem/tests/unit/parallel/`
  (decomposition, local meshes, output shards, three-rank
  loopback runs), `apps/tifem/tests/unit/time_integration/test_start_state_guard.py`; the
  capability marker inventory pins `/parallel/decomposition` and `/parallel/transport`.

### tisolvers: SciPy is the optional extra `nw-tisolvers[scipy]` (libs/tisolvers)

- `TwoLevelSchwarzPreconditioner`, `SparseA1Operator.assemble` and
  `tisolvers.nonlinear.lbfgsb_reference` use SciPy, which `nw-tisolvers` did not declare. It is
  now the extra `nw-tisolvers[scipy]` (`scipy>=1.15.3`); without it those raise `ImportError`
  with the install command instead of a bare `No module named 'scipy'`. `import tisolvers`
  still needs no SciPy. The workspace `dev` group lists SciPy so the tisolvers tests do not rely
  on other members pulling it in.
- Tests: `tests/unit/utils/test_optional_scipy.py`.

### tifem: `Sim_Dyn_GTN` legacy conversion refuses instead of building an unrunnable config (apps/tifem)

- `config_from_legacy("Sim_Dyn_GTN", ...)`, `UnifiedSimManager.from_legacy("Sim_Dyn_GTN", ...)`
  and the deprecated `Sim_Dyn_GTN` wrapper raise `ValueError` naming the fix (a config with a
  material card carrying `Plastic` and `GTN` blocks). Behaviour change: they used to return a
  `damage.model: gtn` config whose only card was elastic, which the manager then refused with
  "requires a GTN law on at least one active bulk domain". The legacy arguments
  (`Constitutive_Law`, `params_file`) have no mapping to a GTN card.
- Tests: the legacy-wrapper regression asserts the warning-then-refusal, and the migration unit
  tests check that no converter emits GTN damage without a GTN material.

### tifem: message and docstring fixes, `tifem-to-vtu` test (apps/tifem)

- `tifem-to-vtu` and the demo 12 post-processing script import `VTUAssembler` from
  `tiprpo.post` instead of the deprecated `tifem.IOPost.AssembleVTU` re-export. The re-export
  stays for external callers; its docstring no longer promises a removal version.
- The `DeprecationWarning` of the legacy managers (`Sim_QS_Mech` ...) names the replacement
  (`UnifiedSimManager('config.yaml').run()` or `UnifiedSimManager(config=...).run()`) instead
  of pointing at a `docs/migration.md` that does not exist.
- `UnifiedSimManager.run` documents that `strategy.execute()` runs the strategy's own
  `initialize()`. No behaviour change.
- Tests: `tifem-to-vtu` argument parsing and input checks (`tests/unit/io/test_to_vtu_cli.py`)
  and a one-element conversion to `.vtu` and `.pvd` files
  (`tests/integration/io/test_to_vtu_cli_conversion.py`).

### ticonstit 0.17.0: unused code removed, R4_innerT implemented, Johnson-Cook carrier validates (libs/ticonstit)

- **Removed** (nothing in the repository used them):
  - module `ticonstit.PFF_Elastic` (class `constitutive_model`, a placeholder that was never
    imported; see #587);
  - module `ticonstit.utils.io_utils` and its export `ticonstit.utils.read_materials`;
  - `ticonstit.Microstructure.multiphase.gibbs_simplex.gibbs_simplex_3phases` (the
    unweighted 3-phase projection; `M_weighted_gibbs_simplex_3phases` stays);
  - `StrainEnergyDecomposition.stress_total_decomposed` and
    `StrainEnergyDecomposition.spectral_stress_decomposition` (`ticonstit.PFF.SEdecomposition`);
  - `RadiationProperties.set_face_properties`, `RadiationProperties.compute_flux_static` and
    `RadiationProperties.compute_linearized_coeff_static`;
  - `ticonstit.CompositeBoxelMandel.mandel_of_tensor` (use
    `ticonstit.utils.elastic_tensor.tensor4_to_mandel`);
  - `EVP_Uni.constitutive_model.get_thermal_operators` and its never-read
    `_legacy_Stress_Update` attribute;
  - `GeneralizedGTNReturn.old_strength` (`ticonstit.GTN.generalized_stress_return`);
  - `ModalAmorBasis.traceful_weighted_modes`;
  - private helpers `CompositeLocalCZM._from_voigt6`, `HillPlasticity._t4_to_m6_raw`,
    `criteria.nixon_j2j3._denominator_scale`.
- **Fixed:** `ticonstit.utils.math_utils.R4_innerT` was a stub that returned `None`; it now
  returns `C_ijkl a_ij` and is exported from `ticonstit.utils`.
- **Validation:** `JohnsonCookGenerated` rejects `edot_ref <= 0`, `m_JC <= 0`, negative `B`,
  `n_JC` or `C_JC`, and `T_melt <= T_ref`, the bounds of the hand-written `JohnsonCook`. The
  law spec `laws/plasticity/johnson_cook.yaml` lists them under `constraints`. The parameter
  names are unchanged (`JohnsonCook` uses `n`, `C`, `m`, `edot0`; see #1092).
- `Stress_models.ElasticAnisotropic._validate_rotation` accepts any array-like, as the
  `OrientedModel` copy did; `OrientedModel` now uses it.
- tifem 0.7.1, tifft 0.2.2 and tipf 0.1.2 require `nw-ticonstit>=0.17.0,<0.18`; the
  `numerixweave` bundle pin moves the same way.

### tifem 0.7.1: rank-4 and Voigt-product helpers come from ticonstit (apps/tifem)

- `tifem.utils.math_utils` re-exports `R4_contract_R2`, `R4_ijkl_R4_ijpq`, `R4_innerT`,
  `R4_rotate`, `mult_mat_Voigt`, `mult_voigt`, `mult_voigt_4` and the `R2`, `Voigt`, `R4`
  types from `ticonstit.utils.math_utils` instead of keeping copies. Import paths are
  unchanged. `to_voigt`, `from_voigt` and `swap_indices` stay in tifem because they always
  return `ti.f64`, while the ticonstit versions follow the input dtype.

### tifft 0.2.2 and tipf 0.1.2: ticonstit 0.17 (apps/tifft, apps/tipf)

- Dependency bump to `nw-ticonstit>=0.17.0,<0.18`; no code change.

### tisolvers 0.3.0, SNode-tree budget: a clear error instead of a segfault past 512 trees (libs/tisolvers, apps/tifem, apps/tifft, apps/tipf)

- Taichi 1.7.4 holds at most 512 SNode trees per program and segfaults at the first kernel
  launch on tree 512; every manager keeps its trees until `ti.reset()`. A process that built
  more than about ten to twenty tifem managers (a sweep, a calibration loop, a notebook)
  crashed in an unrelated `from_numpy` or kernel (#1004).
- New in `tisolvers.utils.snode_trees`: `snode_trees_in_use()`, the `snode_tree_budget`
  context manager / decorator, `SNodeTreeLimitError`, `SNodeTreeBudgetWarning` and
  `SNODE_TREE_LIMIT`. Trees freed through `OwnedFields.release()` or `TreeHandle.destroy()`
  count as free until Taichi hands their ids out again.
- The tifem, tifft and tipf `UnifiedSimManager` constructors and `run()` are guarded: a build
  that would not fit, counting the trees the last build and run of the same manager took in
  this process, raises `SNodeTreeLimitError` before allocating, with the count in use and the
  remedy (`ti.reset()` then `ti.init(...)` between runs, or one process per case); the build
  that leaves no room for another warns. A first build is never refused on an estimate.
  Measured per manager: about 23 trees for a small tifem quasi-static case, 11 to 12 for
  tifft, 2 for tipf. Results unchanged.

### ticonstit 0.16.3: up-front allocation of the device local-CZM record (libs/ticonstit)

- `allocate_device_inputs(n, fill_defaults=False)` allocates the input record without
  launching the default fills; `fill_device_input_defaults(inputs)` runs them later.
- `LocalCZMDeviceSolver(..., scratch_voxels=n)` allocates the block scratch before the
  constituent laws upload their stiffness, and `LocalCZMDeviceSolver.allocate_scratch(n)`
  allocates it at any time; `solve` otherwise allocates it on first use, as before.
- Defaults unchanged, results bitwise identical. tifem 0.7.0 requires `ticonstit>=0.16.3`.

### tifem 0.7.0: composite boxels with a Chen (2021) cohesive interface, experimental (apps/tifem)

- **New `composite_boxel` config block** (needs `allow_experimental: true`): the tiprpo
  per-element geometry file and an `interface` card with tifft's `composite_boxel.interface`
  keys and defaults (`model: chen2021`, `t0n`, `t0t`, `GIc`, `GIIc`, `eta_shape`,
  `mu_interface`, `residual`, `bulk_coupling`). Users write one isotropic `Elastic` card per
  phase; the pair regions of the tiprpo voxel HEX8 mesh belong to the route.
- **New mechanical route** `composite_boxel`: pure elements run the elastic integrator of their
  phase; each pair of phases runs `CompositeBoxelIntegrator`, which gathers the Gauss-point
  strains and calls ticonstit's `LocalCZMDeviceSolver` (two phase strains, a displacement jump
  on the cut plane under the frictionless Chen law, interface damage per Gauss point) for the
  stress and the consistent, unsymmetric tangent. The interface state is committed on an
  accepted step only, so a rejected trial is rolled back exactly; a failed local Newton rolls
  the step back. Outputs `interface_z`, `interface_s`, `interface_traction`.
- **Scope:** quasi-static small strain, full 3-D HEX8, f64, nonsymmetric Krylov solvers with
  the `diagonal` or no preconditioner (the SPD preconditioners `block_jacobi`,
  `additive_schwarz` and `hp_multigrid` are refused). Tested as supported: the schema-default
  Newton-Krylov settings, `tangent_update_freq: per_step`, several pairs of phases with a
  plus-side override, nodal `traction` and `body_force` loads, and `output.format: vtu`. Every
  other combination is refused with its reason; restart from a checkpoint is refused.
- **Geometry against the mesh:** the scaled mesh's element sizes and grid order must match the
  geometry file (`a_gamma` is in the file's length unit; `mesh.scale_factor` rescales the nodes
  only), and pair elements with a phase fraction below 1e-3 are refused.
- **Limits:** an oblique plane locks stress after full separation (demo 28 keeps 10.9 to
  13.4 MPa at z = 1); a plane normal to the load separates completely and dissipates
  `A_cut Gc`.
- **Verification against tifft:** the FFT solve of the same aligned laminate agrees to 1e-14
  to 1e-13 through softening and unloading (with tifft 0.2.1). An oblique plane is not
  covered.
- **Demo 28** `examples/fem/demos/28_composite_boxel_chen_interface` (mesh generated by
  `run.py`, manifest entry `fem28_composite_boxel_bar`).
- Requires ticonstit 0.16.3 (up-front allocation of the local-CZM record); no tiprpo change.

### tifft 0.2.1: the Chen interface damage of a deck without bulk damage no longer heals (apps/tifft)

- **Fix, composite-boxel `interface` decks without bulk phase-field damage.** The local-CZM
  interface damage `z` was promoted to its accepted value (`z_accepted`, the lower bound of
  the next step's solve) only by `SimDataBridge.commit_load_step_transaction`, and the
  manager opened load-step transactions only with bulk damage enabled. A deck with only the
  `composite_boxel.interface` block (or with frozen damage) therefore kept `z_accepted = 0`:
  loading was right, but on unloading `z` fell back to the value of the current opening and
  the interface healed. On a 6x1x1 laminate with one cut voxel (rotated scheme, native
  Nyquist, `t0 = 30 MPa`, `GIc = 100 J/m^2`) loaded to `eps_xx = 9e-4` and unloaded in three
  steps, `z` went 0.994, 0.965, 0, 0 and the stress 11.4, 23.5, 24.3, 12.2 MPa, where the
  irreversible law gives `z = 0.994` throughout and the secant stresses 8.54, 5.69, 2.85 MPa.
- `MacroStrainStrategy` takes a `commit_accepted_step_fn` hook that runs after each converged
  step of the path without damage (never after a rejected one), and the manager wires it to
  the new `SimDataBridge.commit_accepted_mechanical_step`, which promotes `z` to `z_accepted`
  (a no-op without a local-CZM interface; it refuses to run with a transaction open). Plastic
  state is still committed by the step itself, and the cohesive and fiber histories only
  evolve with bulk damage. Decks with bulk damage commit through the transaction as before.
- Test: `apps/tifft/tests/integration/manager/test_local_czm_unloading.py` checks `z` and the
  stress of every step against the closed form of a series laminate with a cohesive plane,
  without bulk damage and on the `composite_boxel.bulk_pf` route (same interface state).

### tifem: a GTN card without the GTN damage block is refused (apps/tifem)

- **Validation.** The GTN integrators are selected by `physics.damage` alone, so a material
  with a `GTN` block (or a `GeneralizedAnisotropicGTN` behaviour) and no
  `physics.damage: {enabled: true, model: gtn}` ran on the plain plastic integrator with no
  void growth and nothing reported (issue #1017). `SimConfig._validate_gtn_cards_need_gtn_damage`
  now refuses it and names the cards, what the damage block says (absent, disabled, or another
  model) and the missing key. A thermal-only run (mechanics disabled) is not refused.
- Tests: `apps/tifem/tests/unit/gtn/test_gtn_config_schema.py`.

### tifem: the energy-minimiser refusal names the solvers of every analysis type (apps/tifem)

- `solver.mechanical.type: lbfgs` / `fr_ncg` were already refused on every route
  (`_validate_no_energy_minimiser`, issue #1028); the message now lists the solvers that run:
  `newton_krylov` or `newton_raphson` for `quasi_static` and `implicit_dynamic`,
  `explicit_central_diff` for `explicit_dynamic`. The capability catalog's disabled-option
  reason says the same. The refusal test covers the explicit-dynamic route too.

### tifem: an anisotropic Criterion on a route that integrates J2 is refused (apps/tifem)

- **Validation.** A material-level `Criterion` (`hill48`, `yld2004_18p`, `yld2011_27p`,
  `nixon_j2j3`) is read only by the generalized-GTN integrator. On a `Plastic` card (built as
  `EVP_Uni`), a classical GTN card (`GTN_Uni`) or a `HyperElastic` card (which reads
  `HyperElastic.Criterion`) it was accepted and integrated as isotropic J2, on every
  formulation and analysis type. `SimConfig._validate_anisotropic_criterion_is_wired` refuses
  those cards and names the routes that honour the criterion (`HyperElastic` with
  `log_strain_associative` on total Lagrangian, generalized GTN on explicit total Lagrangian).
  Elastic cards and thermal-only runs are not refused. Wiring the criteria: issue #1082.
- Tests: `apps/tifem/tests/unit/config/test_anisotropic_criterion_schema.py`; the two strict
  xfails of `tests/cross_package/aniso_plasticity_block/test_small_strain_homogeneous_parity.py`
  now assert the refusal, and its two known-gap tests install the criterion after validation to
  keep pinning the J2 collapse. Docs: `docs/apps/tifem/anisotropic-plasticity.md`.

### tifem 0.6.3: saturated damage no longer sets the reaction limit; inverted Gauss points stop the run; dt floor 5e-4 (apps/tifem)

- **Forward-Euler damage reaction limit.** The reaction-limited step took the largest local
  reaction tangent `K2` over every live Gauss point and skipped an element only when all its
  nodes were exactly 1. `omega''` and the drive `H` are largest where the damage is saturated,
  so points the clamp and irreversibility already hold drove dt towards zero (the demo 26
  F-bar run reached `K2 = 8.9e13` and dt `3.9e-14 s`). The sweep cannot oscillate; the limit
  only keeps a node from overshooting the stationary value of its residual, and that
  overshoot is bounded by the node's room `1 - phi`. An element whose nodes all have room
  `<= 1e-3` (`_REACTION_SATURATION_ROOM` in `FE_integrators/_pf_base.py`) is now left out of
  the maximum; below saturation the bound is unchanged. Both damage fields and the sub-sweep
  counts use it. No pinned explicit phase-field value moved.
- **Inverted Gauss points (`MechanicalVPFIntegrator`, TL, per-integrator route).** The return
  takes each point's rate of deformation from its mid-step Jacobian inverse and the force uses
  its `F^-1`; nothing checked `det F` on this route. A live point with `det F <= 0` at the end
  of the step or at the mid-step configuration is now skipped; unless
  `damage.erosion.min_jacobian` erodes its element at the end of that step, the explicit step
  driver raises with the element, the point, both `det F` values and the remedies
  (`gp_inversion_failure`). 2x2x2, F-bar and one-point routes; no kinematics are clamped.
  `docs/apps/tifem/workflows/fbar-hex8.md` gains a "Limits" section (F-bar with the ASB
  driver needs `min_jacobian`; the one-point HEX8 with hourglass control is the tested
  element for demo 26), as do the `mesh.volumetric` description and the demo 26 README and
  `config_3d_fbar.yaml` (kept; the run stalled at 1.84 us).
- **dt floor.** `solver.time.min_dt_ratio` defaults to `5e-4` (was `1e-6`): the demo 26 F-bar
  run sat at `3.8e-4` of its initial step for six hours, while the sound runs reach at least
  `3.3e-2` (demo 26 3-D) and `5e-3` (every explicit phase-field test file passes with a
  `5e-3` floor). With damage subcycling a damage bound is compared as `max_substeps` times the
  bound. `ExplicitDtCollapse` names the governing bound (`P-wave`, `Phi reaction` or
  `Phi_shear reaction` with its `K2`). Configurations that set the value keep it.
- Tests: `unit/pff/test_pf_integrator_base.py` (saturated element out of the maximum at any
  drive, the plain maximum below saturation, a monotone bounded approach to saturation under
  the gated bound), `integration/pff/test_gp_inversion_guard.py`,
  `unit/time_integration/test_explicit_dynamic_cfl_dt.py`,
  `unit/manager/test_explicit_dynamic_strategy.py`,
  `unit/pff/test_damage_subcycling_controller.py`.

### Packaging for the public beta (workspace, every member)

- **Metadata.** `[project.urls]` point at the public `NumerixWeave/NumerixWeave` repository and
  the docs site, with `Documentation` and `Changelog` added. `license = "MIT"` (PEP 639) with
  `license-files = ["LICENSE"]`; each member carries a copy of the root `LICENSE`, so the
  file is in every wheel and sdist. The `License ::` classifier is gone (PEP 639 forbids it
  next to a license expression). Development status follows the beta release plan. Member README links
  to repository files point at the public repository, so they work on PyPI.
- **One Python window.** Every member says `requires-python = ">=3.10, <3.14"`; the libraries
  were uncapped. `taichi` 1.7.4 ships `cp310`..`cp313` wheels only (MONOREPO_LAYOUT.md §8).
- **Bounded member requirements.** Applications name libraries as
  `nw-ticonstit>=0.16.2,<0.17` (current version, next minor under 0.x SemVer);
  `tools/check_dependency_graph.py` enforces it as R5 (`INV-DG-4`) because uv ignores
  specifiers on workspace sources. tifft and tipf raised their floors to the current library
  versions (`nw-ticonstit>=0.16.2`, `nw-tiprpo>=0.6.0`).
- **`numerixweave` 0.1.0, the umbrella (bundles/numerixweave).** Base install: `nw-ticonstit`,
  `nw-tisolvers`, `nw-tiprpo`; extras `[tifem]`, `[tifft]`, `[tipf]` (one application each)
  and `[all]` (no `[gui]`, the Studio client is a separate repository). It holds
  no code: `module-name = []` makes `uv_build` build a metadata-only wheel. The dependency
  checker enforces this as R6 (`INV-DG-5`: a bundle holds only `pyproject.toml`, `README.md`
  and `LICENSE`).
- **Wheel contents and smoke test.** `uv build --all-packages` produces one wheel and one sdist
  per distribution with no tests, caches or data files. tifem and tifft keep a few stray
  source-tree files out of their artifacts (`source-exclude`: `Mesh_base.old`, two pumapy logs,
  a benchmark script named like a test, a TexGen scratch script with machine-local paths);
  a machine-local path is dropped from `ticonstit/generated/GENERATED.md`.
  `tools/smoke_test_wheels.py` checks every artifact's contents and metadata, installs the
  wheels offline into a fresh venv and, from outside the checkout, imports every package and
  runs one small solve per application (exit codes 0/1/2; unit tests in
  `tools/tests/test_smoke_test_wheels.py`, the full run opt-in with `NW_WHEEL_SMOKE=1`).
- **Install guide** (`docs/installation.md`): `pip install` of each package and of the umbrella
  extras without a checkout, the platform table, how to get a CUDA build of PyTorch (the
  workspace's index routing does not reach wheel consumers), the extras of every member, the
  developer install and commands to check an install. Marked as not yet on PyPI.

### Packaging follow-ups (workspace, every member)

- **Author names.** Every member `pyproject.toml` lists authors, and every `mkdocs.yml`
  `site_author` and the PDF build metadata name the person, not the GitHub handle:
  `Shmuel Osovski`, `Stylianos Tsopanidis`, `Ilya Slobodkin`, `Lev Misiuk`. Names only; the
  maintainer entries keep the one project contact address.

- **`nw-flowtrace` is not published and no extra installs it.** `nw-tifem` no longer has a
  `gui` extra (it held only `nw-flowtrace`), and `full` drops it. The capability preview
  already imported `nw_flowtrace` behind a guarded `ImportError`, so nothing in the shipped
  `nw-tifem` needs it to import or run a simulation; the "unavailable" message of
  `analysis.flowtrace.preview` no longer points at the removed extra. The member stays in the
  workspace and is still built by `uv build --all-packages`. `tools/smoke_test_wheels.py`
  installs `numerixweave[all]` only and no longer imports `nw_flowtrace`; `INV-PP-4` lists
  the extras without `gui`.
- **Stray files removed from the source trees.** `Mesh_base.old` (tifem), the two pumapy
  logs and `IOPost/Weave_Generator.py` and `Math/test_fftr.py` (tifft) were tracked, kept
  out of the artifacts by `source-exclude`, and imported by nothing. They are deleted, the
  `source-exclude` entries, the `Weave_Generator.py` ruff ignore and the matching docs lines
  are gone, and the smoke test still rejects `.old` files in an artifact.
- **Navigation.** `docs/installation.md` is in the docs navigation after Home.
- **Taichi floor `>=1.7.4`** in every member: 1.7.4 is the only release with CPython 3.13
  wheels, and the supported window is Python 3.10 to 3.13. `uv.lock` is re-resolved
  (specifiers only; no package version moved).
- **`nw-capabilities` is listed as published** (alpha, the capability contracts and the
  optional local service) in `MONOREPO_LAYOUT.md` §1 and §9, `docs/installation.md`,
  `SECURITY.md`, the issue-template package dropdowns and the release name-check list;
  `nw-flowtrace` is listed as unpublished. The public README draft gains a row.

### tifem 0.6.2: an erosion event moves no nodal array between device and host (apps/tifem)

- **Performance, explicit erosion routes.** `ErosionDriver._apply_new_erosion` read the
  element masks, the rebuilt mass, the velocity and acceleration (twice), the previous-step
  copies, every damage lump (three times each), every phase field and the positions back to the
  host on each eroding step, changed them in numpy and wrote them back: 33 full-field transfers
  per eroding step on the fem/26 route (per-integrator forward Euler, `mode: delete`, coupled
  phase field, no wall), counting the ledger's and the corrector's mass uploads.
  The event now runs on the device:
  - the new elements with their reason and latch are compacted into a fixed buffer, and the
    orphans follow from integer live-element counts per node (exact in any order); only that
    list and the new orphan nodes are read back;
  - the mass is rebuilt by the integrator as before; the nodes no new element touches keep
    their previous mass exactly (`keep_untouched_mass_kernel`: on a parallel backend the atomic
    reassembly could move their last bits), and the acceleration, kinetic mass, corrector mass,
    frozen-dof mask and the corrector's own mass field are restated in one elementwise kernel,
    on the touched nodes and the orphans only: every other node keeps its values (rewriting it
    as `a * (m / m)` is exact on the CPU but not under CUDA's unsafe floating-point math);
  - the orphans' velocity and acceleration are zeroed, their phase fields pinned to 1, the
    previous-step reaction restated and the damage lumps given their placeholder by masked
    device assignments; the damage lump's finiteness check is a device count;
  - the host mirrors (`m_kin`, the strategy's lumped mass and frozen dofs, `orphans`,
    `_deleted`) are patched from the compacted list of touched nodes and their new mass, so
    they keep their values; neither the corrector nor the ledger uploads anything afterwards;
  - without an active wall the event no longer reads the positions and displacements.
  An event too large for the buffers (8192 new elements, 32768 node entries) takes the
  full-array path, and so does one whose scalar checks fail: the listed new elements must
  number the erosion check's count, the deleted elements (`compression_only`) the host count
  plus the new ones, the patched host orphans the device count, and no untouched live node's
  rebuilt mass may differ from its old one by more than reordering noise (relative 1e-10, 1e-5
  for an f32 mass). A latch written without a reason code (outside the pass, or present at
  driver start) is then rebuilt from the latch as before; the grouped route refuses a moved
  untouched mass, as it refuses a broken support. On the erosion column test (the fem/26 route) an eroding step went from 29
  nodal and 2 element-sized transfers, plus 2 corrector uploads at the next step (33), to 4
  short-list reads and nothing afterwards.
- **State bitwise unchanged on one CPU thread.** Every restated value is the numpy element
  operation (`a * (m_old / m_new)`, copies, fills), so displacement, velocity, acceleration,
  stress, mass and both phase fields are bitwise the previous result; the delete-mode digest
  and the erosion-off digest are unchanged. The booked kinetic work `E_kin_eroded` and the
  restated `C` term are now device sums: their last bits (and those of `balance`) differ from
  the numpy sums; the ledger tolerances are unchanged.
- **Grouped per-material route.** The support checks of the rebuilt mass and damage lump are
  device counts; the new device writes are scratch fields or fields the grouped snapshot
  already covers, and the ledger's device mass copies are re-uploaded after a rollback (also
  one after an exception raised between the restatement and the host mirror update).
- `PFIntegratorBase.lumped_damage_mass(..., validate=True)`: the nonfinite check is a device
  count (an exponent-bit test that fast math cannot fold away, lesson L392); `validate=False`
  skips it, as on the shared phase adapter.
- `ExplicitDynamicStrategy._install_erosion_mirrors` replaces `_install_grouped_erosion_mass`.
- The log-row sums (`ledger_row_kernel`) and the event's kinetic work accumulate in f64
  whatever `default_fp` is; an f32 run summed them in f32 before.
- The collapse latch writes its reason codes through the same accessor as the event, so the
  grouped assembly, which has no `_ero_new`, can use `min_cfl_ratio`.
- Tests: `apps/tifem/tests/integration/pff/test_element_erosion_device_events.py` (device event
  against the host reference, `_helpers/erosion_host_oracle.py`, in every volumetric mode and
  both erosion modes; buffer fall-backs; transfer counts and the no-nodal-transfer budget),
  kernel tests in `test_element_erosion_device_pass.py`. `test_steps_without_erosion_read_no_array_back`
  patched only `Field`, whose transfer methods both concrete field classes override, so it
  checked nothing; it now patches `ScalarField` and `MatrixField` too.
- Docs: `docs/apps/tifem/workflows/element-erosion.md` (device event; the time-step bullet no
  longer says the explicit step is fixed at initialization).

### Demo meshes are generated, not committed (examples, tools)

- **Removed from Git:** 31 FEM demo mesh files (117 MB): the `.inp` meshes of demos
  00–05, 10–15, 21 and `demo_RMT` (base, `refined_*` and `cube_n32`), the gmsh `.msh`
  intermediates beside them and the 04b copy of the round bar. Each is rebuilt byte for
  byte by a generator: `tools/gen_fem_meshes.py`, `tools/refine_hex_inp.py`, or the
  demo's own `gen_mesh.py` / `_gen_mesh.py` (checked with gmsh 4.15.2, meshio 5.3.5). No
  demo result or regression pin moves. Demo 04b's `meshes` is a link to demo 04's.
- **Removed from Git, unread:** `apps/tifem/Data/Meshes/` Taylor_Cyl, Taylor_Cyl_small
  and RVE (`.inp`, `.msh`), `Itest.msh` and `dogbone_with_grips.msh` (105 MB), and
  `apps/tifem/Data/input_files/test_model.yaml`, which named one of them. No code, config
  or test read them.
- **New: `examples/meshes.json` and `tools/gen_all_meshes.py`.** The manifest lists
  every FEM demo mesh (34 entries) with its path, generator call, size class and a
  `generate` flag: true for the small meshes the quick demos and tests read, false for
  the large ones. `python tools/gen_all_meshes.py` builds the flagged set; `--all`,
  `--only NAME...`, `--list` and `--force` change the selection. Meshes with a pinned
  digest are checked after generation. The gmsh meshes need gmsh, now in the workspace
  `dev` group (`uv sync --all-packages` installs it).
- **Demos build their own mesh.** `run.py` of demos 00–05, 04b, 10–14, 16, 17, 21
  and `demo_RMT` builds a missing mesh from the manifest before loading the config
  (12/14/17 keep their `impact_bar_n<N>` path; 15/18 already did this).
- **Tests:** the root `conftest.py` provides `demo_meshes("<name>", ...)`, which builds
  the named meshes once. When a mesh needs gmsh and gmsh is missing (an environment
  synced without the `dev` group) the test skips and says so; with `NW_REQUIRE_GMSH=1`
  it fails, and so does `test_gmsh_imports_when_the_gate_requires_it` in
  `tools/tests/test_gen_all_meshes.py`. `tools/demo_vv.py stage-meshes` builds missing manifest meshes before
  packing them for the cluster.
- `tools/gen_fem_meshes.py`: `gen_notched_bar`, `gen_impact_bar` and
  `gen_taylor_cylinder` take optional explicit edge counts, which the shipped meshes
  need (51 x 51 x 2, 11 x 11 x 51 and 10 / 60 nodes). `gen_plate_hole_quarter` and
  `gen_round_bar_quarter` take `gmsh_options` (and the bar `n_layers`): the shipped
  demo 02 and 04 meshes are `Mesh.MeshSizeMax 0.2`, `Mesh.Smoothing 0`,
  `Mesh.RecombineOptimizeTopology 0`, 60 layers for the bar. gmsh is initialized
  without the user's `~/.gmshrc` / `~/.gmsh-options`, whose saved options changed the
  unstructured meshes.
- **Still committed:** the hand-made meshes of demos 22–24.

### tifem 0.6.1: the deformed-mesh regrow after a collapse erosion reads the device length (apps/tifem)

- **Performance.** `ExplicitDynamicStrategy._regrow_deformed_cfl`, run after elements erode
  for a collapsed length (`damage.erosion.min_cfl_ratio`), read the nodal positions,
  displacements, connectivity and erosion mask back to the host and computed every live
  element's `V / A_max` in numpy (~9 s per eroding step on the 2.95 M-element fem/26 shell).
  It now uses `_min_current_dilatational_length`, the device reduction the periodic
  deformed-mesh check already uses: the same length, the same eroded-element exclusion
  (both erosion modes), every supported element type (HEX8, HEX20, Tet4, Tet10), one scalar
  back. Other connectivities and non-f64 fields keep the numpy form.
- With no live element left, the device reduction returned the largest f64 rather than `inf`
  and was taken as a length; it now counts as no length, as the numpy form does, so the regrow
  leaves the step unchanged there.
- The regrown step equals the numpy-path step to rounding (`det` by cofactors against LU).
- Tests: `apps/tifem/tests/unit/time_integration/test_explicit_dynamic_cfl_dt.py`.
- **Diagnostics, forward-Euler phase-field route.** The once-a-minute `dt bounds` progress line
  (subcycled and unsubcycled) keeps every existing field and closes with the Courant number
  of the step taken on the smallest element, `cfl_factor * dt / P-wave bound`, and the rescale
  rule, e.g. `Courant number 0.900 on the smallest element at the last deformed-mesh check
  (limit 1; dt rescaled to cfl_factor 0.5 when above 0.9 at a check every 10 steps)`. The
  printed P-wave bound carries `cfl_factor`, so a step above it is not a violation. No
  behaviour change.
- Docs: the `cfl_factor` schema description, `docs/apps/tifem/architecture/overview.md` and
  `docs/apps/tifem/workflows/forward-euler-damage-subcycling.md` state that `cfl_factor` sets
  the step at the start and after each rescale, that the total-Lagrangian check runs every 10
  steps and cuts dt only once the Courant number would exceed 0.9, and that with damage
  subcycling the mechanical limit sets the step, so the drift shows there. Tests:
  `apps/tifem/tests/unit/manager/test_explicit_dynamic_strategy.py`.

### Distribution names are `nw-` + the import name (all members, workspace)

- **Packaging change.** The six member distributions are renamed for PyPI:
  `ticonstit` → `nw-ticonstit`, `tisolvers` → `nw-tisolvers`, `tiprpo` → `nw-tiprpo`,
  `tifem` → `nw-tifem`, `tifft` → `nw-tifft`, `tipf` → `nw-tipf`. `tifft` is taken on
  PyPI by an unrelated project; `nw-capabilities` and `nw-flowtrace` already carried the
  prefix. Import names, source folders, config keys, entry-point names and docs paths do not
  change: `pip install nw-tifem` still gives `import tifem`.
- Inter-member dependency specifiers, the self-referencing `full` extras, the root
  `[tool.uv.sources]` keys and `uv.lock` use the new names. `uv … --package` takes the new
  name (`uv sync --package nw-tipf`). The capability descriptors report `nw-tifem`,
  `nw-tifft` and `nw-tipf` as their distribution.
- Release tags use the distribution name: `nw-tifem-v0.6.0`.
- No version bump: none of these distributions has been published, so each new name starts
  at the member's current version.
- An existing environment still has the members installed under the old names. Re-sync it
  once (`uv sync --all-packages`) so the editable installs are recreated under the new names.

### ticonstit 0.16.2: one first-law EOS energy, read by the spall drive (libs/ticonstit, apps/tifem)

- **Behavior change, `EOS.energy: full`.** The `-p dJ` term of the internal-energy update
  (`EVP_Uni.CPP_EOS_eff_full`) used the undegraded EOS pressure, so a spall-damaged point in
  tension gained the work of the intact tensile pressure while carrying only `wt p`. It now uses
  the pressure the material carries: `wt p` in tension, `p` in compression, at this step's
  `wt`. The update is implicit in `E` and solved per pressure branch in closed form
  (`EOS_functions.full_energy_update`; `full_energy_denominator` takes an optional `weight`,
  default 1). Both branches give the same sign of the end pressure while their denominators
  are positive, so exactly one is consistent (both, with equal `E`, at `p = 0`); otherwise the
  end pressure is taken as zero. Before, a step that changed the pressure sign was not treated
  specially: both ends used the undegraded pressure. An intact point (`wt = 1`) and a step in
  compression are bit-identical. A closed tension cycle at fixed spall damage now returns
  exactly the work of the carried pressure. No demo sets `EOS.energy: full`. On a material point
  at `d_t = 0.99` pulled to `J = 1.01` the spall drive (`eos_energy: full`, which integrates the
  undegraded tensile pressure at this `E`) rises by 0.6 %; `E` itself drops from 8.1 MJ/m³ to
  14 J/m³ on the elastic path.
- **Behavior change, implicit plastic PF route.** The `E_int_eos` that tifem's
  `PFDriveAccumulatorMixin` builds for the spall drive (the mechanics does not carry the EOS
  there) was heated by `chi` times the undegraded work. It now follows the EOS return's
  `plastic_work` rule, `chi J ws sigma_y,eff d eps_p` with `ws` after the spall closure, so both
  routes give the same `E` for the same history. The binding refuses `EOS.energy: full`,
  volumetric plastic flow and an EOS drive on a live-state route without the EOS stress (the
  explicit route always carries the EOS when the drive has one). The explicit route is
  unchanged. No demo runs an EOS material on the implicit route.
- Tests: `libs/ticonstit/tests/integration/evp/test_cpp_eos_eff_full_carried_pressure.py`,
  `apps/tifem/tests/integration/pff/test_eos_energy_route_equivalence.py`. `apps/tifem`
  requires `ticonstit>=0.16.2`.

### tifem 0.6.0: forward-Euler damage subcycling inside the explicit step (apps/tifem, examples)

- **New, opt-in.** `solver.time.damage_subcycling` (`enabled`, `max_substeps` default 32,
  `max_damage_increment` default 0.05) on the forward-Euler phase-field route
  (`damage.solver_approach: explicit`). With it on, the step follows the mechanical limits
  (the spall diffusion limit leaves the base step), capped by `max_substeps` times the stable
  damage step and by a damage-increment controller; both damage fields advance in
  `N = ceil(dt / dt_damage)` sub-sweeps at frozen displacement, stress and drive histories,
  spall then shear in each sub-sweep. `PF_R` max-reduces the reaction tangent over all
  sub-sweeps; one host read per step checks every sub-sweep's stability and redoes only the
  damage sweeps (from device copies, with more sub-sweeps) when a tangent grew past the
  estimate. A step whose largest nodal damage rise exceeds `max_damage_increment` caps the
  next step in proportion (no rollback). The cap and the driver tangents are checkpoint
  controls; the progress line reports the sub-sweep count and the bound that set the step.
  Refused on the grouped per-material spall route.
- **Off by default and bit-identical when off**: the coarse demo fem/25 column (14,729 steps)
  and the coarse demo fem/21 coupled plate (4,103 steps) match the previous commit bitwise,
  with and without an `enabled: false` block.
- `ExplicitDynamicStrategy._base_step_damage_cfl_dt` is the hook that keeps the damage
  diffusion limit out of the base step.
- Demo fem/26: `config_3d_subcycled.yaml` (opt-in copy of `config_3d.yaml`); the pinned
  configs are unchanged. Docs: `docs/apps/tifem/workflows/forward-euler-damage-subcycling.md`.
- Tests: `apps/tifem/tests/unit/pff/test_damage_subcycling_controller.py`,
  `apps/tifem/tests/e2e/test_forward_euler_subcycling_spall_column.py`,
  `apps/tifem/tests/e2e/test_forward_euler_subcycling_coupled.py` (slow).

### ticonstit 0.16.1: the EOS internal energy is heated by the plastic work actually done (libs/ticonstit, apps/tifem)

- **Behavior change.** `EVP_Uni.CPP_EOS_eff` / `CPP_EOS_eff_full` (the explicit VPF route's EOS
  return) heated the Mie-Grüneisen internal energy by `chi J sigma_y,eff d eps_p`, the
  undegraded flow stress, while the carried deviator is `ws s_eff`. A sheared-out point
  (`ws -> kappa`) flowed almost for free yet gained energy as if intact; `E` feeds the
  compressive pressure, which is never degraded, so a hot damaged point pushed itself open (a
  closed strain cycle at high shear damage created energy, and the fem/26 3-D shell blew up at
  3.234 µs). `E` now gains `chi J ws sigma_y,eff d eps_p` per reference volume (`ws` after the
  spall closure), the same work that heats `El_Temp`. An intact point (`ws = 1`) is bit-identical,
  and so is every model without shear degradation of the deviator (spall-only with the default
  closure `none`: fem/01, fem/25). Coupled ASB/spall materials with an EOS (fem/26) change after
  damage starts: on the fem/26 2-D quick config (h = 25 µm, to 0.4 µs) the state is bit-identical
  up to the first step after the first shear damage, and at 0.4 µs `E_int_eos` max/mean go from
  605/40.3 to 56.7/25.9 MJ/m³, with the spall and pullback checks of
  `test_demo26_zhang2023_expanding_shell.py` still passing. fem/25 is bit-identical over its
  18931 steps. `EOS.energy: full` adds its `-p dJ` term on top, unchanged.
- The PF shear drive is unchanged: its plastic term is the undegraded work in its own history
  `W_p_dev` (`plastic_work_dev_increment`); it never read `E_int_eos`.
- Tests: `libs/ticonstit/tests/integration/evp/test_cpp_eos_eff_first_law.py`,
  `apps/tifem/tests/integration/pff/test_eos_damaged_layer_patch.py`. `apps/tifem` requires
  `ticonstit>=0.16.1`.

### tiprpo 0.6.0: composite-boxel geometry for tifem: voxel HEX8 meshes and perfect bond (libs/tiprpo, examples, 2026-11-19)

- `libs/tiprpo` is 0.6.0 (new API); `apps/tifem` now requires `tiprpo>=0.6.0`.
- Experimental: `tiprpo.pre.mesh.voxel_hex8.voxel_hex8_mesh` / `write_voxel_hex8_mesh`
  build a voxel-conforming HEX8 mesh from an xyz label image (one element per voxel,
  label = integer region cell set, node and quad face sets `left`/`right`/`front`/`back`/
  `bottom`/`top`).
- Experimental: `tiprpo.pre.microstructure.composite_boxel_geometry` /
  `composite_boxel_hex8_mesh` coarse-grain a fine four-phase label image into elements and
  write the per-element geometry NPZ (`elem_id, mat_id, kind, pair_code, c_plus, normal,
  a_gamma, phase_fractions`; `write_composite_boxel_geometry` /
  `load_composite_boxel_geometry`). Pair normals come from ComBoNormal; `a_gamma` is the
  exact plane cut area over the element volume.
- New `periodic=` option on `supervoxelize_image_torch` and the new
  `interface_strength_torch`: `periodic=False` treats the image faces as free surfaces.
  The default stays periodic, so tifft's normals are unchanged. Free faces are the default of
  the new geometry builder: the periodic stencil tilted cut-element normals at specimen faces
  by 20-60 degrees on the test image.
- Experimental: demo `examples/fem/demos/27_composite_boxel_perfect_bond` fills tifem's
  `Elastic.model: field` card with ticonstit's perfect-bond laminate on cut elements
  (`perfect_bond.perfect_bond_field`). `tests/cross_package/test_composite_boxel_perfect_bond_field.py`
  checks it against the point law, the closed-form laminate and a laminate column.
- ticonstit: new host/device parity test for the Chen-2021 local CZM along softening,
  unload and reload (`tests/unit/cohesive/test_local_czm_host_device_parity.py`).

### tifem: the erosion pass runs on the device (apps/tifem)

- With `damage.erosion` on, a step in which nothing erodes now reads only scalars back to the
  host. The energy ledger keeps its previous-step nodal copies (`u`, `v`, `a`, `F`, `R`) as
  device fields and adds each step's `W_F`, `W_R`, `C` and kinematic-defect terms with one
  device reduction; a log row's kinetic and element energies are another. The collapse trigger
  (`min_cfl_ratio`) compares each live element's `V / A_max` with its reference length on the
  device, through the same per-element length the deformed-mesh CFL refresh uses; the
  reference lengths are a device field filled once. Erosion events (mass rebuild, freezing,
  contacts, damage lumps) still run on the host. Before, every step read the nodal state back
  and, with `min_cfl_ratio`, recomputed every element's length in numpy: 8.8 s per step at
  2.95 M HEX8 against a 0.11 s device step. Which elements erode, and when, is
  unchanged; the ledger values change in their last bits (summation order).
- Contact routes still build the touching-wall dof mask on the host and upload it when it
  changes; their walls keep their state on the host anyway.

### tifem: element erosion without the damage trigger (apps/tifem)

- `damage.erosion.phi_threshold: null` turns the damage trigger off: no element is eroded for
  its damage, a fully damaged element stays in the mesh, the phase-field operators and the
  force, and only `min_jacobian` and `min_cfl_ratio` remove elements. The damage test is
  compiled out of the criterion kernel. `SimConfig` refuses an enabled block with no trigger
  left, and `mode: compression_only` without `min_jacobian` (a collapsed element is deleted
  under either mode). The default stays 0.99; existing configurations run unchanged.
- fem/26 (Zhang 2023 shell) `config_3d.yaml` enables the collapse trigger alone
  (`phi_threshold: null`, `min_cfl_ratio: 0.1`, `mode: delete`): the paper's model has no damage
  erosion, and the h = 10 µm run stopped at 3.24 of 4 µs with `ExplicitDtCollapse` on one
  crushed element of the spall plane.

### `deviatoric_spall_closure: amor_tension` renamed `mean_stress_unilateral` (libs/ticonstit 0.16.0, apps/tifem)

- The closure is not the Amor split (it restores the deviator fully under a compressive trial
  mean stress, switches on that mean stress rather than `tr eps`, and pairs with a spall drive
  without deviatoric energy), so it is renamed `mean_stress_unilateral` in ticonstit
  (`DEVIATORIC_SPALL_CLOSURES`, `spall_closure_mean_stress_unilateral`) and in the tifem schema.
  `amor_tension` stays accepted as a deprecated alias in both (a `DeprecationWarning` names the
  new value); tifem stores and dumps the new name, and ticonstit keeps
  `spall_closure_amor_tension` as the same function object. The default (`none`) is unchanged,
  so default dumps do not change. `libs/ticonstit` is 0.16.0; tifem, tifft and tipf require
  `ticonstit>=0.16.0`.
- **Behavior change (apps/tifem).** The closure on a configuration without a `Plastic` card or
  GTN damage (the degraded-elastic phase-field route, which never calls a return map) is now
  refused at validation; it used to be ignored silently. The message points to the
  `modal_amor` / `spectral` splits.

### Experimental phase-field tension/compression splits (apps/tifem)

- `PF_model.pf_type` and the new `PF_model.mechanical_degradation` accept `spectral` (Miehe)
  and `modal_amor` (stiffness-eigenmode split, Amor on an isotropic stiffness), with tifft's
  pairing rules (`modal_amor` is a matched pair; no `allow_split_mismatch`), and
  `params.dev_degradation_beta` for the modal-Amor pair. `physics.damage.pf_type` accepts the
  same values. Implemented on the quasi-static small-strain degraded-elastic route only
  (`FE_integrator_Disp_PF_Elastic` takes the split's stress and fixed-phi tangent; the drive
  weights the traceless energy with `dev_degradation_beta`); total-Lagrangian, dynamic,
  plastic, GTN, EOS, anisotropic, oriented, f32 and eigenstrain configurations are refused at
  validation. Checked at Gauss points against NumPy Amor and Miehe references (stress,
  tangent, drive) and on a hydrostatic-tension stagger against the homogeneous AT2 curve.
- Experimental: tifem `materials[].PF_model.pf_type`, `materials[].PF_model.mechanical_degradation`
  and `physics.damage.pf_type` values `spectral` and `modal_amor` need `allow_experimental: true`.
- Experimental: tifem `materials[].PF_model.params.dev_degradation_beta` (whole field) needs
  `allow_experimental: true`.

### Phase-field family presets (apps/tifem)

- `PFParams.model` gains `at2_miehe` (AT2: `xi = 0`, `omega = (1-d)^2`, `c_alpha = 2`, from
  `Gc`, `ell`) and `wu_pfczm` (Wu PF-CZM: `xi = 2`, `a1 = 4 E Gc/(pi ell ft^2)`, `c_alpha = pi`,
  from `Gc`, `ell`, `ft` and `softening` = `linear` | `exponential` | `cornelissen`), with
  tifft's spelling; ticonstit's `normalize_pf_params` builds the coefficients on every tifem
  phase-field route. `xi` is validated to {0, 1, 2}. A preset (including `zhang_spall_pfczm`)
  now fixes `xi` (so the `history` + `cg` warning and the initial-damage family check read the
  right family) and refuses a hand-set `m`, `a1`-`a3` or `c_alpha` that the normaliser would
  have overwritten; dumped preset cards omit them. `ft` is refused on `canonical` and
  `at2_miehe` cards (it was ignored), `softening` off `wu_pfczm`. `wu_pfczm` refuses a card
  without an isotropic `Elastic` block. Reference tests: homogeneous AT2 peak
  `(9/16) sqrt(E Gc/(3 ell))` and stress-strain curve; Wu damage onset at `H = ft^2/(2 E)` and
  the crack energy `Gc` of a fully broken band, for two `ell`. See
  `docs/apps/tifem/workflows/phase-field-families.md`.

### Generalized GTN: hardening laws, heating and more cards (libs/ticonstit 0.15.0, apps/tifem, apps/tifft, apps/tipf)

- `libs/ticonstit` is 0.15.0 (new public hardening adapter, generalized GTN heating and the
  classical GTN heating correction below); tifem, tifft and tipf require `ticonstit>=0.15.0`.
- Add `GeneralizedCarrierHardening`: the porous core can use any separable carrier through
  its own `eval_components`, evaluated at `max(rate, rate_floor)` with zero rate slope below
  the floor. `spatial_porous_hardening` keeps `GeneralizedPowerLawHardening` for Voce,
  PowerLawModel and PowerLawSimp (results unchanged, bit for bit) and adapts Johnson–Cook
  with the floor at its reference rate `edot0`: no rate effect below it, so
  `1 + C ln(rate/edot0)` never drops below one. Other carriers are refused.
- The generalized GTN brick now heats adiabatically when `Thermal.QT_factor > 0`: after
  each converged return that advances the point (including the physical-failure commit)
  `T_(n+1) = T_n + QT dW / ((1 - f_(n+1)) rho cp)`, the matrix work `S dalpha` over the
  matrix heat capacity, with `S` at the start-of-step temperature. Before, `QT_factor` was
  silently ignored on this route. Heating needs a positive `Elastic.rho` and specific heat
  and is refused together with stress nucleation. Spec §§ 1, 4.1, 4.4 amended.
- `Behaviour.options.gtn_parameters` can no longer override nucleation values set in the
  GTN card (`f_N`, `s_N`/`gaussian_width`, `eps_N`/`nucleation_strain`, an enabled
  `stress_nucleation` block); such a config is now refused instead of silently using the
  override.
- tifem: the grouped explicit generalized-GTN route admits two or more cards, each with
  its own elastic moduli, any of VoceHardening, PowerLawModel, PowerLawSimp or JohnsonCook
  (rate exponent and thermal softening as the card sets them), the hill48, yld2004_18p or
  yld2011_27p criterion, strain nucleation and `QT_factor` heating. Still refused: stress
  nucleation, GTN palette/shear/gld/eos blocks, per-point nucleation, `gtn_parameters` and
  other options beyond `mode`/`max_iter`/`rel_tol`, nonzero thermal expansion, yield
  scatter, EOS/PF/hyperelastic/cohesive cards, the thermal PDE, erosion, implicit mode and
  the existing run restrictions (f64 global full HEX8 TL central difference, held
  displacement and dead traction).
- tifem single-material generalized GTN: its point history moved to plain per-member
  fields that the start-state guard and checkpoints carry, and it is seeded before the
  start evaluation, so a restart no longer reseeds it. The step validity check now covers
  the returned stresses, the effective porosity and every state member, and skips the
  return on a non-positive or non-finite `det F`: a step that would commit a NaN state is
  now refused ("no history committed"). Small-strain formulations and the thermal PDE are
  refused instead of silently running the total-Lagrangian kernels or ignoring the
  temperature.
- Classical GTN (`ticonstit.GTN_Uni`, both the implicit and the rate-tangent return) heated by
  `QT Wp / (rho cp)` with `Wp = p dEp + q dEq`, the macroscopic work `(1 - f0) sigma_bar
  d eps_M`, over the dense matrix's heat capacity: it under-heated by the factor `1 - f0`. It
  now divides by the porous heat capacity `(1 - f0) rho cp`, so the rise is the matrix work
  over `rho cp`. The temperature rise of a heated classical GTN point grows by `f0/(1 - f0)`
  (2.0 % at `f0 = 0.02`). No shipped demo or regression digest heats a GTN point
  (demos 04 and 04b have `QT_factor: 0`); the two tests that pinned the old rise were updated.

### Explicit TL phase field: the damage diffusion limit no longer shrinks with the mesh (apps/tifem)

- On the total-Lagrangian explicit route the deformed-mesh CFL check rescaled the viscous-damage
  diffusion limit by `(h/h0)^2` (and the forward-Euler strategy every driver's diffusion limit
  with it). The phase-field residual, the reference volumes and the lumped damage mass are
  assembled on the reference mesh, so the damage operator and its forward-Euler limit do not
  change when the mesh deforms; only the P-wave limit follows `h/h0`. The step is now
  `min(dt_mech0 h/h0, dt_damage0)`. Explicit TL phase-field runs take larger steps once the mesh
  deforms: the demo-26 3-D shell cut dt seven times between 2.27 and
  3.23 µs and spent 194k of its 254k steps there. Runs that reached the deformed-mesh rule
  change at the level of the time discretisation; runs that never did are unchanged.
- The strategy controller state no longer carries `_damage_dt_scale`; a checkpoint that does
  still loads, and the value is ignored.
- The forward-Euler phase-field strategy adds a line next to the once-a-minute progress line:
  the deformed-mesh P-wave limit with `h/h0`, each driver's reference diffusion limit, its
  reaction-limited bound and the reaction tangent it used, and which bound set dt. It reads
  host values only.

### demo_RMT: one loading, one start temperature, a seeded neck (examples)

- Every `examples/fem/demos/demo_RMT` variant (explicit adiabatic, Fourier conduction, MCV,
  implicit) now pulls the bar at the same ±45 m/s (7500 /s) from a 298 K start (the
  Johnson–Cook reference temperature; `physics.thermal.initial_temperature` with the heat
  equation off for the adiabatic and implicit variants, which started at 293.15 K), and runs on
  a mesh whose width is narrowed by 2 % at midspan (`_gen_mesh.py --seed-amp`). The implicit
  variant ran at 5000 /s for 40 µs and now runs the explicit variants' 80 µs. `run.py` takes
  the start-ramp strain rate from the end-face velocity entries. A perfectly uniform bar has
  nothing to select a neck site and stayed uniform in every variant; with the seed a neck forms
  at midspan and collapses into a localized band by about 70 µs, the same in explicit and
  implicit dynamics. The README now reports the measured results. Earlier results of the
  implicit variant were obtained without its end velocities, which implicit dynamics dropped
  until its velocity Dirichlet entries were applied (see the implicit-dynamics entry below).
### tifft: unused wiring removed (apps/tifft)

- Removed `tifft.Sim_managers.wiring.coupled_newton_trial`,
  `tifft.Sim_managers.wiring.semismooth_damage_jacobian` and
  `tifft.Sim_managers.factories.strategy_factory` (`StrategyFactory`,
  `StrainControlledStrategyPlaceholder`) with their tests; nothing imported them.
  `UnifiedSimManager` dispatches through `SolveStrategyOrchestrator`.

### tifft: bulk phase field beside the interface CZM (apps/tifft)

- Experimental: `composite_boxel.bulk_pf` runs one constituent-mixture AT1 damage field on
  pure and pair boxels next to `composite_boxel.interface` (`bulk_coupling:
  constituent_degradation`), coupled by Picard passes to a joint natural-map, mechanical and
  local-interface certificate (`CompositeBulkPFRoute`, `CompositeBulkPFStrategy`). The
  interface-plus-damage refusal is lifted only for this block; multiphase boxels and
  `composite_boxel.pf` stay refused with it.
- `SimDataBridge` gains `composite_bundle` and `local_czm_domains()`.
- `composite_boxel.bulk_pf.drive` accepts only `amor` (matched with `modal_amor` mechanics);
  `vol_plus` is refused, because no tifft mechanics degrades only `1/2 K <tr eps>_+^2`.
- `composite_boxel.bulk_pf.anderson` runs safeguarded Anderson trials on the bulk route's
  outer passes through `chen21_anderson` (`BulkAnderson`, device checkpoints on named bridge
  slots); a trial is kept only on the physical gate or a strict improvement of both merits.
- `composite_boxel.bulk_pf.coupling: schur | monolithic` (with `bulk_pf.newton`) takes one
  globalized Newton step per pass on the coupled pair through tisolvers `ReducedSchurNewton` /
  `MonolithicBlockNewton` (`CoupledBulkNewton`), unpreconditioned. It converges before the
  peak and stalls past it (documented).
- `composite_boxel.bulk_pf.fiber_modal` adds fiber-modal rupture fields `phi_F` on pure tow
  voxels (`BulkFiberFamilies`), solved as extra damage blocks of the monolithic route.
- `composite_boxel.cap` is accepted with `composite_boxel.bulk_pf` (refused without it): the
  Chen et al. (2021) cap bounds the bulk damage on pair boxels whose interface failed, rebuilt
  before each phase solve and after the mechanics, with a bounds-stability gate.

### tifft: variational energy route (apps/tifft)

- Experimental: `solver.route: variational_energy` with the `solver.variational_energy` block
  (`profile` V0 / V1, `method` plbfgs / trust_region, `interface`, scales and budgets) runs
  `VariationalEnergyRoute` on a composite boxel lattice: one certified minimization of the
  reduced incremental energy per load step through tisolvers `MixedProjectedLBFGS` /
  `BoundTrustRegion`, committed only after the common certificate and a curvature probe pass.
  Needs `ti.init(fast_math=False)`; fields `damage` and `strain`; manifest key
  `variational_energy`.

### tifft: Anderson fixed-point mechanics (apps/tifft)

- Experimental: `solver.mechanical.nonlinear_mode: anderson_fixed_point` with the
  `solver.mechanical.fixed_point` block drives every mechanical solve by tisolvers
  `SafeguardedAndersonFixedPoint` on `MechanicalFixedPointMap` (small strain, no bulk
  plasticity, not with `coupled_correction`). `SimManager` accepts the resolved mode
  `fixed_point` with an installed `fixed_point_solve`; the manifest records the map's work.

### tifft: fixed-strain coupled corrections (apps/tifft)

- Experimental: `solver.damage.coupled_correction` with `reduced_cohesive` and/or
  `reduced_fiber` runs the reduced cohesive and reduced fiber damage corrections after
  unconverged stagger passes (bounded FISTA with `kkt_tol`, bounds irreversibility, no
  viscosity; refused together with `anderson`). Attempts are recorded per step in the `pff`
  diagnostics and summarised in `manifest.json`.
- The strategy's `coupled_correction_fn` return value is no longer discarded: non-`None`
  records are collected under the step's `pff` diagnostics as `coupled_corrections`.

### Shared load-value evaluator (libs/tiprpo 0.5.0, apps/tifem, apps/tifft)

- `tiprpo` is 0.5.0: new `tiprpo.pre.loading.evaluate_time_varying` (ramp, cosine ramp, cyclic,
  tabular; pure Python). tifem's `TimeDependentBC` and tifft's `TimeVaryingValue` both call it;
  tifem and tifft require `tiprpo>=0.5.0`. tifem results are bitwise unchanged (checked against
  the previous implementation on 1.2 million random evaluations).
- tifft behavior change, last digit only: a zero-length ramp now steps to `end` at exactly
  `t = t_start` (tifem's rule), and a tabular value at a knot shared by two intervals is
  computed from the earlier interval (tifem's rule).

### tifft: Jacobi phase-field preconditioner, `physics.damage.pf_type` deprecated (apps/tifft)

- **Behavior change.** `solver.damage.phi_solver.preconditioner: diagonal` (the default) is now
  a real Jacobi preconditioner for the unconstrained `cg` phase solve: the exact diagonal of
  the phase operator, re-assembled at every operator build. Before, `none` and `diagonal` both
  ran plain CG. Every `cg` phase solve that did not set `none` now takes fewer iterations and
  its result moves within the solver tolerance; the bounded solvers (`fista`, `pdas_*`,
  `hybrid`, `lbfgs_b`), and so demos 01 and 02, are unaffected. Set `preconditioner: none` to
  get the old iterations back.
- `physics.damage.pf_type` is deprecated: accepted with a `DeprecationWarning`, never read, and
  removed in the next minor release. The model is `materials[].PF_model.pf_type`. The demo
  configs no longer set it.
### tifft: the unbounded `cg` phase solve is limited to AT2, and the default is `pdas_cg` (apps/tifft, 2026-11-18)

- **Default changed.** `solver.damage.phi_solver.type` now defaults to `pdas_cg` (was `cg`).
  A deck that omits the key now runs the bound-constrained active-set solve with
  irreversibility carried by the bounds (`irreversibility: auto` resolves to `bounds`, was
  `history`). No example, demo or documentation deck in the repository relied on the old
  default; decks that set `type` explicitly are unchanged.
- **Now refused at validation:** `phi_solver.type: cg` unless every phase-field family of the
  deck (each material, both branches of a coupled material, `composite_boxel.pf`) is AT2
  with `omega = (1-d)^2` (`model: at2_miehe`, or canonical coefficients `xi: 0, m: 2,
  a1: 2, a2: -0.5, a3: 0`). The error names the offending materials and points to
  `pdas_cg` / `fista`.
- **Why.** `cg` solves the linearised phase equation once per stagger without bounds, which
  is the exact update only for a quadratic convex local energy. For AT1 and Wu the elastic
  stage needs the lower bound: the unbounded minimiser is negative wherever
  `2 H < Gc/(c_alpha ell)`, and grows like `1/H` once the tangent mass reaches its
  `1e-10` floor. Demo 01's deck (canonical AT1) on a 16x16x8 grid with `cg` reached damage
  `-87` after the first step and `-6.6e36` at the third, where the solve hit its iteration
  cap. The canonical
  `xi: 0` family (default `a1 = 1`, rational `omega`) has negative curvature, so the floored
  tangent is not the Hessian and one unbounded step reached `d = 11.3`. On `at2_miehe` the
  `cg` route is symmetric positive definite and matches `pdas_cg` to `1e-11`.
- Demo 07's comment and README no longer blame a `set_rhs` bug; they state which family
  `cg` accepts.

### tifft 0.2.0: every config key is wired or refused (apps/tifft)

- `apps/tifft` is 0.2.0 (new config surface and behavior changes).
- **Loads that now vary.** `loading.components[].value` types `cosine_ramp`, `cyclic` and
  `tabular` are evaluated (they used to return the constant `start`). `cyclic` is
  `amplitude * sin(2 pi frequency t)` and needs both keys; `tabular` interpolates
  `[[t, v], ...]` with strictly increasing times. A non-default key the chosen type does not
  read is refused.
- **Fields that now raise at validation:** `physics.mechanics.analysis_type: dynamic`; the
  top-level `damage_solver` block (use `solver.damage`); enabled phase-field damage without a
  `solver.damage` block (it used to construct and then fail in `run()`); an enabled
  `composite_boxel.cap` (no supported deck combines bulk phase-field damage with the interface
  CZM it needs); `grid.dim` other than 3; non-default `solver.fft.rtol` / `maxiter`; non-zero
  `physics.damage.pf_viscosity` (use `solver.damage.viscosity`);
  `solver.mechanical.type: newton_krylov` together with `nonlinear_mode: linear` or
  `preconditioner: diagonal`; `krylov_restart` / `krylov_max_restart` on a non-GMRES solver.
  `physics.damage.pf_type` that disagrees with the materials now warns.
- **Removed:** `optimization.field_allocation`, `optimization.compact_threshold`.
- **Changed:** `solver.mechanical.type: newton_krylov` now forces the Newton loop
  (`nonlinear_mode: auto` resolves to `newton`). Plain `gmres` now uses `krylov_restart`
  (default 20, unchanged by default).
- **`debug` now works:** `print_solver_diagnostics` prints per solve and per step (demo 06
  sets it), `solver_iteration_csv` / `step_diagnostics_csv` are written, and
  `check_nan_inf` counts NaN/Inf in strain, stress and damage on the device at the end of each
  step and raises `FloatingPointError` (or warns with `nan_inf_raise: false`).
- **New keys:** `materials[].PF_model.params.ell_axes` (per-axis phase-field length, one
  grid-wide ratio), `physics.damage.frozen` (seeded damage held fixed, no phase-field solve),
  `physics.damage.a1_latch` (`monotone` is a material change, recorded in the manifest),
  `optimization.stub_dead_staging_fields`, `solver.mechanical.krylov_max_restart`,
  `solver.damage.kkt_rms_tol`, `solver.damage.phi_solver.preconditioner: history_spectral`.
- **Capability surface:** catalogs gain `fgmres`, the `reference_green` / `green` /
  `green_jacobi` preconditioners, `composite_boxel_bundle`, `HyperElasticNeoHookeanLogJ` and
  the registered small-strain EVP laws; the expert view shows `/composite_boxel`;
  `phase_field.anisotropic_ell` is available. Every catalog is now pinned by a test.

### Experimental options need `allow_experimental: true` (libs/nw-capabilities 0.2.0, apps/tifem, apps/tifft, apps/tipf, 2026-11-18)

- **Behavior change.** A config that sets an option marked experimental now fails
  validation unless it also carries the top-level `allow_experimental: true`; the error
  names each option's path. Configs that use no experimental option are unchanged. One
  shipped example (`demo_RMT/config_thermal_mcv.yaml`, `implicit_mcv`) and the tifem tests
  that select an experimental value were updated to opt in.
- Experimental: tifft `materials[].PF_model.pf_type: modal_amor` and
  `mechanical_degradation: modal_amor` (stiffness-eigenmode split, Amor limit), and the
  `allow_split_mismatch` escape hatch, now need the opt-in.
- Experimental: tifft `PF_model.params.model: smeared_cohesive` (yarn transverse cohesive
  plane), `params.yarn_cohesive.fiber_rupture` (second, fiber-rupture damage channel) and
  `composite_boxel.pf.model: smeared_cohesive` (cohesive interface on pair boxels) now need
  the opt-in.
- Experimental: tifem `materials[].PF_model.deviatoric_spall_closure: crack_normal` now needs
  the opt-in.
- Experimental: tifem `solver.damage.phi_solver.type: hybrid` and `solver.thermal.type:
  implicit_mcv` now need the opt-in. The demo config
  `examples/fem/demos/demo_RMT/config_thermal_mcv.yaml` and the tifem tests that select
  either value were updated to carry `allow_experimental: true`. The tifem capability
  provider marks the `thermal_mcv` workflow and the `hybrid` constraint entries as
  experimental, and its workflow seeds add the opt-in when they select a marked value.
- A run that uses experimental options emits one `ExperimentalOptionWarning` listing them and
  records them: tifft adds `experimental_options` to `manifest.json` (empty list when none);
  tifem and tipf write `run_metadata.json` to the output directory when the list is not empty.
- Guided authoring views of the three capability providers leave out fields the schema marks
  experimental; the complete-document views still edit them. The published JSON Schema carries
  `"maturity": "experimental"` or `"experimental_values": [...]` on marked properties.
- `nw_capabilities.experimental` (new, nw-capabilities 0.2.0): the marker helpers, collector,
  opt-in check, run warning and guided-view filter the apps share. The apps require
  `nw-capabilities>=0.2.0`.
- The convention is recorded as `INV-EXP-1..7` in `INVARIANTS.md`; each member's stability page
  has an Experimental tier, including the library classes (`ticonstit`
  `FiberModalAmorDamage` and the crack-normal spall split, `tisolvers` `GMRESSolverFast`), the
  unwired tifft experimental modules and the tipf Metal back end, which stays outside the
  opt-in because the config does not select it.

### Generated plasticity laws on tifem and tifft material cards (libs/ticonstit 0.14.0, apps/tifem, apps/tifft)

- A tifem material card can name a generated (MechDSL) plasticity law by `type`
  (`SwiftVoce`, `JohnsonCookGenerated`, `ZerilliArmstrong`) and write its parameters flat
  in `Plastic`, like the typed blocks. The parameters are checked against the names the
  law declares in `ticonstit.generated`'s manifest, so a generated law needs no
  hand-written schema class: an unknown law lists the available ones, and missing,
  undeclared, non-numeric or non-finite parameters fail with the law's declared names.
  The block is kept as `GeneratedPlasticParams`; the typed blocks of `JohnsonCook`,
  `PowerLawModel`, `PowerLawSimp` and `VoceHardening` parse exactly as before.
- Admitted in tifem (f64, isotropic `Elastic`, small-strain or total-Lagrangian):
  - one card on quasi-static, explicit and implicit dynamics: small-strain runs of a
    one-element cube match an independent NumPy J2 radial return within the return map's
    2e-6 relative budget; total-Lagrangian runs match the typed card with the same flow
    stress (`VoceHardening`, `PowerLawSimp`) to 1e-10;
  - Taylor–Quinney heating: stress, PEEQ and the adiabatic Gauss-point temperature match a
    NumPy radial return solved at the start-of-step temperature followed by
    `T += QT dp q / (rho cp)` (JohnsonCookGenerated softening and rate factor,
    ZerilliArmstrong `C1 exp(-C3 T)`);
  - the staggered thermal PDE with one card on quasi-static or explicit mechanics: the
    same history as the typed `JohnsonCook` / `VoceHardening` card to 1e-10;
  - several J2 plastic cards, generated with typed or with each other, on the grouped
    quasi-static and explicit rate-form routes (small strain and total Lagrangian): each
    element matches the one-card run of its owner to 1e-10, with owner-swap margins above
    1e-3. The generated laws join `_VERIFIED_EXPLICIT_RATE_FORM_TYPES`.
- Refused with a reason: kinematic-hardening laws (`ArmstrongFrederick`, `Chaboche`; no
  route stores backstress state), laws with a table or string parameter
  (`TabulatedIsotropic`, the `ZerilliArmstrong` `variant`, so FCC is not reachable from a
  card), rate-coupled ZerilliArmstrong (`C4 != 0`: its `dR` omits the strain-rate
  derivative, so the Newton slope would be inexact), hand-written registry laws without a
  card schema, a non-plastic card beside a generated one, several cards with implicit
  dynamics or the thermal PDE, the thermal PDE with implicit dynamics, damage, GTN, EOS,
  `Behaviour`/`Criterion`, orientation, yield scatter, eigenstrains, updated Lagrangian and
  f32. Hourglass control, compact storage and mesh-selected elements keep their allowlists.
- tifft: a card whose `type` names a generated law has its `Plastic` mapping checked the
  same way at load; hand-written law cards pass through unchanged. ZerilliArmstrong
  (non-separable `R(p, edot, T)`) runs on the small-strain J2 return map only and is refused
  on the Criterion/Behaviour bricks and in finite strain. Live one-voxel tests match an
  independent radial return (small-strain J2) and the typed PowerLawSimp card (Hill48 and
  finite-strain J2, 1e-10).
- Add `ticonstit.registry.check_plasticity_parameters(name, params)` and
  `ticonstit.plasticity_cards` (`check_generated_isotropic_card` and the contract facts the
  manifest lacks). Version: ticonstit 0.13.0 → 0.14.0 (additive public API); tifem, tifft
  and tipf require `ticonstit>=0.14.0`.
- The generated carriers still lack the parameter-row interface of the hand-written laws
  (`PARAM_NAMES`, `make_params`, `default_param_row`, `eval_components_params`); the
  multi-row palettes therefore accept hand-written laws only. That interface belongs to
  the MechDSL emitter and a regeneration of the committed carriers.

### tifem 0.5.1: consistent TL tangent confirmed on CUDA (apps/tifem, 2026-11-18)

- `apps/tifem` is 0.5.1. The consistent total-Lagrangian tangent below is confirmed on an
  A100 (CUDA): `test_oriented_history_pk1_tangent.py` (3 passed),
  `test_finite_strain_dynamics.py` (15 passed) and `test_oriented_hill_history_tl_route.py`
  (6 passed). No behavior change in this release.

### Combined-hash checkpoints no longer load (apps/tifem)

- Checkpoints written by earlier revisions of the material-domain work, which record one
  combined `route_hash` for boundary conditions and solver settings instead of `boundary_hash`
  and `solver_hash`, no longer load: restart refuses them with a message naming the earlier
  revision. The combined hash covered the whole solver block, so any new solver setting (the
  `solver.thermal.stagger_tol` and `solver.mechanical.stagger_tol` keys, even at their defaults)
  made it unverifiable. A state mismatch in such a checkpoint is still reported by its identity
  key first. Checkpoints with the split hashes are unchanged: a boundary change refuses, a
  solver-setting change warns.

### Consistent TL tangent (libs/ticonstit 0.13.0, apps/tifem)

- Add `physics.mechanics.tl_tangent: consistent`: the Jacobian of the discrete
  Hughes–Winget total-Lagrangian step (midpoint kinematics with the unrotated
  midpoint strain increment, both half-step rotations of the stress, algorithmic
  return-map moduli) for the closest-point J2 law without equation of state (the
  phase-field plastic route is covered by an entry below), on single-material and
  grouped HEX8, HEX20, Tet4 and Tet10 meshes. A thermal
  eigenstrain (`physics.mechanics.eigenstrains`) is covered: an isotropic
  increment has no displacement derivative, an orthotropic one turns with the
  half-step rotation and its derivative is assembled. It needs Newton–Krylov with
  `gmres`, `gmres_fused`, `fgmres` or `bicgstab` and is refused on every other
  route. `symmetric` (default) and `exact` are unchanged, bit for bit on a
  single-threaded rate-form TL run. Against central differences of the assembled
  force the mismatch falls from 3.9e-3 (`symmetric`, 0.1 rad spin with 1 % stretch
  from a stressed state) to 1e-11, and from 4.9e-5 to 1e-12 on the small-increment
  eigenstrain state. On a cube cell cut into six Tet4 or Tet10 elements (plastic steps with
  a 0.1 and a 0.5 rad spin; for Tet10 also two material groups, elastic and plastic) the
  mismatch reaches 4e-11 to 8e-10 (Tet4) and 3e-11 to 7e-10 (Tet10), the band of HEX8 and
  HEX20.
- Add `ticonstit.EVP_Uni.constitutive_model.cpp_update_jacobians`, the derivatives
  of the closest-point stress update in its carried stress and strain increment.
- Extend `physics.mechanics.tl_tangent: consistent` to the implicit phase-field
  plastic route (`disp_pf`, `MechanicalPFIntegrator`, staggered phase field) at fixed
  phase field: the force uses the degraded stress while the carried stress is the
  effective one, and the tangent differentiates the degraded stress in both. It is the
  Jacobian of the mechanical residual at fixed phase field, not the derivative with
  respect to it; eigenstrains are not wired on this route. Still refused: the
  explicit/dual-field phase-field mechanics, the degraded-elastic phase-field
  integrator, the elastic integrator, an equation of state, externally composed
  degradation and a deviatoric spall closure without a registered slope. Against central
  differences of the assembled force at a fixed non-uniform nodal phase field the mismatch
  is 1.8e-10 to 6.9e-10 (HEX8 and HEX20; shear band, spall, both, with and without the
  `amor_tension` closure; tension and compression), where the default tangent of that
  integrator stops at 2.9e-2. On a sheared cube with a heterogeneous phase field the
  Newton residual falls as 1.5e3, 4.1, 2.2e-4, 3.5e-10; the default tangent needs 10 to
  21 iterations per solve.
- Add `ticonstit.EVP_Uni.constitutive_model.cpp_update_jacobians_eff` (with
  `cpp_update_jacobians_eff_refusal`): the damage-degraded closest-point update and its
  Jacobians of the physical stress in the carried effective stress and the strain
  increment at fixed damage (worst relative error against central differences 2.4e-10 and
  1.2e-10). Add a slope registry for the deviatoric spall closures:
  `register_deviatoric_spall_closure(name, closure, mean_stress_slope=None)`,
  `register_deviatoric_spall_closure_slope` and `deviatoric_spall_closure_slope`; the
  shipped closures (`none`, `amor_tension`, `crack_normal`) are piecewise constant, slope zero.
- Extend `physics.mechanics.tl_tangent: consistent` to the implicit classical GTN route
  (`damage.model: gtn`, implicit return map, `FE_integrator_Disp_GTN.MechanicalIntegrator`):
  the tangent differentiates the porous return at fixed start-of-step porosity, matrix
  strain, temperature and nucleation maximum, with a rate-dependent matrix, strain and
  stress nucleation, and elastic or coalesced points as their trial stress. Still refused:
  the rate-tangent GTN update, the explicit, grouped and generalized GTN routes, and
  potential, growth or nucleation hooks other than the shipped ones. Against central
  differences of the assembled force at a non-uniform porosity the mismatch is 5.2e-11 to
  8.4e-10 with the local return converged to round-off (HEX8 and HEX20, tension and
  compression, stress nucleation active or cut), where the default tangent stops at 8.6e-3
  to 1.9e-2; at the default local tolerance (1e-6 on the yield function) the mismatch is
  about 5e-7. On a sheared porous cube the Newton residual falls as 3.9e4, 1.0e4, 3.8e2,
  4.4, 9.9e-4, 9.7e-11; the default tangent needs 11 to 17 iterations per solve.
- Add the material keys `GTN.local_tol_res` and `GTN.local_tol_inc` (finite, > 0): the
  residual and Newton-increment tolerances of the classical GTN local return, passed to the
  new `tol_res` / `tol_inc` arguments of `ticonstit.GTN_Uni.constitutive_model` by the
  material builder before the kernels compile. Omitted, the law keeps its precision defaults
  (1e-6 / 1e-10 in f64, 1e-4 / 1e-7 in f32), so results are unchanged. The consistent GTN
  tangent is exact only to about `local_tol_res`; the tangent tests now set 1e-13 / 1e-16
  through these keys instead of patching the law. The generalized GTN builder refuses them.
- Add `ticonstit.GTN_Uni.constitutive_model.implicit_update_jacobians` and
  `implicit_update_jacobians_elem` (with `implicit_update_jacobians_refusal`): the implicit
  GTN stress update and its Jacobians in the carried stress and the strain increment,
  including the dependence on the start-of-step mean stress through the stress-nucleation
  threshold and the exact derivative of the phase-field split (worst relative error
  against central differences 5.1e-10 and 6.1e-10). `get_Cep_implicit` is unchanged; its
  scalar sensitivities now come from the shared `_implicit_return_sensitivities`.
- Each integrator now declares whether it implements the consistent tangent through
  `CONSISTENT_TL_TANGENT_REFUSAL` in its own class body (empty string: implemented,
  otherwise the reason; a subclass does not inherit the claim), via the shared
  `ConsistentTLTangentMixin`, instead of the operator factory whitelisting one class.
  The `symmetric` and `exact` tangents and `cpp_update_jacobians` are unchanged.
- Version: ticonstit 0.12.0 → 0.13.0 (additive public API: the update Jacobians above, the
  deviatoric spall closure slope registry and the `tol_res` / `tol_inc` arguments of
  `GTN_Uni.constitutive_model`). tifem, tifft and tipf require `ticonstit>=0.13.0`; tifem
  calls the new Jacobians.

### Explicit dynamics starts from the consistent acceleration (apps/tifem)

- Every explicit route (plain, grouped, GTN, phase field, forward-Euler phase field, and through
  `MechanicalSubSolver.start_explicit` the thermo-mechanical stagger and `SinglePhysicsStrategy`;
  mesh-selected mixed elements have no explicit route) starts from `a_0 = M^-1 (f_ext(0) - f_int(u_0))` with the lumped mass
  (`ExplicitDynamicStrategy._start_acceleration`). Before, the start acceleration was zero, so a
  body loaded at `t = 0` carried a velocity error of `dt a_0 / 2` through the whole velocity-Verlet
  run. `f_int(u_0) - f_ext(0)` comes from the step's own stress update and force assembly, run
  under a `StartStateGuard` that writes back bitwise every Taichi field of the state and of the
  mechanical operator it changed, so no plastic strain, porosity, damage drive, history, erosion
  or hourglass state is committed; `Force` keeps the start residual. Displacement-prescribed DOFs
  take their boundary start acceleration (shared with the implicit start,
  `prescribed_start_acceleration`), velocity-prescribed DOFs zero. A restart takes the
  checkpointed acceleration and does not evaluate the start. A failure the step would report
  (a grouped return map, invalid stateless-TL kinematics, a nonfinite force) raises from the start
  evaluation at t = 0, naming the strategy, with the state restored (there is no dt to cut). An
  unloaded, stress-free start is
  bitwise unchanged on every explicit route. The erosion energy ledger starts from the start
  residual instead of a zero force.
- Test references that started from `a_0 = 0`: the 1-D chain of
  `test_explicit_gtn_external_loads.py` (elastic traction and body-force columns) now starts from
  `a_0 = f_ext / m`; `test_explicit_spall_shared_baseline.py` checks that the residual assembly
  leaves `Force` (now the start residual) unchanged instead of zero.

### Thermal stagger runs explicit phase-field damage and erosion through the plain strategy (apps/tifem)

- The thermo-mechanical stagger steps explicit mechanics with the strategy class the same run
  without the thermal PDE selects (`SolveStrategyOrchestrator.mechanics_strategy_class`; for
  phase-field damage `ExplicitDynamicPFFStrategy`), so `damage.erosion` now erodes with thermal
  physics on: the erosion pass runs at the same point of the step, writes the `eroded` output and
  the erosion log, and an inert-coupling run is bitwise the plain erosion run through `execute()`.
  An eroded element carries no force and no plastic heat; the thermal operator has no notion of
  erosion, so it keeps its conduction and heat capacity. An erosion run cannot restart on either
  route (its latch, mass and ledger are not checkpointed).
- `solver.damage.max_stagger > 1` is no longer refused with thermal physics on explicit dynamics:
  the stepper is the explicit phase-field strategy, whose step iterates the mechanics-damage
  stagger.
- Still refused with thermal physics on explicit dynamics: `solver_approach: explicit`, now with
  the reason (the forward-Euler strategy is not one of the stagger's steppers).

### Thermal stagger reports the explicit damage stagger and writes the plain phase-field outputs (apps/tifem)

- `solver.damage.max_stagger > 1` with thermal physics on explicit dynamics runs the explicit
  phase-field strategy's own stagger iteration (pass count, convergence check, start-of-step
  restore before a repeated pass, `on_stagger_failure`, the unconverged-stagger report at the end
  of the run): an inert-coupling run with `max_stagger: 10` that repeats the mechanics on several
  steps is bitwise the plain run through `execute()`, and the stagger's step result now reports
  the passes and the stagger residual. The stagger writes the phase-field outputs of the plain
  route it omitted (`w_p_dev`, `w_p_vol_tensile`, `psi_vol_eos_full`, `e_int_eos`) through
  `strategies/_output_fields.py`, which both routes share.
- `solver.n_phi_skip > 1` is refused with thermal physics on explicit phase-field dynamics: the
  stagger honoured it before, the explicit phase-field step solves the phase field every step (as
  on the plain route).

### Corotational TL stress update is second order on rotating, stretching paths (apps/tifem)

- **Results change.** The corotational (Hughes-Winget) Total Lagrangian rate-form route
  rotated the midpoint rate of deformation by the half-step rotation before the local update,
  `R_half D_mid R_half^T`, although `D_mid = sym(grad_x v)` on the midpoint configuration is
  already in the midpoint frame. The stress increment was therefore rotated half a step too
  far, and the stress was only **first order** in the step on any path whose spin and stretch
  do not commute (simple shear, rotation with stretch, general motion). The rate now reaches
  the law unrotated (`TLCorotated.stress_to_voigt_MID`); the stress carry is unchanged. On a
  single element whose nodes follow the motion, 20/40/80 steps: simple shear (gamma = 1)
  against the exact Jaumann solution 3.4e-2/1.7e-2/8.5e-3 before, 1.4e-4/3.6e-5/8.9e-6 now;
  rotation by 1 rad with 20 % log stretch against `R C:ln U R^T` 4.2e-2/2.1e-2/1.0e-2 before,
  6.6e-4/1.6e-4/4.1e-5 now; J2 past yield on that path self-converges at order 2.0 (1.0
  before). Pure rotation, pure stretch and coaxial paths are unchanged.
- Affected: rate-form plastic (`FE_integrator_Disp_Plastic`, single and grouped), classical
  GTN, generalized GTN (whose midpoint material frame `R_half Q_n R_0` now matches the rate it
  is handed), PF-plastic and VPF on `formulation: total_lagrangian`. Every TL run of these with
  rotation and stretch changes, by about half the rotation per step times the stress increment
  per step; explicit runs with small steps move little (the fem/12 3 us window: stress by
  9e-5 of its maximum; the eroding VPF column, 140 steps: stress by 1e-4 to 6e-4). The CPU
  digests of `test_demo12_erosion_off_digest.py` and `test_erosion_delete_digest.py` and the
  measured tangent constants of `test_finite_strain_dynamics.py` are re-recorded.
- The tangent rotation (`update_Cep_from_MID`) is unchanged and fits the corrected update
  better: the finite-difference mismatch of the assembled tangent under a 0.1 rad spin with a
  1 % stretch drops from 4.5e-2 to 3.9e-3.
- Orthotropic thermal expansion on this route expresses its increment in the midpoint material
  frame `R_half Q_n` (`EigenstrainCoupling.rate_frame`); the carried `EigRot` still advances as
  `R_half R_half Q_n`. A body whose shape is held while it rotates now converges at second
  order, like a freely expanding rotating body.

### Implicit dynamics: Newton starts from the last accepted displacement when the predictor overshoots (apps/tifem)

- The Newmark predictor `u_pred = u_n + dt v_n + (1/2 - beta) dt^2 a_n` assumes
  `a_{n+1} = 0`. In a mode the step does not resolve (`omega dt >> 1`) that carries a large
  `a_n`, it lies `beta dt^2 |a_n|` from a solution that stays near the static displacement; the
  trapezoidal rule then gives `a_{n+1} ~ -a_n`, so it recurs every step. A thermal eigenstrain
  present at `t = 0` (initial temperature different from `stress_free_temperature`) is such a
  load: a laterally free HEX8 bar with `rho = 1e-3`, `dt = 1 s` had `a_0 = 2.4e11 m/s^2` and
  `u_pred = 6e10 m` for a solution of `6.2e-4 m`. On the rate-form plastic route the return map
  at that strain gave a first Newton iterate at 555 m with `||r|| = 2.3e14 N`, which
  `NewtonKrylov`'s `||F|| > 1e10` guard reports as diverged, down to the cut-back floor; the
  elastic route "converged" in one step to the `rtol * r0 = 2.4e10 N` tolerance with the
  displacement quantised at the `7.6e-6 m` resolution of `6e10` (4 % off, spurious shear).
  `MechanicalSubSolver` now also evaluates the effective residual at `u_n` when the residual at
  the predictor exceeds the inertia force of the whole predictor shift, and starts Newton there
  when it is strictly smaller. When the predictor wins it is evaluated again, so the step is bit
  for bit what it was. Both the nonlinear and the linear-fallback implicit-dynamic paths do this.
- Results change. Implicit-dynamic results on routes without an eigenstrain can change within
  the solver tolerance in steps where the last accepted displacement has the smaller residual
  (seen on a plastic bar under a sudden Dirichlet pull: `||r_eff||` 3.3e9 at the predictor,
  1.7e4 at `u_n`). The relative tolerance is anchored on the start residual, so such steps now
  converge to a much tighter absolute residual. The elastic route's response to a sudden load
  on a light body was previously off: the bar above gave a lateral displacement of
  0.0006485 m against the exact discrete 0.000624 m; it now matches to round-off.

### Thermal stagger with explicit mechanics: explicit step control, fail-closed thermal solve, refusals (apps/tifem)

- The stagger's explicit mechanical step is the explicit strategy's own step, dt control
  included (`MechanicalSubSolver.advance_explicit`): every step takes the dt the stepper resolves
  (deformed-mesh CFL refresh, `ExplicitDtCollapse` below the dt floor, landing on velocity-ramp
  starts and ends and on the end time) and the thermal and
  phase-field updates take the same dt, the explicit-thermal stability limit checked against it
  every step. Before, the stagger fixed dt once: a face driven into a bar at 200 m/s never cut
  dt, went nonfinite after 66 steps and completed without error, and a short velocity ramp or the
  end time was overshot (an automatic-dt run of 1 µs ended at 1.0928 µs). A run with inert
  coupling is now bitwise the plain explicit run through `execute()`. An ungrouped staggered
  explicit step that leaves a nonfinite nodal state raises.
- Explicit routes (plain and staggered) run to the end time or to `solver.time.n_steps`; the
  step budget `total / solver.time.dt` is gone. A numeric `dt` above the CFL limit is only a cap,
  so that budget ended the run early without error (total 4 µs, `dt` 1 µs: four steps of
  0.137 µs, stopping at 0.546 µs).
- Restart of the staggered explicit route carries the explicit stepper's dt controls (its
  deformed-mesh `_dt_base`) and runs the stepper's post-load hook (`_after_checkpoint_load`,
  split out of the explicit strategies' `_checkpoint_load`); a continuation equals the
  uninterrupted run. Without the controls a restart after a deformed-mesh dt cut resumed at the
  reference-mesh dt.
- A thermal linear solve that does not converge (nonzero `info` or a nonfinite residual from
  the tisolvers Krylov solver) now raises instead of being reported converged, on the
  backward-Euler and Maxwell–Cattaneo thermal sub-steps and on the quasi-static stagger.
- `solver.n_T_skip != 1` is refused with `physics.thermal.enabled`: every thermal route advanced
  the temperature by one mechanical dt only on every n-th step, losing the heat of the skipped
  steps (a bar heated plastically over 40 steps gained 1.11 K of nodal heat with
  `n_T_skip: 4` against 4.40 K with 1).
- Refused with thermal physics on explicit dynamics, which runs through the stagger:
  `damage.erosion` (no erosion pass ran), `solver_approach: explicit` (no forward-Euler
  phase-field update ran; the phase field stayed zero) and `solver.damage.max_stagger > 1` (the
  stagger takes one pass).
- The phase-field operators get the mechanical boundary context without its nodal loads, as
  the thermal operator does: a quasi-static phase-field run with a traction failed to compile
  its first phase-field residual.
- The stagger writes the explicit GTN strategy's output fields (`frac`, `is_vanished`,
  `ramp_counter`, `peeq` were missing), and the stagger, the explicit strategies and the GTN
  output read every field in original mesh order through one helper
  (`strategies/_output_fields.py`); GTN fields on a compact Gauss-point view were written in
  storage order.
- The stagger no longer tests for `unittest.mock.Mock` in production code.

### Thermal stagger stops on a relative displacement change (apps/tifem)

- The quasi-static thermo-mechanical stagger compared the absolute L2 change of the nodal
  displacement (in the mesh's length unit) between passes with `solver.damage.stagger_tol`: it
  looked up `solver.mechanical.stagger_tol`, which the schema did not have, and always fell
  back to the phase-field tolerance. Its meaning changed with the length unit and with the mesh
  size. The measure is now `||u_k - u_(k-1)|| / max(||u_k||, 1e-6 * D * sqrt(n))`, with `D` the
  diagonal of the reference bounding box and `n` the node count, against a new key
  `solver.mechanical.stagger_tol` (default `1e-6`). The floor moves every node by a millionth
  of `D`, so a body at rest converges on the first check. For displacement norms below 1 (in
  the mesh's length unit) the default is tighter than the former absolute check.
- The phase-field check stays an absolute change under `solver.damage.stagger_tol` (the field
  lies in [0, 1]); the quasi-static and explicit phase-field staggers, which check only the
  phase field, are unchanged. No shipped demo config runs the quasi-static thermo-mechanical
  stagger (the thermal demos are implicit or explicit dynamic, one pass per step). Configs that
  set a tight `solver.damage.stagger_tol` to tighten the displacement check should set
  `solver.mechanical.stagger_tol` instead.

### Thermal stagger stops on a relative temperature change (apps/tifem)

- The quasi-static thermo-mechanical stagger compared the absolute L2 change of the nodal
  temperature (kelvin) between passes with `solver.thermal.rtol`, the linear thermal solve's
  tolerance. At a tight `rtol` the check sat at the round-off of the field and never passed (a
  conducting bar with `rtol = 1e-13` ran all 20 passes of every step without converging); at a
  loose one its meaning changed with the mesh size and the temperature scale. The measure is
  now `||T_k - T_(k-1)|| / max(||T_k||, 1 K * sqrt(n))` against a new key,
  `solver.thermal.stagger_tol` (default `1e-6`); `rtol` keeps only its linear-solve role.
  The phase field keeps its absolute L2 check against `solver.damage.stagger_tol`; the
  displacement check became relative too (entry above). Configs that set a tight `rtol` to tighten the stagger should
  set `stagger_tol` instead. The transient routes take one pass per step and are unchanged.

### Loads on whole-body regions are refused (apps/tifem)

- A `traction` or `body_force` on the region `all`, `all_nodes` or `*`, or on an empty named
  node set, was dropped without a message: the load builder resolved regions with
  `mesh.get_nodes_by_region`, which knows no whole-body alias, and skipped an empty result. The
  mesh-selected element route already refused this. The schema now refuses the aliases on
  every load kind (`LoadBC`: "whole-body loads are not supported yet"), and every builder
  (nodal, pressure, heat flux, radiation, and the mesh-selected route) resolves its region
  through one helper, `bc_factory.resolve_load_nodes`, which refuses the aliases with the same
  message and an empty or missing node set. Pressure, heat flux and radiation already refused
  an empty set; for them only the message changes. Dirichlet conditions and initial velocities
  keep the aliases. No shipped example, test or doc config used a whole-body load region, and
  every `examples/**/*.yaml` validates as before.

### Explicit dynamics refuses a material without a wave speed (apps/tifem)

- The explicit stable time step skipped a material card that gave no P-wave speed, and when
  no card gave one the step fell back silently to `1e-6` s, which could be far above the stable
  limit. Under every explicit analysis (plain, grouped, phase field, GTN, forward Euler, and
  explicit mechanics on the thermal stagger) each bulk card that owns elements (from the domain
  manager; every bulk card when the sim has none) must now give a finite positive speed, or the
  run stops at setup with a `ValueError` naming the card and the density and moduli the
  estimate reads. The `1e-6` s fallback is gone. A configured `solver.time.dt` is capped by the
  same estimate, so it needs it too. Refused card types: `HyperElastic` `hgo` and `Elastic`
  `field`. Cohesive cards are outside the bulk estimate. A parametrised test builds every card
  family the schema accepts through `MaterialFactory` and checks the analytic speed (isotropic,
  anisotropic, Neo-Hookean and the other `HyperElastic` models, J2 and Hill48 plasticity,
  Johnson–Cook with EOS, classical and generalized GTN) or the refusal.

### Nodal loads act on explicit GTN bodies (apps/tifem)

- A nodal `traction` or `body_force` did not load a classical GTN body on explicit dynamics,
  with or without the thermal PDE: `ExplicitDynamicStrategy._assemble_internal_forces` takes the
  GTN integrator's `Force_update` kernel, which assembles the internal force alone, and only
  the operator's `assemble_residual` (the other routes) subtracts the nodal loads, so the
  loaded body stayed at rest. The strategy's load helper (`_subtract_explicit_loads`) now
  subtracts the operator's nodal loads after a `Force_update` kernel and the follower pressure
  loads on every route. This covers `ExplicitDynamicGTNStrategy`, the thermal stagger that
  steps it, and the single-material generalized-GTN integrator (it inherits the same
  `Force_update`); the grouped routes already subtracted the loads in their residual.
  A 1 x 1 x 4 GTN column under a traction and under a body force now follows an independent
  1-D central-difference chain to 1e-10 below yield; past yield its top nodes balance momentum
  with the returned stress, and it matches the same column driven by the traction run's
  top-face motion.

### Thermal eigenstrains: EOS cards, committed rate-form start temperature, corotational orthotropic expansion, adiabatic drive (apps/tifem, libs/ticonstit)

- Adiabatic thermal expansion under explicit dynamics: with `physics.thermal.enabled: false`,
  `eigenstrains: [thermal]` is accepted on the rate-form plastic route under `explicit_dynamic`
  (small strain and corotational TL, single and grouped; orthotropic cards on TL carry
  `EigRot`). The driver is the live `El_Temp` read at each Gauss point before the step's return
  map, i.e. the heating accepted up to the previous step: the one-step lag of the implicit
  routes. `EigTemp` / `EigTemp0` (and `EigRot` / `EigRot0`) are now allocated on these routes,
  committed by the explicit step, kept in the grouped explicit trial snapshot and checkpointed.
  An initial temperature different from `stress_free_temperature` is a step load at t = 0. Still
  refused, by name: explicit dynamics with the thermal PDE on, the VPF phase-field and explicit
  spall routes (EOS pressure would count the thermal pressure twice), explicit GTN and
  generalized GTN, and the other explicit routes. Runs without an eigenstrain are bitwise
  unchanged.

- A card with an `EOS` block and a thermal expansion is no longer refused on the routes that
  apply eigenstrains. None of them evaluates the EOS (the volumetric response is the elastic
  bulk modulus), so the card takes the full eigenstrain and runs bit for bit like the same card
  without the EOS block; the EOS carries no thermal volume change there. An integrator that
  takes the pressure from the EOS refuses an eigenstrain at binding.
- Rate-form routes form the eigenstrain increment from a committed per-Gauss-point start
  temperature, the new old-state pair `EigTemp` / `EigTemp0` (the temperature the accepted
  stress was computed with; initialised to `stress_free_temperature`, committed on step
  acceptance, rolled back on cut-back, checkpointed). Before, the start value was the nodal
  `Temperature0`, which made the increment identically zero under `implicit_dynamic` and lost
  `alpha (T^(k) - T^(k-1))` per step in the quasi-static stagger. Now admitted: rate-form
  routes (single and grouped) under `implicit_dynamic`, where the mechanics of step n sees the
  temperature at the end of step n-1 as on the elastic routes, and a `stress_free_temperature`
  different from the initial temperature (the initial eigenstrain enters on the first step
  through the return map). Per-card initial temperatures with thermal expansion stay refused.
- Orthotropic thermal expansion on the corotational (Hughes-Winget) TL rate-form route (single
  and grouped). The route carries a per-Gauss-point material rotation, the new old-state pair
  `EigRot` / `EigRot0` (`Q_{n+1} = R_half R_half Q_n` from the element orientation; committed,
  rolled back and checkpointed like `Stress0`; allocated only when a card has differing
  principal coefficients on this route). The increment is expressed in the frame of the rate
  the return map receives, the midpoint frame `R_half Q_n`. The tangent omits the displacement
  derivative of `R_half` in that increment, as it already does for the rotated stress.
- `ticonstit`: `EigenstrainCoupling.advance_rate_frame` (`R_half R_half Q_n`, with host twin);
  the coupling docstring states the law frame of the increment (`rate_frame`, `R_half Q_n`).
- Thermal expansion may be driven by the adiabatic Gauss-point temperature: with
  `physics.thermal.enabled: false`, `eigenstrains: [thermal]` is accepted for rate-form
  plastic cards under quasi-static or implicit-dynamic analysis (explicit dynamics: first item;
  a card without a `Plastic` block is a config error). The driver is the committed `El_Temp0`, so a step expands by the plastic heating accepted up to
  the previous step (one-step lag); the current iterate is never read. With the thermal PDE on,
  the conducted temperature drives as before.

### Staggered explicit thermo-mechanics follows the explicit strategy (apps/tifem)

- The staggered strategy with explicit mechanics now puts the prescribed velocity Dirichlet
  values on the start state before the first step (`Velocity`, the archived `Velocity0` and a
  zero start acceleration on those DOFs), as `ExplicitDynamicStrategy` does; it started those
  DOFs at rest. Both routes call the same helper (`apply_start_velocity_constraints` in
  `strategies/_initial_state.py`), and the first step of the two routes is bitwise equal on a
  bar whose face moves from `t = 0`.
- Explicit mechanics on the thermal stagger never applied prescribed motion: its central
  difference step called operator hooks (`apply_bcs`, `apply_velocity_bcs`,
  `update_stress_and_forces`, `compute_dt_cfl`) that no production operator implements, so a
  prescribed displacement left the bar at rest, a prescribed velocity acted only through the
  start state, follower pressure loads were ignored and an automatic `dt` was
  `1e-6 * cfl_factor` s. `MechanicalSubSolver` now steps explicit mechanics with the explicit
  strategy itself (`ExplicitDynamicStrategy`, or `ExplicitDynamicGTNStrategy` for GTN) and the
  stagger keeps the clock and the archive; the CFL limit replaces an automatic `dt` and caps a
  given one. With the coupling inert (no expansion, no Taylor–Quinney heat, no thermal
  softening) the displacement, velocity and stress histories are bitwise those of the run
  without the thermal PDE (elastic and PowerLaw bars under a prescribed velocity, a
  displacement ramp and a traction; a GTN bar under all three). Explicit
  `MechanicalSubSolver` now needs the run's `components`.
- A mechanical traction or body force with the thermal PDE enabled raised `TaichiTypeError`
  in the thermal residual (`NodalLoadVector` assembled into the scalar thermal load vector):
  every operator shared one boundary context. The thermal operator now gets that context
  without the mechanical loads.
- Classical GTN on explicit dynamics with the thermal PDE now has the explicit GTN route's
  update (one constitutive update and one element-failure pass per step, element deletion,
  the live running maximum as the accepted state), so `GTN.stress_nucleation` is no longer
  refused there; the stress-nucleation route tests (monotonic path against the exact integral,
  flat until the previous peak on unload–reload, restart) cover it. The thermal stagger
  also publishes the GTN output fields (`volfrc`, `hydro`, `fstar`, `snumx` with stress
  nucleation, `triaxiality`) on every analysis type; it published none.
- `SinglePhysicsStrategy` seeds `boundary_conditions.initial_velocity` through
  `MechanicalSubSolver.start_explicit` / `start_implicit` (it ignored it), steps explicit
  mechanics with the explicit strategy, evaluates the time-dependent BCs at each step end on
  its other paths, and refuses an initial velocity without inertia (quasi-static mechanics,
  mechanics disabled) as the schema does. No config selects this strategy
  (`SolveStrategyOrchestrator` never returns it); `test_initial_velocity_routes.py` builds it
  on the plain explicit and implicit runs.
- The explicit classical GTN strategy (one material) did not apply nodal loads; see
  "Nodal loads act on explicit GTN bodies" above.

### Phase-field history commits only the accepted state; thermal eigenstrain on the degraded-elastic phase field (apps/tifem)

- The phase-field crack-driving history (`History`, `History_shear`) has a committed copy,
  `History0` (`History0_shear`), archived on step acceptance and restored on cut-back and
  failed trials. Every PF pass sets `History = max(History0, drive)`, so only the last iterate
  of an accepted step enters the irreversible maximum. Before, every pass took
  `History = max(History, drive)` in place, so the largest drive of any iterate stayed, including
  passes of unconverged stagger iterates and rejected steps. The implicit staggers (quasi-static
  mechanics-damage and the thermo-mechanical stagger; single-material, grouped and
  partial-spall routes) now commit the drive of the converged iterate. Explicit
  dynamics already restored `History` before each repeated pass, and the forward-Euler sweep
  takes one pass per step, so their results are unchanged (`History0` is the live field on the
  forward-Euler route).
- The quasi-static thermal stagger evaluates the mechanical residual once more after each
  pass's linear solve, so the PF drive reads the strain and stress of the solved displacement
  instead of the displacement before the solve.
- Results of phase-field runs whose stagger iterates overshot the converged drive change:
  the history is now the converged one. On a Total Lagrangian stagger the linearised first
  pass used to leave a drive larger than the converged one (0.27 % on a HEX8 SVK bar stretched
  by 0.2 %). The loaded-HEX8 oracles of the grouped and partial spall history tests now commit
  the history per accepted step; their displacements moved by up to 3.0e-8 (6.8e-6 relative).
- `History0` / `History0_shear` are checkpointed with `History` (compact rows on a partial
  phase support), seeded from `initial_damage` and zeroed by erosion. Phase-field history
  checkpoints written before this change lack them and are refused on restart.
- `physics.mechanics.eigenstrains: [thermal]` is admitted on the degraded-elastic phase-field
  route (small strain and St. Venant-Kirchhoff, quasi-static): the drive reads the mechanical
  strain (`eps - eps*`, or `ln J - tr eps*` under TL). Before, a free body cooled by 100 K (or
  started 100 K below its stress-free temperature) kept a spurious history of
  `K/2 (3 alpha dT)^2 = 1.08e6` J/m^3 for steel on small strain (3.5 J/m^3 under TL, from the
  linearised first pass), and the route was refused. Under `implicit_dynamic` it stays
  refused.

### Rigid-wall contact: no per-step mass download (apps/tifem)

- `RigidWallContact` with HEX20 quad8 faces no longer downloads the whole nodal `Mass` field
  on every face-pressure evaluation. It caches the face-node mass and re-reads it after
  `activate`, `refresh_after_erosion`, `set_state` and the new `invalidate_mass()`. The
  erosion driver calls `invalidate_mass()` on every wall whenever it rebuilds the mass.
  Wall trajectories are bitwise unchanged. Code that writes `sim.Mass` during a run must call
  `invalidate_mass()` afterwards.

### Consistent start for implicit dynamics; demo 11 back in the release (apps/tifem, examples)

- Implicit dynamics (plain and staggered thermo-mechanical) now honours
  `boundary_conditions.initial_velocity`; it was silently ignored and every implicit run
  started at rest.
- The staggered strategy with explicit mechanics (thermal enabled, central difference in
  `MechanicalSubSolver`) now seeds `boundary_conditions.initial_velocity` through the
  shared builder (`MechanicalSubSolver.start_explicit`): it ignored it and started at rest.
  The start matches `ExplicitDynamicStrategy` (whole-step `Velocity` and `Velocity0` set
  to `v_0`, zero start acceleration). Every dynamic route is now covered by one
  parametrised test (`test_initial_velocity_routes.py`).
- `boundary_conditions.initial_velocity` with quasi-static mechanics (plain, GTN or
  staggered thermal) or with mechanics disabled is refused by the schema; it was silently
  ignored.
- `initial_velocity` entries take an optional `gradient` [1/s]: each listed component is
  `value + gradient . X` in the reference coordinates [m], so a body can start with a linear
  (e.g. homogeneous stretching) field. Explicit dynamics accepts it too. `value` must be
  finite.
- The implicit start computes `a_0 = M^-1 (f_ext(0) - f_int(u_0))` with the lumped mass
  instead of assuming zero; on prescribed displacement DOFs `a_0` is the BC's own start
  acceleration (a tabular start is read as samples of a smooth history).
- New `InconsistentImplicitStartWarning`, issued once at setup when an implicit run with
  `solver.newmark.gamma = 0.5` has a displacement BC that already moves at `t = 0` and no
  initial velocity, so the body starts at rest. With the trapezoidal rule that start makes
  the boundary velocity alternate 0 / 2v and the acceleration grow every step.
- Demo 11 (`fem/11_impdyn_tl_evp_thermorad`, issue #944) is un-retired and runs with
  average acceleration: `config.yaml` ramps the pulled face up from rest over 10 steps,
  the new `config_initial_velocity.yaml` starts the block with the matching stretching rate.
  `config.debug_short.yaml` and `refined_config.yaml` take the smooth start too. Both main
  configs are in the `vv_fem_a` V&V lane.
- Demo 11 also ships each start with dissipative Newmark (beta = 0.3025, gamma = 0.6):
  `config_dissipative.yaml` and `config_initial_velocity_dissipative.yaml`. Over the full
  250 steps they damp the lateral ringing that average acceleration leaves after the
  plastic onset (max |a_x| at step 250: 2e-3 against 350 to 400 m/s^2), need 5 Newton
  iterations a step instead of 6.6 to 7.1, and move the mean axial stress by about 1e-5
  relative. The README compares the four runs and points to the generalized-alpha issue
  #1005. Both are in the V&V lane, the physical back-fill baseline and the demo docs; the
  demo-11 regression test covers all four configs and checks that the damped lateral
  acceleration does not grow past the onset.

### Taichi program lifetime

- tifft, tipf and the `ticonstit` Schur-sensitivity record no longer store Taichi
  `SNodeTree` objects, which hold the `Program`: they keep a `TreeHandle` (tifft, tipf,
  via `tisolvers.utils.snode_trees.finalize_tree`) or a private equivalent
  (`ticonstit`, a pure leaf). A reset program is no longer kept alive past `ti.reset()`.

### Material-domain execution (apps/tifem)

- Classical GTN may cover part of the mesh. Behaviour change: `damage.model: gtn` no
  longer requires a GTN law on every card. A card with a `GTN` block runs the grouped
  explicit GTN integrator; a card without a damage block runs undamaged on its own
  integrator (isotropic `Elastic`, PowerLaw or Johnson–Cook) and is no longer refused,
  so a forgotten `GTN` block is not an error any more: setup logs one line per card
  (material ID, law, damage law or none, element count). Still errors, before any field
  is allocated: a card with a phase-field law under `gtn` (new message), a GTN card under
  `phase_field` (new message), a `gtn` run without any GTN card, and `damage.model: none`
  with a damage law on a card. Supported: explicit total-Lagrangian dynamics, full 3D
  HEX8, f64, flat PowerLaw GTN cards (one or more; the two-card limit is gone) beside
  such cards. The damage update, deletion and force ramp run on the GTN elements only;
  each group contributes its own status to the one status read per attempt. With
  `field_allocation: adaptive` (default) or `compact` the GTN state, including `Frac`,
  `Force_snapshot` and `ramp_counter`, is stored on the GTN elements and the plastic
  state on the GTN and plastic elements; `global` keeps both on every element. Runs in
  which every card is a GTN card are unchanged. Quasi-static, small-strain, HEX20/TET,
  f32, generalized-GTN and phase-field runs with undamaged cards stay refused.
- Compact state is stored per physics scope (`ScopeSupport`): the rate-form plastic
  state and the classical GTN damage state (Gauss-point fields, `Frac`, `Force_snapshot`)
  each keep one row per owning element. Rows are ordered by card ID, then by original
  element ID, so a card's elements form one block and the grouped plastic kernels read
  `row = base + k` with the block's first row as a runtime argument. Behaviour changes:
  compact plastic rows no longer follow the execution permutation (they do not move with
  `enable_permutation`, `enable_morton_sort` or the order of the cards); results and
  checkpoints, which are keyed by original element ID, are unchanged. In a run where only
  some elements own a scope, a field of that scope reads 0 on the other elements in every
  layout, except `El_Temp`, which reads the initial temperature of the element's card
  there (an element without plastic state has no adiabatic heating; with the thermal PDE
  it reads the conducted temperature, as stored), and the output
  always includes the
  scope's `int8` element ownership mask (`plastic_state_owner`, `gtn_state_owner`).
  Checkpoints accept a compact scope that covers part of the mesh and save it as its
  owners' rows; a generalized-GTN state that covers part of the mesh is refused instead of
  losing the other owners' plastic rows. `FieldSet.payload_bytes()` reports the stored
  bytes per field category.
- The quasi-static GTN route beside undamaged cards also runs `formulation: small_strain`:
  the residual drives the Aravas return with the strain increment from the committed
  displacement and assembles `B^T sigma`; the tangent is `B^T C B` with the library's
  derivative of the return in the strain increment, symmetrized. HEX8 and HEX20 as in total
  Lagrangian. A one-card GTN run stays total Lagrangian only.
- Classical GTN runs beside `Elastic`, PowerLaw and Johnson–Cook cards on quasi-static
  Newton steps in total Lagrangian (before, several cards with a GTN card ran explicit
  dynamics only). Each GTN card evaluates the implicit residual of the GTN integrator over
  its own elements from the committed state, with the default corotational tangent; a
  failed or nonfinite return rejects the step, which is cut and restored. Full HEX8, and
  HEX20 with cards without a GTN law beside the GTN cards; the GTN and plastic state and
  their archives can be stored on their owners. Verified up to the stress peak of the GTN
  cards; softening past it is not covered by a reference. Not available on this route:
  `tl_tangent: consistent`, implicit dynamics, adaptive time control.
- Element deletion of GTN acts on explicit dynamics only. Setting
  `damage.gp_failure_fraction` or `damage.ramp_window` in a quasi-static GTN run is now
  refused (before, the setting was ignored): implicit GTN steps delete no element.
- Classical GTN runs in small strain (`formulation: small_strain`) on explicit dynamics in
  a run with several material cards: the per-card GTN integrator drives the same Aravas
  return with the strain increment of the step, carries the stress without rotation and
  assembles `B^T sigma`; deletion and the force ramp are unchanged. Full HEX8, and HEX20
  with cards without a GTN law beside the GTN cards; the GTN and plastic state can be
  stored on their owners. A single-card GTN run and generalized GTN stay total Lagrangian
  only.
- `damage.model: gtn` with `physics.mechanics.formulation` other than `total_lagrangian`
  is refused when the material routes are validated (except the small-strain route above). Before, an explicit GTN run with
  `formulation: small_strain` ran the total-Lagrangian corotational update unchanged (the
  GTN integrators never read the formulation; results were identical to the
  `total_lagrangian` run), and a quasi-static one failed while compiling its kernels.
- HEX20 meshes (`mesh.element_type: hex20`: 2x2x2 points for stress and state, the HRZ
  mass lump on the 27-point rule) run the grouped per-card routes that were full-HEX8 only.
  Newly admitted on HEX20: grouped explicit rate-form dynamics for isotropic `Elastic`,
  PowerLaw and Johnson–Cook cards (other plastic card types stay refused there); the
  plastic state stored on the plastic elements of a mixed `Elastic`/plastic run, on
  explicit, quasi-static and implicit dynamics, small strain and total Lagrangian; and
  classical GTN beside `Elastic`, PowerLaw or Johnson–Cook cards on explicit
  total-Lagrangian dynamics, with the GTN state on the GTN elements (`Force_snapshot` has
  20 node rows per point). HEX20 with GTN cards only, and compact storage of a HEX20 run in
  which every element is plastic, stay refused. Tetrahedra stay refused on these routes.
- A run with `Elastic` cards beside PowerLaw or Johnson–Cook cards stores the plastic
  state (`PEEQ`, `EPrate`, `El_Temp` and their archives) on the plastic elements only.
  Behaviour change: `optimization.field_allocation: adaptive` (the default) now selects
  this layout whenever only some elements own the plastic state and the route supports
  it, independent of `compact_threshold`; `compact` selects it too and raises when the
  route does not support it (before, it was refused for any mix with `Elastic` cards);
  `global` keeps a row per element. Supported: the grouped rate-form route in f64 on full
  3D HEX8, small strain or total Lagrangian, explicit dynamics, quasi-static and
  implicit dynamics, isotropic `Elastic`, PowerLaw and Johnson–Cook cards.
  With the thermal PDE, eigenstrains, an element dump, damage or another plastic card
  type, `adaptive` keeps the global layout and `compact` raises with the reason. Results
  are the same in both layouts; the rollback copy and the checkpoint hold the plastic
  elements only, and a restart between the two layouts stays refused.
- The checked grouped mechanics–Fourier step (implicit dynamics, small strain) admits
  isotropic `Elastic` cards beside PowerLaw cards. Groups without a return-map flag (the
  `Elastic` groups) contribute none; at least one PowerLaw group is required. The heat check
  is unchanged and is verified against the per-step conduction oracle on a mixed bar.
- `solver.mechanical.type: lbfgs` and `fr_ncg` are refused when the configuration is
  validated, on every route: they minimise an energy, and tifem assembles a residual and a
  tangent only. Before, a quasi-static run failed with `AttributeError` at the first nonzero
  residual and an implicit-dynamic run silently used its Newton fallback instead of the
  requested method. The mechanical sub-solver now raises for a nonlinear solver without a
  residual interface instead of falling back.
- `Elastic` cards run beside PowerLaw and Johnson–Cook cards on the grouped rate-form
  route with the constant elastic integrator instead of the plastic integrator with a
  sentinel yield stress: explicit dynamics (newly admitted) and quasi-static analyses in
  small strain or total Lagrangian, and small-strain implicit dynamics. Behaviour change
  for configurations already admitted on the quasi-static and implicit-dynamic routes:
  under total Lagrangian an `Elastic` element is now St.-Venant–Kirchhoff, as in a
  one-card run of that card, where it was corotational hypoelastic (Hughes–Winget) before,
  so finite-strain results change; small-strain results agree to rounding. `Elastic`
  elements no longer step the plastic state (`PEEQ`, `EPrate` stay 0, `El_Temp` keeps its
  initial value without the thermal PDE). Mixed runs take the clauses of the
  constant-elastic route for the `Elastic` cards (isotropic stiffness, no EOS, damage, criterion or cohesive interface); total-Lagrangian implicit dynamics, the
  staggered thermal PDE (conduction everywhere, heat and thermal softening in the plastic
  groups) and thermal eigenstrains (each group its own card's, adiabatic or nodal driver) are
  admitted with reference tests. Compact storage stays refused with its own message. On explicit
  total-Lagrangian steps each `Elastic` group reports a nonpositive Jacobian or a
  nonfinite response through the step's one status read.
- The grouped plastic operators allocate the shared TL tangent scratch (a 6x6 and a 3x3
  matrix per Gauss point) only on routes that read it: total-Lagrangian tangent assembly
  with the symmetric or exact tangent, and the registered finite-strain route. Explicit
  dynamics, small strain and the consistent tangent run without it; results are unchanged.
- Refuse `hp_multigrid` together with a Dirichlet condition that has
  `after_ramp: release` on every route that wires the preconditioner for
  mechanics (single-material and grouped; quasi-static and implicit dynamic): it
  captures the Dirichlet mask once at setup and would precondition with stale
  constraints after the release. One shared check
  (`config.predicates.hp_multigrid_release_refusal`) gives the same message on the
  grouped constant-elastic route and at the wiring in `ComponentFactory`. Explicit
  dynamics stays allowed.
- Johnson–Cook `Plastic.m` must be positive: the tifem config schema and the
  `ticonstit` `JohnsonCook` parameter builder reject `m <= 0` (the thermal factor
  `1 - θ^m` is zero for `m = 0`, which removes all strength). PowerLaw and Voce
  cards keep `m >= 0` as a rate exponent. The grouped-route refusals of `m <= 0` are
  removed because configs can no longer reach them.
- Bind supported grouped mechanical, thermal and phase-field assembly to each
  domain's material object and preserve original element identities in rollback
  and checkpoint state. Unsupported compositions retain setup diagnostics.
- Add bounded explicit Zhang-spall routes with unequal owner capacities, optional
  `PF_model.explicit_time_viscosity`, and inactive phase-field neighbors. Shared
  nodes receive one assembled capacity and one update.
- Add disconnected HEX8/TET4 PowerLaw assembly with typed state and reordered
  restart. The existing constitutive stopping tolerance is unchanged.
- Reject heterogeneous active MCV relaxation times until conservative interface
  assembly is available; qualify common-relaxation insulated transport separately.
- Preserve grouped erosion/contact mass, wall state and energy bookkeeping across
  rejected trials and supported reordered restarts. Continue erosion CSV output in
  a new segment, leaving prior output intact. Reject nonplanar grouped wall seeds
  before activation.
- Widen the multi-material envelopes to what the existing kernels run and a test with
  an independent reference checks (more cards, solver options, distinct owner
  parameters on the elastic, rate-form, GTN, spall and Fourier routes); untested
  variants stay refused. See `docs/apps/tifem/architecture/overview.md`.
- Config validation refuses a Dirichlet entry that no solver of the run applies, on every
  route (one card or several): `velocity` in a quasi-static run, `temperature` without
  `physics.thermal.enabled`, `phase_field` without phase-field damage or with values outside
  [0, 1], `phase_field_shear` outside a `pf_type: coupled` run, and `displacement`/`velocity` with
  mechanics disabled. The boundary factory
  built these as constraints that no solver read, so configs that ran with them now fail
  validation. A `velocity` Dirichlet condition under explicit dynamics is checked on the
  grouped constant-elastic route (distinct `Elastic` stiffnesses) against an independent
  central-difference chain.
- `phase_field` Dirichlet conditions are applied, and a new `phase_field_shear` field
  prescribes the shear field of `pf_type: coupled` (`phase_field` then targets the spall
  field; each field keeps its own no-healing floor): every phase solve (history CG, the FISTA /
  PDAS / hybrid box solves, the forward-Euler sweep) holds the prescribed dofs at
  `max(phi_bar(t), Phi0)` by elimination, so a prescribed value never heals existing damage;
  compact phase supports map the nodes to their dofs. Ramp, hold and release work as for the
  other fields (scalar Dirichlet values, temperature included, now honour
  `after_ramp: release`). Checked against the discrete 1-D AT2 column on the single-card
  history and PDAS routes, the explicit phase-field route, the thermo-mechanical stagger,
  the grouped and partial-support spall history routes with distinct cards, the forward-Euler
  sweep, and the grouped explicit spall route with two Johnson-Cook spall owners (which still
  refuses them with an unspalled owner or with erosion).
- **Behavior change:** a `temperature` Dirichlet condition with `after_ramp: release` now
  frees its nodes once the ramp has ended (a cut-back step restores the constraint). It used
  to be held at the ramp's end value for the rest of the run, the `release` being ignored.
  Checked on an insulated thermal column: after the release the heated end cools and the
  column's heat content is unchanged; with `hold` the end stays at its value.
- Grouped constant elastic runs one-point HEX8 (`integration: reduced`) without hourglass
  control, which binds a single elastic law; config validation warns whenever several
  material cards meet one-point HEX8, since its zero-energy modes are then not resisted.
  Checked on motions that excite none of them (implicit and explicit dynamics of a held
  column, a fully prescribed quasi-static column) against per-owner references.
- Implicit dynamics applies `velocity` Dirichlet conditions; it used to drop them without
  notice (single card and grouped cards alike, e.g. the end velocities of
  `examples/fem/demos/demo_RMT/config_implicit.yaml`). Each step holds a velocity-prescribed
  DOF at the displacement whose Newmark corrector returns the prescribed velocity, so velocity
  and acceleration on those DOFs follow the prescribed history; the start state takes the
  prescribed velocity and its rate at `t = 0`. Checked against an independent Newmark column
  for one card and for distinct cards. `solver.newmark.gamma = 0` with a velocity entry is a
  config error. Undamped runs (`gamma = 1/2`) warn once (`PrescribedVelocityKinkWarning`)
  when a prescribed velocity's or displacement's rate jumps inside the run, e.g. a linear ramp
  that then holds: the acceleration (velocity, for a displacement) of those DOFs then swings
  about the new rate every step.
- A velocity and a displacement Dirichlet condition on the same node component now raise at
  setup, naming both entries; explicit dynamics assumed such node sets disjoint and gave the
  overlap no defined result. Every entry is active from `t = 0`, so a hand-over on one DOF
  (one condition released before the other takes over) cannot be expressed yet; the message
  says so.
- Grouped classical (Aravas) GTN accepts three or more flat PowerLaw cards; it was
  limited to two. A test checks every element of three clearly different cards, in both
  card orders, against the one-card run of its owner.
- Checked backward-Euler Fourier increments (standalone, partial-support and grouped
  mechanics–Fourier) accept `solver.thermal.preconditioner: none`; the solve previously
  failed on the missing preconditioner. Radiation and tabulated conductivity keep CG with
  diagonal preconditioning.
- Grouped elastic phase-field history accepts block-Jacobi and `hp_multigrid`
  mechanics preconditioning: the degraded-elastic integrator now exposes the
  block-diagonal assembler. Additive Schwarz stays refused.
- Grouped explicit rate-form applies follower `pressure` loads; the grouped trial
  previously skipped the follower pass, so the route refused pressure.
- Isotropic and anisotropic `Elastic` cards can share one grouped quasi-static
  total-Lagrangian model; each owner keeps its own stress path.
- Explicit central difference runs distinct constant isotropic `Elastic` cards (small
  strain or St.-Venant–Kirchhoff TL) and distinct Neo-Hookean/St.-Venant–Kirchhoff
  `HyperElastic` cards. A hyperelastic step that meets a nonpositive Jacobian or a
  nonfinite response stops the run. The explicit time-step estimate now reads the
  Neo-Hookean bulk modulus (`kappa`); a Neo-Hookean card previously contributed no wave
  speed.
- Explicit central difference runs anisotropic `Elastic` cards (total Lagrangian),
  alone or grouped with other anisotropic or isotropic cards, with per-element
  orientations. The time-step estimate bounds an anisotropic card's wave speed with
  the new `ticonstit.utils.elastic_tensor.max_wave_speed_bound` (the smaller of the
  largest Mandel-stiffness eigenvalue and the largest eigenvalue of `C_ijil`, over the
  density), which never underestimates the largest acoustic-tensor speed, exceeds it
  by at most `sqrt(3)` and is rotation invariant. An anisotropic card previously
  contributed no wave speed, so a single anisotropic card ran at the 1 µs fallback step;
  grouped anisotropic cards were refused. `acoustic_tensor` and `max_acoustic_modulus_bound` are
  also new in `ticonstit.utils`.
- Mesh-selected (mixed HEX8/TET4 and HEX20/TET10) models accept nodal `traction` and
  `body_force` loads, including on the PowerLaw route; these loads apply their vector
  once per listed node with no element integration. A load region must be a nonempty
  named node set, and checkpoint identity records the resolved load node IDs, so a
  restart after a load set changed membership under the same name is refused like a
  changed Dirichlet set (a changed load value was already refused through the boundary
  hash). `pressure` and heat loads stay refused on this route.
- Remove `optimization.execution_chunks`; a config that sets it is rejected as an
  unknown key.
- Grouped erosion and contact checkpoints written by earlier revisions of this work
  no longer load. Other checkpoint formats are unchanged, and checkpoints written
  before the material-domain work load again.
- Checkpoint metadata stores per-element restart identity as hashes, and a
  solver-setting change between write and restart warns instead of refusing.
- On routes whose checkpoints do not capture all state, writing a checkpoint is
  allowed with a warning and only `restart_from` is refused (#1003).
- Newton-Krylov runs the configured inner linear solver: `minres` gives MINRES
  (previously CG/PCG) and `gmres_fused` the fused GMRES. Under Newton, `minres`
  requires `preconditioner: none` or `diagonal`.
- The fast-dump raw-output directory lock is gone.
- The default `field_allocation: adaptive` falls back to the global layout when
  compact storage is unsupported.
- `tisolvers`: `NewtonKrylov` accepts `method="minres"` and `"gmres_fused"`;
  `DiagonalPreconditioner.apply_metric` clamps entries below `eps` like `apply`.
- `tisolvers`: a `NewtonKrylov` direction that cannot lower `||F||` ends the solve with
  `status='failed'` on that iteration instead of repeating to `max_iters` (the line search
  needs a strict decrease and stops below the resolution of `x`; a below-resolution step
  from an unconverged inner solve is `failed`, not `stagnated`).


### Eigenstrain module (libs/ticonstit)

- `ticonstit`: new `ticonstit.eig_strain` package. Stress-free strains are removed from the
  kinematics before a law runs, so they work with any law: `eps - eps*` (small strain),
  `D - d eps*/dt` (rate form) and `F F*^-1` with `F* = exp(eps*)` (finite strain). It ships
  `ThermalExpansion` (isotropic or orthotropic, with a separate `stress_free_temperature`),
  `EigenstrainBundle` (total, or deviatoric-only for a law that owns the volumetric response)
  with `ZeroEigenstrain`, and the `EigenstrainCoupling` adapter, which compiles to nothing when no eigenstrain is configured.
  `pk2_from_mechanical` / `pk2_tangent_from_mechanical` map a law's PK2 stress and tangent at
  `F_mech` back to the reference configuration, and `log_volume_ratio` gives `ln det F_mech`.
  See `docs/libs/ticonstit/eigenstrains.md`.

### Thermal expansion in the mechanics (apps/tifem)

- `physics.mechanics.eigenstrains: [thermal]` (default empty) removes thermal expansion from the
  kinematics on the elastic integrator (small strain with constant stiffness or
  `Elastic.model: field`; TL St. Venant-Kirchhoff, anisotropic `eval_pk2` and stateless
  hyperelastic laws), single material or per material on the constant-elastic, oriented-elastic
  and stateless-hyperelastic grouped routes, and on the rate-form plastic integrator (small
  strain and corotational TL, single or grouped). Elastic routes run quasi-static and (small
  strain, single SVK) implicit dynamic, where the mechanics of step n sees the temperature at
  the end of step n-1; rate-form routes run quasi-static only. New card keys
  `Thermal.stress_free_temperature` (required, no default, not `T_ref`) and
  `Thermal.thermal_expansion_principal` (orthotropic, card orientation frame).
- Refused by name rather than run with wrong physics: cards with an `EOS` block (no wired route
  evaluates the EOS, so the thermal volume change would be lost), rate-form routes under
  implicit dynamics (the single transient pass sees no temperature increment), rate-form routes
  with per-card initial temperatures, the degraded-elastic phase-field route (its history drive
  would keep a spurious tensile drive after cooling), explicit dynamics and every other route.
  The binding fails closed when it cannot resolve the owner cards.
- `Thermal.thermal_expansion` may now be negative (contraction on heating), like the principal
  values; non-finite values are refused. Without the switch the coefficient has no mechanical
  effect and the build warns (`UnreadThermalExpansionWarning`); results are unchanged. See
  `docs/apps/tifem/workflows/thermal-expansion.md`.

### Classical GTN stress nucleation is opt-in (libs/ticonstit)

- `ticonstit`: the classical `GTN_Uni` law no longer adds stress-controlled nucleation
  (formerly centred at `sig_N = 1e9` with the strain amplitude `f_N` and strain width
  `s_N`) when only `f_N`, `s_N`, `eps_N` are given; stress nucleation now runs only when
  `sig_N` is passed together with its own `f_N_stress` and `s_N_stress` (stress units),
  and `NucleationBundle.both` and `GTNParamPalette` take those values separately.
- `ticonstit`: classical GTN stress nucleation adds `B(u) max(u - chi, 0)` per step, with
  `u = sigma_bar + p` at the end of the step and `chi` the running maximum of `u`, carried
  as `GTNInput.chi_n` / `GTNOutput.chi` (and `chi_n=` on the tangents). The Implicit map
  now counts the flow-stress increment (it used only `dp`), and neither map removes
  nucleated porosity when `u` falls. `GTN.stress_nucleation` (`enabled`, `f_N`, `s_N`,
  `sig_N`) now configures the classical builder; enabled blocks need all three values,
  and the tifem schema no longer defaults them (`s_N`, `sig_N` in stress units).
  Results with stress nucleation off are bitwise unchanged.
- `tifem`: the GTN integrator passes the running maximum to the law on every classical GTN
  route. Explicit dynamics (one material and grouped classical GTN) reads `chi_n` from
  `SNUMX` and stores `out.chi`; vanished points are switched off and hold their maximum.
  Quasi-static and the thermal stagger (quasi-static or implicit-dynamic mechanics) read the new committed field `SNUMX0`
  in the residual and in the algorithmic tangent, so both use the same nucleation active
  set; `SNUMX0` is committed on step acceptance, restored on cut-back and checkpointed
  with `SNUMX`. Before, `chi_n` was never passed and on the implicit route `IsNuc` stayed
  0, so stress nucleation did not act. `IsNuc` is now diagnostic when stress nucleation is
  on, and the GTN strategies publish `snumx` as an output field. Implicit GTN checkpoints
  written before this change lack `SNUMX0` and are refused on restart.
- `tifem`: grouped classical GTN admits strain nucleation (`GTN.f_N > 0`) and
  `GTN.stress_nucleation`, each bound per owner card.

### HEX20 erosion contact synchronization (apps/tifem)

- Refresh wall-facing exposed quad8 faces after mechanical mass rebuilding, retaining
  pressure-only elements until deletion and removing deleted faces and orphan nodes.
- Use current nodal masses for contact impulses and preserve the activated wall plane;
  newly exposed nodes keep their velocities until contact. HEX8 behavior is unchanged.
- Reuse capacity-managed Taichi face operators and PCG storage, with positive inactive
  diagonals and cached SciPy LU overflow fallback. Preserve the existing face-resultant law.

### Implicit solver robustness (libs/ticonstit 0.11.0, libs/tisolvers, apps/tifem, 2026-11-08)

Owner decision D43, from the demo-11 findings of D41 (lesson L20261108-mxnw).

- **Changed (ticonstit):** every `EVP_Uni` update and tangent evaluates the carrier's rate
  factor as the overstress factor `r = min(max(H, 1), 1e8)`: `R(p) Q(T)` is the static yield
  surface and a plastic rate below `edot0` flows at the static stress (Abaqus' Johnson-Cook
  convention). The elastic check and the plastic branch now use the same flow stress, so the
  return map is continuous at plastic onset (it dropped ~4.6 % for the demo-11 power law at
  dt = 2 ms, 16 MPa for a JC card). The radial return (CPP, CPP_EOS, CPP_EOS_eff share one
  multiplier solve, `_radial_return_multiplier`) stops on the relative residual
  `|g| <= tol_res * flow stress` with the exact Newton slope (the rate term carries `1/dt`);
  the absolute increment test (`tol_inc`, now unread) stopped a stiff rate law at ~10 MPa. The
  f32 default `tol_res` is 1e-5 (was 1e-4). Results change for JohnsonCook, PowerLawModel and
  Voce wherever plastic flow runs below `edot0`; rate-independent laws move by at most an ulp.
- **Fixed (tisolvers):** `NewtonKrylov` stops with `status='failed'` and a `reason` when the
  inner solve returns a null direction above tolerance (CG/PCG breakdown, `p.Ap <= 0`) instead
  of repeating the same iteration to `max_iters`; it rejects a non-finite direction the same
  way, and reports `status='stagnated'` when a step below the step tolerance no longer lowers
  `||F||` (round-off floor) instead of spinning. CG and PCG treat `p.Ap` and `r.z` that are not
  positive and finite as a breakdown: an indefinite preconditioner (block Jacobi on an
  indefinite tangent) used to make `r.z < 0`, and `beta = rho_new / max(rho, 1e-300)` then
  overflowed to a NaN direction.
- **Added (tifem):** `solver.time.cutback` (on by default): an implicit step whose mechanical
  Newton solve does not converge is rolled back to the last accepted state and retried with
  `dt * factor`, then grows back; cut steps end on the configured step end exactly; an
  exhausted budget (`max_cuts`, `dt_min`) raises `CutbackBudgetExhausted`. Implicit dynamics,
  quasi-static Newton (and GTN) and the staggered pass with implicit-dynamic mechanics. A
  `stagnated` Newton solve is not a failure and is not cut.
- **Fixed (tifem):** the rate-form plastic route (`FE_integrator_Disp_Plastic`, quasi-static and
  implicit dynamics, no phase field) builds one constitutive block per distinct material
  through the grouped operator; before, every element ran with the first material's law. The
  other plastic routes (explicit rate-form, phase-field, GTN) refuse a mesh with several
  distinct materials and name them.
- **Fixed (tifem):** `El_Temp` / `El_Temp0` start at `physics.thermal.initial_temperature`
  (room temperature without a thermal block) with the thermal PDE on or off; they started at
  0 K with it off, so the softening of JC / PowerLaw was lost and Voce was stiffened.
### Spall drive EOS energy defaults to `full` with plasticity (libs/ticonstit 0.10.0, apps/tifem, 2026-11-08)

- **Changed:** `PF_model...spall.drive.eos_energy` unset now resolves to `full` (the Zhang 2023
  eq. 19 path integral `-int H(-p) p d ln J` of the full EOS pressure) when the material has
  an EOS and plasticity; `cold` stays the default without plasticity and an explicit value
  wins (`resolve_pf_drive_spec`, owner decision D39). `cold` reads the thermal dilatation of
  plastic heating as tension (lesson L20261107-tkzt). Every tifem EOS material carries a
  `Plastic` block, so `full` is the tifem default; all shipped EOS demos (fem/01, 25, 26)
  already set it, so no demo changes. A mechanics route without the path-integral pass
  refuses `full` at operator construction (none is reachable today). On the fem/12-like EOS
  bar of `test_hex8_hourglass_vpf_eos_bar` the nodes with `phi > 0.5` drop from 138 to 54
  (one-point + hourglass) and 144 to 60 (F-bar) of 496.
- **Fixed:** the docstrings cited Zhang 2023 eq. 18 for the tensile volumetric energy; eq. 18
  is the split `psi = psi+_vol + psi-_vol + psi_dev`, eq. 19 the integrals (as the demo READMEs
  say).

### Compression-only element erosion (apps/tifem, libs/ticonstit, 2026-11-06)

- **Added:** `physics.damage.erosion.mode: delete | compression_only` (default `delete`, bitwise
  unchanged on all four volumetric modes: `tests/regression/test_erosion_delete_digest.py`).
  `compression_only` keeps an eroded element's mass (no orphans, no mass rebuild) and gives it
  `sigma = -p I` with `p = max(p_eos(1/J - 1, E_frozen), 0)` or `max(-K ln J, 0)` (new ticonstit
  `EVP_Uni.compression_only_pressure`), absolute `J` (`J_bar` under F-bar, the mean-gradient `J`
  on the one-point HEX8, no hourglass force); it stays out of the phase field, whose orphans
  are pinned to 1. A guard deletes it (latch 2) when a GP `det F` drops below
  `delete_jacobian` (default 0.1) or its bulk wave would cross it in less than `dt`
  (ticonstit `compression_only_bulk_tangent`); the log adds `n_deleted`. The `eroded` field
  now writes the latch (0 live, 1 eroded, 2 deleted).
- **fem/26** with `compression_only` (`combined` 0.95) reaches 6 us with R_i = 3.20 mm at
  3.7 us (paper 3.24; 3.96 under `delete`); without erosion it diverges at 4.67 us (kappa 0) and
  4.73 us (kappa 1e-5). fem/12 coupled F-bar reaches 100 us under both modes.

### Phase-field element erosion, explicit TL phase-field route (apps/tifem, 2026-11-06)

- **Added:** `physics.damage.erosion` (default off: no erosion code is compiled, the off route
  is bitwise the previous one on fem/12, F-bar, one-point + hourglass, HEX20, fem/25 and
  fem/26). An element erodes once its damage reaches `phi_threshold` (`field`: `combined`
  `1 - (1 - d_t)(1 - d_s)`, `spall`, `shear`, `either`; `require`: `all_gp` | `element_mean`)
  or, with `min_jacobian`, once a GP's `det F` drops below it. An eroded element: no force
  and zero `Stress` / `Stress_eff` / PF drive history / hourglass state; its mass leaves the
  nodes (orphaned nodes frozen, `v = a = 0`); it leaves `PF_R`, `PF_K` and the damage lump
  (natural `grad(phi) . n = 0` on the new surface, orphaned nodes pinned to `phi = 1`); it
  never sets the CFL length; active rigid walls extend to the surface it exposes. Outputs:
  the `eroded` cell field and `<output>/erosion_log.csv` with the energy ledger
  `KE + E_kin_eroded + W_F - W_R - C = KE_0` (`C` the exact central-difference term), which
  closes to round-off on a free bar through erosion. Refused on implicit / quasi-static,
  non-PF, small-strain and restart runs. Docs: `docs/apps/tifem/workflows/element-erosion.md`.
- **Removed:** `damage.gp_failure_threshold`, inert since #537 (GTN deletion reads
  `gp_failure_fraction`; the PF routes deleted nothing). It is now rejected with its
  replacements named; the 28 example decks and the deck generators that carried it dropped the line.
- **Changed:** fem/12 (`config.yaml`, `refined_config.yaml`) runs F-bar
  (`mesh.integration: full`, `volumetric: fbar`).

### Switchable EOS internal energy (libs/ticonstit, apps/tifem, 2026-11-06)

- **Added:** `materials[].EOS.energy: plastic_work | full` (default `plastic_work`, bitwise
  unchanged). `full` adds the volumetric work `-p dJ` per reference volume to the EOS energy,
  trapezoidal in the EOS pressure with `p_n+1 = p(chi_n+1, E_n+1)` solved in closed form (the
  Mie-Grueneisen pressure is linear in `E`): ticonstit `EVP_Uni.CPP_EOS_eff_full` (the start-of-step
  `J_n` through the `_volumetric_J` seam) and `EOS_functions(energy=...)`, `energy_slope`.
  Explicit VPF route only. Docs: `docs/apps/tifem/workflows/eos-energy.md` (next to the spall
  drive's `eos_energy: cold | full`).

### One-point HEX8 hourglass control with an EOS, explicit TL phase-field route (apps/tifem, libs/ticonstit, 2026-11-06)

- **Opened:** `mesh.hourglass_control: deviatoric_fluctuation` on the explicit TL
  Johnson-Cook + phase-field route now accepts an `EOS` block. The one-point `det Fbar` (the
  element `v / V0`) reaches the EOS return through the `_volumetric_J` seam; the stiffness
  scale tests the deviatoric spall closure at the EOS return's own mean stress
  `-p_eos(1/J - 1, E_n)` (new ticonstit `EVP_Uni.eos_closure_mean_stress`, also used by
  `CPP_EOS_eff`); the element frequency bound uses `max(K_el, rho0 C0^2)`. Hourglass control
  and F-bar are refused together.
- **Unchanged:** the standard, F-bar and non-EOS hourglass paths are bitwise identical on a
  fem/12-like window. Test: `tests/regression/test_hex8_hourglass_vpf_eos_bar.py`.

### F-bar for the fully integrated HEX8, explicit TL phase-field route (apps/tifem, 2026-11-06)

- **Added:** `mesh.volumetric: fbar` (default `standard`) with `mesh.fbar_jbar: centroid`
  (default, de Souza Neto et al. 1996) or `volume_average`. Each GP uses
  `F_bar = (J_bar / J)^(1/3) F`: the corotational return receives
  `D_bar = dev D + tr(D_bar)/3 I`, the EOS pressure and energy, the drive accumulator
  and the spall drive read `J_bar`, `Sim.Strain` stores `E(F_bar)`, and the internal force
  is the variationally consistent one (deviatoric GP term plus the element pressure
  resultant on the dilatation gradient). Constitutive code unchanged (INV-IMP-4).
- **Envelope:** `hex8` + `integration: full`, total Lagrangian, `explicit_dynamic` with
  phase-field damage (`MechanicalVPFIntegrator`), f64, EOS optional. Small strain, the
  implicit routes (non-symmetric tangent, needs GMRES), explicit without phase field, other
  elements, cohesive blocks and f32 are refused by `SimConfig`.
- **Effect on `fem/12`** (CPU): no spurious spall in the compressive impact zone (standard:
  200 elements at 4.25 us), first-layer mean PEEQ at 12 us 0.45 (HEX20 0.47, standard
  undamaged 0.28). Docs: `docs/apps/tifem/workflows/fbar-hex8.md`.

### PF + plasticity: effective-stress return, implicit PF drive, EOS Gamma0 (libs/ticonstit 0.9.0, apps/tifem, 2026-11-05)

- **Fixed (libs/ticonstit):** the PF-degraded EVP return (`EVP_Uni` CPP and CPP_EOS)
  degraded the yield by `ws` and then the returned deviator by `ws` again, so the
  physical flow stress was `ws^2 sigma_y`; and the caller fed the degraded stress back
  as the next trial, so `ws`/`wt` compounded every step (elastic states decayed at fixed
  strain). The return is now effective-stress plasticity (Zhang 2023 Eqs. 24/28/32):
  trial from the effective stress, undegraded yield, one degradation of the result.
  `StressUpdateOutput.stress_eff` and `Closest_Point_Projection_eff` return the
  effective state; `get_Cep_cpp_alg` builds its ratios from it; `VM` and heating are
  physical. Plastic flow no longer depends on the damage.
- **Fixed (apps/tifem):** the PF-plastic integrators (explicit `MechanicalVPFIntegrator`,
  implicit `MechanicalPFIntegrator`) carry `Stress_eff` / `Stress_eff0` (allocated with
  phase field) and write the degraded image to `Stress`; the composition seams return at
  the undegraded yield and degrade once. The ASB elastic drive reads `Stress_eff`, so a
  spall closure factor in the deviator no longer leaks into it.
- **Fixed (apps/tifem):** the implicit PF-plastic route passed `d_s = 0` (no ASB
  degradation while the PF residual undid one); it now passes `d_s = d_t = phi`, stress
  and tangent. It also accumulates the PF drive state (`W_p_*`, EOS path integral) from
  `*0` archives per accepted increment, so plastic and `eos_energy: full` drive terms
  are accepted on quasi-static / implicit-dynamic runs.
- **Fixed (apps/tifem, libs/ticonstit):** the schema's `EOS.gamma0` never reached
  `EOS_functions` (key `Gamma0`), so Gamma0 was always 1.5. `MaterialFactory` maps it, and
  `EOS_functions` rejects unknown parameter keys.

### Quasi-static tangent load predictor; fem/02 converges in 5 Newton iterations a step (libs/tisolvers, apps/tifem, examples, 2026-11-05)

- **Root cause:** each quasi-static step started Newton from the old interior
  with the new Dirichlet values on the boundary nodes only. On fem/02 the 1 mm
  load-face increment landed in the ~0.2 mm load-face element layer, so the
  first iterate sat at von Mises ~1e12 Pa with an indefinite tangent: CG broke
  down on negative curvature, Armijo took steps of 1e-3 and Newton needed
  95-182 iterations per step (some steps failed on arm64 and CUDA). The
  assembled TL Neo-Hookean tangent was consistent (central FD 2.5e-11). The
  100-iteration Krylov default with point Jacobi was the second limit on the
  750k-DOF, one-element-thick mesh.
- **Added (libs/tisolvers):** `NewtonKrylov.solve_linearized(x, F, rhs, out,
  atol=...)`, one solve of `J(x) out = rhs` on the tangent assembler, JVP,
  inner Krylov method and preconditioner Newton uses.
- **Added (apps/tifem):** `solver.mechanical.load_predictor` (`"tangent"`,
  default, or `"none"`) and `load_predictor_rtol` (1e-5). The quasi-static
  strategies solve `K_ff du_f = -(R_f + K_fd du_d)` at the converged state and
  start Newton from `u_n + du_d + du_f` when that lowers `||R||`; the rtol
  reference stays `||R||` at the plain start.
- **Changed (examples):** fem/02 uses `block_jacobi`, `nk_krylov_maxiter: 3000`
  and `rtol: 1e-12`: 5 Newton iterations every step over the full run, two
  arm64 runs agree to 2e-10. fem/04b `rtol` 1e-5 -> 1e-7, so the shorter
  Newton tail (2 iterations a step, 3 before) keeps its run-to-run spread at
  ~5e-9 instead of ~2e-6.

### KKS demos finite on CUDA; tie-tolerant handoff labels (libs/ticonstit 0.7.0, apps/tipf, 2026-11-05)

- **Root cause (NaN):** CASE_5 closes the simplex with `phi_2 = 1 - (phi_0 + phi_1)`.
  Where the tanh profiles saturate, CUDA's reassociated evaluation gives
  `-5.55e-17` (2**-54) in 1560 cells of the pf/02a grid, and the KKS pair weights
  `sqrt(phi_a * phi_b)` in `prefactor` and `Antitrapping` return NaN from step 0
  (pf/02a and pf/02b non-finite on CUDA; arm64 evaluates the closure to exactly 0).
- **Fixed (libs/ticonstit):** `GibbsSimplexMixin.prefactor` and
  `AntitrappingMixin.Antitrapping` clamp the pair product at 0. A positive product is
  unchanged; a negative one gives a zero weight. Minor bump 0.6.0 → 0.7.0; tipf,
  tifft and tifem require `ticonstit>=0.7.0`.
- **Fixed (apps/tipf):** `KKSModel.initialize` clamps every phase at 0 after the
  case initializer. No renormalisation: the clamped amount is below half an ulp of 1,
  so the cell sum is unchanged in f64. Every arm64 pf demo field array is
  bit-identical to main.
- **Fixed (apps/tipf):** `dump_label_handoff` labels a cell with the lowest phase
  index within `LABEL_TIE_ATOL = 1e-9` of the cell maximum instead of `np.argmax`.
  The mirror-symmetric tie row of pf/01a/01b had flipped labels between CUDA and
  arm64 on ulp noise. On arm64 the labels of pf/01a, 01b, 02a and 02b change only in
  tied cells (4, 170, 43 and 782 cells, gap <= 1.7e-16; the next-smallest gap in
  those demos is >= 7e-4).
- **Changed (apps/tipf tests):** the 50x-CFL implicit KKS test no longer requires every
  Newton step to stagnate. On main every step failed on a NaN trial residual from the
  unclamped sqrt; the first steps now converge, and `converged` is still accepted only
  with `F_norm <= newton_tol`.

### fem/24 generalized-GTN probe validates and runs again (apps/tifem, examples, 2026-11-03, #953)

- **Root cause:** the `generalized_gtn` card (not `legacy_control`, which always
  validated) never passed `MaterialConfig` since it was added in 2744201d0. Its
  perfectly plastic Voce row (`Q_inf: 0.0`, the `h = 0` the GTN reference step
  uses) hit the schema's `Q_inf > 0` bound, and `Thermal.alpha` is not a key
  (ticonstit reads `thermal_expansion`; `alpha` was silently dropped there).
  pydantic reported the plain `PlasticParams` union, so the first error named
  `JohnsonCookParams.A`. Once the card validated, the run hit a second fault: the
  GTN reference module imports `_helpers.gtn_single_element` (since the f29b0e644
  test cut), but `run.py` put only ticonstit's `tests/` on `sys.path`, whose
  `_helpers` shadows tifem's.
- **Changed (apps/tifem):** `VoceHardeningParams.Q_inf` is `>= 0`, matching
  ticonstit's Voce row and the generalized-GTN palette ("Q_inf must be
  nonnegative"). `Q_inf = 0` is perfect plasticity, `sigma_y = sigma0`; nothing
  divides by it.
- **Fixed (examples):** fem/24 `config.yaml` uses `Thermal.thermal_expansion`;
  `run.py` loads each reference with its own test root on `sys.path`. The
  published-mode test now validates every card through `run.make_config`, the
  `SimConfig` construction `run.py` uses, so the cards and the run path cannot
  drift apart, and the bad-orientation test matches the rotation error instead of
  passing on any `ValueError`.

### Explicit GTN porosity seeded and kept non-negative (libs/ticonstit, apps/tifem, 2026-11-03, #958)

- **Root cause (seed):** `UnifiedSimManager._initialize_primary_fields_from_config` seeded
  `VolFrc` only when `VolFrc0` was also allocated. `VolFrc0` is implicit-only, so explicit
  dynamics started every GP at `f = 0` instead of the material's `initial_void_fraction`.
- **Root cause (negative f):** the `GTN_Uni` Implicit (Aravas) return map accepted any
  root of `R1 = R2 = 0`. `Phi` is even in `q` and `R1` fixes `(dEp, dEq)` only up to the
  sign of the multiplier, so at high triaxiality (the first loading wave of the demo-04
  column, `p/sigma_bar ~ 4-5`) Newton converged onto a mirror root with `q < 0` or
  `dEq < 0`. There `dEp` has the opposite sign to `p`: the void shrank under tension,
  `PEEQ` decreased and `f` reached `-1.3e-2`. The Rate_Tangent update has the same gap
  under compression: one explicit step of `(1 - f0) dEp` can exceed `f0`. On the demo
  column the zero start is what exposed it: with `f0 = 1e-3` seeded, the old map gives
  the same trajectory as the fixed one. At a material point the old maps also return
  `f < 0` from `f0 > 0` (Implicit: `f0 = 1e-4` in 1 % uniaxial tension; Implicit
  sub-stepped and Rate_Tangent: compression). The growth term `(1 - f) dEp` has the
  correct sign.
- **Fixed (libs/ticonstit):** both maps report such an increment as `converged = 0`
  without raising `simulation_failed_flag`: Implicit when `f < -tol_inc`,
  `dEq < -tol_inc` or `q < 0`, Rate_Tangent when `f < -tol_inc`. The returned porosity
  is bounded to `[0, ff]` (the existing `ff` cap plus `f = 0` within `tol_inc`).
- **Fixed (apps/tifem):** `VolFrc` is seeded from `initial_void_fraction` on every GTN
  path, `VolFrc0` only where it exists. The explicit GTN integrator's `Update` calls
  `Stress_Update_substepped_elem` (up to 64 sub-steps, cut factor 2), so a rejected
  increment is integrated in sub-steps. A GP still rejected at 64 sub-steps keeps its
  start-of-step state.
- **Changed (numbers):** the demo-04 tiny-column regression baseline is re-recorded for
  the seed: `void_max` at step 50 is 0.1993 (was 0.0554) and ff = 0.25 at step 100 (was
  0.2145). Porosity there stays within [1e-3, 0.25], and the old map with the seed alone
  gives the same staged values (4 digits), so the sub-stepping does not move them. No GP
  exhausts the 64 sub-steps there. Quasi-static demo 04b is unchanged.
- **Known limitation:** with `initial_void_fraction: 0` the same column has one GP that
  exhausts the sub-steps on two steps: near the cavitation limit `Phi` has a local
  minimum above 0 at small increments and the admissible root is far away, so the
  backtracking Newton stagnates at any sub-step size. A bracketed solve in the plastic
  multiplier would remove it.

### Demos retired from the current release (examples, tools, 2026-11-02)

- The pre-beta demo V&V found 11 demos broken as configured: fem/03, 05, 11
  and 13–18, pf/05 and the `config_binary_ac.yaml` variant of pf/01a. They stay
  in the tree but are listed in `examples/retired_demos.toml` with their issue
  (#942–#952) and reason. `tools/run_all_demos.py` skips them unless
  `--include-retired`, and their READMEs and the FEM demo reference say they are
  not validated. Remove an entry when its demo passes V&V again.

### Bounded history-route phase field and seed interpolation (apps/tifem, libs/tiprpo, 2026-11-02, #533 follow-up)

- **Root cause:** `solver_approach: history` always built a plain CG solver and took one
  unconstrained increment `K_phi dPhi = -R`, then enforced only `phi >= phi_old`. That is
  sound only for AT2. The seeded demos run PF-CZM (14, 17, 12 spall variant; non-convex,
  `alpha'' < 0`, `K_phi` indefinite with 221 negative eigenvalues on demo 17) or AT1
  (15, 18), so the increment has no upper bound. Under the full-integration default the
  seeded history sampled at the 2x2x2 points (6.0e7 against 8.4e5 at the centre)
  drove demo 17 to `phi = 2.88`. Neither the Gauss-point seeding (pointwise-correct
  samples of the seeder grid) nor the consistent local term is the cause: a direct
  solve with a lumped local term is still unbounded (`phi` in [-26, 32]).
- **Changed (apps/tifem):** the history route honours `phi_solver.type`. `cg` keeps
  the linear increment (unchanged numbers); `fista`, `pdas_cg`, `pdas_vi` and `hybrid`
  build the tisolvers box solver and take `solve_phase_field`'s constrained path on
  `[phi_old, 1]` with the history drive (also from `PFFSubSolver`). `SimConfig` warns
  for `history` + `cg` with a law that is not AT2. No app-side clamp.
- **Changed (demos):** `phi_solver.type: fista` in demos 14 (`config`, `refined_config`,
  `_spall_cfl03`), 15, 17, 18 (`config`, `refined_config`) and the demo-12
  `_asb_only_refined_v250` / `_spall_only_refined_v250` variants. Demo 01 already set
  `fista` under `history` and silently ran CG; it now runs FISTA.
- **Fixed (libs/tiprpo):** `damage_seeding.spectral._trilinear_interpolate`
  extrapolated linearly outside the seed grid. Demo 15/18's curved bands sit at 5 mm
  from the centre, outside the 64^3 x 0.15 mm grid, so the nodes read extrapolated
  values up to `phi = 11.7` and never the intended band. Weights are now clamped (the
  tifem voxel interpolator already did this); points inside the grid are bitwise
  unchanged. Demos 15/18 `config.yaml` use a 128^3 grid, which contains the bands, but
  the mesh nodes then see at most `phi = 6e-5`: the 0.5 mm bands are not resolved by
  the mesh, so these two demos need a seed/mesh redesign in V&V. Their
  `refined_config.yaml` (2.4 mm grids) still exclude the bands.

### HEX8 defaults to full integration (apps/tifem, 2026-11-02, #533)

- **Changed (breaking for numbers):** `mesh.integration` now defaults to `full`
  (2x2x2 Gauss) for HEX8. Before, an omitted key selected the one-point element
  without hourglass control, whose tangent carries twelve spurious zero-energy
  modes per element (`4n - 1` near-null modes on an `n^3` block); direct and
  coarse-grid solves fail on it. A configuration that sets nothing now gets a
  rank-sufficient element on every route.
- Setting `mesh.hourglass_control: deviatoric_fluctuation` without `integration`
  selects the stabilised one-point element (`integration: reduced`), as before.
  `integration: reduced` with `hourglass_control: none` stays available as an
  explicit, unstabilised legacy choice. HEX20 and the tetrahedra are unchanged
  (an omitted key records `reduced` for them).
- Full integration rather than a stabilised default: the stabilisation covers
  isotropic elasticity (small strain and SVK total Lagrangian) and small-strain
  quasi-static J2 power-law plasticity in f64 only, so a stabilised default would
  refuse or silently re-element most production configurations (thermal, PFF,
  GTN, EOS, TL plasticity, f32). Full integration costs eight Gauss points per
  element and locks volumetrically near incompressibility; inside its envelope
  `hourglass_control: deviatoric_fluctuation` avoids both.
- **Migration:** configurations and demos that must reproduce pre-change
  numbers add `integration: reduced`. Every `examples/fem/demos` HEX8 config
  without the key now runs full integration and is re-validated; the
  `12_.../variants/elastic_front_probe` reduced-vs-full pair pins `reduced`.
  `ElementFactory` falls back to `full` for a mesh config without the attribute.
  Docs: `docs/apps/tifem/workflows/hourglass-control.md` (Configuration).

### Apple Metal: partial, experimental, f32-only support (apps/tipf, libs/tisolvers, libs/tiprpo, apps/tifem, apps/tifft, docs, 2026-11-02)

- Scope for the public beta: tipf (`explicit_fd`, `imex_fd`), tiprpo, and the
  tisolvers Krylov solvers, L-BFGS-box and NewtonKrylov run on Metal in f32. tifem,
  tifft, the ticonstit material laws and the tisolvers eigen solvers do not. The
  table is `docs/backend_support.md`. CPU and CUDA f64 results are unchanged.
- tipf: the IMEX and stencil-operator kernels take kernel arguments of the working
  dtype (f64 kernels for f64 fields, f32 kernels for f32 fields).
  `solver.imex.tol` is now optional: unset, it is `1e-8` for f64 (as before) and
  `1e-5` for f32, which an f32 solve can reach; `IMEXIntegrator(rtol=None)` is
  `1e-10` / `1e-5`. New `tipf.backend` selects `default_fp` from `TI_BACKEND`
  (f32 on Metal) for the pf demo `run.py` files; `UnifiedSimManager` and the
  capability provider refuse Metal with f64 or with `implicit_fd`. The pf 04
  pipeline refuses Metal (its stage 2 is tifft).
- tisolvers: `NewtonKrylov(dtype=None)` follows the active `default_fp`
  (was hard f64); `finite_diff_epsilon=None` keeps `1e-8` for f64 and uses
  `sqrt(eps_f32) * sqrt(n_dofs)` for f32, where `1e-8` gave a zero JVP. Explicit
  values win.
- tiprpo: `Output.homogenize_tensor` / `homogenize_scalar` return in `default_fp`
  (f32 kernels for Metal, f64 unchanged).
- tifem and tifft: `UnifiedSimManager` raises `UnsupportedBackendError` on a Metal
  runtime before any allocation (Metal used to abort the process), and the
  capability providers no longer list `metal`.
- Tests: an opt-in `metal` marker lane (macOS arm64 with `TI_BACKEND=metal` or
  `NW_METAL_LANE=1`), documented in `docs/testing_strategy.md`; BiCGSTAB at 64x64
  is `xfail(strict=False)` on Metal (breakdown).
- Docs: removed Metal claims that did not hold (release platform matrix, fem
  `SIMULATION_GUIDE.md`, fem demo 21, fem/fft demo READMEs, pf demo 01a usage).

### Student bundles retired (bundles, 2026-11-02)

- Removed `numerixweave-fem`, `numerixweave-fft` and `numerixweave-pf` (CalVer
  2026.04.0) from `bundles/`, the workspace members and `uv.lock`. Their
  starter repositories never existed and the devpi index they installed from
  is gone.
- The planned `numerixweave` umbrella package replaces them: per-app extras
  (`[tifem]`, `[tifft]`, `[tipf]`), `[gui]` for the Studio client and `[all]`.
  `bundles/` stays as its tier; the dependency-graph rules
  for bundles (`INV-DG-2`, `INV-DG-3`) are unchanged.

### Lab devpi index and student mirrors removed (tools, templates, .github, 2026-11-02)

- Removed the devpi deployment and account scripts (`tools/devpi/`), the
  student-mirror generator (`tools/generate_user_mirror.py`, its templates in
  `templates/user-mirror/` and its test), the bundle helper scripts
  (`tools/build_local_bundles.sh`, `tools/extract_bundle_source.sh`), and the
  `sync-mirrors.yml` and `publish-wheels.yml` workflows. Both workflows had been
  switched off since the devpi VM went down on 2026-04-06.
- Releases go to PyPI only, built from the public `NumerixWeave/NumerixWeave` mirror
  of `stable`; the trusted-publishing workflow that replaces `publish-wheels.yml`
  is part of the release preparation.
- `tools/tests/test_ci_workflows.py` no longer checks the devpi workflow.

### Anisotropic plasticity guides and verification examples (2026-10-09)

- Added source-backed ticonstit, tifem and tifft guides for registered behaviours,
  tensorial Voigt conventions, one-time external orientation, history ownership,
  supported combinations and backend limits.
- Added an independent-reference Hill48 material-point workflow through
  `constitutive_harness`, FEM assembly probes for a legacy small-strain control,
  registered finite-strain Hill and explicit GTN with fixed old damage, and a
  two-phase oriented Hill FFT manager example. No production algorithm changed.
- Preserved canonical provenance: `mechdsl-lawgen` identifies the generator
  contract; `HAND-AUTHORED TRANSITIONAL CARRIER` identifies authored carriers.
  `MultiSurfJ2IsoFlow` remains the coupled multi-flow formulation name.
- Documented the ordinary FEM EVP factory's legacy wiring and the bounds of
  finite-strain/grouped support. Phase 10's owner-approved progression does not
  erase the outstanding CUDA exceptions tracked by #909.

### Elastic stiffness field under small strain; public static re-solve (libs/ticonstit, apps/tifem, 2026-10-05)

- **Added (ticonstit):** `ElasticField.get_Lmat_gp(element, gp)` and the EVP
  wrapper pass-through `constitutive_model.get_Lmat_gp`: the per-point
  small-strain stiffness (stored Pattern-2, `σ_v = C @ ε_v` with tensorial
  Voigt ε, the `is_eng=2` convention of `ElasticIsotropic.get_Lmat`).
  Additive API (version not bumped).
- **Added (tifem):** `Elastic.model: field` under `formulation: small_strain`
  (`σ = C[e, gp] : ε`, exactly linear): the elastic integrator gathers
  `get_Lmat_gp` per Gauss point in its small-strain residual and tangent
  kernels (`_gp_indexed_small_strain`, set PRE-JIT by `FEOperatorFactory`;
  `is_eng != 2` is refused). `SimConfig._validate_elastic_field` now accepts
  `total_lagrangian` or `small_strain` and rejects an `orientation` palette
  under `small_strain`. TL behaviour is unchanged.
- **Added (tifem):** `UnifiedSimManager.solve_static(*, warm_start=False,
  t=None) -> SubSolveResult` (delegating to `QuasiStaticStrategy.solve_static`):
  one Newton-Krylov solve with the current material state, without time
  advance, archive, stagger or output; returns converged / Newton iterations /
  residual and the total Krylov iterations. Replaces the private
  `strategy._newton_solve()` in the docs and tests.
- **Fixed (tifem):** the small-strain "assemble the constant tangent once"
  skip in `MechanicalOperatorPartial.update_operator` reused the previous
  field's `Ktangent` after an `ElasticField` refill (Newton then stalled at
  `max_iters` with a ~0.4 % displacement error on the series-bar test). The
  operator now records the field's `n_fills` and re-assembles when it changed
  (`_stiffness_revision`); other laws are unaffected.
- Docs: `docs/apps/tifem/document.md` §5 "Elastic stiffness field" and
  "Manager contract"; `docs/libs/ticonstit/document.md`.

### Arc-length (Riks / Crisfield) path-following solver (libs/tisolvers, 2026-10-05)

- **Added (tisolvers):** `tisolvers.nonlinear.ArcLengthSolver`, a matrix-free
  Crisfield arc-length continuation of `R(u, λ) = 0` on Taichi fields through
  limit points and snap-backs. Tangent predictor with the continuity sign
  (secant predictor optional), Newton corrector on the bordered system by the
  two-solve Batoz–Dhatt / Keller split on GMRES / FGMRES / BiCGSTAB (CG for
  SPD tangents), consistently linearised or Crisfield spherical closure,
  a pluggable step-control seam (`step_control=`: the built-in `"iterations"`
  growth rule — the default — and the Ramm / Crisfield `"ratio"` rule
  `ds · clip((n_target/n_used)^exponent, floor, cap)`, or a user object with
  `next_ds` / optional `cutback_ds` / optional `reject`, the last able to
  refuse a converged step and force a cut-back from the record values alone;
  exported as `StepController`, `IterationCountController`,
  `IterationRatioController`), limit-point detection from the tangent-sign
  (`det K`) reversal, `load` / `displacement` turning-point reports, `λ`
  bounds and stop callbacks, and opt-in per-step diagnostics
  (`solve(..., history="summary" | "full" | "none")`, default `"summary"`;
  only `"full"` keeps the per-iteration `corrector_residuals`; the mode
  changes host memory only). The step record carries `turn_cos` (angle
  between consecutive converged increments) for rotation-type criteria. All
  inner products, bordered scalars and convergence flags stay on device; the
  layer makes one device-to-host read per corrector iteration, pinned by
  tests under every controller and history mode. Library defaults are
  generic (`ds_min = ds0 · ds_shrink^max_cutbacks`, `ds_max = 4 ds0`);
  nothing study-specific is carried. Motivated by post-peak snap-backs in a
  reduced fibre-composite study, whose script-level Riks loop it supersedes
  for library use (`INV-IMP-4`). Docs:
  `docs/libs/tisolvers/arc_length.md`. Tests:
  `libs/tisolvers/tests/unit/nonlinear/test_arc_length.py`. Additive public
  API; version not bumped.

### Frozen per-Gauss-point elastic stiffness field (libs/ticonstit, apps/tifem, 2026-10-05)

- **Added (ticonstit):** `Stress_models.ElasticField`, a stateless elastic law
  whose 6×6 stiffness is a `ti.Matrix.field(6, 6, shape=(n_elem, n_gp))`,
  filled and refilled from numpy (`set_C_voigt` Pattern-1, `set_C_mandel` with
  an explicit shear order) without re-JIT; kernel entry
  `eval_pk2_gp(F, element, gp)` (St.-Venant–Kirchhoff, Pattern-2 tangent).
  `Elastic: {model: field}` resolves to it; the EVP wrapper gains
  `eval_pk2_gp` / `_has_gp_elastic_eval_pk2`. Additive public API (minor-bump
  candidate; version not bumped).
- **Added (tifem):** `Elastic.model: field` (`ElasticFieldParams`,
  `SimConfig._validate_elastic_field`: TL only, `type: Elastic`, no damage,
  single material). The build allocates the `(NELM, nGP)` field; the elastic
  TL oriented route calls `eval_pk2_gp(F_mat, element, GPi)`
  (`_gp_indexed_eval_pk2`). Host access:
  `tifem.Sim_managers.elastic_field.elastic_field_law(manager)`. Docs:
  `docs/apps/tifem/document.md` §5 "Elastic stiffness field".

### tipf consolidation: green baseline, dead-code removal, bundle pins (apps/tipf, libs/tiprpo, bundles, .github, 2026-09-30)

Consolidation cycle after the tipf audit of 2026-09-30.
Branch `tipf-consolidation`.

- **Tests (tipf):** the `tipf_graduation` quarantine (`apps/tipf/tests/plan_tests/`,
  9 files / 66 tests) is graduated into the tier suites (64 tests under
  `unit/`, `integration/`, `regression/`, `e2e/`, renamed by subject; the 7
  legacy v1 configs rewritten to schema v2) and `plan_tests/` is removed. One
  git-object perf meta-test and the obsolete `MultiPhase_Field` shim test are
  deleted. KKS 2-D Neumann goldens + capture script now live in
  `tests/regression/fixtures/` (`kks_2d_neumann_golden_01a.npz` is tracked at
  last), the P6-5 evidence in `tests/regression/evidence/`.
  Binary-AC test helpers drop the KKS-only `physics.initial_condition` the
  migrator now emits; its `ValidationError`, raised after a KKS manager had
  declared Taichi fields, had cascaded into ~90 single-invocation failures
  (`Members of the following field have different shapes`). The whole
  `apps/tipf/tests` tree is green in one run (478 passed).
- **CI:** the `apps/tipf` PR fast path runs the `unit`, `integration` and
  `regression` tiers (`-m "not slow and not gpu …"`, 345 tests) instead of
  `tests/unit` only; `e2e` and `slow` stay on the `workflow_dispatch` full
  suite. Pinned by `tools/tests/test_ci_workflows.py`. Trigger is still
  `workflow_dispatch`-only (#697).
- **Fixed (tiprpo):** `tiprpo.pre` and every NumPy-only
  `tiprpo.pre.damage_seeding` submodule no longer import Taichi at import
  time — the Gaussian-blob seeders resolve lazily (PEP 562). This restores
  tipf's Taichi-free config-schema contract (3 tests) and nw-capabilities'
  import-light discovery. New `libs/tiprpo/tests/unit/test_pre_import_is_taichi_free.py`.
- **Fixed (tipf):** `handoff_continuous.npz` / `handoff_label.npz` report the
  effective (CFL-clamped) `dt` actually integrated and the strategy's
  accumulated `t`, in `time.dt` units, instead of `n_steps * time.dt`. New
  optional key `configured_dt` in both archives; the label archive now also
  carries `step`, `t`, `dt`. `schema_version` stays 1.
- **Removed (tipf):** the public name `tipf.Models.MultiPhase_Field`
  (`MultiphaseKKS` shim) and `KKSModel.Execute()` with its `ti.GUI` /
  `yaml.dump` / pandas side channels; the last `Execute()` trajectory is
  frozen in `tests/regression/fixtures/explicit_fd_trajectory_golden.npz`
  (rtol 1e-12 pin). The dead grid stencil mixins
  (`grid/_stencils_{2d,3d}.py`, 41 methods, zero call sites) and the
  never-read `is_boundary` / `zero_boundary*` int32 mask fields are gone
  (−1.7k lines). `KKSModel` seeds its temperature from the legacy dict key
  `"temperature"` (default 900.0 K — bit-identical).
- **Packaging (tipf):** `pandas` dropped from core dependencies; `tisolvers`
  pinned `>=0.1.0`; `debug` extra emptied (matplotlib stays core for
  `tipf.compare` / `tipf.debug`); `full = tipf[debug,viz,notebooks]`.
- **Bundles:** `numerixweave-pf` pins `ticonstit`, `tisolvers`, `tiprpo`
  (tipf's workspace runtime deps); `tools/build_local_bundles.sh` builds them
  for the pf track (new `--list` dry run) and the `tipf-user` mirror pins and
  routes them to the lab index. New `tools/tests/test_user_mirror_bundles.py`
  keeps bundle pyprojects, `generate_user_mirror.WORKFLOWS` and
  `BUNDLE_MEMBERS` in lockstep. fem/fft still omit `tiprpo`; no track
  bundles `nw-capabilities` (follow-up).
- **Breaking (tipf `SimConfig`):** no longer accepts `microstructure`,
  `debug.*`, `time.show_frame_frequency`, `output.handoff_voxel_file`,
  `optimization.kernel_profiler` (all were validated and ignored);
  `grid.stencil_scheme` accepts only `3`; `TimeVaryingValue` /
  `MicrostructureConfig` / `DebugConfig` removed from
  `tipf.Sim_managers.config`. The migrator maps `Initialization_case` →
  `physics.initial_condition` and emits no placeholder block.
- **Removed (tipf capabilities):** the `microstructure.random_spheres.generate`
  operation and its manifest capability. No tipf config field consumes a
  generated microstructure. A tiprpo- or nw-capabilities-hosted provider
  would break `INV-DG-1`, so the operation was dropped rather than moved.
  Generation remains available as the tiprpo Python API
  `tiprpo.pre.microstructure.random_spheres`. The read-only
  `resource.microstructure.inspect` operation stays, for handoff archives.
- **Added (tipf):** `physics.initial_condition` (KKS `CASE_1..CASE_9`, Binary
  AC `tanh_front`, model default when omitted) and `physics.temperature`
  (isothermal KKS temperature in K, default 900, rejected for athermal
  models) — both plumbed to the models; `tipf.initial-conditions` capability
  catalog; model requirements expose the IC vocabulary and `uses_temperature`.
  The vocabulary is declared on `ModelCapabilities` (`initial_conditions`,
  `default_initial_condition`, `isothermal`; `registry.isothermal_names()`);
  **breaking:** the `MODEL_INITIAL_CONDITIONS` / `ISOTHERMAL_MODELS` constants
  are removed from `tipf.Sim_managers.config`.
- **Fixed (tipf):** demos 02a/02b run their documented `CASE_5` (the manager
  hard-coded `CASE_2` for every run); `tipf.debug` imports plainly and
  `StepWalker.snapshot()` returns a `DebugSnapshot`; plan-era docstrings in
  schema/manager/strategies/precision/stencils/debug describe current
  behaviour; `implicit_fd.py` lesson pointer L064 → L084.
- **Breaking (tipf BCs):** the one-release deprecation shims are retired
  before the first release — `KKSModel` / `BinaryAllenCahn` require a
  keyword-only `boundary_plan: BoundaryPlan` (`None` → `TypeError` with the
  compile recipe; the legacy `Boundary_conditions` dict key is ignored);
  legacy BC kind strings, `FieldBCInput` and `normalize_field_bc` are gone
  from `tipf.bcs` (and the `normalize_field_bc` re-export from
  `tipf.Sim_managers.config`).
  Direct callers: `BoundaryPlan.compile(BCConfig(fields={…
  FieldBCConfig.uniform(kind, ndim)}), specs, grid, dtype)` — see
  `docs/apps/tipf/workflows/boundary-conditions.md`. Tests inject plans via
  the shared `uniform_boundary_plan` fixture; the suite emits zero tipf
  `DeprecationWarning`s.
- **Breaking (tipf IMEX):** `tipf.integrators.IMEXIntegrator` and
  `ImexFDStrategy` require `boundary_plan=` — a bound `BoundBoundaryPlan`
  (`plan.bind({"phis": field})`); the `bc="periodic" | "neumann"` /
  `FieldBCConfig` argument is removed (`None` or any non-bound plan →
  `TypeError`). `ImplicitFDStrategy.boundary_plan` is typed
  `BoundBoundaryPlan | None` (`None` still discovers `model.boundary`). The
  tipf test conftest ignores, by exact message only, two third-party
  import-time warnings (CPython 3.13 `locale.getdefaultlocale` via taichi;
  taichi's 6x6 `ti.Matrix` advisory from `ticonstit.bricks`), so
  `-W error::DeprecationWarning` runs stay meaningful for tipf's own warnings.
- **Layout/docs:** `apps/tipf/misc_docs/` moved to `docs/apps/tipf/theory/`
  (INV-LY-3) with a nav section; `capability_roadmap.md` added to the nav;
  root strays `test_link.py` and `numerixweave-gui.jsonl` deleted;
  the beta roadmap corrected (6-member CI matrix, #264 closed, tipf implicit
  strategy landed, tipf tier migration done).
- **Removed (tipf):** `KKSModel` no longer reads the legacy dict key
  `load_simulation`, and its checkpoint-restart path (`get_last_step` plus the
  `.npz` reload before `initialize`) is removed. The path was unreachable
  from config because the manager always injected `False`, and the manager
  no longer emits the key. The migrator and the capability `document.migrate`
  still accept the key in legacy YAML and drop it with a warning.
- **Layout (tipf):** the legacy upstream cases (`apps/tipf/Cases/`:
  `Case_*.yaml`, `Dictionary.yaml`, `Cases_list.{ods,xlsx}`,
  `mmc4_reduced.tdb`) moved to `examples/pf/legacy_analysis/cases/`
  (`INV-LY-2`), with a README on migrating them via
  `tools/migrate_tipf_case.py`. The migrator docs, demo provenance notes and
  tests point at the new path.

### Retroactive: tipf capability provider (apps/tipf, libs/nw-capabilities, 2026-08-26)

Recorded after the fact. `apps/tipf` ships `tipf_capability_descriptor`
(entry point `numerixweave.capability_providers`) and
`tipf.capabilities.*` (provider, authoring profile `tipf.schema-v2`,
catalogs, templates from `examples/pf/demos`, a real legacy-v1 → schema-2.0
`document.migrate`, structured `run.execute` via `python -m
tipf.capabilities.runner`), at parity with tifft; `nw-capabilities>=0.1.0`
became a tipf runtime dependency. The Studio live-desktop checkpoint for
tipf (nw_S_gui P4-1…P4-4 acceptance boxes) has not been performed.

### Retroactive: `fgmres` exposed in tipf's solver config (apps/tipf, 2026-09-20)

`SolverConfig` accepts `fgmres` for the IMEX `linear` solver and the
implicit `krylov` solver (`bd36a213`, `3c988603`, `7ccf4e91`); the tisolvers
side is reviewed (`67c34568`). The tipf-side hook (+35/−6) has had no
dedicated review; its two tests graduated with the quarantine on 2026-09-30.

### Safeguarded Type-II Anderson on the coupled damage iteration (libs/tisolvers, apps/tifft, POC driver, 2026-09-08)

Opt-in outer accelerator for the small-strain elastic full POC with bounded
primary and fiber damage (ADR `adr_anderson_phi.md` rev. 3). Mixing math lives
in `tisolvers.nonlinear.AndersonMixer` (INV-IMP-4): Type-II proposal with
fixed channel weights `W_c = 1/n_c`, observe/propose/accept/reject/reset
lifecycle, device Gram assembly and host float64 solve, dtype-aware rank
policy (`1e-12` f64 / `1e-5` f32). tifft owns field layout, `evaluate_at_damage`
(rebuild the nonlinear natural map; do not solve damage), independent
device candidate checkpoints that nest inside the load-step transaction,
and the enabled-route state machine. Trial gate is eligibility plus
`K_inf(AA) < K_inf(P_k)` with no `kappa`. Off (`anderson` absent or
`enabled=False`) is the existing Picard stagger: no extra evaluations.
Enabled route fails closed without `kkt_tol`, on `phi_solver.type='cg'`,
finite strain, `displacement_jfft`, and non-Elastic materials. POC:
`--anderson [on|off]`, `--anderson-depth/beta/warmup/rank-tol/regularizer/max-evaluations`.
Candidate rejection does not shrink the load increment. Full-POC cluster
comparison is not part of this landing. Follow-up: `reject()` also resets
the warm-up counter; evaluation-budget exhaustion cannot leave a nested
candidate checkpoint blocking the next substep retry; bounds/latch probes
are device reductions (scalar readback only); a latch/contact transition on
a retained evaluation resets the mixer before `propose()`; Anderson counters
include phase-operator applications and FFT launches.

### Box-constrained L-BFGS as the true-energy minimiser of the damage channel subproblem (libs/tisolvers, apps/tifft, POC driver, 2026-09-07)

`tisolvers.nonlinear.LBFGSBoxAdapter`: two-metric projected L-BFGS on a box
(ε-active set from gradient projection, two-loop direction on the free set
and steepest descent on the active set, projected Armijo on the actual
displacement, free-set-restricted curvature pairs with a relative skip rule
for non-convex energies, the natural-map residual in `a0` units as the ONLY
success test; a "stopped moving" or round-off-floor exit is `stalled`, never
success; curvature history reset per solve). tifft `phi_solver.type =
"lbfgs_b"` minimises every damage channel's PHYSICAL energy `Σ[gc Gc/(c_α ℓ)
α(d) + H ω(d; a1)] + ½⟨d, K_grad d⟩` on `[d_n, 1]` at frozen mechanics /
History / contact / coefficients — one bounded minimisation per channel per
stagger in place of the build → QP → re-linearise loop, no Picard tangent,
no curvature floor (fiber channel closures; channel 0 through the LHS
dispatchers with `SimData.set_pf_mass_scale(0.0)`, the exact `K_grad`
apply). Requires `kkt_tol`; refuses the QP-path knobs. POC `--phase-solver
lbfgs_b`, manifest `phase_solver`; the frozen probe now dumps the channel's
frozen subproblem (`FiberDamageChannel.dump_frozen_state`, NPZ) and
a POC benchmark script compares both methods on it through
the same `PFFSubSolver` with an independent certificate. On the fixture: same
energy and certificate as the certified Picard loop with 199 operator
applications against 1215 (71 iterations vs 1080 FISTA iterations). ADR
`adr_lbfgs_b_channel_minimiser.md` (implemented; #806 narrowed to the
channel subproblem — the coupled boxdamage model has no potential).
Review of #868 (four findings, all reproduced): the natural-map poison is
taken before the projection (a NaN gradient at a bound could certify), a
non-finite energy never certifies, the scalar bank and the channel loss
fields use the backend-aware reduction dtype (Metal), curvature pairs are
stored from the fused triple reduction under the relative rule alone (the
inherited absolute `1e−12` floor rejected valid small-curvature pairs), and
a per-subproblem `prepare` hook refreshes channel 0's anisotropic-ell ratio
and the fiber `k0` once at entry (the minimiser had bypassed the operator
builder that did this). One scalar readback per iteration — the natural
map, active count, step size and the curvature scalars of the new iterate.
Second round: kernel scalar arguments of the box adapter AND of the base
`LBFGSAdapter` (`float_type`) are `float` = `default_fp` (an explicit
`ti.f64` argument does not compile on Metal / Vulkan); a complete Metal f32
solve with populated curvature history is a test; the Armijo round-off
stall floor follows the backend's energy dtype; channel 0's assembly-tag
dispatch is cached at bind time.

### After k1: dtol subordinate to the certificate, per-channel tangent-mass floor, device-accumulating energy provider (libs/ticonstit, apps/tifft, POC driver, 2026-09-07)

k1 (491481, study §13.2) certified no burst step because fiber m2 never
solved its QP: its inner loops ended at a natural-map residual of ~0.9 a0 on
`dtol` (77×) and `maxiter` (73×) stops. (1) Under `kkt_tol` a FISTA `dtol`
stop — whose own KKT tests did not pass — is normalised to `converged =
False`, `stop_reason = dtol_uncertified`; the inner loop then reports
`kkt_stalled` instead of a success. (2) The mechanism: on the softening
range the raw tangent reaches `−3600 a0` (latched `a1`, large drive) and the
`1e−10` floor makes those dofs free sliders in an operator of norm `O(1e4
a0)` — a QP no first-order solver resolves within budget. New
`UniPF_Frac.k_mass_floor` / `set_tangent_mass_floor` (default `1e−10`,
byte-identical), read by the tangent functions and the tifft RHS kernels, set
per channel as `f · a0_c` by `SimDataBridge.configure_tangent_floor` from
`DamageSolverConfig.tangent_floor_over_a0` (POC `--phi-tangent-floor`,
manifest `phi_tangent_floor`): a modified-Newton curvature floor — same
fixed points, a well-conditioned model, damping only the negative-curvature
dofs. Prediction for the next arm in ADR §1.6; the −3600 a0 regime is not
reproducible on the test fixture. (3) Host/device audit B1: the line-search
energy provider no longer returns a Python float per evaluation;
`set_local_energy_provider` takes `(stress, strain, phi, out, slot) -> None`
(the provider adds into the sub-solver's device slot; one fused kernel for
the quadratic terms zeroes it; ONE transfer per energy evaluation, the
innermost crossing of the Armijo loop), legacy float providers still
accepted. B2 (auto-τ round trip) and B3 (`refresh_pf_ell_ratio` per
re-linearisation + stale docstring) filed as #865 / #866. Lesson L241.

### KKT gate revision 2: coupled-state consistency, certificate-only inner stop, one bounded loop per channel, Armijo descent guard (apps/tifft, POC driver, 2026-09-07)

Owner review of `cdb94758` (four findings). (1) The KKT stagger gate could
certify a state whose History update had just flipped a contact or rewritten
a mechanics-facing cohesive coefficient (`a1`, `gc_scale`) AFTER the pass's
mechanics converged — equilibrium under the inputs about to be committed was
never shown. `SimDataBridge.mark_coupled_state` / `coupled_state_changes`
(shadow copies of every cohesive record's `contact_state` / `a1` /
`gc_scale`, one exact-compare kernel per record per pass) feed the new
strategy hooks `mark_coupled_state_fn` / `coupled_state_changes_fn`; the gate
now requires mechanics converged AND every channel certified AND the pass's
update consistent (payload `coupled_state_consistent`,
`coupled_state_checked`, `coupled_state_changes`; CSV
`coupled_state_consistent`, `coupled_contact_flips`,
`coupled_coefficient_changes`). (2) With `kkt_tol` set the sub-solver's
increment exits no longer imply success: only the certificate does; an
iterate that stops moving without certifying is `kkt_stalled`, an exhausted
build budget `kkt_budget`, a Picard solve nothing re-certified
`kkt_unverified` — all `converged = False`. (3) `PFFSubSolver.solve` runs ONE
bounded loop of `newton_inner_maxiter` builds per call; `max_stagger` is the
strategy's mechanical cap and no longer multiplies the channel budget (the
k1/k75 campaign arms ran under the old nesting, up to 600 solves per channel
per pass). (4) The Armijo step is reverted outright when the directional
derivative is non-negative or non-finite (`reason = not_descent` /
`nonfinite`; the reviewer's `E = d − (1 − 5e−5) d²` counterexample was being
accepted); an exhausted backtracking on a descent direction is `budget`.
Anderson ADR rewritten to revision 2 (stateful map, transactional candidate
evaluation, acceptance on the fresh coupled certificate, claims corrected) —
not implemented. KKT ADR rev. 2, lesson L240.

### Damage KKT certificate, nonlinear channel subproblem, energy line search; fiber operator frozen (libs/ticonstit, apps/tifft, POC driver, 2026-09-07)

The stagger decided convergence on increments between iterates and on the
inner solver's flags for the linearised QP — never on an independently
evaluated residual of the problem being solved (owner review of the viscosity
ADR, 2026-09-07). `DamageSolverConfig.kkt_tol` adds the natural-map residual
`N(d) = d − proj_[d_n,1](d − R(d)/a0)` of every channel's FRESHLY built
operator/RHS at the current iterate, evaluated before every bounded solve: an
iterate below it is not solved (`stop_reason = kkt_converged`, zero
iterations) so the certified state is the committed one; with
`pff_lhs_mode = newton` it is the inner re-linearisation stop; and
`MacroStrainStrategy` converges the outer loop when every channel certifies
the state reached after the pass's mechanics (`stagger_criterion = kkt`,
`damage_kkt_over_a0`; the increment tests are reported, not decisive; a
channel without a certificate never certifies). `line_search = armijo`
globalises every bounded update on the channel energy
`Σ[gc Gc/(c_α ℓ) α(d) + H ω(d; a1)] + ½⟨d, K_grad d⟩` (new ticonstit
`UniPF_Frac.local_energy_density_local` + host twin), the QP iterate being a
trial direction; a non-descent direction is reverted and reported.
`tau = auto` now measures the convexification threshold at the current
iterate (no one-stagger lag). Schema validators: not with `cg`; `kkt_tol`
cannot be tighter than `atol_state` in a0 units (the certificate is bounded
below by the QP inexactness). Wired in `UnifiedSimManager` (production bridge
only) and the POC (`--phi-kkt-tol`, `--pff-lhs-mode`,
`--phi-newton-inner-maxiter/-tol`, `--phi-line-search[-c1/-max-halvings]`;
manifest, per-step and CSV `damage_kkt_*`, `phase_<key>`,
`secondary_<key>_<channel>` columns, all opt-in).

Defect fixed on the default path: `FiberDamageChannel`'s operator evaluated its
tangent mass at the live `rec.damage`, which is FISTA's in-place iterate — the
bounded solve ran on an operator drifting with its own iterate (not the fixed
QP the Lipschitz bound and stop tests assume; discontinuous at the floor
switch). The mass is now frozen at the coefficient build (`_kmass`), the
hot-loop apply is a multiply per dof. The e3 fiber golden was regenerated; on
the driven test state one Picard QP per stagger now moves damage 1–4 % per
pass toward a fixed point the certified inner loop reaches in 13–14
re-linearisations and every later pass skips — the drifting operator had been
"solving" that nonlinearity inside FISTA by accident. Channel 0 was never
affected. Lesson
L239. Defaults (`kkt_tol = None`, `line_search = none`) leave every payload
key, CSV column and channel-0 golden byte-identical.

### Hotfix: viscous `mu` ran `tau / dt`, not `tau` — reference step added (apps/tifft, POC driver, 2026-09-06→07)

The Duvaut–Lions proximal coefficient was computed as `mu = tau * a0 / dt` with
`dt` the arc-length FRACTION of the load step (`|dE| / L_path`), while `tau` is
defined as `mu / a0` (ADR eq. 1.4 — the unit `tau_conv`, `floor_hits` and
`tau: auto` are expressed in). On the 10-step campaign deck `1 / dt` was
111–160, so every arm of the first valid sweep ran at
`mu / a0` between 33 and 1600: all channels convexified (zero floor hits even at
`tau = 0.3`), inner solves trivial, and the damage increment `-R / mu` per step
negligible — the trajectories were linear-elastic through step 6, +44–47 %
above the converged unregularised reference at step 9, and `tau`-independent;
the relaxation variant exhausted its 5-cycle cap while advancing the gradient
flow by ~1 %. Now `mu = tau * a0 * dt_ref / dt` with `dt_ref` the reference
step's pseudo-time: the load step's own nominal increment (so `mu = tau * a0`
on every unsubstepped step and `mu / h` on a substep) or the new
`ViscosityConfig.reference_increment` (`--phi-viscosity-ref-increment`, the
coarse path's increment for an eta-fixed refinement study). `L_path` cancels,
so `--steps` truncation no longer changes `mu`; `unit_step` is unchanged.
Diagnostics gain `dt_ref` (CSV `visc_dt_ref`), the manifest
`phi_viscosity_ref_increment`. Bridge, fiber-channel, manager-wiring and POC
e2e tests re-pinned to `mu = tau * a0` at the step. The 491343 numbers are the
infinite-viscosity bracket, not a `tau` sweep; V1–V8 to be rerun. ADR §2.3,
study §12.4, lesson L238. Viscosity-off path untouched.

Alongside, the `relax_to_stationary` cycles now stop on a stationarity
certificate of the rate-independent problem instead of on "phi stopped
moving": `SimDataBridge.relaxation_increment` returns a third value,
`max_c mu_c * max|d_c - d_{c,n}| / a0_c` (the unregularised KKT residual on
the free dofs at a converged viscous stagger, in `a0` units), and
`MacroStrainStrategy` certifies it against the new
`ViscosityConfig.relax_kkt_tol` (default `stagger_phi_tol`); the increment test
alone bounded the residual only by `mu * tol`. The payload gains
`relax_kkt_over_a0` and the per-cycle `relax_history`; a two-value hook keeps
the old increment test.

### Hotfix: viscous Picard RHS carried +mu d_n instead of -mu (d - d_n) (apps/tifft, 2026-09-06)

The Duvaut–Lions right-hand side of every damage channel (fiber
`FiberDamageChannel._refresh_coefficients`, channel 0 `_compute_b_pf_domain*`)
was assembled as `K_visc d_k - (a0 + s0) + mu d_n` with the VISCOUS mass on
both sides, i.e. missing `-mu d_k`. The stagger then converged to
`R(d) = mu d_n` — a spurious source proportional to the step-start damage —
so phi grew on every pass wherever `d_n > 0` and the outer loop ran to the
stagger cap even pre-nucleation (first V2 campaign arm). Now
`K_visc d_k - (a0 + s0) - mu (d_k - d_n)`: the mass terms cancel at a fixed
point and `R(d) + mu (d - d_n) = 0` remains (ADR eq. 1.3 as written). New
exact linearisation-identity tests (`A d - b == R_full(d) + mu (d - d_n)` for
any iterate) on both channels pin it; the previous oracles had encoded the
same misreading. The viscosity-off path is untouched (goldens bit-identical).
Every V-arm bias number recorded before this fix is invalid; the inner
iteration collapse they showed is real (the conditioning part was right).

### Viscosity follow-ups: iterate anchor and automatic tau (apps/tifft, POC driver, 2026-09-06)

`ViscosityConfig` gains `anchor: step_start | previous_iterate` and accepts
`tau: "auto"` with `tau_auto_margin` (ADR viscous regularisation §2.2).
`previous_iterate` anchors the proximal term on the stagger iterate — the
proximal (Levenberg–Marquardt) Picard step whose fixed point is the
rate-independent stationary point, so there is no rate bias and no relaxation
cycles (`relax_to_stationary` is refused with it); the box lower bound stays
the step-start state. `auto` sets every channel's `tau` each stagger to the
minimal convexifying value `max(2(xi-1), -min K_raw/a0) + margin` from the
previous stagger's curvature reduction (one scalar read-back per stagger, only
under `auto`). POC: `--phi-viscosity auto`, `--phi-viscosity-auto-margin`,
`--phi-viscosity-anchor`; manifest keys; CSV column `visc_tau_*` (effective
tau). Defaults unchanged; the block absent stays byte-identical.

### POC substep gate rejects an exhausted outer stagger (POC driver, 2026-09-06)

`classify_load_step` in the POC case driver read only the inner
phase-solver `converged` flags, so a load step whose OUTER stagger loop hit
`max_stagger` with every inner solve converged was accepted at the full
increment — all nine 20-pass steps of the instrumented fiber-rupture probe
went through this way with `--substep on`. The gate now
returns a new trigger, `stagger_nonconverged`, when the strategy's payload
carries `max_stagger_exhausted` without `stagger_converged`; the inner-solver
triggers keep precedence and the `active_frac_cap` relief valve is untouched.
Campaign decks run with `--substep on`, so a stagger-exhausted step is now
retried at a shrunk increment instead of being recorded as converged.
### Duvaut–Lions viscous regularisation of the damage channels (libs/ticonstit, apps/tifft, POC driver, 2026-09-06)

Opt-in `solver.damage.viscosity` block (`ViscosityConfig`: `tau`, `time_scale`,
`relax_to_stationary`, `max_relax_cycles`). Every damage channel's residual
gains `mu (phi − phi_n)` with `mu = tau·a0/dt`, anchored on the load-step-start
state the bounded solvers already use as their lower bound. ticonstit exposes
the UNFLOORED tangent mass (`UniPF_Frac.phase_tangent_coeffs_local_raw`) and the
viscous variants `phase_tangent_coeffs_local_visc` / `phase_tangent_coeffs_visc`
that add `mu` BEFORE the `K_MASS_FLOOR = 1e-10` floor, so on the ξ=2 PF-CZM
family (`alpha'' = −2`) `tau >= 2` makes the linearised bounded QP the exact
positive Hessian of the proximal incremental energy instead of a floored
non-convex Picard step. The stagger becomes a proximal alternating
minimisation; `relax_to_stationary` runs the unilateral gradient flow at fixed
load (re-anchoring `phi_n` between converged viscous staggers) to remove the
rate bias. Pseudo-time by load-path arc length so the 10/30/100-step paths of
the same window integrate the same evolution; substeps scale it. POC flags
`--phi-viscosity`, `--phi-viscosity-time`, `--phi-relax-to-stationary`,
`--phi-relax-max-cycles`, manifest keys under `solver`, and opt-in
`solver_diagnostics.csv` columns (`visc_dt`, `relax_cycle`, per-channel
`visc_mu_*`, `visc_kraw_min_over_a0_*`, `visc_floor_hits_*`). Off by default:
no viscous kernel is bound, every golden and manifest byte-identical.

### Device-resident inner-loop scalars for the bounded solvers (libs/tisolvers, apps/tifft, tools, 2026-09-06)

Follow-up to the AST host-device crossing audit (`tools/hd_scan.py`, added):
the highest-frequency host↔device syncs in the damage stack now stay on
device, with the legacy arithmetic preserved operation-for-operation.

- **FISTA**: the O'Donoghue–Candès restart sign test, the Nesterov `t_k`
  recursion (still f64), and the momentum coefficient live on device
  (`_fista_momentum_restart`, one launch); the per-iteration host read of the
  restart dot and host write of the momentum coefficient are gone. Restart
  evidence (`n_restarts`, `restart_iterations`, `restart_dot`) accumulates in
  device fields and is read once per solve. New
  `ConstrainedDamageBase.momentum_restart_fold` (fold without the host read);
  `momentum_restart_dot` keeps its contract.
- **PDAS-CG masked CG**: `<r,z>`, `<p,Ap>`, `<r_new,z_new>` fold into device
  scalars and alpha/beta are computed by device kernels (breakdown guard
  included, `alpha=0` on the flag so the iterate is untouched exactly as the
  host break was); the only per-iteration sync is one packed
  (`||r||²`, breakdown-flag) read for the stopping test. Was 3 reads + 3
  writes per iteration.
- **PFFSubSolver**: the cross-stagger `final_delta` is measured on device
  (snapshot field + order-exact max-abs reduction; one scalar crosses) instead
  of two full-field `to_numpy` copies per stagger; numpy test doubles keep the
  host path. Buffers ride finalized `FieldsBuilder`s (L235).
- **Removed dead code**: `MacroStrainStrategy._phi_change_norm` and
  `_max_abs_phi_delta_kernel` (superseded by `_phi_stagger_metrics`; only a
  test called them).

Bit-identity: damage-channel and fiber-rupture goldens reproduce bit-for-bit;
the full damage suite passes. The multi-test arm64 session segfault seen while
validating is the pre-existing L235 heap-layout landmine (the unmodified base
crashes identically when a trivial stub test file is collected alongside).

### Dimensionless `atol_state` and the POC preset flip (apps/tifft, POC driver, 2026-09-06, #851)

`PhiSolverConfig.atol_state_units: absolute | a0` (default `absolute`, legacy).
With `a0` the phase-field sub-solver multiplies `atol_state` and `inner_atol`,
before every solve, by the operator owner's PF residual scale
`a0 = max over PFF domains of gc_scale * Gc / (c_alpha * ell)`, so one
dimensionless value means the same convergence on every deck and channel.
New `SimData.compute_pf_residual_scale()`, `SimDataBridge.pff_residual_scale_provider`,
`FiberDamageChannel._residual_scale_provider` (its family's own scale),
`PFFSubSolver.set_residual_scale_provider` (fails closed when `a0` is requested
without a provider; the result dict carries `residual_scale`);
`UnifiedSimManager` wires the bridge provider and refuses `a0` in override mode
(no new override hook). The POC `poc_bounded` preset now runs
`phi_stop_units=gradient`, `atol_state_units=a0`, `atol_state=1e-5`,
`phi_maxiter=1500`; `--phi-maxiter` / `--atol-state` default to the preset
with the historical `300` / `1e-4` fallback, new `--atol-state-units`; a run
without a preset is bit-identical to before. Capability surface: the new field
travels in the generated schema bundle (its `sha256` revision changes;
`DOCUMENT_VERSION` stays `1.0.0`, as for every previous additive field) and
reaches Studio through the schema-driven `/solver/damage` field group — no
catalog change. Docs: `config-reference.md`, `providers.md`, POC README.

### One gradient-unit stop rule for the bounded phase-field solvers (libs/tisolvers, apps/tifft, POC driver, 2026-09-06, #850)

The four box-constrained damage solvers certified convergence in three
different units and `PFFSubSolver` forwarded one `rtol`/`maxiter` pair to all
of them: FISTA
tested the residual of ONE step (the gradient divided by the Lipschitz
constant — on a stiff channel `atol_state=1e-6` fired at a gradient of 0.03
and returned iterates 5e-2 off in phi as converged); PDAS-CG compared an
absolute free-set CG residual with `tol_pdas` while its CG stopped relative to
`||b||` (never converged, re-solved a stable active set for the whole budget);
hybrid skipped its PDAS stage on the step-scaled residual; PDAS-VI received
`maxiter` as its inner Krylov budget (100 s per solve).

- **tisolvers** (legacy defaults bit-identical): `FISTASolver.solve(stop_units=
  "step"|"gradient")` — `"gradient"` certifies the KKT residual
  `d - P(d - grad)`, the iteration is untouched; `PDASCGSolver.solve(atol_state=,
  inner_atol=)` (gradient-unit state-aware outer test, absolute floor
  `max(atol, tol*r0)` for the masked CG via `solve_cg_masked(atol=)`);
  `HybridDamageSolver.solve(atol_state=, inner_atol=, stop_units=)` (one
  tolerance for both stages, like-for-like skip decision).
- **tifft**: `PhiSolverConfig` gains `stop_units`, `inner_maxiter`,
  `inner_rtol`, `inner_atol`, `warmup_iters` (defaults reproduce the previous
  kwargs exactly; validators are value-based so canonically rendered documents
  round-trip); the factory forwards `atol_state` to `pdas_cg` and `hybrid`;
  `PFFSubSolver` maps the inner knobs to the active-set solvers' Krylov stage
  and hybrid's warm-up. New `solver.damage.phi_solver` section in
  `config-reference.md`; `capabilities-surface.md` records that the damage
  solver reaches Studio as a schema-driven field group.
- **POC**: `--phi-stop-units`, `--phi-inner-maxiter/-rtol/-atol`,
  `--phi-warmup-iters`, all recorded in the manifest;
  a POC benchmark script (`--mapping fixed`) reproduces the mapping on the
  fiber channel's real operator (FISTA 1e-5 in phi in ~600 iterations / 1 s;
  PDAS-VI 1.8 s instead of 105 s).
- Known, pre-existing: a canonically rendered `pdas_cg` document still fails
  the capabilities round-trip test on demo 02 because the Lipschitz validator
  is presence-based and a unit test pins that refusal.

### tiprpo 0.3.0: per-axis voxel spacing in damage-seeding (libs/tiprpo, 2026-09-01)

`GridSpec.spacing` (and every spacing-consuming helper in
`pre/damage_seeding/`) now accepts `float | tuple[float, float, float]`
instead of assuming cubic voxels: `_fft_grad_and_lap`,
`ExplicitSpectralRelaxation._wave_number_squared`,
`_fd_laplacian_periodic`, `scaled_fd_laplacian_operator`,
`_trilinear_interpolate`, `_make_xyz_mesh`, `_make_edge_window`, and
`PFCZMSeederFFT._make_grid`/`_check_edges`. A scalar still broadcasts to
`(h, h, h)` and is bit-identical to `0.2.0`'s behavior; an `(hx, hy,
hz)` triplet is honored per-axis. Fixes a ~12x z-curvature misweight on
anisotropic grids like the POC/frzs ComBo grid (3.5:1 in z) that the old
shared-scalar `fftfreq` silently mishandled (see
lesson L229). `apps/{tifem,tifft,tipf}` keep
their `tiprpo>=0.2.0` pins — this is a backward-compatible addition, not
a floor bump.

### tiprpo: exact Jacobian of the pore pseudo-distance (libs/tiprpo, 2026-08-20)

Ellipsoid / superellipsoid analytic `grad` is now `∇(eval)`: the
pseudo-distance `φ = F/|∇F|` is differentiated including the
`∇|∇F|` curvature term, then chained through `smooth_max0` and the
damage profile (issue #802). The `φ` *value* is still the first-order
Taubin estimate. Sphere contract unchanged.

### tifft / tifem initial-damage pore patterns (apps/tifft, apps/tifem, 2026-08-20)

`physics.damage.initial_damage` pattern Literal gained `sphere` /
`ellipsoid` / `superellipsoid`. `radius` is optional with required-when
for penny / cylinder_conic / curved_band / sphere. New fields:
`semi_axes`, `exponent`, `surface_eps`, `fd_grad`. Apps dispatch to
`PF_PatternSeeder.run_{sphere,ellipsoid,superellipsoid}`; seeding stays
in tiprpo. Pore YAML example uses a 128³ window and constitutive numbers
that keep `profile: exp` admissible; AT2 `n>3` warning is material- and
grid-dependent.
### `dot()` moved onto the arch-shaped partials bank (libs/tisolvers, 2026-08-21, stage 3)

Fixes a **GPU regression** introduced by the two default flips below, and
speeds the CPU up on the way.

- **The problem.** `dot()`'s two-phase path still used the original
  `_dot_kahan_parallel_phase`: `P = 256` work-items, each summing a contiguous
  chunk **serially**. That is the right shape on a CPU (P work-items are P
  threads) and the wrong one on a GPU (all but a handful of lanes idle).
  Measured on an L4: it became the single top kernel (1.17 ms/call at 64³,
  5.13 at 128×128×64, against 1.78 ms for the whole operator apply) and made
  the new default **7-8% slower than the legacy path** end to end.
- **The fix.** `dot()` now uses the same form the fused kernels already used —
  one fully parallel pass scattering into the padded bank, then the
  compensated serialized fold. Same treatment for GMRES's `_dot_V` on the
  legacy MGS path in both `gmres.py` and `gmres_fast.py`.
- **CPU got faster too**: the CG's per-iteration dot went 1.064 → 0.531 ms per
  call at 6 threads and 0.933 → 0.478 (load-corrected) at 24 — ~2× at both.
- **Removed** (unreferenced afterwards; no test pinned them):
  `_dot_kahan_parallel_phase`, `_dot_kahan_reduce`, `_elem_prod`,
  `_dot_V_kahan_parallel*`, `_run_dot_V_kahan_parallel`, and the
  `partial_sum` / `partial_comp` / `_num_partitions` workspace in all three
  bases. Net −319 lines: five hand-written serial-chunk kernels became one
  shared parallel one.
- **Accuracy**: phase 1 loses per-element Kahan compensation (an atomic cannot
  carry one) and keeps chains of `n/P ≤ ~1024`; the cross-slot fold stays
  compensated, and accumulation was already `f64` via `resolve_reduce_dtype`.
  Measured within 1e-14 of `math.fsum` on 1e6 adversarial elements, and still
  at least as accurate as the single-scalar atomic path.
- Full `libs/tisolvers/tests` green (540 passed, 2 skipped).

### Two-phase reductions across all of tisolvers (libs/tisolvers, 2026-08-20, stage 2)

Completes the change below, which covered only the linear base.

- **Behavior change — the default is now `"kahan"` in every solver family**:
  `NonlinearBase` / `NewtonKrylov` / FR-NCG / `LBFGSAdapter`, BiCGSTAB /
  MINRES / GMRES (and the fast/fused variants), `ConstrainedDamageBase` /
  FISTA / PDAS-CG / PDAS-VI / hybrid. `"pairwise"` stays selectable
  everywhere. **`NewtonKrylov` forwards its own mode to any inner Krylov
  solver it constructs**, so before this change an NK-built CG silently
  reverted to the legacy path even after the stage-1 flip.
- **Every per-iteration fused reduction is now partitioned**: BiCGSTAB's three
  fused kernels (4 scalars), MINRES's `_axpby_and_dot` (currently uncalled;
  treated so a future wiring cannot reintroduce the pathology), GMRES's
  `_arnoldi_block_dot` (one lane per Arnoldi coefficient, folded in a single
  batched launch — its `j+1` targets were adjacent entries of one dense field,
  i.e. the single-scalar pathology wearing an array), L-BFGS's curvature
  triple and `_dot_history`, and the damage solvers' projected-gradient norms
  and PDAS masked dot. Vector/matrix unknowns now do one atomic per element
  instead of one per component.
- **`utils/partials.py`** is the single owner of the bank, the arch-shaped
  slot mapping, and both folds, inherited by all three solver bases instead of
  being copied three times.
- Deliberately untreated: the Chebyshev power-iteration spectral estimate
  (setup, not per-iteration), diagnostics / violation / mask-change counters,
  and the Schwarz scatter-adds (vector targets, not one scalar).
- Full `libs/tisolvers/tests` suite green (537 passed, 2 skipped); 33 new
  accuracy cases pin every treated kernel to a `math.fsum` reference in both
  modes.

### Two-phase reductions are the default in the linear solvers (libs/tisolvers, apps/tifft, 2026-08-20)

- **Behavior change — default flip.** `LinearSolverBase` / `CGPCGSolver`
  `reduction_mode` now defaults to `"kahan"` (two-phase: a parallel
  partial-sums phase, then a serialized on-device Kahan-compensated fold)
  instead of `"pairwise"` (a single-scalar `ti.atomic_add` accumulation — the
  name was always a misnomer, it is not pairwise summation). tifft's
  `PhiSolverConfig.reduction_mode` default flipped to match. `"pairwise"`
  stays selectable; no API change.
- **CG's fused update is now covered by the mode.** `_update_x_r_and_r2`
  accumulated `||r||²` into one scalar with per-element atomics *regardless*
  of `reduction_mode`. It now keeps the elementwise `x`/`r` update fully
  parallel (unchanged, GPU-safe) and scatters into a bank of padded partial
  accumulators, folded in a second compensated pass. Slot mapping is
  compile-time arch-shaped: contiguous chunks + cache-line padding on CPU,
  modulo on GPU.
- **Measured (ComBo finite-strain 64³ CG, f64, warm-step median, arm64).**
  6 threads 21.6 → 17.1 s/step; 24 threads 60.6 → 19.0 s/step (3.2×).
  Kernel-level, same grid: 21.0 → 0.92 ms/call at 6 threads, 233 → 0.53 at 24.
  Krylov/Newton counts and per-step residuals are bit-identical. Accuracy on
  1e6 adversarial elements vs `math.fsum`: `||r||²` rel. error 1.7e-14 →
  9.6e-16.
- **Not yet validated on GPU** — deferred to the next L4 session. The fused
  design keeps the elementwise loop fully parallel, but the *default flip*
  also routes `dot()` through the pre-existing 256-partition Kahan phase,
  whose serial-chunk shape is untested on CUDA.

### Anisotropic plasticity remediation — Phase R (libs/ticonstit, 2026-07-20)

Issues #748/#749. Remediates the PR
#744/#745/#747 challenge-review findings (F1–F8/D1–D3, Y1–Y9, N1–N7): the
anisotropic plasticity line was unit-locked to MPa, with silent
convergence-control and tangent-failure contracts. Lands on the `aniso_barlat`
integration line — no `main`/`stable` impact and no package version bump
(`libs/ticonstit` stays put).

- **Unit invariance (correctness core).** The criteria and the dense 7×7 local
  solve now behave identically at Pa, MPa, and normalized scales in both
  dtypes: `bricks/dense7.py` `solve7`/`solve7_multi6` gained internal row+column
  equilibration and a dtype-aware relative pivot tolerance (no API change);
  `criteria/yld2004.py`/`yld2011.py` power sums are pre-power-factored and their
  f64 finite-difference steps are relative; `criteria/j2.py`/`hill48.py` split
  `q_physical` (exact 0 at the hydrostatic apex) from a derivative-only
  `q_safe`, so the safety floor no longer leaks into the plastic gate or
  `eqv_stress`.
- **Behavior change — legacy failure result.** `Stress_models/HillPlasticity.py`
  `stress_update` now returns the **last-converged state** on a failed plastic
  step (matching the generic path), not the elastic predictor. The elastic
  predictor is exposed separately via the new `elastic_trial()` accessor
  (byte-equal to the previous failure output). No in-repo consumer depended on
  the old behavior.
- **Behavior change — convergence controls.** Legacy `max_iter`/`tol` are now
  **live per-call arguments** to `stress_update`, forwarded into the executed
  Newton return; the previously-silent `behaviour.max_iter`/`tol` construction
  attributes are dead knobs (construction-time convergence kwargs raise an
  explicit `TypeError` naming the replacement). The local residual is now
  dimensionless and unit-invariant; default tolerances are dtype-aware and
  floored at a scale-aware multiple of machine epsilon (an under-floor request
  is clamped with a host-side warning). `abs_tol` is reinterpreted from a
  dimensioned stress term to a dimensionless additive slack (default 1e-8 →
  1e-10) as part of making the residual unit-invariant.
- **Behavior change — tangent API.** `HillPlasticity.consistent_tangent` now
  runs **one** local nonlinear solve per constitutive update (consuming the
  stress half's factored system via `AssociativeAnisotropicPlasticityBlock.
  factored_consistent_tangent` instead of re-solving) and returns
  `(tangent, tangent_ok)` with a new required `converged` argument. Tangent
  failure is an explicit propagated status — a zero tangent can never silently
  pair with a converged stress. This is a breaking signature change on a public
  method with no deprecation shim; all in-repo callers were migrated in the same
  change.
- **New seams / diagnostics.** Public Nixon segment-selection / right-derivative
  seam (`criteria/nixon_j2j3.py` `value_frozen_segment` /
  `value_grad_frozen_segment` / `value_grad_hess_frozen_segment` /
  `segment_index`) for the aniso-blocks P5-5 hardening carrier; opt-in
  construction-time Nixon card admissibility (`validate_admissibility=True`:
  per-segment denominator positivity, the classical Cazacu–Barlat `|c| ≤ 3√3/2`
  band, Hessian PSD spot-check) that turns mid-simulation NaN into a clear
  host-side error; `substep_retry_status` classifier for the frozen-partition
  substep tangent; dtype-aware `sqrt(eps)` Yld eigenvalue-gap degeneracy
  tolerance with per-column hybrid-Hessian fallback.
- **Performance (parity-preserving).** De-static'ing the 8-sweep Jacobi
  eigensolver loop in `criteria/yld_common.py` cut the Yld2004
  `value_grad_hess` cold Taichi JIT from **>480 s to ~6 s (~77×)** and the
  golden suites from ~30 min to 3–6 min, with bit-for-bit identical results.
- **Provisional-CPU backends.** Yld default derivative backends are marked
  provisional-CPU (`docs/libs/ticonstit/stability.md`); GPU compile/benchmark is
  blocked by a Metal failure (issue #751) and re-selection is deferred to the
  P9-6 offline GPU gate (issue #752). Full sigma-star nondimensionalization,
  device restructuring, and the runtime-vs-baked material-parameter
  implementation are deferred to aniso-blocks P6-2 / P9-5 / P9-6 per the plan.

### tipf boundary-condition schema v2 (apps/tipf, 2026-07-15) — BREAKING

Issue #708. Replaces
tipf's flat, model-shared boundary-condition config with a **field-keyed**
schema so every model state field owns its own per-face policy and, where a
model transports more than one field, its own compiled neighbor-map
topology. Full reference: `docs/apps/tipf/workflows/boundary-conditions.md`.

- **Breaking: config schema.** `bc.<face>: <kind>` (schema v1, one flat
  policy shared across every model field) is replaced by
  `bc.fields.<field_name>.<face>: {kind, value}` (schema v2,
  `version: "2.0"`). Binary Allen-Cahn owns one boundary field, `phis`; KKS
  owns two, `phis` and `c`, each independently compiled — a KKS `c: neumann`
  policy no longer silently rides the `phis` map. Legacy flat `bc.x_min`/etc
  documents are rejected at validation (`extra="forbid"` on both shapes),
  never silently coerced.
- **Migration (non-destructive).** `python tools/migrate_tipf_case.py INPUT
  OUTPUT` converts legacy flat-key `Cases/Case_*.yaml` and stale schema-v1
  `bc.*` documents to schema v2. `INPUT` and `OUTPUT` must be different
  paths — the migrator never edits a config file in place. It refuses
  (`MigrationError`) to auto-migrate legacy scalar Dirichlet values, because
  schema v2 requires per-field component vectors a flat scalar cannot
  supply; those must be added by hand.
- **Per-field Dirichlet lifting.** Nonzero Dirichlet faces use exact linear
  lifting (`tipf.bcs.runtime.BoundaryPlan.compile` / `.bind` →
  `BoundBoundaryPlan`, `tipf.bcs.apply.DirichletApplicator`): the solved
  state is the homogeneous free correction, recovered against the
  prescribed boundary field and written back exactly every step — never a
  penalty or ghost-cell approximation.
- **Conservative total species flux (KKS).** A homogeneous-Neumann `c` face
  now conserves total species mass exactly, because the antitrapping
  current is assembled as a conservative face divergence (diffusion +
  antitrapping, with an exterior-face override to zero) rather than a
  gradient-only stencil that silently drops the antitrapping contribution
  at the boundary and leaks mass. New: `antitrapping_face_divergence_2d_row`
  (2-D) alongside the existing 3-D `antitrapping_face_divergence_3d_row`.
- **Supported strategy matrix.** `explicit_fd` and `implicit_fd`
  (phase-implicit / concentration-explicit for KKS) run Binary and KKS in
  2-D and 3-D under schema v2. `imex_fd` remains a single-scalar-field
  integrator; **vector-φ multiphase-KKS IMEX is explicitly out of scope**
  this cycle and raises an actionable `NotImplementedError` — an unchanged
  capability boundary, not a regression.
- **No package version or checkpoint-schema change.** `apps/tipf` stays at
  `0.1.0` Alpha; this is a config-schema-only breaking change. Rollback is
  file/config based: revert the feature and keep version-1 config files to
  restore the prior release's behavior. Version-2 config files are not
  silently accepted by the pre-migration code (`extra="forbid"` rejects the
  nested `bc.fields` shape).
- Four failure lessons recorded in the lesson registry
  (`L080`-`L083`): the single-map ownership trap, constructor-initialization
  ordering, total-flux-vs-gradient-only Neumann semantics, and the
  non-constructible vector-KKS IMEX branch.

### tiprpo 0.2.0 Alpha graduation (libs/tiprpo, apps/tifem, apps/tifft, apps/tipf, 2026-07-12)

Issues #682-#685.
Graduates `libs/tiprpo` from a pre-alpha extraction to a full NumerixWeave
member: `Development Status :: 2 - Pre-Alpha` → `3 - Alpha`, version
`0.1.0` → `0.2.0`. This entry is the formal graduation stamp (P4-4);
functional/test/CI/docs work landed in the phases below.

- **Modularity + contracts (Phase 1, #682):** extracted the FFT spectral
  operators and seed-quality metrics, the explicit relaxation engine, and
  dependency hygiene (torch/plotly gated behind `ml`/`viz` extras); curated
  a public `tiprpo.{pre,post}` API surface with deprecation shims for the
  old import paths.
- **Contract surfaces (Phase 2, #683):** a dependency-free PF-constitutive
  contract and a constrained-solver contract so `tiprpo` can drive
  `ticonstit` PF laws and `tisolvers` damage solvers without importing
  either (`INV-DG-1`); cross-package `ticonstit` contract tests; narrative
  contract docs.
- **Config-driven explicit↔implicit equilibrium swap (Phase 3, #684):** a
  pydantic `DamageSeedingConfig` (mirroring `tifem.analysis_type`),
  `SeederFactory`, and a new `ImplicitRelaxation` driver — a matrix-free
  box-constrained equilibrium solve via `tisolvers.damage` (FISTA/PDAS-CG),
  alongside the legacy explicit spectral relaxation path selectable purely
  by config. Cross-package `tisolvers` seeding contract test; demo + docs
  parity for both paths.
- **Full-member housekeeping (Phase 4, #685):**
  - `libs/tiprpo` is the pilot member for the tiered test layout
    (`unit/integration/regression/e2e/`, auto-applied markers via
    `docs/testing_strategy.md`); most `plan_tests/` graduated, the P4
    quarantine remainder is cleared by `/AutViam close-plan`.
  - `libs/tiprpo` joins the CI member matrix (`.github/workflows/ci.yml`)
    and the wheel-publish tag trigger (`tiprpo-v*`); a repo-root
    `cross-package` job runs after all member legs. **Not yet exercised by
    a live GitHub Actions run** — hosted-runner CI validation is deferred
    to #697 per a binding user directive against triggering Actions from
    this plan; treat the matrix/job wiring as structurally verified, not
    dispatch-green.
  - `docs/libs/tiprpo/` graduates into the root MkDocs nav between tiSolvers
    and Apps (overview/pre/post/damage-seeding/contracts pages); README
    refreshed to the curated API.
  - Consumer pins widened in this commit: `apps/tifem`, `apps/tifft`,
    `apps/tipf` now declare `tiprpo>=0.2.0` (previously an unpinned
    workspace-path dependency); `MONOREPO_LAYOUT.md` and the contributor
    guidance updated to match.
- **Post-phase review hardening (PRs #696/#700 adversarial + Gemini
  reviews):** demo configs' `pattern.center` is now honored as the actual
  crack/ring placement (was silently ignored; demo YAMLs carry the true
  grid centres); `GaussianBlobsParams` rejects non-positive
  cutoff/decay/steepness ranges; the implicit-path FD Jacobian caps its
  forward perturbation at `1 - d_clip_eps` so laws singular at `d = 1`
  cannot NaN (upper-side-only — a symmetric clip provably changes the
  operator conditioning); the documentation-governance state directory added
  to the allowed top-level set.
- **Plan closure (`/AutViam close-plan`, 2026-07-12):** Phase-4 quarantine
  cleared — CI workflow contracts graduated to
  `tools/tests/test_ci_workflows.py` (incl. the loud-skip #697 dispatch
  evidence gate), version-metadata sync to
  `libs/tiprpo/tests/regression/test_version_metadata_sync.py`; process
  meta-tests retired. Hosted-runner CI validation remains deferred (#697);
  the tisolvers `estimate_lipschitz` zero-seed defect found by P3-4 (#695)
  was fixed upstream in PR #698.

Known issue (not this plan's scope, filed during Phase 3): `tisolvers`
`FISTASolver.estimate_lipschitz` collapses its power-iteration estimate on
a zero initial seed (#695); every `tiprpo`/`tifft` injection site works
around it via the public `lipschitz=` override.

Closes #682, #683, #684 (phases 1-3, already closed). Completes the P4-4
task of #685 (phase 4); the phase issue itself closes at plan close-out.

### GUI Workflows v2 — workflow-first FEM config GUI (backend audit + UI rebuild) (apps/tifem, gui/, 2026-07-09)

Plan #650 (8 milestones, 22 tasks). Rebuilds the TiFEM config GUI around
*workflows* instead of raw forms, backed by an audit engine that derives the
GUI's option space from the live source of truth rather than hand-authored lists.
The M5→M6 owner go/no-go gate separates the standalone backend audit (Phases 1–5)
from the UI rebuild (Phases 6–8).

#### Backend audit (`apps/tifem/src/tifem/gui/workflows/`)
- **App-agnostic core** — `AppAdapter` registry (tifem live; tifft/tipf
  INV-DG-2-clean stubs), a 9-level `EvidenceLevel` ladder, an engine-outermost
  axis model, and `report`/`combo_generator`/`combo_classifier`/`workflow_synthesizer`.
- **Source probes + harvest** — strategy/schema/factory probes reflect
  `SolveStrategyOrchestrator`, `SimConfig`, and `_create_damage_solver` into
  evidence-backed combos (`source_inventory`, `demo_harvest`, `regression_harvest`).
- **Constraint manifest** (`core/constraint_manifest.py`) generated FROM the
  `SimConfig` validators and guarded by a merge-blocking manifest↔`SimConfig`
  **fidelity property test** (the plan's top risk R1) so it cannot drift.
- **App-scoped API** on `gui/server.py`: `GET /api/apps`, `/api/constraints`,
  `/api/workflows`, and `POST /api/workflows/validate` (all `?app=`-scoped;
  `POST /api/validate` unchanged).
- **Generated artifacts** under `docs/apps/tifem/workflows/gui/` — combo audit,
  workflow catalogue, constraint manifest, and a workflow atlas — all
  evidence-honest (confidence + ui_status per entry; thermal/GTN not hand-promoted).
- Retired the legacy `sim-setup` skill to pointer stubs (superseded by this
  source-of-truth audit).

#### UI rebuild (`gui/`)
- Reducer store + engine registry, workflow picker/stepper/inspector tabs, and a
  `constraint_engine.ts` that consumes the manifest verbatim (frontend R1 echo).
- Curated workflow step cards, an expert-editor bridge with `form_renderer`
  demoted to the fallback plus a round-trip contract, and the v2 workflow shell
  mounted as the primary surface in `gui/src/main.ts`.
- §11.3 scenario suite on both surfaces (frontend vitest, backend pytest) and a
  first-class `examples/fem/demos/24_cohesive_interface` demo.

The workflows were verified manually.
Deferred (honestly recorded): YAML→workflow inference (opens expert-mode
fallback); desktop bundled-launch / live Open-Save / run-SSE streaming
(owner-visual-pending, tracked by #403/#404).

### RK4 smooth-ODE integrator brick (constitutive law-codegen, cycle 1, phase 1) (libs/ticonstit, 2026-07-04)

Issue #604. A classical 4th-order Runge-Kutta `@ti.func` step for *smooth*
material-point ODE evolution — secondary creep without active yield, smooth
damage kinetics, internal-variable ODEs. Deliberately **not** for active-yield
return maps (those stay on the implicit Newton bricks); an R1 guardrail enforces
that at compile time.

- **New (`bricks/rk.py`):** `rk4_step(y, t, dt, rhs, ctx)` — one branchless path
  for scalar and small-vector state, `rhs`/`ctx` passed as `ti.template()`.
  Guardrail `mark_return_map` / `is_return_map` / `assert_smooth_rhs` plus a
  compile-time `ti.static_assert` inside `rk4_step` that refuses a `rhs` marked as
  a return map.
- **Tests (`tests/bricks/test_rk.py`, 13):** order-of-accuracy (LSQ convergence
  slope 4.03 ∈ [3.8, 4.2]) and a nonlinear-hardening creep analytic comparison at
  `rtol=1e-5`; both mutation-proven discriminating.

### MultiSurfJ2IsoFlow brick (constitutive law-codegen, cycle 1, phase 2) (libs/ticonstit, 2026-07-05)

Issue #605. Several isotropic Mises mechanisms competing through **one shared** von
Mises stress (`σeq = σeq_tr − 3μ·Σ_a Δλ_a`), not `Nf` independent J2 returns.

- **New (`bricks/multi_flow.py`):** `FlowLaw` protocol, `J2MisesFlow`,
  `NortonCreepFlow`, `assemble_multiflow_residual`, `multiflow_return` — a coupled
  `Nf ≤ 4` local Newton where a single flow reduces exactly to `j2_newton_return`;
  branchless per-flow active-set (active = coupled consistency row, inactive =
  identity row pinning `Δλ_a = 0`).
- **Tests (`tests/bricks/test_multi_flow.py`):** two-mechanism (J2 + Norton creep)
  oracle vs an independent NumPy solve (~1e-16), single-flow-equals-J2 reduction,
  all-elastic. A Gate-B review caught and fixed a silent-NaN wrong-answer path
  (`ti.pow` at an intermediate negative `Δλ`).

### Config-gated local-solver menu + shared singular-guard unification (constitutive law-codegen, cycle 1, phase 3) (libs/ticonstit, 2026-07-05)

Issue #606. A config-gated `@ti.func` dispatch over the tiny fixed-size (`N ≤ 4`)
material-point return `F(x) = 0`, a config-gated local-solver algorithm menu
(standard Newton/dogleg/Broyden/LM methods),
plus a de-triplication of the scale-invariant singular-Jacobian guard.

- **New (`bricks/local_solvers.py`):** `local_solve(x0, residual_fn, jacobian_fn,
  algo_flag, tol, max_iter, ls_max_iter, ls_alpha)` — compile-time `ti.static`
  dispatch over `NEWTON_ANALYTIC` (default; routes verbatim to
  `implicit_local.newton_system`), `NEWTON_NUMERICAL` (forward finite-difference
  Jacobian, `h = √εf64·max(1,|xᵢ|)`), `POWELL_DOGLEG` (trust-region single dogleg
  on `½‖F‖²`, Cauchy-step fallback on a singular Jacobian), and the named **loud
  R4 stubs** `BROYDEN` / `LEVENBERG_MARQUARDT` (`ti.static_assert(False)` — never a
  silent no-op).
- **Refactor / tech-debt paydown (`bricks/implicit_local.py`, `local_solvers.py`,
  `multi_flow.py`):** unified the singular-Jacobian guard into **one public,
  row-equilibrated** `@ti.func jacobian_is_singular(J)` (previously tripled:
  column-only in `newton_system` — the un-row-scaled **#567** debt — row-equilibrated
  in `_multiflow_newton`, and a third copy in `local_solvers`); `newton_system` is
  now row-scaled (#567 resolved). Extracted the shared bounded-Newton loop
  `_newton_core` (analytic vs forward-difference Jacobian selected by a compile-time
  flag) so `newton_system` and `newton_numerical` no longer duplicate it.
  `powell_dogleg` now caches the Jacobian across rejected trust-region steps.
- **New public API:** `jacobian_is_singular` exported from `ticonstit.bricks`.
- **Tests (`tests/bricks/test_local_solvers.py`, 15):** dispatch routing, newton
  analytic bit-parity vs `newton_system`, FD-vs-analytic Jacobian at `rtol=1e-6`,
  dogleg-converges-where-plain-Newton-stalls (Powell badly-scaled function —
  non-singular max-iter exhaustion, distinct from a singular bail), a NaN-injection
  reduction-ratio backstop, and INV-IMP-4 structural guards. All Gate-A/B minors
  mutation-verified.

### `ticonstit.registry` — constitutive-law registry seam (constitutive law-codegen, cycle 0, phase 1) (libs/ticonstit, 2026-07-01)

Issue #617. Introduces `ticonstit.registry`, a pure-Python (Taichi/SymPy-free,
INV-DG-1 leaf) registry of constitutive laws so generated laws (M0 MechDSL
codegen, Phase-2 SwiftVoce) can register and be discovered without editing the
builder — a name-keyed constitutive-law registry.

- **New (`ticonstit/registry.py`):** `LawSpec` frozen dataclass (name, kind, cls,
  required, optional, generated, source_hash, contract); six kind buckets
  (plasticity, finite_strain, hyperelastic, damage, eos, brick); public API
  `register`/`register_plasticity`/`get`/`list_kinds`/`list_laws`/`table` (miss
  raises ValueError/KeyError with an `available=` listing), plus
  `clear_`/`snapshot_`/`restore_registry_for_tests` for test isolation.
- **Registration (`Stress_models/PlasticityModels.py`, `__init__.py`):** the five
  legacy plasticity laws (JohnsonCook, VoceHardening, PowerLawModel, PowerLawSimp,
  Elastic) auto-register at `import ticonstit` under their legacy `MODEL_TABLE`
  keys.
- **`Mat_Obj_builder.MODEL_TABLE`** is now a live, read-only `Mapping` view over
  `registry.table('plasticity')` (deprecated in favour of `registry.get`); the
  hard-coded dict literal is gone. Byte-identical drop-in for the five laws, and
  generated laws appear automatically once registered.
- **Note:** `import ticonstit` now eagerly loads the Taichi *module* (no
  `ti.init()`) to populate the registry; `ticonstit.registry` itself stays
  Taichi/SymPy-free. tests in `tests/test_registry.py`.

### tifft constitutive unification through ticonstit + PFF convergence fix (apps/tifft, libs/tisolvers, 2026-06-26)

Plan `tifft_constit_unify` (#483, #579). Routes tifft's FFT constitutive path
through `ticonstit` instead of hand-rolled Hooke/tangent, unifies phase-field
degradation across small- and finite-strain, retires the dual `lk`/`kl` tangent
convention, and unblocks the seeded goose PFF demos.

- **Elastic path → ticonstit (apps/tifft):** small-strain elastic stress+tangent
  now consume `ticonstit.ElasticIsotropic`; a single
  `SimData._select_degradation_func` (with a `@ti.func` identity sentinel for
  damage-free materials) threads `g(d)` into elastic and finite-strain
  stress/tangent. Replaces the old `(1-d)²` degradation — inconsistent with the
  `ω(d)` damage evolution and singular at `d=1`, which stalled seeded PFF (#579).
- **Uniform finite-strain degradation:** `_calc_stress_domain_finite` /
  `_apply_C_deps_domain_finite` return `g(d)·P` and `g(d)·∂P/∂F`; damage-free
  finite-strain stays byte-identical via the sentinel; the two-point tangent
  stays on the `kl` convention (∂P/∂F lacks minor symmetry).
- **Plastic cleanup:** removed the outer double-degradation `(1-d)²` on the
  plastic CPP kernels (CPP degrades internally via
  `EVP_Uni._pf_degradation_pair`); tangent routed through `cm.get_Cep_*` on `kl`.
- **Convention:** retired the dual `lk`/`kl` tangent convention — the elastic path
  is now convention-free (`apply_C(x)` bit-identical to `apply_C(x.T)`).
- **Seeded demos (01/02):** penny-seed recipe (diagonal precon, rotated scheme,
  κ=1e-3) applied; both run end-to-end convergently with rising `d_mean(t)`;
  microstructures frozen + committed; goose-golden regression bodies wired
  (golden-gated pending user NPZ, #228/#229).
- **tisolvers (libs/tisolvers):** PDAS-CG re-feasibilises the free-CG iterate onto
  `[d_old, 1]` each outer iteration (`e7d1750f`), fixing demo-02 constrained-damage
  divergence (FISTA was already immune).

Closes #483, #579. Unblocks #228/#229. Follow-up #587 (configurable elastic
phase-field degradation).

### GTN element deletion + gradual nodal-force ramp (VANLMN, V-6) (libs/ticonstit, apps/tifem, 2026-06-24)

Verification-checklist item **V-6** of the GTN reference map, issue #537.
Turns on the previously-dormant GTN element-deletion scaffolding, faithful to the
Fortran oracle `VANLMN` (`gtn_ref.f` 2695–2782) / `GLFORC` (2391–2537). The entire
explicit hot path is **branchless** — zero `if` statements in the three GTN kernels
(`ti.select` / arithmetic masks / compile-time `ti.static` only).

- **Lib (`ticonstit/GTN_Uni.py`):** `GTNOutput` gains `fstar` — the committed
  Tvergaard effective porosity f*(f), populated on both integrator paths
  (`_eval_fstar`). New palette-aware `fstar_fail_elem(elem)` exposes the per-group
  f* freeze band (= 0.9/q1) so the app's deletion trigger is per-group correct.
  Both are pure additive lib exposure — the app never recomputes f* (INV-IMP-4).
- **App (`tifem/FE_integrator_Disp_GTN.py`):** the dormant no-op scaffold is
  replaced by the live oracle algorithm. **Trigger** — a GP fails when
  `f* ≥ 0.99·fstar_fail` (oracle 99%-of-cap lead). **Cascade** — an element vanishes
  all its GPs once `nfrct ≥ gp_failure_fraction·nGP` failed (default 0.45 reproduces
  the oracle `NFRCT>3` on the 8-GP hex; collapses to "single GP failed" at nGP=1);
  `nfrct` is a fresh per-step reduction, never accumulated. **Ramp** — the live
  per-GP nodal internal force is snapshotted at vanish and decayed by the telescoping
  `(rc-1)/rc` so `ramp_counter` walks `XVAN-1…0` and the re-injected force is
  `snapshot·(XVAN-n)/XVAN` (a clean linear ramp over `ramp_window`=50 steps), then
  removed — smooth unloading, no force discontinuity. A vanished GP is frozen
  (option B: zero-rate masked update → cheap NaN-free elastic exit), its stored
  stress dies to 0, and its porosity is pinned to ff (oracle `VOLFRC=FFT`). The
  implicit path (`Calc_Inner_Force`) is intentionally untouched (the benefit is
  explicit-dynamics-specific).
- **State (`field_registry`/`field_allocator`):** new per-GP `Fstar`, `is_vanished`,
  `ramp_counter` (the dead `Force_degradation` is renamed/repurposed to the latter),
  and a per-element `Force_snapshot` `(nelm, ngp, nverts, dim)` field (the oracle
  `FNODE`, allocated via `_resolve_element_shape` with a new `ngp` arg).
- **Config (`DamageConfig`):** new `gp_failure_fraction` (0.45) and `ramp_window`
  (50) keys, threaded onto the GTN integrator PRE-JIT in `operator_factory`. The
  legacy `gp_failure_threshold` is kept (deck back-compat) but **deprecated** — it
  no longer drives the cascade.
- **Tests:** `test_gtn_regression.py` replaces the legacy-faithful no-op assertion
  with `test_element_deletion_fires_at_fstar_trigger`, `test_vanished_void_pinned_to_ff`,
  and `test_force_ramp_is_linear_to_zero` (pins the exact 49→0 telescoping ramp on
  demo-04); `test_TCR_407.py` adds the new config-key validation; the allocator suite
  pins the `Force_snapshot` shape.
- **Follow-up:** a live/dead sparse-partition optimisation (skip dead-GP elastic
  evals under heavy fragmentation) is logged to Tech-Debt Project #3, issue #565.

### GTN stress-nucleation loading detector (SNUC=σ̄+p running-max peak, V-5) (libs/ticonstit, apps/tifem, 2026-06-24)

Verification-checklist item **V-5** of the GTN reference map, issue #552.
Chu–Needleman stress nucleation now fires only at a new peak of `σ̄ + p` (the
oracle `PHICHK` `SNUMX`/`IPS` loading detector), instead of trusting a static
caller-set `isnuc` flag.

#### Added (libs/ticonstit)

- **`out.sigbar` on `GTNOutput`** — the committed matrix flow stress σ̄
  (= `eval_components(peeq, edot, T)`; undegraded) exposed by both integrators
  (`_Rate_Tangent_impl`, `_Implicit_impl`) at the end-of-step state. Drives the
  driver-owned V-5 detector without a redundant constitutive call in the app.

#### Added (apps/tifem)

- **Stress-nucleation loading detector in `FE_integrator_Disp_GTN.Update`** —
  after the committed per-GP stress write it computes `SNUC = out.sigbar + out.p`,
  sets `IsNuc = (SNUC > SNUMX)` (read at the start of the next step ⇒ the oracle's
  one-step `ISNUC = IPS` lag), and updates the per-GP running max `SNUMX` (already
  a registered GP field, previously unused). App-owned history bookkeeping
  (INV-IMP-4 — no constitutive logic). Runs every step but only affects results
  when stress nucleation is enabled (otherwise `isnuc` is inert, `B`=0).

#### Tests (libs/ticonstit, apps/tifem)

- `test_adiabatic_heating.py` gains `test_sigbar_is_matrix_flow_stress`
  (parametrized over the rate-tangent and implicit paths): `out.sigbar` equals
  `sig_y0 + H·peeq` on a plastic step and the start-of-step σ̄ on an elastic step.
- `test_gtn_regression.py` gains `test_stress_nucleation_detector_running_max`
  (SNUMX > 0 and monotone non-decreasing — running max) and
  `test_stress_nucleation_detector_fires_on_loading_only` (IsNuc=1 at a new peak,
  0 on unloading/softening — both branches exercised by the demo-04 run-to-failure).

### GTN adiabatic (Taylor–Quinney) self-heating — rate-tangent + implicit (libs/ticonstit, 2026-06-24)

Verification-checklist item **V-4** of the GTN reference map, issue #551.
Both GTN stress integrators now apply the adiabatic self-heating the oracle
(`gtn_ref.f` `STRESS` 1710/1747) applies, instead of returning the temperature
unchanged.

#### Added (libs/ticonstit)

- **Taylor–Quinney self-heating in `GTN_Uni._Rate_Tangent_impl` AND
  `_Implicit_impl`**, reusing the mechanism EVP_Uni's **non-EOS** paths already
  carry (`_Cut_Plane_Visco_impl` / `_Closest_Point_Projection_impl`): the
  end-of-step plastic work is converted to heat and added to the temperature in
  place, `out.El_Temp = T + χ·Wp/(ρcₚ)`, with χ = `StressModel.thermal.QT`,
  ρ = `elastic.rho`, cₚ = `thermal.Cp`. There is **no** `local_temp_update` gate
  and **no** stored/dissipated split — those are EOS-path-only (`_CPP_EOS_impl`);
  the non-EOS analog these integrators mirror heats unconditionally and leaves the
  EOS-only `stored`/`dissipated` outputs at 0. The only GTN change vs EVP's J2
  `Wp = Δλ·VM` is the porous flow's hydrostatic term: `Wp = σ:Δεᵖ = p·ΔEₚ + q·ΔE_q`.
  Explicit / end-of-step (the σ̄(T) softening it drives is felt on the next step —
  the adiabatic-shear feedback loop). The block is compiled out
  (`ti.static(self._has_thermal)`) when no thermal model is configured, so
  thermal-free configs are byte-for-byte unchanged. The implicit consistent
  tangent is unaffected (it does not consume `El_Temp`).

#### Tests (libs/ticonstit)

- New `libs/ticonstit/tests/gtn/test_adiabatic_heating.py` (6 cases): exact
  `χ·Wp/(ρcₚ)` rise on a plastic step for BOTH the rate-tangent and implicit
  paths; elastic step ⇒ no heat; `thermal=None` ⇒ exact no-op (heating compiled
  out, plastic update still runs); monotone temperature rise under sustained load;
  EOS-only `dissipated`/`stored` stay 0 on the non-EOS path.

#### Notes

- The oracle's `XJAC` (J) factor is dropped (J ≈ 1; the spatial-rate map does not
  track it), matching the §5.2 wiring target `ΔT = χ·σ:Δεᵖ/(ρcₚ)`.

### GTN no longer schema-requires explicit_dynamic; config-schema test hygiene (apps/tifem, 2026-06-23)

#### Changed (apps/tifem)

- Removed the stale `SimConfig._validate_gtn_requires_explicit` validator (#553). A
  GTN damage config is no longer rejected at the **schema** layer for a non-explicit
  `analysis_type` — the library exposes both the implicit Aravas return map and the
  explicit rate tangent. Runnable `(analysis_type, damage_model)` pairs remain gated
  by the strategy orchestrator's `_STRATEGY_MAP` (the single authority; it
  fail-fasts with an actionable "Unsupported physics combination … Supported: […]"
  error). Note: only `(explicit_dynamic, gtn)` has a wired strategy today, so a
  quasi-static GTN config now passes schema but is still rejected by the orchestrator.

#### Fixed (tests, apps/tifem)

- `test_invalid_bc_field` asserted `field="velocity"` was invalid, but `velocity` is
  a legitimate `DirichletBC.field`; switched to `acceleration` (genuinely outside the
  Literal). Inverted the now-obsolete `test_gtn_requires_explicit_dynamic` →
  `test_gtn_no_longer_requires_explicit_dynamic`.

### GTN PHICHK σ̄-Newton rate-tangent corrector (opt-in) + YAML exposure (libs/ticonstit, apps/tifem, 2026-06-23)

Follow-up to GTN issue #531 (PHICHK alignment of the Peirce–Needleman rate-tangent
Φ-corrector). The original "step-cap on the Δλ-Picard" item was investigated and
**dropped**: a trust region on the Picard iterate is path-only (inactive at
convergence), so it provably cannot widen the stable envelope (measured across cap
values 0.01–0.5 and triaxialities T=1..4). The real fix — a faithful adaptation of
the reference Fortran `PHICHK` σ̄-drift corrector — ships behind an opt-in flag with
the default path byte-stable.

#### Added (libs/ticonstit)

- **`rate_tangent_corrector="picard" | "newton_sbar"`** constructor kwarg on
  `GTN_Uni.constitutive_model` (default `"picard"`). `"newton_sbar"` runs an EXACT
  Newton on the matrix flow stress σ̄ (θ-free, frozen predictor-relaxed stress; the
  `|Δσ̄| ≤ 0.2·σ̄` PHICHK L93 cap) to drive the GTN flow potential to consistency —
  parameterized on ε̄_M via the `σ̄ = R(ε̄_M)` chain rule (same Newton root as PHICHK,
  no `R⁻¹`). It converges single large explicit-dynamic steps at high triaxiality
  that the Δλ-Picard cannot close without substepping. Resolved at JIT via
  `ti.static`, so the opt-in is a true add with no consumer shift.
- **`corrector` key** in `Mat_Obj_builder`'s GTN build path — read from the `GTN:`
  block (default `"picard"`, validated), threaded to
  `constitutive_model(rate_tangent_corrector=...)`.

#### Added (apps/tifem)

- **`GTN.corrector`** config field (`Literal["picard","newton_sbar"]`, default
  `"picard"`) on the `GTNParams` schema; only effective when
  `update_flag="rate_tangent"`. Carried through to the builder via `model_dump`.

#### Tests (libs/ticonstit, apps/tifem)

- New `libs/ticonstit/tests/gtn/test_rate_tangent_newton_sbar.py` (7 cases:
  single-step consistency across triaxialities, θ-free closure, the
  envelope-win contrast vs the Picard, freeze-stress/adjust-σ̄, `do_rate=1`
  approximate-Jacobian convergence, the L93 cap being path-only, and the
  invalid-flag reject). Builder threading + schema cases added to
  `plan_tests/gtn/test_P3-1.py` and `tests/test_unified_config_schema.py`.

#### Notes

- `do_rate=1`: the σ̄-Newton Jacobian omits the `∂σ̄/∂ε̄̇_M·(1/Δt)` rate coupling
  (do_rate=0 parity first); it still converges to a consistent state (the residual
  it closes is the true rate-coupled σ̄) — a stall only raises, it never commits a
  wrong state. The GTN reference map documents both correctors and the
  negative δλ-cap result; V-2/V-3 are marked resolved; the remaining oracle
  wiring-axis gaps are tracked as #551 (adiabatic heating), #552 (isnuc loading
  detector), #537 (VANLMN element deletion).
### hp-multigrid AMG preconditioner: vector-native, scipy-free, BSR + block-Jacobi (libs/tisolvers + apps/tifem, 2026-06-24)

Completes the scipy-free BSR rework of hp-multigrid (CPU-verified). The
production Smoothed-Aggregation AMG (`hp_multigrid`) preconditioner now solves a
real tifem elasticity problem end-to-end (`examples/fem/demos/00_elastic_smoke`)
through `NewtonKrylov` + CG — **vector-native, scipy-free, with a BSR 3×3 fine
operator and a Chebyshev-accelerated block-Jacobi smoother** — converging to the
same solution as the `diagonal` default with **strictly fewer inner-CG iterations
and a near-h-independent trend**. **Closes #534.**

#### Added (libs/tisolvers)

- **`tisolvers/utils/eig3.py`** — robust analytic 3×3 symmetric eigensolver
  (D. Eberly / Geometric Tools: scale-by-`amax`, best-separated-extreme
  eigenvector first, middle via a 2×2 in the orthogonal complement). Used by the
  block smoother's inverse-sqrt. A faithful PORT of
  `ticonstit/utils/tensor_spectral.sym_eig3` — `INV-DG-1` forbids a cross-import,
  so the duplication is logged as tech-debt (shared math lib, #567).
- `tisolvers/tests/test_eig3.py` — pins reconstruction + `R·G·R ≈ I` on the
  degenerate high-dynamic-range blocks (`diag(c,1,c)` etc.) that arise from
  partial-node symmetry BCs.

#### Changed (libs/tisolvers, apps/tifem)

- **Layout-aware V-cycle** (`MultigridVCyclePreconditioner` / `SmoothedAggregation
  AMGPreconditioner`): the apply boundary is vector-native (`kind="vector"`,
  `vec_dim=dim`) so it indexes CG's `ti.Vector.field` directly — the root fix for
  the #534 SIGBUS (a scalar layout copied a dim-vector into a flat scalar slot).
- **BSR 3×3 fine operator** (`bsr.py`) + block SpMV (the F6 format win); coarse
  levels stay scalar-CSR (F13b).
- **Chebyshev-accelerated block-Jacobi smoother** threaded through
  `SmoothedAggregationAMGPreconditioner` and **enabled in the tifem
  `component_factory`** (`use_block_smoother=True`, configurable) — the plan's
  production end-state.
- **scipy removed** from the AMG path and from `tisolvers` runtime deps: a pure-
  numpy `NpCSR` shim + hand-rolled Taichi SpGEMM (Galerkin RAP) + `np.linalg`
  coarse solve replace `scipy.sparse`/`scipy.linalg`.

#### Fixed (libs/tisolvers)

- **Block inverse-sqrt eigensolver bug.** The block smoother's per-node
  `R_a = G_a^{-1/2}` used an analytic 3×3 eig that mis-assigned eigenvectors on a
  near-exact DOUBLE root at high dynamic range — the `diag(c, 1, c)` block a
  `sym_y` partial-node BC makes (constrained middle DOF ~1 next to two free DOFs
  at E≈2e11). It returned an orthonormal `V` that did NOT diagonalise the block
  (reconstruction error ~1.0), so `R_a` was wrong by ~1e10 and the Chebyshev
  recurrence amplified to ~1e168 (CG diverged, `r_norm 5.87e7` — the same symptom
  as #534 but a different cause). Routed `_invsqrt3` through the robust
  `utils/eig3.sym_eig3` and removed the buggy in-class `_sym_eig3`.

### Large-strain St.-Venant–Kirchhoff + common finite-strain interface (libs/ticonstit, 2026-06-15)

Phase 2 of the finite-strain constitutive effort, building on
the Phase 1 spectral/tensor foundations. Adds the switchable two-measure interface
both apps consume (tifft → 1st-Piola `P` + full `∂P/∂F`; tifem → 2nd-Piola `S` +
6×6 Voigt `∂S/∂E`) and the St.-Venant–Kirchhoff model for GooseFFT case 3.

#### Added (libs/ticonstit)

- **Common finite-strain interface** on `HyperElastic.py`. Every finite-strain
  model now exposes `eval_pk1(F) -> (P, ∂P/∂F as R4)` and
  `eval_pk2(F) -> (S, ∂S/∂E 6×6 Voigt)`, switchable via a
  `stress_measure: Literal["pk1","pk2"] = "pk1"` constructor kwarg with a
  compile-time `ti.static(self.is_pk1)` branch in the primary `eval(F)` (the two
  arms return differently-shaped tangents, so the branch must be static). The full
  `∂P/∂F` uses ticonstit's shared `R4` (81-vector, flat `i*27+j*9+k*3+l`) so tifft
  (full tangent) and tifem (Voigt projection via `r4_to_voigt6`) share one tensor
  vocabulary instead of a bespoke 9×9. `HyperElasticNeoHookean` was refactored to
  conform; its existing `(S, ∂S/∂E 6×6)` numpy / `*_ti` path stays byte-stable.
- **`StVenantKirchhoff`** model — `C4 = K·II + 2μ(I4s − ⅓II)`, `S = C4:E`,
  `P = F·S`, transcribed from GooseFFT `finite-strain/hyper-elasticity.py:63-68`
  and built from the Phase-1 `II`/`I4s`/`r4_to_voigt6`/`R4_contract_R2` helpers
  (`(K, mu)` constructor only). The PK1 tangent uses the closed form
  `∂P_ij/∂F_kl = δ_ik S_lj + F_im C4_mjln F_kn`, which is GooseFFT's line-67 `K4`
  re-expressed in ticonstit's `∂P_ij/∂F_kl` layout — the verified index mapping is
  `∂P_ij/∂F_kl == K4_goose[j,i,k,l]` (the first index pair swapped, from GooseFFT's
  operator `K_dF = trans2(ddot42(K4, trans2(δF)))`). PK2's `∂S/∂E` is the constant
  `C4` as a 6×6 Pattern-2 Voigt.
- **`tests/_goose_fs_ref.py`** — shared, verbatim single-tensor numpy transcription
  of GooseFFT `hyper-elasticity.py` (`goose_stvk(F, K, mu) -> (P, K4)`), the
  authoritative parity oracle. The model (numpy twin *and* Taichi kernel) is
  cross-checked against it and against central-FD of `P` to `1e-10`, including at
  the large shear `F[0,1]=1.0` at both GooseFFT material contrasts — parity at that
  extreme is what pins the `K4[j,i,k,l]` swap (the no-swap mapping is off by 0.11).
  Reused/extended by Phase 3 (log-strain J2). 20 new kernel-wrapped tests
  (`plan_tests/LS/test_P2-1.py`, `test_P2-2.py`); the existing hyperelastic suite
  stays green (55/55 across `test_hyperelastic.py` + `plan_tests/LS/`).

#### Changed (libs/ticonstit)

- **`HyperElasticNeoHookean` kinematics deduplicated.** Extracted a shared
  `@ti.func _kinematics_ti(F) -> (J, C_inv, I1)` so `stress_ti` /
  `tangent_voigt_ti` / `_dS_dC_ti` no longer each recompute the right
  Cauchy–Green invariants inline. Behavior byte-identical (Taichi-vs-numpy parity
  held at 1e-13/1e-12).

### Large-strain spectral/tensor foundations + R4 truncation fix (libs/ticonstit, apps/tifem, 2026-06-15)

Phase 1 of the finite-strain constitutive effort, which will
unblock the GooseFFT finite-strain E2E cases (StVK + log-strain J2).

#### Added (libs/ticonstit)

- **`utils/tensor_spectral.py`** — new `@ti.func` module of SPD spectral and
  4th-order-tensor primitives the finite-strain models need: `spd_log` / `spd_exp`
  (matrix log/exp via `ti.sym_eig`), the GooseFFT-convention identity tensors
  `I4`/`I4rt`/`I4s`/`II` + `dyad22`/`dyad11` as ticonstit's `R4` (81-vector) type,
  `r4_to_voigt6`/`voigt6_to_r4` (Pattern-2, byte-identical to
  `HyperElastic._tensor4_to_voigt`), and `dlog_spd` — the log-strain linearization
  (GooseFFT `dln2_d2`) with a relative-tolerance near-degenerate guard. 11 exports,
  27 kernel-wrapped tests (the first ticonstit tests to exercise the `@ti.func`
  path rather than a numpy twin). Documents a `ti.sym_eig` arm64 near-degenerate
  eigenvector limitation (production targets Linux/CUDA).

#### Fixed (libs/ticonstit, apps/tifem)

- **Silent `i32` truncation in the `R4` 4-tensor algebra.** `R4_contract_R2`,
  `R4_ijkl_R4_ijpq`, and `R4_rotate` initialised their accumulators with a Python
  int literal (`sum = 0`), so Taichi typed them `i32` and truncated every
  non-integer product — silently corrupting any contraction with non-integer
  4-tensor entries (e.g. `I4s`'s `0.5`). Fixed to `0.0` in **both** the
  `libs/ticonstit` and the duplicate `apps/tifem` copies of `utils/math_utils.py`.

### GooseFFT linear-elasticity E2E demos + even-grid Nyquist convention (apps/tifft, 2026-06-14)

#### Added (apps/tifft)

- **Two GooseFFT-matched small-strain demos + E2E regression tests.**
  `examples/fft/demos/03_linear_elasticity_homogenization` (odd `31³`, cubical
  inclusion) and `04_linear_elasticity_spheres` (even `32³`, random spheres)
  reproduce the upstream GooseFFT examples `small-strain/linear-elasticity.py`
  and `small-strain/spherical-inclusions/linear_elasticity_even.py`
  (tdegeus/GooseFFT, MIT). Each ships a deterministic `microstructure.npz` and is
  golden-checked by `apps/tifft/tests/regression/test_goose_linear_elasticity.py`
  and `…_spheres.py` — homogenized `<σ>` matches the GooseFFT golden exactly, and
  the per-voxel field check matches field-by-field (skipped in CI; the multi-MB
  field goldens are gitignored/regenerable). The golden generators are kept
  outside the published tree; small summary + phase NPZs are committed.
- **`solver.fft.nyquist` even-grid Nyquist convention knob.** The Nyquist mode has
  an ill-defined derivative on even grids, so its treatment is a free choice.
  `component` (default; tifft's existing behaviour — zeroes only the Nyquist
  wavenumber component per axis, preserving Hermitian symmetry) and `plane`
  (classical Moulinec–Suquet / GooseFFT — zeroes the whole Nyquist planes). The
  two agree exactly on odd grids and homogeneous fields and differ by ~1% on
  heterogeneous even grids; demo 04 uses `plane` to match the GooseFFT golden.
  Threaded `Frequencies → GOps → OperatorFactory → FFTSolverConfig`; the default
  keeps the small-strain path byte-for-byte unchanged. Unit test:
  `apps/tifft/tests/test_nyquist_convention.py`.

#### Notes

- Finite-strain GooseFFT cases (`finite-strain/hyper-elasticity.py`,
  `finite-strain/elasto-plasticity.py`) are **not yet supported** — tifft's FFT
  path is small-strain linear-elastic + PFF only (`formulation="finite_strain"`
  is an inert schema literal; no F/P kinematics or hyperelastic/plastic
  constitutive). Reference goldens are generated and committed; the
  implementation follows in a later change.

### FFT homogenization fixed on odd grids; Taichi FFT backend retired (apps/tifft, 2026-06-14)

#### Fixed (apps/tifft)

- **Elastic FFT solve produced zero stress on odd grids** — the Green operator and
  PyTorch FFT backend were written against the even-only Taichi FFT and silently broke
  on odd grids (demos use even `[32,32,16]`; the GooseFFT linear-elasticity case is
  `31³`). Three coupled bugs: (1) `Frequencies.get_q` returned fftshift-centered
  wavenumbers `q=-N/2+k` instead of natural FFT ordering, breaking Hermitian symmetry on
  the DC hyperplanes (non-idempotent projection → indefinite `G:C` → CG breakdown);
  (2) `Math.fft_pytorch._do_fft` wrapped the transform in `ifftshift→fftn→ifftshift`,
  which only round-trips for even N; (3) `SimDataBridge.mech_step` never persisted the
  post-Newton Cauchy stress into `sd.stress` on the damage-off path, so output read zeros.
  After the fix the `31³` elastic solve converges and `<σ_xy>` matches the GooseFFT golden
  exactly. Regression test: `apps/tifft/tests/test_fft_odd_grid_regression.py`
  (analytic, even + odd parity).
- **`rotated`/`fd`/`central` frequency schemes were grid-spacing dependent** (issue
  #462). `get_q` now restores the
  physical angular wavenumber `q = 2π·w/(N·dx)` (natural ordering + `2π/L` scaling), so
  every scheme builds its symbol from the dimensionless phase `2π·w/N`. This (a) makes the
  `standard` projection correct on non-cubic grids (per-axis `1/Lᵢ`), (b) makes
  `central`/`fd` correct as written (they apply `q·dx`), and (c) gives the discrete
  Laplacian its physical `1/length²` units. `xi_Rotated` was switched to form the phase
  `q·dx` for its `cos`/`tan` arguments. The `standard` GooseFFT match is unchanged (the
  scaling cancels in `q q/|q|²` on a cubic grid). Regression test:
  `test_fft_odd_grid_regression.py::test_scheme_dx_invariance` (all four schemes,
  bit-exact `dx`-invariance).

#### Tests (apps/tifft, libs/ticonstit)

- **Updated the PFF LHS cross-checks to the Picard-tangent contract.** The 6 stale failures in
  `wiring/test_simdata_pf_residual.py` asserted the pre-NV-1 residual operator `(a0+s0)·x`, but
  the LHS was switched to the tangent `K_mass·x − k0·∇²x` in commit 84166d37. The cross-checks now
  use the **real** `UniPF_Frac.phase_tangent_coeffs` as the oracle (evaluated via a one-shot
  kernel), not a hand-copied Python re-derivation that could silently drift from ticonstit — this
  required dropping `from __future__ import annotations` in that file (PEP 563 stringifies kernel
  arg annotations, which Taichi 1.7.4 can't parse — the original reason for the Python mirror).
- **Closed the `phase_tangent_coeffs` coverage gap in ticonstit.** Added
  `test_UniPF_Frac.py::TestPhaseTangentCoeffs` — `ddalpha`/`ddomega` (the latter FD-vs-analytic),
  the `K_mass` composition + positive-definite clamp, and residual-component passthrough. The
  tangent math (used by both tifft and tifem PFF operators) previously had no direct test.
  Test-only — ticonstit/tifem production code is untouched; tifem PFF-consumer tests verified green.

#### Deprecated (apps/tifft)

- **`solver.fft.backend = 'taichi_f64'` is being retired.** The hand-rolled radix-2 Taichi
  FFT (`tifft.Math.fft.FFT3D`) is power-of-2/even-only and no longer consumes the production
  data path (`SimData.res1`/`res2` are `torch.Tensor` since the device-threading refactor),
  so it errors at runtime. `pytorch` is the sole supported backend.

### Cohesive quasi-static production fix + test/doc hygiene (coh_followups, 2026-06-10)

Deferred follow-ups from Phase 5 of the cohesive-element work.

#### Fixed (apps/tifem)

- **Cohesive quasi-static stale-tangent stall** — `MechanicalOperatorPartial.update_operator`
  (`fe_operators/adapters.py`) took a small-strain fast-path that skips tangent reassembly after
  iteration 0. Correct for a constant linear-elastic bulk, but the cohesive interface tangent is
  **state-dependent** (it tracks the current opening/damage at each interface Gauss point), so a
  `small_strain` cohesive quasi-static sim froze the iteration-0 tangent and Newton stalled
  (residual plateau, not the f64 floor). The skip is now gated on `self._cohesive is None`, so a
  wired cohesive element forces reassembly every Newton iteration while bulk-only small-strain
  operators keep the fast-path unchanged (no per-iteration reassembly). The DCB/MMB e2e
  (`tests/e2e/test_cohesive_dcb_mmb.py::_make_quasistatic_strategy`) drops its prior
  `total_lagrangian` workaround and runs the real `small_strain` production path through
  `QuasiStaticStrategy` / `tisolvers`.
- **`-k operator` test-isolation failures** — two autouse Taichi fixtures
  (`tests/plan_tests/pr350/test_bc_wiring.py`, `tests/test_fe_operators/conftest.py`) ended their
  teardown on a bare `ti.reset()`, leaving the runtime dead for the next collected test (4
  `TaichiRuntimeError: forgot ti.init()` victims under `-k operator`). Both now re-init at
  teardown.

#### Changed (tests, repo-wide hygiene)

- **Bare-`ti.reset()` fixture teardowns hardened** — 28 autouse/module fixtures across
  `apps/tifem`, `apps/tifft`, `libs/ticonstit`, and `libs/tisolvers` whose teardown ended in a
  bare `ti.reset()` now re-initialise a CPU runtime, so no collection order can leave a test
  facing a dead Taichi runtime. GPU-arch fixtures (CUDA/Vulkan/Metal) are intentionally excluded.
- **P5-1 e2e doc accuracy** — corrected the DCB `l_cz` magnitude comments (`~3.1 m`, `l_cz/dx ~ 1555`
  mode-I / `~1244` explicit-driver; previously stated `~3.1 mm` / "~1 element") and reworded the
  explicit-driver docstring to describe the asserted `n_soft > 0` softening fallback rather than an
  unreached mode-I energy agreement. Doc-only; no assertion or tolerance changes.

### Cohesive interface element — full-3D delamination element (coh Phase 3, 2026-06-09)

Phase 3 of the cohesive-element work. Adds the full-3-D
generic `CohesiveInterface` element: a zero-thickness interface that bonds two
element faces, interpolates the opening on the *current* midsurface (objectivity,
TCR-501 ported to 3-D), calls the Phase-1 `CohesiveLaw` inline inside its Taichi
kernels, and assembles both the internal force (race-free two-pass scatter) and a
consistent element tangent (the law's 2×2 rotated into a symmetric 3×3
traction-jump modulus). Newton–Cotes is the default quadrature so the Q8 face
integrates at its nodes. Not yet wired into the solvers — Phase 4 connects the
operator seam.

#### Added (apps/tifem)

- **`Elements/CohesiveInterface.py` — `CohesiveInterface`** (`@ti.data_oriented`):
  `2·nface` nodes, 3 DOF/node (`FaceQuad8` → COH3D16 / `FaceQuad4` → COH3D8).
  Element-owned irreversible history (`max_delta`, `damage`), current-config
  midsurface kinematics (`_midsurface_kinematics`: local frame `(g1, g2, n)` and
  surface Jacobian `detJ` both on `X + U` for objectivity),
  `Calc_Inner_Force_Cohesive(X, U, Force, dt)` (two-pass: per-element fill then
  atomic scatter), and `Calc_Element_Stiffness_Cohesive(X, U, dt)` (dense
  per-element `Ktangent`, symmetrised `(D + Dᵀ)/2` for the implicit CG path).
- **`Elements/protocols.py` — `CohesiveElementProtocol`**: runtime-checkable
  structural protocol parallel to `ElementProtocol` (which cohesive elements
  deliberately cannot satisfy — `test_TCR_401` asserts the negative).
- **Public exports**: `CohesiveInterface` and `CohesiveElementProtocol` are now
  re-exported from `tifem.Elements` (`Elements/__init__.py`), alongside the
  existing `CohesiveElements` / `Element` / `ElementProtocol`.
- **`apps/tifem/tests/test_cohesive_interface.py`** — element gate suite: 3-D
  objectivity under rigid rotation, Newton–Cotes-vs-Gauss serendipity
  oscillation, element-tangent vs central finite difference (both face
  providers), single-element force balance, and a pure-mode-I zero-shear tangent
  regression (issue #424).

#### Fixed (apps/tifem)

- **Zero-shear element-tangent degeneracy** (`Calc_Element_Stiffness_Cohesive`,
  issue #424). The shear-direction embedding
  `Ts_sec·I + (dTs_ds − Ts_sec)·(m ⊗ m)` collapsed the in-plane shear stiffness to
  zero at exactly `delta_s = 0` (pure mode-I), because both the unit shear
  direction `m` and the secant `Ts_sec = T_s/delta_s` vanish there — leaving the
  tangent rank-deficient in the interface sliding DOFs and degrading implicit
  mode-I / DCB conditioning. Now guarded with a tolerance on `delta_s` relative to
  the mixed-opening magnitude; below it the in-plane block falls back to the
  isotropic elastic stiffness `dTs_ds = (1 − d) K_s` (the `delta_s → 0⁺` limit).
  The internal-force path was already correct (`T_s = 0` at `delta_s = 0`).

### Cohesive-element groundwork — selectable face quadrature (coh Phase 2, 2026-06-08)

Phase 2 of the cohesive-element work. Adds a selectable
quadrature rule to the surface reference elements so the upcoming Q8 cohesive
interface can integrate at its nodes (closed Newton–Cotes) instead of its Gauss
points — nodal integration cures the serendipity traction oscillation
(Schellekens & de Borst 1993). Default behaviour is unchanged; only the future
cohesive element opts into the new rule.

#### Added (apps/tifem)

- **`rule` constructor argument on `FaceQuad4` / `FaceQuad8`**
  (`Ref_elements/face_elements.py`), typed
  `Literal["gauss", "newton_cotes"]`, default `"gauss"`. The Gauss branch is
  byte-for-byte unchanged (Q8 3×3 / 9 pts, Q4 2×2 / 4 pts) so every existing
  caller — only the `Ref_elements/__init__` re-export — is unaffected.
  `"newton_cotes"` places the quadrature points at the element nodes: `FaceQuad4`
  uses the four corners each with weight 1 (trapezoidal), and `FaceQuad8` uses
  the eight serendipity nodes with weights `wᵢ = ∫∫ Nᵢ` — corner `−1/3`,
  mid-side `4/3` (sum = 4). The negative corner weights are intentional. An
  unknown `rule` raises `ValueError`; each instance stores `self.rule`.
- **`apps/tifem/tests/test_face_quadrature.py`** — quadrature test suite (14
  cases) locking weight sums, the serendipity nodal weight vector,
  quadrature-point/node coincidence, and polynomial exactness per rule with
  negative controls, at `rtol=1e-10` (f64).

### True Total-Lagrangian formulation — assembly infrastructure and routed stress paths (2026-05-24)

Phases 1-5 of wiring a genuine Total-Lagrangian (TL) kinematic path into the
mechanical integrators. Root cause:
every mechanical demo declared `formulation: total_lagrangian` while the
integrators silently ran small-strain kinematics. This change lands the shared
assembly foundation and wires the currently implemented TL stress routes:
SVK / Green-Lagrange for elastic paths and Hughes-Winget corotational updates
for the rate/plastic paths. Unwired formulations or routes remain follow-up
work, but `formulation: total_lagrangian` is no longer a blanket kinematics
no-op on the routed paths.

#### Added (apps/tifem)

- **`physics.mechanics.geometric_stiffness` config key** (`MechanicsConfig`,
  default `true`). Gates the initial-stress / geometric tangent `K_geo`;
  Total-Lagrangian only. An after-validator emits a `UserWarning` when the flag
  is meaningless (non-explicit, non-`total_lagrangian` + `false`) or a no-op
  (`explicit_dynamic` + `true`, which assembles no Newton tangent).
- **`Element_class_TL.get_G`** — geometric-gradient operator `[9, 3·nverts]`
  built from reference-configuration `∂N/∂X`, the standard companion to
  `get_BNL`. With `Ŝ = diag(S, S, S)` it reproduces the textbook
  `K_geo[3i+α,3j+β] = δ_αβ (∂Nᵢ/∂X)ᵀ S (∂Nⱼ/∂X)`.
- **`FE_integrators/_tl_assembly.py::TLAssemblerMixin`** — material-route-
  agnostic TL assembly as the single source of truth: `_tl_internal_force`,
  `_tl_material_tangent`, `_tl_geometric_tangent`, and the canonical
  `_tl_total_tangent` (material tangent + `ti.static`-gated geometric tangent in
  one call, so callers cannot drop the `geometric_stiffness` gate). The Voigt
  double-contraction metric `diag(1,1,1,2,2,2)` is applied internally, matching
  `Element_class_TL.Domain_B_Tensor_voigt` / `FE_integrator_Disp_Elastic.get_E_tangent`.

#### Changed (apps/tifem)

- **`FEOperatorFactory.create`** threads `formulation` and `geometric_stiffness`
  onto every mechanical integrator instance (`disp` / `disp_pf` / `vpf`)
  pre-JIT, so they can become `ti.static` switches in the kernels. Integrator
  routing (`_select_integrator_class`) is unchanged.

`INV-DG-1` preserved — `libs/*` still do not depend on workspace members; TL
push-backs stay in `tifem`.

#### Changed (libs/ticonstit)

- Small constitutive-support updates used by the routed corotational TL path:
  von-Mises helper exposure and tangent/yield-gate adjustments. No new
  dependency from `libs/*` to workspace members was introduced, preserving
  `INV-DG-1`.

### Issue-triage cleanup wave (2026-05-21)

Resolves six items surfaced by the
open-issues triage of 2026-05-21 — three duplication
refactors, one fragile-path follow-up, one phase-field-validation
decision, and the grad-student onboarding pass.

#### Changed (apps/tifft)

- **AT2-only enforcement on `PFParams.xi`** (#264). The phase-field
  normalisation constant ``c_alpha`` in
  `MaterialDomainManager.c_alpha_by_mat` is hard-coded to the AT2
  value ``8/3``; ``PFParams`` now rejects any ``xi != 1.0`` at
  validation time with a message naming the issue, and the
  `MaterialDomainManager` upload path adds a defence-in-depth
  ``NotImplementedError`` if a non-AT2 ``xi`` ever bypasses validation.
  AT1 / arbitrary-``xi`` support remains an explicit follow-up rather
  than implicit-and-silently-wrong.

#### Changed (docs / examples)

- **Grad-student onboarding pass** (#245).
  - `apps/tifft/docs/PROVIDERS.md` trimmed from 400 to 93 lines: a
    single-page reference to the six `UnifiedSimManager` override
    callables, with a "When to override" / "What NOT to override" /
    troubleshooting matrix and a worked partial-override example.
  - `examples/fft/demos/01_elastic_pff_random_spheres/README.md` and
    `examples/fft/demos/02_constrained_damage/README.md` rewritten
    around the four onboarding sections — *How to run*, *How to
    inspect* (ParaView walkthrough), *How to modify* (YAML key →
    schema validator table), and *Troubleshooting* (NaN-in-stress,
    CUDA OOM, dimension errors, schema-rejection of `xi`).
  - The contributor guide's "Running an FFT homogenization" workflow
    refreshed to point at the demo READMEs and PROVIDERS.md, and to
    flag the AT2-only `xi` invariant from issue #264.

#### Changed (libs/tisolvers)

- **Dtype-aware determinant guard in `BlockJacobiPreconditioner`** (#273).
  Replaces three hard-coded `1e-300` literals (B=3 cofactor det guard and
  B=1 scalar denominator guard) with a module-level
  `_DET_FLOOR_BY_DTYPE = {ti.f64: 1e-300, ti.f32: 1e-30}` registry and a
  `_resolve_det_floor()` helper. The instance stores `self._det_floor` at
  construction so v2 mixed-precision support only needs to relax the
  existing `ti.f64`-only `TypeError` — no kernel-side change required.

#### Changed (apps/tifem)

- **Single mirror-template stiffness kernel** (#272). Collapses the
  duplicated stiffness/tangent `_full` kernels in all five Disp
  integrators (`Disp_Elastic`, `Disp_Plastic`, `Disp_PF_Elastic`,
  `Disp_PF_Plastic`, `Disp_VPF`). `get_E_tangent` and
  `_calc_element_stiffness_kernel` now take a `mirror: ti.template()`
  flag; `mirror=True` keeps the production lower-triangle + copy path
  while `mirror=False` emits the `Sim.debug.assemble_full_K` full-pair
  debug variant. Taichi specializes per template-arg value so the
  compiled binaries are unchanged from the previous `_full` split.
  Removes the now-unused `_get_E_tangent_full` and
  `_calc_element_stiffness_kernel_full` siblings.
- **`BlockJacobiAssemblerMixin`** (#271). Hoists the byte-for-byte
  identical `assemble_block_jacobi(self, D)` wrapper into a new mixin in
  `FE_integrators/_block_jacobi_assembly.py`. The four mech integrators
  (`Disp_Elastic`, `Disp_Plastic`, `Disp_PF_Plastic`, `Disp_VPF`) now
  inherit the wrapper instead of carrying their own copy.
- **`tifem.Sim_managers.config.predicates.has_plasticity`** (#270).
  Promotes the previously-private `operator_factory._has_plasticity` to
  a public predicate module so the field allocator, the operator
  factory, the quasi-static / staggered strategies, and the
  `MechanicalSubSolver` all derive plasticity presence from one place.
  `_has_plasticity` is kept in `operator_factory` as a thin alias for
  the existing test imports.

#### Changed (tests / tools)

- **`tools/repo_paths.repo_root()`** (#269). New sentinel-driven repo-root
  helper (walks up looking for the workspace-root `pyproject.toml` with
  `[tool.uv.workspace]`) replaces the fragile
  `Path(__file__).resolve().parents[4]` traversal in
  `apps/tifem/tests/regression/test_block_jacobi_demo10.py`. Reusable
  across other regression / integration tests that need to anchor on
  the monorepo root.

### tifft — YAML-driven UX + physics-correctness overhaul (tifft_ux / tifft_ux_fix / tifft_ux_fix1, 2026-05-06–2026-05-11)

Full conformance refactor bringing `tifft` to feature parity with `tifem`'s
YAML-driven workflow, then fixing the physics-correctness gaps found by the
adversarial audit: Phases 0–5 (conformance), Phase 10 (fixes) and the
MaterialDomainManager + SimData per-domain refactor.

#### Added (tifft)

- **`UnifiedSimManager`** (`apps/tifft/src/tifft/Sim_managers/unified_manager.py`) —
  single entry point: `UnifiedSimManager(config=cfg).run()`. Mirrors tifem's
  manager contract byte-for-byte in the run.py shim.
- **Pydantic config schema** (`Sim_managers/config/schema.py`) — `SimConfig`
  with `GridConfig`, `MaterialConfig`, `MicrostructureConfig`, `LoadingConfig`
  (strain control implemented; stress/mixed/displacement stub → `NotImplementedError`),
  `FFTSolverConfig`, `MechanicalSolverConfig`, `DamageSolverConfig`,
  `PhiSolverConfig`, `OutputConfig`, `OptimizationConfig`, `DebugConfig`.
  Runtime precision invariant: `assert_precision_invariant` in
  `UnifiedSimManager.__init__` ensures `optimization.ti_type`,
  `SimData.default_fp`, and FFT-backend dtype all agree.
- **Factory layer** (`Sim_managers/factories/`) — `GridFactory`, `MaterialFactory`,
  `FFTBackendFactory` (pytorch | taichi_f64), `OperatorFactory` (GOps with
  scheme + Lap_freq), `SolverFactory`, `MicrostructureFactory`
  (random_spheres | voxel_file), `OutputFactory`.
- **Strategy layer** (`Sim_managers/strategies/`) — `SolveStrategyBase`,
  `MacroStrainStrategy` with outer mech↔PFF stagger loop honouring
  `max_stagger` / `stagger_tol`, `PFFSubSolver`, `SolveStrategyOrchestrator`.
  Stub modules (`macro_stress`, `macro_mixed`, `macro_displacement`) raise
  `NotImplementedError` with link to `STUBS.md`.
- **`MaterialDomainManager`** (`apps/tifft/src/tifft/domains/material_domain_manager.py`) —
  voxel-domain partitioning mirroring tifem's `DomainManager`. Per-material
  parameter fields (`K_by_mat`, `mu_by_mat`, `Gc_by_mat`, `lc_by_mat`, …),
  compact DOF maps for damage and plastic state, `pf_assembly` hom/het
  auto-selection. No Morton sort (FFT lattice order preserved).
- **`SimDataBridge`** (`Sim_managers/wiring/sim_data_bridge.py`) — wires
  `UnifiedSimManager` to the legacy `SimData`/`SimManager` stack. Provides
  `mech_step`, `pff_state_provider`, `pff_operator_builder`, `pff_rhs_builder`,
  `field_provider` with the per-domain PF assembly path (SPALL/ASB/COUPLED,
  hom vs het chosen per domain). Enforces `ti.FieldsBuilder` finalization
  order at construction time.
- **`SimData` per-domain refactor** — drops the legacy single-Constit
  interface. `Calc_Stress`, `Apply_C_deps`, `Mult_Q`, `Make_LHS_pf`/`_Het`,
  `_compute_coeff_sums` all dispatch per domain with zero in-kernel branching.
  Compact DOF maps for damage (`pff_dof_map`) and plastic state
  (`plastic_dof_map`); zero allocation when physics is absent.
- **`phi_solver.inner_method` forwarded** to `PDASVISolver` constructor —
  schema choice now maps to runtime behaviour (cg | minres | gmres).
- **Damage model / coupling fail-closed validator** — `GTN` and `monolithic`
  raise `NotImplementedError` at `SimConfig` validation time instead of
  warning-then-silently-rerouting.
- **Demos** (`examples/fft/demos/`):
  - `01_elastic_pff_random_spheres/` — elastic + spall PFF, random sphere
    microstructure, YAML-driven, `run.py` ≈ 50 lines.
  - `02_constrained_damage/` — PDAS-VI constrained damage.
  Both demos emit non-zero stress, strain, and monotonic damage into a
  `.vti`/`.pvd` time series openable in ParaView.
- **`STUBS.md`** (`Sim_managers/strategies/STUBS.md`) — authoritative roadmap
  for deferred control modes (stress/mixed/displacement) and damage models
  (GTN, monolithic coupling).
- **`apps/tifft/docs/DOMAIN_MANAGER.md`** + **`PROVIDERS.md`** — architecture
  doc for the domain partitioning model and the override-provider contract.

#### Changed (tifft)

- `SimData.__init__` signature: `nphases` + `Constit` replaced by
  `domain_manager: MaterialDomainManager` + `materials: dict[int, constitutive_model]`.
  `Assign_phases` becomes a deprecated shim forwarding to
  `domain_manager.set_phases`.
- `SimManager._correction` moved to a dedicated `ti.FieldsBuilder`
  (finalized after `SimData`'s tree) — fixes dual-finalization Taichi
  SNode violation.
- `phi_solver.inner_method` now forwarded to `PDASVISolver.__init__`.
- Dead placeholder paths deleted: `_default_pff_operator_builder`,
  `_default_pff_rhs_builder`, `_default_pff_state_provider`,
  `_default_field_provider`, `_default_mech_step`, `placeholder_builder`,
  eager `inner_solver.finalize()` block.

#### Added (tiprpo — new workspace library, 2026-05-07)

- **`libs/tiprpo`** — shared pre+post-processing library (pure leaf,
  INV-DG-1). Consumed by `tifem`, `tifft`, future `tipf`/`tiMPM`.
  - `tiprpo.pre.microstructure.{generators, schema}` — `random_spheres`,
    `voxel_file` generators with Pydantic validators (volume-fraction bounds,
    `r_min ≤ r_max`, seed reproducibility).
  - `tiprpo.post.voxel.{vti_writer, vti_assembler, npz_writer}` — VTI/PVD
    serialisation with **cell-centered topology** (`nx+1, ny+1, nz+1`
    ImageData, cell_data); async binary dump → post-convert pipeline.
  - `tiprpo.post.mesh.{vtu_writer, vtu_assembler, spr_recovery}` — relocated
    from `tifem.IOPost` (no logic change).
  - `tiprpo.post.{output_manager, fast_dump, manifest, step_result}` —
    relocated from `tifem.IOPost`.

#### Added (ticonstit — 2026-05-07)

- `PureElastic` no-op plasticity wrapper (`Stress_models/PlasticityModels.py`)
  — satisfies the plasticity-model interface with a no-op return-mapping
  (zero plastic strain, identity tangent contribution). Registered as
  `MODEL_TABLE["Elastic"]` so `build_material_objects` routes YAML
  `type: Elastic` without the σ₀=1e15 `PowerLawSimp` sentinel.

#### Changed (tifem — 2026-05-07)

- `apps/tifem/src/tifem/Sim_managers/factories/material_factory.py`:
  `_translate_elastic_dict` shim and its `DeprecationWarning` retired;
  `type: Elastic` routes through `MODEL_TABLE["Elastic"] = PureElastic`.
- `apps/tifem/src/tifem/IOPost/__init__.py` re-exports `tiprpo.post.*` and
  `tiprpo.post.mesh.*` via a compatibility shim. Shim header pins removal to
  tifem release `0.7.0`.
- `apps/tifem/pyproject.toml` adds `tiprpo` as a workspace dependency.

### Removed (tifft_ux Phase 9 — task P9-2, 2026-05-09)

- `examples/fft/legacy/full_sim.py`, `examples/fft/legacy/constrained_damage_example.py`,
  and `examples/fft/legacy/README.md` deleted. The deprecation window
  documented in the legacy README has elapsed; the supported replacements
  are `examples/fft/demos/01_elastic_pff_random_spheres/` (replaces
  `full_sim.py`) and `examples/fft/demos/02_constrained_damage/` (replaces
  `constrained_damage_example.py`). Both demos are YAML-driven and route
  through `UnifiedSimManager.run()`.

### Deprecated (tifft_ux Phase 9 — deferral note)

- `tifem.IOPost` re-export shim **not yet removed**: tifem version is
  currently `0.4.0`, and the shim header pins removal to release `0.7.0`
  (see
  [`apps/tifem/src/tifem/IOPost/__init__.py`](./apps/tifem/src/tifem/IOPost/__init__.py)
  comment block from task P3-3). The shim continues to re-export
  `tiprpo.post.*` and `tiprpo.pre.mesh.*` symbols identity-preservingly.
  Removal will be cut by a follow-up task once tifem reaches `0.7.0`.

### tisolvers

#### Added

- `AdditiveSchwarzPreconditioner` — overlapping-block domain-decomposition
  preconditioner extracted into its own module (`tisolvers.linear.additive_schwarz`).
  Phase 1 delivers the validated constructor (10 parameters, 8 `ValueError`
  checks including overlap-cap at `block_shape//2`), `has_metric()`, and a
  `NotImplementedError` stub for `apply()`. Numerical kernels follow in
  phases 2–11.
  PR #152.

- `AdditiveSchwarzPreconditioner` Phase 2 — partition metadata.
  Adds `_build_partition_metadata` (Python-side `blocks_per_axis`, `num_blocks`,
  per-block `core_*` and `patch_*` ranges with the boundary-aware overlap
  contraction) and `_allocate_metadata_fields` (four `(num_blocks, 3)` `ti.i32`
  fields uploaded via `from_numpy` with size-1 padding on inactive trailing
  axes so kernels can dispatch on `ti.static(layout.ndim)` without
  special-casing). Plan task IDs P2-1..P2-4.

- `AdditiveSchwarzPreconditioner` Phase 3 — overlap counts and
  partition-of-unity weights. Three new `@ti.kernel`s
  (`_zero_overlap_count`, `_accumulate_overlap_count`, `_compute_overlap_weight`)
  produce two global fields shaped over `layout.dims`: `overlap_count` (count
  of patches covering each node) and `overlap_weight` (`1 / max(count, 1)`).
  Sum invariant: `Σ_s w_s(I) = 1` at every node — the foundation for weighted
  scatter. Plan task IDs P3-1..P3-2.

- `AdditiveSchwarzPreconditioner` Phase 4 — scalar identity apply path.
  `apply(z, r)` now executes for `layout.kind='scalar'` and
  `local_solver='identity'` in both `mode='weighted'` (atomic_add of
  `overlap_weight[I] * r[I]` per patch — collapses to `z == r` under PoU)
  and `mode='restricted'` (plain stores over disjoint core regions).
  Vector/matrix layouts and non-identity local solvers raise
  `NotImplementedError` until later phases. Plan task IDs P4-1..P4-2.

- `AdditiveSchwarzPreconditioner` Phase 5 — local-buffer infrastructure.
  Allocates three padded local buffers `local_r`, `local_u`, `local_tmp`
  with shape `(num_blocks, n0, n1, n2)` and trailing inactive axes of
  size 1. New kernels: `_extract_scalar` (two-phase: zero whole buffer,
  then fill actual patch entries with patch-relative local indices),
  `_scatter_scalar_weighted` (atomic_add over patch with `overlap_weight`),
  `_scatter_scalar_restricted` (plain stores over core, **using
  `patch_start` for local-buffer indexing even when iterating over
  `core_*` ranges**). `apply()` rerouted from direct global scatter to
  `extract → local solve → scatter`; `_local_solve_identity` is the
  substitution point for Phases 6 and 7. Plan task IDs P5-1..P5-4.

- `AdditiveSchwarzPreconditioner` Phase 6 — scalar diagonal local solver.
  New `set_diagonal(diag_field)` Python method (validates shape against
  `layout.dims`, stores by reference). New `_local_solve_scalar_diagonal`
  kernel computing `local_u = local_r / ti.max(diag, eps)` over actual
  patch extents using the same `ti.static(layout.ndim)` 3-branch dispatch.
  `apply()` dispatches on `local_solver in {'identity', 'diagonal'}`;
  missing diagonal raises `RuntimeError` at apply time, not at construction.
  Cross-check anchor: AS@`overlap=0` weighted matches `DiagonalPreconditioner`
  within `rtol=1e-12` (1D and 2D), bitwise-equal in practice. Identity
  regression guard (5 Phase-4 tests) remains green. Plan task IDs
  P6-1..P6-2.

### Added

- Monorepo scaffold per `MONOREPO_LAYOUT.md`: `libs/`, `apps/`, `bundles/`,
  `examples/`, `docs/`, `tools/`, `templates/`, and workspace-wide
  `pyproject.toml` owning shared dev/docs/notebooks groups and PyTorch
  index routing.
- `tools/check_dependency_graph.py` — enforces the libs→apps→bundles DAG at
  pre-commit / CI time. See its module docstring for the three rules (R1–R3)
  and the exit-code contract. Covered by 29 unit tests under
  `tools/tests/test_check_dependency_graph.py`.
- Workspace-root `[tool.pytest.ini_options].markers` vocabulary consolidated
  across both legacy `tifem` and `tifft` pytest configs: `slow`, `unit`,
  `integration`, `regression`, `e2e`, `gpu`, `gui`, `requires_display`,
  `requires_gmsh`, `requires_pyvista`, `requires_meshio`.

### demo_meshes (examples/fem, 2026-04-27)

Closes the FEM-demo mesh gap (demos without a mesh file).
PR #50.

#### Added

- **Mesh generator** (a gmsh script kept outside the published tree)
  that produces all 7 unique HEX8 meshes for the 9 demos under
  `examples/fem/demos/` in a single `uv run --with gmsh python ...` invocation
  (~30 s on Apple Silicon). Each generator is documented inline with its
  meshing strategy and resolution rationale.
- **Pure HEX8 meshes** committed alongside their demos at
  `examples/fem/demos/<NN_*>/meshes/<name>.{msh,inp}`:

  | Demo | Mesh | Strategy | hex |
  |---|---|---|---:|
  | 01 taylor_impact | `taylor_cylinder` | Octagon-based 12-block transfinite (reuses `apps/tifem/Data/Meshes/CylinderMesh.py`); n_radial=10, n_axial=60 | 57,348 |
  | 02 plate_with_hole | `plate_hole_quarter` | OCC rect-minus-disk + 1-layer extrude, blossom-full-quad | 123,186 |
  | 03 / 13 | `notched_bar` | Transfinite box + Miehe-style implicit notch (run.py injects `phi=1` on the band) | 2,500 |
  | 04 gtn_round_bar | `round_bar_quarter` | Quarter O-grid (3-block) extrude + radial node-warp for the circumferential notch (R=5 → r=2.5 mm) | 41,700 |
  | 05 quench_block | `block_eighth` | Transfinite cube, 17 nodes/edge | 4,096 |
  | 10 / 11 | `block` | Transfinite cube, 13 nodes/edge, union of all 7 BC sets including `outer_surface` for radiation | 1,728 |
  | 12 expdyn | `impact_bar` | Transfinite box (5×5×50 mm) | 5,000 |

  All `.inp` files verified with `meshio.read(...).cells` to contain only
  `quad` (face groups) and `hexahedron` blocks — no triangles, no wedges.

#### Changed

- All 9 demo `config.yaml` files now reference `meshes/<name>.inp` instead
  of `meshes/<name>.msh`. Reason: `meshio`'s gmsh writer encodes physical
  groups in `field_data` + `cell_data`, which `apps/tifem/.../Mesh_base.py`
  does not consume (it reads `cell_sets_dict` + `point_sets`). Abaqus `.inp`
  roundtrips both natively, so the generator writes both formats per demo
  and configs point at `.inp` for actual loading.

#### Fixed

- **gmsh `addPhysicalGroup(dim, tags, tag=0)` tag-mismatch.** Discovered
  while wiring up the converter: passing `tag=0` writes `field_data` with
  `tag=1` but the cells themselves carry `gmsh:physical=0`, causing the
  converter to match the wrong cells (`sym_x` quads got assigned to the
  volume "0" group instead of the hex cells). Resolved repo-wide in the
  generator by passing `tag=100` for every volume group; cells now
  correctly populate `cell_sets["0"]`.

#### Demo runtime status

Mesh-only blockers cleared for all 9 demos; the 4 demos with additional
upstream blockers (10, 11, 12, 13)
still need their respective `MechanicalPFIntegrator`, `Phi` allocator, and
`COUPLED.psi_drive` fixes (some unblocked by leftovers2 PR #28
P5-2 — re-verify after merge).
Smoke-test through `DomainManager` validation passed for demo 05 — 4096
elements, all checks pass before Taichi JIT compilation.

---

## Per-package changes

The sections below describe each member package's delta from its legacy
upstream repo. Versions are the monorepo's starting point — the first wheel
uploaded to devpi will carry these numbers.

### `libs/ticonstit` — 0.2.0 (unreleased)

Ported from the archived `tiConstit` repo.

#### Added

- Packaged under the `ticonstit` distribution name (lowercase, matching the
  NumerixWeave distribution convention).
- Self-contained `[project]` metadata and uv build-backend configuration.

#### Changed

- **BREAKING: import-name rename.** `from constitutive_laws import X` →
  `from ticonstit import X`. All sub-packages (`PFF`, `EOS`, `Stress_models`,
  `Thermal`, `HyperElastic`, `Mat_Obj_builder`, `MechBase`, `EVP_Uni`,
  `utils`) preserve their internal names — only the top-level package
  changed. Downstream consumers (`tifem`, `tifft`) updated in lockstep.
- Runtime deps pared to the minimal set per MONOREPO_LAYOUT §3: `taichi`,
  `numpy`, `scipy`, `sympy`, `pandas`, `pyyaml`. Tooling deps (mkdocs,
  ipykernel, pymdown-extensions) moved to workspace-root
  `[dependency-groups]`.

#### Removed

- Legacy `[dependency-groups].dev`, `[tool.pytest.ini_options]`,
  `[tool.ruff.lint]` — moved to workspace root.
- Built mkdocs `site/` directory.

#### Fixed (leftovers1, 2026-04-25)

- **`decomposition_adapter.psi_drive` signature fix** (leftovers1 Phase 2):
  five `@ti.func` shims (`ASB.psi_drive`, `SPALL.psi_drive`,
  `COUPLED.psi_drive` dev/vol+ branches, `COUPLED.psi_drive_asb`,
  `COUPLED.psi_drive_spall`) were calling the underlying
  `StrainEnergyDecomposition` 2-arg methods with 3 positional args —
  a `TaichiCompilationError` waiting to happen. Public
  `psi_drive(K, mu, state, J, history)` signature **unchanged** for callers.
  Locked in by 5 numerical-correctness tests at
  [test_decomposition_adapter.py](./libs/ticonstit/tests/test_decomposition_adapter.py)
  + 2 binding-path tests in
  [test_UniPF_Frac.py::TestPsiDriveBinding](./libs/ticonstit/tests/test_UniPF_Frac.py).

- **Taichi 1.7.4 compat:** `.outer(...)` → `.outer_product(...)` migration
  across `ElastoViscoPlastic_Single`, `ElastoViscoPlastic_multi`, `EVP_Uni`
  (24 sites). Restored demo canary from 1/4 → 4/4 passed.

- Shared `steel_probes` fixture consolidated into
  [`libs/ticonstit/tests/conftest.py`](./libs/ticonstit/tests/conftest.py)
  (de-duplicated K/μ/stress/strain probes across P2-2 + P2-3 test files).

---

### leftovers2 (libs/ticonstit, 2026-04-26)

Resolves `bug_003` from the
`/ultrareview` of leftovers1 PR #20 (leftovers2 Phase 5, verified
end-to-end in Phase 6).

#### Fixed

- **BREAKING (numerical):** `StrainEnergyDecomposition.deviatoric_energy_from_stress`
  off-by-μ at
  [`libs/ticonstit/src/ticonstit/PFF/SEdecomposition.py:193`](./libs/ticonstit/src/ticonstit/PFF/SEdecomposition.py).
  Divisor changed from `/(4.0 * mu * mu)` to `/(4.0 * mu)` per the
  sympy-verified canonical derivation `ψ_dev = μ·(ε':ε') = σ':σ'/(4μ)`. Any
  external consumer of `deviatoric_energy_from_stress` returning a value
  will see results **larger by a factor of μ** (e.g., ~3·10¹⁰× for steel-like
  materials with μ=30 GPa). Demo canary 4/4 PASS, 0 xfail post-fix
  (PYTHONHASHSEED=0 + PYTHONHASHSEED=random both bit-identical). Docstring
  rewritten with the three-line derivation and units `Pa = J/m³` explicit.
  Review finding `bug_003` of 2026-04-25; the formula was adjudicated with
  a survey of external consumers.

#### Added

- New regression guard
  [`libs/ticonstit/tests/test_se_formula_consistency.py`](./libs/ticonstit/tests/test_se_formula_consistency.py)
  — 4-state parametrized bijection test (pure shear, hydrostatic, biaxial
  deviatoric, seeded random full-tensor) asserting
  `deviatoric_energy(μ, ε) == deviatoric_energy_from_stress(μ, σ)` for
  σ = 2μ·ε at rtol=1e-12 on CPU f64. Authored against pre-P5-2 code per
  the plan-mandated fail-then-pass authoring sequence; gate-A FAIL with
  magnitude ratio = μ recorded in the git history at commit `3cd059b`,
  gate-C PASS at commit `3f96486`. The fail-then-pass arc is the
  load-bearing evidence the formula correction works.

#### Resolved

- `bug_003` from the 2026-04-25 review
  ✅ closed by Phase 5 (commits `3cd059b` + `3f96486` + `563afeb`).

---

### `libs/tiprpo` — 0.2.0 Alpha

New workspace member created in Phase 0.7a of the tifft UX work.
Plan rationale: shared pre/post-processing surface (mesh + voxel) across
`tifem`, `tifft`, and `tipf`. Pure leaf per `INV-DG-1` — runtime deps are
`numpy`, `pydantic`, `taichi`, `pyvista`, `vtk`, and `scipy` (no internal
workspace deps), with optional `viz` [plotly — vtk itself is already a
runtime dep, retained here as a compat shim], `ml` [torch], `mesh`
[meshio], and `notebooks` [ipykernel] extras. Graduated `0.1.0` Pre-Alpha →
`0.2.0` Alpha — see the top-of-file
"tiprpo 0.2.0 Alpha
graduation" entry for the full graduation changeset.

#### Changed (P1-3)

- Plotly PF-CZM diagnostics and PyTorch ComBoNormal helpers are now optional:
  install `tiprpo[viz]` for Plotly diagnostics or `tiprpo[ml]` for Torch.
  The base `tiprpo` import no longer imports either heavy dependency.

#### Added (P3-1)

- Workspace member skeleton: `libs/tiprpo/pyproject.toml`,
  `src/tiprpo/{__init__, pre/__init__, post/__init__}.py`,
  `tests/{__init__, conftest, test_smoke}.py`.
- 4 P3-1 plan-gate tests (`tests/plan_tests/tifft_ux/test_P3_1.py`)
  asserting INV-DG-1 leaf status + import resolvability.
- `conftest.py` with a temporary `sys.path` shim that auto-expires once
  P3-4 wires the workspace.

#### Completed (Phase 3 follow-ups, `tifft_ux` plan)

- P3-2: relocated `tifem.IOPost.{Output, Output_New, vtu_writer,
  mesh_topology, quadrature_table, spr_recovery, AssembleVTU}` into
  `tiprpo.{post.*, pre.mesh.*}` (pure rename, no logic change).
- P3-3: thin re-export shim in `tifem.IOPost.__init__`.
- P3-4: registered `tiprpo` in root `[tool.uv.workspace]` + `[tool.uv.sources]`
  and added to `apps/tifem/pyproject.toml` runtime deps (now also
  `apps/tifft`, `apps/tipf` per the `tiprpo_graduation` plan, pinned
  `>=0.2.0`).
- P3-5: dep-graph checker auto-discovery audit + `pre-tiprpo-extraction`
  rollback tag.

---

### `libs/tisolvers` — 0.1.0 (unreleased)

Ported from the archived `tiSolvers` repo.

#### Added

- Packaged under the `tisolvers` distribution name. Exposes three solver
  families as subpackages: `tisolvers.linear`, `tisolvers.nonlinear`,
  `tisolvers.damage`.

#### Changed

- Runtime deps pared to `taichi`, `numpy`, `scipy`, `sympy` per §3. All
  mkdocs / pytest / ruff tooling moved to workspace-root groups.

#### Removed

- Legacy `[dependency-groups].dev` and workspace-wide tool config — now at
  the root.
- Built mkdocs `site/` directory.
- Legacy review artefacts (`repo-review.md`, `taichi-interface-review.md`,
  `ruff_fmt.diff`, `ruff_reviewed.md`).

#### Added (leftovers1, 2026-04-25)

- **`FISTASolver.solve()` Lipschitz floor clamp + `lipschitz_clamped` diagnostic**
  (leftovers1 Phase 3): host-side
  guard at `libs/tisolvers/src/tisolvers/damage/fista.py:237-242` clamps the
  estimated Lipschitz constant to `L_FLOOR = 1e-12` (f64) / `1e-6` (f32) when
  the operator's spectral radius collapses to zero. New `"lipschitz_clamped":
  bool` key in the result dict — strictly additive; public `solve()`
  signature unchanged. Lets callers skip a downstream `try/except
  ZeroDivisionError` workaround. `HybridDamageSolver` propagates the flag
  per-call (OR-fold across multi-FISTA stages).
  Locked in by 2 unit tests at
  [`libs/tisolvers/tests/plan_tests/test_P3-3.py`](./libs/tisolvers/tests/plan_tests/test_P3-3.py)
  (zero-operator + nonzero-sanity, CPU f64).

---

### `apps/tifem` — 0.4.0 (unreleased)

Ported from the archived private TiFEM repository.

#### Added

- Six `[project.optional-dependencies]` extras carved out of the legacy flat
  runtime dependency dump, per MONOREPO_LAYOUT §3:
  - `mesh` — `pygmsh`, `gmsh`
  - `viz` — `pyvista`, `plotly`, `scienceplots`
  - `ml` — `torch`, `torchvision`, `torchaudio`, `lightning`,
    `torch_geometric`, `pyro-ppl`, `mlx*` (darwin only)
  - `gui` — `panel`, `hvplot`, `holoviews[recommended]`, `lumen[ai-openai]`,
    `param`, `colorcet`, `watchfiles`, `trame`, `trame-vuetify`, `trame-vtk`,
    `python-multipart`, `fastapi`, `uvicorn[standard]`, `jinja2`
  - `notebooks` — `ipykernel`
  - `full` — composes `tifem[mesh,viz,ml,gui,notebooks]`
- Per-package ruff `per-file-ignores` for Taichi / scientific-idiom Greek
  letters in `Elements/`, `Time_integration/`, `bc_loads/radiation.py`,
  `FE_integrators/`, `__init__.py`, and for `B011`/`S101` under `tests/`.

#### Changed

- Import chain updated to the new `ticonstit` name (see above).
- Minimum install (`tifem` core) is now ~500 MB instead of legacy's ~4 GB
  because torch / pyvista / panel / trame / gmsh moved to extras.

#### Removed

- `thirdparty/` subtrees (`thirdparty/tisolvers`, `thirdparty/ticonstit`) —
  both are workspace members now, resolved via `[tool.uv.sources]` at the
  root. The `[tool.uv.sources]` redirects pointing at `thirdparty/*`
  dropped with them.
- `src/tifem_gui/` — legacy desktop-shell adapter, removed upstream.
- `src/tifem_panel/` — Panel-based frontend, out of scope for the current
  monorepo plan.
- `src/tifem_frontend_models/` — shared frontend contract models, dropped
  with `tifem_panel`.
- `schemas/` — Pydantic schema artefacts, to be regenerated fresh.
- `[tool.uv.index]` PyTorch block — now declared once at workspace root.
- `[tool.coverage.*]` blocks — workspace-root config.
- Legacy `dependency-groups` (`dev`, `docs`, `gui`, `api`) — merged into
  extras or moved to workspace-root dev group.

#### Fixed (leftovers1, 2026-04-25)

- **Removed `_pf_base.py` `.decomp.decomp.*` workaround**
  (leftovers1 Phase 4a). Previously
  reached around the buggy `psi_drive` shim via a 3-node attribute chain
  (`pf_adapter.decomp.decomp.deviatoric_energy_from_stress(...)`); now calls
  `pf_adapter.psi_drive(K, mu, state, 1.0, Hold)` directly inside `PF_R` and
  `PF_K` Gauss-point loops (Option 4a-i, helpers fully removed). Two
  `@ti.func` wrapper helpers deleted; algebraic bit-parity preserved via
  `J=1.0`.

- **Removed `_pf_helper.py` `try/except ZeroDivisionError`**
  (leftovers1 Phase 4b). The
  silent-swallow workaround is dead now that FISTA self-heals via the
  `L_FLOOR` clamp. Replaced with `result =
  damage_solver.solve(sim.Phi, sim.Phi0, verbose=0)` + `logger.debug` gated
  on `result.get("lipschitz_clamped", False)`. The `Phi` cold-start seed
  block retained as a documented convergence optimization (no longer a
  correctness requirement).

- **Permanent `ast` regression guards** at
  [`apps/tifem/tests/plan_tests/test_pf_base_no_workaround.py`](./apps/tifem/tests/plan_tests/test_pf_base_no_workaround.py):
  pure stdlib `ast.walk` checks (<0.2s) that fail loudly if any future PR
  reintroduces the `.decomp.decomp.*` chain or the `except ZeroDivisionError`
  handler. Failure messages cite the upstream fix commits and link back to
  `leftovers1.md`.

- **Force_phi / KPF parity tests** at
  [`apps/tifem/tests/FE_integrators/test_pf_base_parity.py`](./apps/tifem/tests/FE_integrators/test_pf_base_parity.py)
  — 4 formula-chain parity tests at `rtol=1e-10` (CPU f64) covering ASB-only,
  SPALL-only, COUPLED Force_phi + COUPLED KPF FD-Jacobian.

- **Staggered thermal harmonization** (leftovers1 Phase 5):
  replaced the `Residual_T.to_numpy() → -r → from_numpy` round-trip in
  `staggered._solve_thermal` and `thermal._implicit_step` with in-place
  Taichi negation via the existing `tifem.utils.field_ops.negate_field`
  helper (no new kernel needed). Same path: `_implicit_step` now passes
  `x=sim.Temperature` explicitly to `assemble_residual` to satisfy the
  `ThermalOperatorPartial` adapter contract at
  `fe_operators/adapters.py:138-148`. IEEE-754 bit-parity proven via
  `np.array_equal` in
  [`apps/tifem/tests/plan_tests/test_P5-3_thermal_harmonization.py`](./apps/tifem/tests/plan_tests/test_P5-3_thermal_harmonization.py).

- **Mock fidelity:** `_make_mock_operator` in
  [`apps/tifem/tests/test_unified_sub_solvers.py`](./apps/tifem/tests/test_unified_sub_solvers.py)
  param names renamed from `u_field/sim/out_field` to `x/state/out_r` to
  match the real `ThermalOperatorPartial.assemble_residual` interface — net
  test-fidelity improvement (mocks should mimic real signatures).

---

### leftovers2 (apps/tifem, 2026-04-26)

Resolves `bug_001`, `bug_002`, `bug_004`, and `bug_006` from the
`/ultrareview` of leftovers1 PR #20,
plus two sibling gaps surfaced by plan-review v2 (Gap A delete pr350
test; Gap C three-state AST guard), in leftovers2 Phases 2-4, verified
end-to-end in Phase 6.

#### Removed

- `apps/tifem/tests/plan_tests/april_fix/test_P4_3_volumetric_energy_accessor.py`
  — april_fix P4-3 plan was retired by leftovers1 §Phase 4a (commit
  `3f3d34e` removed the `_volumetric_energy_from_strain` helper). The
  test asserted `helper MUST exist`, which is the **opposite** of what
  the new authoritative AST guard
  [`apps/tifem/tests/plan_tests/test_pf_base_no_workaround.py`](./apps/tifem/tests/plan_tests/test_pf_base_no_workaround.py)
  asserts. `bug_004` resolution; commit `16e052c` (Phase 2 P2-1).
- `apps/tifem/tests/plan_tests/pr350/test_deviatoric_energy_accessor.py`
  — pr350 P2-4 plan was retired by leftovers1 §Phase 4a. The 22 references
  in the file were AST-shape assertions that both the
  `PF_ASB.decomp.decomp.*` chain AND the `_deviatoric_energy_from_stress`
  accessor exist; both were removed. Plan-review v2 Gap A; commit
  `16e052c` (Phase 2 P2-2).

#### Fixed

- **`bug_001`** module-scoped `taichi_env` fixture leak at
  [`apps/tifem/tests/FE_integrators/test_pf_base_parity.py:77-89`](./apps/tifem/tests/FE_integrators/test_pf_base_parity.py).
  Post-yield block now ends with
  `ti.reset(); ti.init(default_fp=ti.f64, arch=ti.cpu)` per the Cohesive
  canonical pattern, restoring session defaults so subsequent test
  modules don't see an uninitialised Taichi runtime. Fixture docstring
  cites the canonical pattern at
  [`test_element_class_Cohesive.py:27-39`](./apps/tifem/tests/test_element_class_Cohesive.py)
  and the explicit anti-pattern warning at
  [`test_multi_material_pf_numerical.py:72-77`](./apps/tifem/tests/plan_tests/april_fix/test_multi_material_pf_numerical.py).
  Commit `7b8fa92` (Phase 3 P3-1).
- **`bug_002`** + gemini-code-assist scope expansion: 3 thermal-path
  `state=None` sites at
  [`apps/tifem/src/tifem/Sim_managers/strategies/staggered.py:293,294,300`](./apps/tifem/src/tifem/Sim_managers/strategies/staggered.py)
  symmetrised to `state=sim`. Mirrors leftovers1 P5-2 in
  `sub_solvers/thermal.py:160-175` (which symmetrised every state-passing
  in `_implicit_step`). Without this widening, two latent
  `AttributeError` traps would have remained in the same `_solve_thermal`
  function. Demo 11 canary stable post-edit. Commit `9e1f87f`
  (Phase 4 P4-1).
- **`bug_006`** mock `_apply_A` kwarg drift at
  [`apps/tifem/tests/test_unified_sub_solvers.py:121`](./apps/tifem/tests/test_unified_sub_solvers.py)
  — renamed `out` → `out_y` to mirror the 7 production `apply_A`
  implementations across `apps/tifem/src/tifem/fe_operators/`. No runtime
  behavior change (current callers positional); future kwarg-form callers
  no longer trip on the mock. Commit `9e1f87f` (Phase 4 P4-2).
- **Parity test second oracle.** `test_pf_base_force_phi_parity_asb_only`
  in [`test_pf_base_parity.py`](./apps/tifem/tests/FE_integrators/test_pf_base_parity.py)
  now carries an independent strain-form bijection assertion alongside
  the existing parity check. Catches a future regression in
  `deviatoric_energy_from_stress` independently. Commit `563afeb`
  (Phase 5 P5-4 KEPT BY CONSTRUCTION verdict).

#### Added

- New permanent regression guard
  [`apps/tifem/tests/plan_tests/test_taichi_fixture_conventions.py`](./apps/tifem/tests/plan_tests/test_taichi_fixture_conventions.py)
  — three-state AST guard classifying every fixture named `taichi_env`
  into one of three legitimate patterns: (a) module-scoped + init+restore
  (Cohesive), (b) module-scoped + no-touch (`test_EVP_Uni.py:18-22`),
  (c) function-scoped + autouse=True. FAILS only the historical
  anti-pattern (init pre-yield + bare `ti.reset()` post-yield). Mandated
  18-line module docstring per plan §4 P3-2 (commit `7b49e01`) becomes
  the durable convention reference after the plan retires.
  Plan-review v2 Gap C; commit `d2c7f42` (Phase 3 P3-2).

#### Resolved

- `bug_001`, `bug_002`, `bug_004`, `bug_006` from
  the 2026-04-25 review
  — all four ✅ closed by leftovers2 Phases 2-4.
- Plan-review v2 Gap A (delete `pr350/test_deviatoric_energy_accessor.py`)
  ✅ closed (commit `16e052c`).
- Plan-review v2 Gap C (three-state AST guard) ✅ closed (commit `d2c7f42`).

---

### `apps/tifft` — 0.1.0 (unreleased)

Ported from the archived `tiFFT` repo.

#### Added

- Five `[project.optional-dependencies]` extras per §3: `mesh`, `viz`, `ml`,
  `notebooks`, `full`. No `gui` extra — `tifft` currently ships no
  Panel/Trame frontend.
- `mlx>=0.18` / `mlx-graphs` / `mlx-data` (darwin only) in the `ml` extra
  for parity with `tifem`'s `ml` extra; legacy tifft had these in the flat
  runtime dump.
- `torch>=2.6.0` promoted to **core** runtime dependency (not an extra).
  `tifft.Math.fft_pytorch` is the production FFT backend on CUDA / Apple
  Metal, with the Taichi `ti.f64` implementation acting as the validation
  reference — shipping `tifft` without torch would leave the production
  backend unreachable. The remainder of the torch ecosystem (torchvision,
  torchaudio, lightning, torch_geometric, pyro-ppl) stays in `ml`.

#### Changed

- Import chain updated to the new `ticonstit` name.
- `Examples/` moved to workspace-level `examples/fft/` (lowercased).
- Same ~500 MB vs ~4 GB reduction as `tifem` by moving heavy stacks to
  extras.

#### Removed

- `src/tifft/Solvers/` and `src/tifft/Constit/` — vendored subtrees replaced
  by the workspace members `libs/tisolvers` and `libs/ticonstit`. The
  `[tool.uv.sources]` redirects pointing at `src/tifft/{Solvers,Constit}`
  dropped with them.
- `src/tifft/tryouts/` — sandbox scratch, not part of the library surface.
- Legacy flat dependency dump including `mkdocs*`, `pymdown-extensions`,
  `mkdocs-minify-plugin` — moved to workspace-root `docs` group.
- `TISOLVERS_IMPLEMENTATION_CHECKLIST.md`, `TISOLVERS_SUBMODULE_PLAN.md` —
  one-shot migration notes superseded by `MONOREPO_LAYOUT.md`.
- Understand DB (`tiFFT.und/`) and 13 MB ripgrep dump (`tiFFT.txt`).

#### Added — `tifft_ux` Phase 6 (factory layer, 2026-05-07)

8 thin-adapter factories landed under
`apps/tifft/src/tifft/Sim_managers/factories/`, translating the typed
Phase 5 pydantic config sections into concrete runtime objects (tifft UX
Phase 2). The public surface:

- **`GridFactory`** — `GridConfig → GridMetadata` (broadcasts scalar
  spacing to a 3-tuple).
- **`FFTBackendFactory`** — `FFTSolverConfig → FFTBackend` wrapper
  exposing uniform `forward / backward` over Taichi-f64 and PyTorch
  backends. Replaces the F7 import-time hardcode in `SimData.py`.
  PyTorch remains the default per plan A.3 risk register.
- **`OperatorFactory`** — `(FFTSolverConfig, GridMetadata, nphases) →
  GOps`, mapping lowercase scheme strings to the legacy TitleCase
  discriminator. `Lap_freq` is threaded through `GOps.__init__` to
  `Frequencies(freq2=...)`. Anisotropic grids raise
  `NotImplementedError` (deferred to Phase 7).
- **`SolverFactory`** — three entry points
  (`build_mechanical / build_damage / build_inner`) covering CG / PCG /
  BiCGSTAB / GMRES / MINRES / FISTA / PDAS-CG / PDAS-VI / hybrid via
  `tisolvers`. Returns `SolverBundle(solver, kind, precond_choice,
  solve_kwargs)`; preconditioner instantiation deferred to the strategy
  layer (needs an assembled `diag_field`).
- **`MicrostructureFactory`** — `MicrostructureConfig → np.ndarray`
  dispatching to `tiprpo.pre.microstructure.generators.{random_spheres,
  voxel_file}`; identity-preservation contract on `MicrostructureConfig`
  honoured.
- **`OutputFactory`** — `OutputConfig → TifftOutputManager` with the
  **F9 mitigation** (only `mkdir(parents=True, exist_ok=True)`; legacy
  `delete_files=True` semantic dropped) and the **F21 voxel/mesh
  split** (`format='vti'` → `tiprpo.post.voxel.vti_writer`,
  `'npz'` → `npz_writer`, `'vtu'` rejected at the FFT factory).
- **`MaterialFactory`** — bridges `list[MaterialConfig]` to
  `ticonstit.Mat_Obj_builder.build_material_objects`. Plan B.7
  bulk-shear `{K, G}` Elastic blocks converted to `{E, nu}` for
  `ElasticIsotropic`; `'model: isotropic'` injected; `type: Elastic`
  exercises `MODEL_TABLE['Elastic'] → PureElastic` (P2-2 integration
  sentinel).
- **`StrategyFactory`** — `SimConfig → StrainControlledStrategyPlaceholder`
  for `loading.control == 'strain'`; raises `NotImplementedError`
  pointing to
  `apps/tifft/src/tifft/Sim_managers/strategies/STUBS.md` (removed since)
  for the stress / mixed / displacement stub modes. P7-2 will replace
  the placeholder with a live `MacroStrainStrategy`.
- **`apps/tifft/src/tifft/Sim_managers/strategies/STUBS.md`** — new
  deferred-mode roadmap referenced by both the `LoadingConfig` schema
  comment (Phase 5 P5-3) and the `StrategyFactory` error message
  (P6-8).

#### Changed — `tifft_ux` Phase 6

- `apps/tifft/src/tifft/Operators/GOps.py` — `__init__` gained an
  optional `Lap_freq=None` kwarg threaded to `Frequencies(freq2=...)`;
  `gops.laplacian_scheme` is now set natively rather than as a
  post-construction attribute. Backwards-compatible: omitting
  `Lap_freq` keeps the legacy "Laplacian uses the strain scheme"
  behaviour.

#### Tests — `tifft_ux` Phase 6

8 new unit-test files under `apps/tifft/tests/` covering the factories
(43 test functions, 48 cases with parametrize expansion, 100 % pass).
Phase 6 combined gate:
`uv run pytest apps/tifft/tests libs/tiprpo/tests` →
**346 passed / 7 skipped** in 234 s. Dep-graph check clean (9 members,
0 violations).

---

### `apps/tipf` — 0.1.0 (unreleased, Alpha)

Graduated from placeholder/scaffold status to an Alpha app member with a
maintained source tree, member docs, tiered tests, and PF examples.

#### Added

- `docs/apps/tipf/` member docs covering config schema, model registry,
  strategy/integrator choices, mechanical coupling, debug tools, and
  verification/data-artifact conventions.
- `examples/pf/README.md` plus `examples/pf/legacy_analysis/README.md`;
  historical one-off analysis scripts and the archived spreadsheet moved out
  of the PF examples root with provenance.
- `tools/tests/test_run_all_demos_discovery.py` covering the PF demo slots
  registered in the demo runner (alternate-config variant, demo-03 scaffold
  contract, handoff pipeline, `legacy_analysis/` exclusion).
- `apps/tipf/tests/regression/test_explicit_fd_strategy_trajectory.py`
  pinning the `ExplicitFDStrategy` trajectory bit-identically
  (`rtol=1e-12`) to the legacy `MultiphaseKKS.Execute()` kernel sequence.

#### Changed

- `apps/tipf/pyproject.toml` version bumped to `0.1.0` with classifier
  `Development Status :: 3 - Alpha`.
- Core dependencies now explicitly include `ticonstit>=0.6.0`, `tisolvers`,
  and `tiprpo`: `tipf` consumes `ticonstit` KKS/anisotropy APIs,
  `tisolvers` IMEX/implicit solver adapters, and `tiprpo`
  schema/output/handoff APIs.
- `tools/run_all_demos.py` now enumerates PF demo slots, including the
  BinaryAllenCahn 01a config variant and the PF-to-FFT elasticity handoff
  workflow. Demo 03 remains an honest scaffold and is smoke-covered by its
  expected `NotImplementedError` guard.

#### Fixed

- `imex_fd` now propagates `binary_allen_cahn`'s uniform boundary policy into
  the 2-D matrix-free Laplacian and comparison energy, adding homogeneous
  Neumann support while preserving periodic defaults. Three-dimensional
  Neumann and vector-valued multiphase-KKS IMEX remain explicit capability
  boundaries (#669).

---

### `bundles/numerixweave-fem`, `bundles/numerixweave-fft`, `bundles/numerixweave-pf` — 2026.04.0

Student-facing meta-packages. Zero code, just pinned dependency sets matching
the three supported workflows. Released on CalVer. The initial `2026.04.0`
tag will be cut once all upstream members are green on CI.

---

## Migration notes

- **Git history.** Per MONOREPO_LAYOUT §0 and §8, the four legacy upstream
  repos (`tiConstit`, `tiSolvers`, the private TiFEM repository, `tiFFT`) were archived
  read-only on GitHub rather than subtree-merged. Their commit histories
  remain accessible at their archived URLs for provenance; the NumerixWeave
  monorepo starts fresh at `bc04127` with no back-chain.
- **Legacy per-package changelogs.** Dropped as part of the fresh-start
  migration. This `CHANGELOG.md` supersedes the four legacy `CHANGELOG.md` /
  release-notes files in the upstream repos. Nothing of substantive
  user-facing value was lost — the legacy changelogs primarily tracked
  internal refactors and pre-v0.x scaffold churn from before the
  consolidation plan was adopted.
- **Authorship.** Preserved via `authors` metadata in each member's
  `pyproject.toml`. The `co-authored-by` trailers on the initial monorepo
  commits attribute the port work to their automation sources.
- **Version bumps.** `ticonstit` gets the only pre-merge version bump
  (0.1.0 → 0.2.0) because the import-name rename is a hard breaking change.
  The other three members keep their legacy version numbers
  (`tisolvers==0.1.0`, `tifem==0.4.0`, `tifft==0.1.0`) because their public
  import surface and API shape are unchanged by the move.
