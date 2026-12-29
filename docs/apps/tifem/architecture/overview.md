# tifem Architecture Overview

`tifem` is organized around a configuration-driven finite-element runtime. The
active path begins with `SimConfig`, enters `UnifiedSimManager`, and then
assembles mesh, elements, fields, materials, boundary conditions, operators,
solvers, and solve strategies.

Material density and specific heat are first-class on each material card as
`Physical: {rho, cp, taylor_quinney}` (see `MaterialConfig` in
`Sim_managers/config/schema.py`). Constitutive blocks may still declare the
legacy mirrors (`Elastic.rho`, `EOS.rho0`, `Thermal.specific_heat`);
reconciliation seeds `Physical` from those mirrors so unmigrated demos keep
loading. Dynamic mass / CFL and plastic-work heating read `Physical` after
that pass. This is a **tifem-only** schema surface — `tifft` / `tipf` do not
accept a `Physical` block.

Every boundary load (`traction`, `body_force`, `pressure`, `heat_flux`, `radiation`) acts on a
named node set of the mesh. `traction` and `body_force` apply the authored vector once per
listed node, with no element integration; `pressure`, `heat_flux` and `radiation` act on the
complete HEX8 faces of the set. The whole-body aliases `all`, `all_nodes` and `*`, which
Dirichlet conditions and initial velocities accept, are refused on loads by the schema
(whole-body loads are not supported yet), and every load builder resolves its region through
`bc_factory.resolve_load_nodes`, which refuses the aliases and an empty or missing node set.
A traction or body force on such a region used to be dropped without a message.

```mermaid
flowchart TD
  Config["YAML / SimConfig"] --> Manager["UnifiedSimManager"]
  Manager --> Mesh["MeshFactory + DomainManager"]
  Manager --> Fields["FieldAllocator"]
  Manager --> Components["ComponentFactory"]
  Components --> Material["MaterialFactory -> ticonstit"]
  Components --> Solver["SolverFactory -> tisolvers"]
  Components --> Operator["FEOperatorFactory + FE_integrators"]
  Components --> BC["BCContextFactory + bc_loads"]
  Components --> Strategy["SolveStrategyOrchestrator"]
  Strategy --> Output["OutputManager / FastDump"]
  Output --> VTU["tifem-to-vtu"]
```

The source package held 197 Python files on 2026-11-23. The largest active
subsystem is `Sim_managers`, which owns config schemas, field allocation,
factories, strategies, sub-solvers, and the unified manager. See
[../document.md](../document.md#4-module-inventory) for the source-derived
module table.

## Element ownership

`DomainManager` partitions bulk elements into contiguous ranges with the same
element type, material-list index, and physics flags. Bindings resolve that index
to the card's stable material ID and concrete constitutive object. With permutation enabled, it
groups each key into one domain and can Morton-sort elements within that
domain. With permutation disabled, each domain is a maximal run in original
mesh order, so a key can occur in several domains. Node numbering stays global
in either mode. Use `get_domains_by_key` to retrieve every matching run.
`get_domain_by_key` raises `ValueError` when several runs match.

The normal manager exposes `optimization.enable_permutation` and
`optimization.enable_morton_sort`, both defaulting to `true`. Disabling
permutation also disables Morton sorting. Both orders reach the compact thermal and
phase-field storage and the sparse assembly. The other element loops run in the order
of the mesh file, so a mesh with scattered element numbers gains from being renumbered
before the run. Persistent homogeneous element fields remain in original mesh order; binding views distinguish original, permuted,
and per-type indices explicitly.

`mesh.element_type: mesh` selects one of two disconnected bulk pairs from the
mesh blocks. Set `mesh.integration: full` for HEX8/TET4 or HEX20/TET10. HEX8
uses eight stiffness points and mesh-selected HEX20 uses 27. TET4 and TET10
use their standard one- and four-point rules. Homogeneous HEX20 uses eight
stiffness points and 27 mass points.

Both mixed pairs support one or two isotropic elastic material cards.
The HEX8/TET4 pair also supports one or two isotropic J2 PowerLawModel
cards with common Young's modulus and Poisson ratio. Both pairs use global
f64 small-strain quasi-static Newton mechanics with any Krylov method and
identity or diagonal preconditioning; each block owns its own tangent rows, so
block-Jacobi and multigrid preconditioning are refused. Every node must belong to a bulk cell. The two
types must have disjoint node IDs, and prescribed displacement regions must
resolve to nonempty node sets before allocation. For the quadratic pair,
startup validates finite positive reference Jacobian determinants at the
selected quadrature points. CPU fixture evidence covers straight-sided
affine cells. Nodal `traction` and `body_force` loads are accepted on both
pairs and on the PowerLaw route: each applies its authored vector once per
listed node of a named node set, with no element integration, so it does not
depend on which element type owns the node. A load region must resolve to a
nonempty named node set before allocation. `pressure` (explicit follower load
on HEX8 faces) and the heat loads are refused. Other mixed pairs, cross-type
interfaces and coupled physics are outside this route.

Nodal displacement, force, diagonal and solver workspaces are shared. Each type
owns connectivity, quadrature and GP state with its original element IDs.
Each type–material pair uses its own owner map. A material card supplies the same
constitutive object to both element types. Same-family shared nodes receive the
sum of the incident element contributions. Mixed PowerLaw keeps its
plastic strain, plastic strain rate and adiabatic temperature histories
inside each type block. The two blocks share the quasi-static unit
constitutive pseudo-time and the failure status of each concrete material.

Rollback restores the shared fields and every type block on-device. Checkpoint
v2 records the type-specific geometry and state plus resolved boundary membership;
restore validates that identity before loading across changed traversal and
material-card orders.
NPZ displacement stays in global node order. Requested stress and strain are
written as `stress_<type>` and `strain_<type>` for each present type,
accompanied by `element_ids_<type>`. The type suffixes are `hex8`,
`tet4`, `hex20` and `tet10`. Requested PowerLaw PEEQ is written as
`peeq_hex8` and `peeq_tet4`. The IDs identify the original mesh rows
of each GP array, whose quadrature count comes from its element type.

`optimization.field_allocation` is resolved before production allocation.
`global` keeps every field on every element in original order. When only some
elements own a scope, `adaptive` (the default) stores that scope on its owners
if the route supports it and keeps the global layout otherwise; `compact` does
the same but raises, with the reason, when the route does not. The threshold
`compact_threshold` plays no part in that choice. Today the plastic state can be
stored on part of the mesh: isotropic `Elastic` cards beside PowerLaw and
Johnson–Cook cards on the grouped rate-form route, f64, full 3D HEX8 or 3D
HEX20, small strain or total Lagrangian, explicit dynamics, quasi-static or
implicit dynamics. HEX20 keeps its state on the 2x2x2 stress points, as HEX8
does, and its explicit mass is the HRZ lump on the 27-point rule. The thermal PDE, eigenstrains, element dumps, damage and
other plastic card types keep the global layout.

When every element owns the plastic state, `adaptive` resolves from
active-physics support and the configured threshold and falls back to `global`
where compact storage is not supported. An explicit `compact` request then
requires small-strain f64 mechanics, full 3D HEX8, and multiple PowerLaw cards
with the same isotropic moduli on every bulk element, without thermal and damage
PDEs, EOS, cohesive interfaces, orientation/material overrides, stabilization or
element dumps; quasi-static and implicit-dynamic runs also need cutback enabled.
Grouped explicit mechanics always snapshots trial state, with retry controlled
by its cutback setting. An ineligible compact request raises before field placement.
Selecting `global` preserves the existing storage layout; it does not qualify
a new physics composition.

Compact state is stored per physics scope (`allocation/scope_support.py`,
`ScopeSupport`). The rate-form plastic state (`PEEQ`, `EPrate`, `El_Temp` and
their archives) and the classical GTN damage state (its Gauss-point fields,
`Frac` and `Force_snapshot`) each keep one row per owning element. Rows are
ordered by card ID, then by original element ID, so the elements of one card
form one block; the order does not depend on the execution permutation or on the
order of the cards. A grouped plastic integrator launches its card's elements in
ascending order and reads `row = base + k`, with the block's first row passed to
the kernel as a runtime integer next to the group size. Consumers that do not
iterate by group use the device map from original element to row. Geometry,
stress, strain and nodal mechanics stay in original order.

`FieldSet.to_original_numpy` returns every field in mesh order. A field of a
scope that only some elements own reads 0 on the other elements, in the global
layout as well; the Gauss-point temperature `El_Temp` reads the initial
temperature of the element's card there instead. Such a run always writes the scope's element ownership mask
(`plastic_state_owner`, `gtn_state_owner`, `int8`, original element order) so a
stored zero can be told from an element outside the scope. Version 2 checkpoints
save a compact scope as its owners' rows in original element order, record the
owners in the layout identity, and validate material assignments and field
identity before any live upload. Restart between global and compact mechanical
layouts remains refused. `FieldSet.payload_bytes()` gives the stored bytes per
field category.

A checkpoint records the nodes and components of each displacement and velocity
condition, the nodes of each nodal load and the faces of each pressure
(`boundary_bindings`; the standalone thermal routes record their own node and
face lists). A node set with other members under the same name is refused, and
the message names the condition. A checkpoint written before these records
existed loads with one warning; one of a Law card does not. The nodes of
`contact.rollers` and `initial_velocity` regions are recorded in the same way under
`roller_and_start_bindings`; a checkpoint without that entry loads with the warning.
`control_names` lists the step controls the checkpoint holds, and a checkpoint
that has lost one of them is refused.

Standalone Fourier transport supports partial thermal activation on full 3D
HEX8 with f64 and fixed positive steps, using explicit stepping or backward
Euler with CG, GMRES or BiCGSTAB and diagonal or no preconditioning. Set `Thermal.enabled: false` on
inactive cards; their GP temperature retains the configured initial value.
Active thermal nodes and elements use compact spaces even when the requested
base allocation is `global`. Shared active nodes have one temperature. Inactive
neighbors contribute neither conductivity nor capacity, giving a natural
insulating boundary. Compact nodal indices retain original mesh order and
compact element matrices follow the active execution permutation. Output maps
the fields back to original mesh identities. Checkpoint v2 stores the active
rows in original element order and records the retained-temperature policy.
Restart permits material reorder and execution-permutation changes with the
same physical owners.

For this standalone Fourier envelope, an optional per-card
`Thermal.initial_temperature` sets a finite positive temperature in kelvin;
absent values inherit the global initial temperature. Active owner temperatures
are projected once onto the continuous nodal field with lumped heat-capacity
weights. The projection conserves total active sensible heat, but generally
redistributes heat between incident regions at their shared nodes. Inactive
elements retain their own card temperature at Gauss points. Inactive-only nodal
output uses the global fallback and an active-node mask; that placeholder does
not represent each inactive owner's physical temperature. Checkpoint identity
includes explicit owner initialization while preserving older absent-field inputs.

This standalone Fourier envelope requires sequential coupling, `n_T_skip: 1`,
`solver.time.cutback.enabled: false`, fixed steps, and
standard field output. Both schemes support natural insulation and constant
exterior `heat_flux`. A flux value is a finite
scalar in W/m², positive into the body. Each named node set must consist of
complete exterior HEX8 faces on active thermal elements. Face quadrature
builds the scalar nodal loads at setup. Both boundary modes support per-card
initial temperatures.

Both schemes also support constant, positive `temperature` Dirichlet values
on active node sets, with `after_ramp: hold` and scalar values in kelvin. The
manager applies these values before the initial thermal state is archived.
Compact support maps each named set to active temperature DOFs. This boundary
mode requires the global initial temperature for free nodes and a configuration
without other loads. Backward Euler assembles the residual at the held
temperature and solves for increments only on free DOFs with diagonal
preconditioning. Checkpoint v2 records the resolved original node IDs and held
values. A restart requires the same resolved boundary and held values.

Fully active standalone Fourier runs with per-card initial temperatures can
also use tabulated conductivity with natural insulation. Set
`Thermal.conductivity` to a mapping with paired `T` and `values` arrays, where
temperatures are strictly increasing and in kelvin and conductivity values
are positive and in W/(m·K). The same run can use a constant conductivity on
another card. Fixed-step backward Euler with CG and diagonal preconditioning
evaluates the library's clamped piecewise-linear conductivity at the old
accepted Gauss-point temperature for both residual and matrix assembly.
Volumetric heat capacity is constant. This route uses global f64 fields and
full HEX8 elements. Checkpoint identity includes the table knots and values.

Fully active standalone thermal runs can use constant `radiation` loads with
fixed-step linearized backward Euler, CG and diagonal preconditioning. Each
load names convex planar exterior HEX8 faces and supplies `emissivity`,
`ambient_temperature` in kelvin, and an optional `view_factor` that defaults
to one. The boundary law evaluates flux and its tangent at the mean of the
accepted face-node temperatures. It distributes each face's contribution
equally among its nodes. The single linear solve advances the temperature using
that old-temperature linearization. Its discrete boundary heat over a step
uses the old flux plus the tangent times the mean face temperature increment.
This envelope uses global f64 fields, sequential stepping and radiation-only
boundaries. Initial, accepted and restored temperatures must be finite and
positive. Restart also verifies the resolved faces and linearization rule.

Standalone Fourier stages temperature increments on the device for both full
and compact support. A rejected trial preserves accepted nodal and Gauss-point
temperature, the archive, and the last accepted increment. Explicit stepping
uses its existing scalar result to check the trial. Backward Euler publishes the
staged increment after CG convergence and finite-state checks. Full support uses
checked scalar observations in place of the legacy host-array updates.

Checkpoint v2 records the exterior quadrature rule and the resolved original
owner and node IDs for each authored flux. A loaded restart requires those
same faces, including when node-set names stay the same. Older loaded archives
without the resolved face identity cannot establish a compatible restart.
On insulated full-support restart, the
strategy validates and restores the complete archive, preserves the archived
increment, and recomputes the derived Gauss-point temperature once from the
restored nodal temperature. Request `temperature_gp` to write Gauss-point
temperature in original element order. The compact support additionally
provides `temperature_active` for nodal output.

The default `output.format: vtu` uses the raw FastDump writer for this
standalone Fourier envelope. Its raw-v1 files keep original mesh order and use
the writer's standard float32 representation. Choose `output.format: npz` to
retain the NumPy output path and its field precision. Raw output stores data for
subsequent conversion to VTU.

One FastDump writer owns an output directory until it closes. A run resumed from
a checkpoint (every analysis type) adds its steps to the raw output in the same
directory and preserves previous steps and nested checkpoints. A step after the
checkpoint that the earlier run had already written is replaced when the resumed
run writes it again; one that it does not write again stays, and the log names
the first such step. Before the first step is computed the writer validates
manifest structure, payload lengths and exact stored mesh bytes, and the run
stops if the directory holds a damaged dump or that of another mesh. Existing
NumPy output requires an explicit NumPy format or a new output directory. An
unfinished step from before the checkpoint is refused: inspect the output or
choose a new directory. A run that is not resumed clears a previous dump from
the directory at its first output, except on checked standalone Fourier, which
always appends. Its diagnostics CSV files, `roller_history.csv`, `run_metadata.json`
and the checkpoint folder stay when they lie there; of a file in a subfolder the
whole subfolder stays.

A resumed run appends to `debug.step_diagnostics_csv`, `debug.solver_iteration_csv`
and `roller_history.csv` after dropping the rows past the checkpoint; a file with
other columns is started anew, with a warning. The checkpoint, the output directory
(also one whose `manifest.json` is lost) and these files are checked first, and the
trimmed files replace the originals together, so a refused restart leaves them and
`run_metadata.json` as they were. So does a restart from a checkpoint at the end
time, which has no step left. A run that fails after its first new step does not
bring the dropped rows back.

A run restarted from an earlier checkpoint (`restart.restart_step`) that writes its own
into the same folder first renames the later ones from `step_<step>` to
`superseded_<step>` and logs it. A new run that writes checkpoints does so with all that
its folder holds. No restart takes them and `keep_last` does not count
them; to use one again, give it its old name back. Both rename the checkpoints of a decomposed
run in the folder too, as that run would, and a decomposed run renames those of a serial one.

A decomposed run writes one file per rank and a manifest instead
([Checkpoints and restart on several ranks](../workflows/entrypoints.md#checkpoints-and-restart-on-several-ranks)).
`tifem.parallel.checkpoint.RankCheckpoints` takes the place of the checkpoint manager there: it
stores the owned rows of the nodal fields and all rows of the element fields that the manager
names, and checks the same step controls.

A checked coupled path advances two or more PowerLaw/J2 material owners with
small-strain implicit Newmark mechanics and full-support Fourier backward
Euler. It uses full 3D HEX8, f64 global storage, fixed steps and held
displacement conditions covering every mechanical degree of freedom. The
Newmark parameters, both Krylov methods, the mechanical preconditioner and
cutback are free; the thermal solve uses diagonal or no preconditioning. With every
mechanical degree of freedom held the mechanical solve has nothing to do, so the
mechanical options do not change the result there. Thermal
expansion and Maxwell–Cattaneo relaxation are refused because no mechanical
integrator consumes a thermal strain. The
authored `physics.thermal.coupling: staggered` selects the checked transaction
on this transient path, which takes one mechanical solve and one thermal solve
per step. Each owner supplies its plastic heat using its Taylor–Quinney
fraction, and the accepted nodal temperature is interpolated to the
Gauss-point mechanical state for the next step. A failure restores both
physics, including the accepted heat source and temperature increment.
The same coupled path accepts per-card `Thermal.initial_temperature`. The
capacity-weighted projection preserves total initial sensible heat and supplies
the first Gauss-point temperature to the mechanical return map. The projected
temperature is continuous at shared nodes. Each region's sensible heat can
change during that projection.

With a uniform initial temperature, the checked coupled path also permits one
free mechanical displacement component; all remaining components must have held
displacement conditions. The mechanical solve includes inertia and the thermal
solve includes each owner's plastic heat and conduction. This remains a single
sequential pass, not an iterative thermomechanical convergence claim. Owner-specific
initial temperatures still require fully prescribed displacement. Checkpoints for
the one-free-component route include the resolved displacement node sets and
components, so reusing a boundary name for different nodes is rejected before
state upload.

Explicit dynamics coupled to the thermal PDE (`StaggeredMultiPhysicsStrategy`, one
mechanical and one thermal pass per step) takes its mechanical step, `dt` control included,
from the explicit strategy itself: `MechanicalSubSolver` holds the strategy class the same run
without the thermal PDE selects (`SolveStrategyOrchestrator.mechanics_strategy_class`:
`ExplicitDynamicStrategy`, `ExplicitDynamicGTNStrategy` for GTN damage,
`ExplicitDynamicPFFStrategy` for phase-field damage) whose state archive is deferred to the
stagger, and `advance_explicit` runs that strategy's own `_step` with the stagger's clock and
step number. Each step's `dt` and end time are therefore the explicit strategy's: the CFL
limit (a numeric `solver.time.dt` only caps it), the deformed-mesh CFL refresh, the `dt` floor
(`ExplicitDtCollapse`), landing on velocity-ramp starts and ends and on the end time; the
thermal update takes the same `dt`, and the explicit-thermal stability limit is checked
against it every step. So are the lumped mass, the start state, prescribed displacements and
velocities with their rates, follower pressure loads, rigid-wall contacts and the GTN
element-failure pass. With phase-field damage the mechanical step is the explicit phase-field
strategy's: its mechanics–damage stagger iteration (`solver.damage.max_stagger`,
`stagger_tol`, the start-of-step restore before a repeated pass, `on_stagger_failure` and the
unconverged-stagger report at the end of the run), the history update and the element erosion
pass (`damage.erosion`, with its `eroded` output and erosion log) all run inside it, and the
stagger writes the same phase-field outputs (`phi`, `history`, the drive state `w_p_dev`,
`w_p_vol_tensile`, `psi_vol_eos_full`, `e_int_eos`, and `eroded`). An eroded element carries no
force and publishes no plastic heat, but the thermal operator has no notion of erosion: the
element keeps its conduction and heat capacity. An ungrouped step that leaves a nonfinite nodal
state raises. With the coupling inert (no thermal expansion, no Taylor–Quinney heat, no thermal
softening) a run through `execute()` is bitwise that of the explicit strategy without the
thermal PDE, erosion and repeated stagger passes included. As on the plain explicit route, the
run ends at the end time (the last step clipped onto it) or after `solver.time.n_steps` steps;
`total / dt` is no step count. Checkpoints carry the explicit stepper's `dt` controls, and a
restart runs its post-load hook; an erosion run cannot restart on either route (its latch, mass
and ledger are not in the checkpoint). Grouped explicit mechanics is not coupled to the thermal
PDE (the operator factory refuses it). The schema refuses the forward-Euler phase field
(`solver_approach: explicit`) with thermal physics on, since the stagger's stepper is the
explicit phase-field strategy of `history` / `damage_solver`, and `solver.n_phi_skip > 1`, since
that strategy solves the phase field every step. The thermal and phase-field operators never
assemble the mechanical nodal loads (traction, body force, pressure); their boundary context
carries only the constraints. `solver.n_T_skip` must be 1 with thermal physics: every thermal
route advances the temperature by one step of the mechanical `dt`, so a skipped step's heat
would be lost.

Every explicit route starts from the consistent acceleration
`a_0 = M^-1 (f_ext(0) - f_int(u_0))` (`ExplicitDynamicStrategy._start_acceleration`, called at
the end of `initialize`, or by `MechanicalSubSolver.start_explicit` once the stagger
has written the start velocity). The step is velocity Verlet, so a body
loaded at `t = 0` that started from rest in acceleration would carry a velocity error of
`dt a_0 / 2` for the whole run. `f_int(u_0) - f_ext(0)` is evaluated by the step's own stress
update and force assembly; that evaluation runs under a `StartStateGuard`, which writes back,
bitwise, every Taichi field of the state and of the mechanical operator that it changed, so no
plastic strain, porosity, damage drive, history, erosion or hourglass state is committed. Its
copies are device clones in one SNode tree freed after the restore, or host copies when no tree
slot is free or, on CUDA, when the clones would leave less free device memory than the larger
of 10 % of the device and 1 GiB (on an integrated GPU, which shares the system memory, the file
cache counts as free). On
displacement-prescribed DOFs `a_0` is the boundary value's start acceleration (as for implicit
dynamics), on velocity-prescribed DOFs zero. The start reads the failure status the step reads
(grouped material flags, the stateless-TL kinematic status, a nonfinite force) before the guard
restores the state, and raises: the start has no dt to cut. An unloaded, stress-free start keeps `a_0 = 0`
exactly. A restart takes the checkpointed acceleration and does not evaluate the start again.

Every explicit route subtracts the nodal loads (traction, body force) and the follower
pressure loads from the internal force each step. Most routes take the internal force from
the operator's residual, which already subtracts the nodal loads; the explicit GTN
integrators (classical and single-material generalized) assemble it in their own
`Force_update` kernel, and the strategy subtracts the nodal loads after it. With element erosion
a pressure load drops the faces of deleted elements (`PressureLoad.end_with_element`).

Partial MCV remains guarded. Implicit MCV also refuses unequal relaxation
times across active material domains during setup. Physical heat conservation
across a relaxation-time jump requires conservative flux continuity, including
interface terms beyond the existing temperature-only equation. The retained
heterogeneous diagnostic tracked an augmented temperature-rate quantity.

With a common relaxation time, the standalone source-free insulated problem
conserves physical heat when the initial capacity-weighted temperature rate
is zero and the initial acceleration satisfies the thermal equation. The
full-HEX8 CPU reference fixture uses a compatible test-seeded profile and
distinct owner conductivity and volumetric capacity. This does not add an
authoring interface for spatial initial temperature rates or accelerations.

Each grouped integrator launches every pass once over its material group's
element map. The two integer bounds are kernel arguments, so groups share one
kernel specialization, and the result does not depend on how the owner's
elements are split into domains.

Grouped explicit f64 mechanics supports full HEX8 with distinct J2 PowerLaw or
Johnson–Cook cards, each with its own isotropic elastic moduli, in small-strain or
total-Lagrangian kinematics. A Johnson–Cook card needs `Plastic.m > 0` (the config schema and the
`ticonstit` builder both reject `m <= 0`): the thermal factor `1 - θ^m` is zero for `m = 0`. Compact storage keeps the narrower small-strain
PowerLaw envelope with common moduli. The route advances shared nodes once and
accumulates owned material forces and masses. Trial snapshots and failure
aggregation stay on-device; one aggregate scalar is read per attempted step
before acceptance or retry. Enabled cutback restores all trial state before
reducing the step. Follower `pressure` loads are applied after the owners' internal
forces, on the deformed faces, in every attempt. Coupled physics, EOS, anisotropic elastic
blocks, non-J2 criteria, orientation, yield scatter, temperature or phase-field Dirichlet
conditions, released or contact constraints and stabilization are refused.

`Elastic` cards may run beside the PowerLaw or Johnson–Cook cards of the grouped
rate-form route, on explicit dynamics, quasi-static and implicit-dynamic analyses in small
strain or total Lagrangian. The operator chooses each group's integrator from its card: an
`Elastic` card runs the constant elastic integrator of the grouped constant-elastic route
(small-strain Hooke, St.-Venant–Kirchhoff under total Lagrangian), so its elements match a
one-card run of that card, and a plastic card runs the rate-form plastic integrator.
`Elastic` elements are outside the plastic scope and never write the plastic state: with
`field_allocation: adaptive` or `compact` it is stored on the plastic elements only, with
`global` it keeps an unused row per `Elastic` element, and in both layouts `PEEQ` and `EPrate`
read 0 there and `El_Temp` the card's initial temperature. On explicit steps each group contributes its own failure
flags to the one status read per attempt: a plastic group its return-map flag, an `Elastic`
group under total Lagrangian a flag for a nonpositive Jacobian or a nonfinite response, which
skips the invalid point and rejects the attempt. With `tl_tangent: consistent` the `Elastic`
groups keep the St.-Venant–Kirchhoff tangent, which is already the derivative of their force.

Temperature in such a run: with the staggered thermal PDE (quasi-static and implicit
dynamics) heat conducts through every element with its owner's conductivity and capacity, only
the plastic groups produce heat, and their return map reads the conducted temperature of the
start of the step (thermal softening); `El_Temp` follows the conducted temperature on every
element. A thermal eigenstrain applies each card's own coefficient and stress-free
temperature in both kinds of group. With the thermal PDE off it is driven by the adiabatic
Gauss-point temperature, which an `Elastic` element never heats, so it expands at its initial
temperature. The checked grouped mechanics–Fourier step (implicit dynamics, small strain,
per-step rollback of the heat state) takes PowerLaw cards with isotropic `Elastic` cards
beside them: an `Elastic` group conducts, produces no heat and reports no return-map flag, so
the step's retry is decided by the PowerLaw groups' flags alone. Other plastic laws stay
outside that step. The clauses of the constant-elastic route otherwise apply
to the `Elastic` cards (isotropic stiffness only, no EOS, damage, criterion, cohesive
interface or rigid-wall contact). Rows on the plastic elements only are not available with
the thermal PDE or with eigenstrains: `adaptive` then keeps the global layout and `compact`
raises.

Grouped classical GTN uses the existing Aravas return for flat PowerLaw GTN
cards (one or more), each owning elements (checked with two and with three GTN cards
against one-card runs of each owner); elastic moduli and hardening, rate and thermal-softening
exponents may differ between them, and so may strain nucleation (`GTN.f_N`,
`nucleation_strain`, `gaussian_width`) and stress nucleation
(`GTN.stress_nucleation`, see [GTN stress nucleation](#gtn-stress-nucleation)).
Regions with different GTN values need one card each: `GTN.palette`, `GTN.per_gp_f_N_strain`
and `GTN.per_gp_f_N_stress` are refused when the configuration is validated, for classical and
generalized GTN, because no route reads them. The explicit central-difference route
requires f64 total-Lagrangian full HEX8 and a positive nominal step with optional cutback.
With cards without a GTN law beside the GTN cards the mesh may also be 3D HEX20 (2x2x2
stress and state points, HRZ mass on 27 points, a force-snapshot row per node).
Several cards with a GTN card also run quasi-static Newton steps in total Lagrangian:
each GTN card evaluates the implicit residual of the GTN integrator over its own elements
from the committed porosity and plastic state, with the default corotational tangent
(`tl_tangent: consistent` is refused there), and a failed return rejects the step. Element
deletion acts on explicit dynamics only: implicit GTN steps delete no element, and a
quasi-static GTN run that sets `damage.gp_failure_fraction` or `damage.ramp_window` is
refused. Implicit dynamics with several GTN-family cards is refused. The quasi-static GTN
route is verified up to the stress peak of the GTN cards only: past it the material softens,
no element is deleted, and the deformation can localize inside one element (between the two
planes of stress points of a HEX20), which no reference covers.
The grouped explicit and quasi-static routes also run `formulation: small_strain`: the same
return map is driven by the strain increment of the step, the stress is carried without
rotation and the force is `B^T sigma`; the quasi-static tangent is `B^T C B` with the
library's derivative of the return in the strain increment, symmetrized. A one-card GTN run
and generalized GTN have total-Lagrangian corotational kinematics only, and
`damage.model: gtn` with another formulation is refused there.

GTN may cover part of the mesh. `damage.model: gtn` names the damage family of
the run; a card is classified by its own law. A card with a `GTN` block runs
the GTN integrator. A card without a damage block runs undamaged on the
integrator it has in a run without damage: an isotropic `Elastic` card on the
constant elastic integrator, a PowerLaw or Johnson–Cook card on the rate-form
plastic integrator. The GTN update, the deletion trigger and the force ramp are
launched over the GTN elements only. A card that declares a phase-field law is
refused at setup, before allocation, and so is a run without any GTN card;
`damage.model: none` with a damage law on a card stays an error, and a GTN card
(a `GTN` block or a `GeneralizedAnisotropicGTN` behaviour) without
`physics.damage: {enabled: true, model: gtn}` is refused when the configuration
is validated: it would otherwise run on the plain plastic integrator with no
void growth. Setup logs one line per card (material ID, law, damage law or
none, element count). Each group reports its own status to the
one status read of an attempt: a GTN group its trial status, a plastic group its
return-map flag, an `Elastic` group its kinematic flag. With `field_allocation:
adaptive` or `compact` the GTN state (including `Frac`, `Force_snapshot` and
`ramp_counter`) is stored on the GTN elements and the plastic state on the GTN
and plastic elements; output expands both with 0 outside and writes
`gtn_state_owner` and `plastic_state_owner`. When every card is a GTN card the
state stays global and in original order. Each owner advances its porosity,
plastic strain and temperature through its bound law. The shared step status
covers local return failures, invalid kinematics and nonfinite force-ramp state.
Physical failure latches the integration point and gradually removes its
internal-force contribution. The element retains its mass and connectivity.

Grouped generalized GTN binds two or more registered porous cards, one owner
each. Every card has isotropic elasticity with its own moduli and density, a
VoceHardening, PowerLawModel, PowerLawSimp or JohnsonCook law (rate sensitivity
and thermal softening as the card expresses them), a hill48, yld2004_18p or
yld2011_27p criterion, optional strain nucleation and optional adiabatic heating
through `Thermal.QT_factor` (the brick advances the per-point temperature
`gtn_T`, mirrored to `El_Temp`). The mechanical-only route uses f64
total-Lagrangian full HEX8 and explicit central difference at a positive nominal
step with optional cutback. Density, initial porosity, GTN coefficients and
material orientation are bound per owner. Nodal assembly stays global while one
native integration-point block follows the element permutation. Version 2
checkpoints identify its rows by original element ownership and reconstruct the
public history fields on restart. The native effective stress retains its
end-frame hydrostatic component after physical failure ramps the visible stress
to zero. Numerical return failure rejects the trial through the same aggregate
step status as classical GTN. Stress nucleation, the reserved GTN blocks,
`gtn_parameters`, thermal expansion, the thermal PDE and non-mechanical loading
stay refused.

A single generalized GTN card runs the staged single-material integrator: every
point is staged, and the step is refused (nothing committed) on any
non-converged return or non-finite kinematics, stress, effective porosity or
state. Its point history is held in plain fields that checkpoints carry, seeded
before the start evaluation. It requires total-Lagrangian explicit dynamics and
refuses the thermal PDE; heating is adiabatic through `Thermal.QT_factor`.

On both generalized GTN routes the material values of a card (GTN coefficients,
criterion coefficients, hardening values, elastic moduli and the heating factor) are
read from the behaviour's parameter fields at run time, not compiled into the kernels.
A rerun with changed card values therefore reuses Taichi's offline cache. A new mesh, a
different number of cards, heating switched on or off, another criterion or hardening
law, or other `Behaviour.options` still compile new kernels. Each card is its own group
with its own update kernel; [first run and the kernel
cache](../../performance/kernel_cache.md) lists what compiles and the cache size cap.

Grouped mechanics shares the simulation's TL tangent and stress scratch rather
than allocating a full-mesh copy for each material, and allocates it only where it is
read: total-Lagrangian tangent assembly with the symmetric or exact tangent, and the
registered finite-strain route. Explicit dynamics, small strain and the consistent
tangent (which keeps its own dP/dF scratch) run without it. Each group writes only its
owned original element IDs. The aggregate owns nodal buffer clearing and the
single external-load contribution; tangent-bearing loads and cohesive
contributions retain their route-specific guards.

The constant-isotropic elastic factory binds each owner's actual stiffness for
any number of `Elastic` cards on one element type, in f32 or f64: small strain
quasi-static, implicit dynamic or explicit central difference, or St.-Venant–Kirchhoff
total Lagrangian quasi-static or explicit. Explicit steps assemble the owners' internal
forces through the grouped residual and use the per-owner lumped mass and wave speed;
they have no material failure flags, so there is no trial retry. The grouped operator only sums each owner's force, tangent action,
diagonal and mass, so the Krylov method, load predictor and cutback are free, and
so is the preconditioner except that `hp_multigrid` is refused together with a
Dirichlet condition that has `after_ramp: release`, as on every assembled route (see
below), and additive Schwarz is refused when the solver components are built. Coupled
temperature, EOS, rigid-wall contact and cohesive interfaces raise instead of
reusing the first card. One-point HEX8 (`integration: reduced`) is admitted without
hourglass control, which is single-material only: its twelve zero-energy modes per
element are then not resisted, and the schema warns when several material cards meet
one-point HEX8. A motion that excites none of those modes is computed exactly; the
laterally held column under implicit and explicit dynamics and a fully prescribed
quasi-static column are checked against independent per-owner references. Whether a
given loading can excite hourglass modes is the user's responsibility.
A `velocity` Dirichlet condition is checked under explicit dynamics against an
independent central-difference chain with a velocity-driven top, and under implicit
dynamics against an independent Newmark column (see below); the grouped oriented
anisotropic and stateless hyperelastic explicit routes have the same velocity-driven check
(3-D oracle force and 1-D column). Cards that differ only in density (same `E` and `nu`)
take the grouped route too and keep each card's lumped mass (`rho_by_mat`), checked on
explicit and implicit dynamics; total-Lagrangian implicit dynamics, which the grouped route
refuses, falls back to the single operator, whose mass also reads `rho_by_mat`.

Dirichlet fields, every route: the boundary factory builds a constraint for every
entry, so `SimConfig` refuses an entry no solver of the run reads, which would otherwise
be dropped silently. `displacement` needs `physics.mechanics.enabled`; `velocity` needs
a dynamic analysis (explicit dynamics imposes it as the nodal velocity, implicit dynamics
through the Newmark displacement update; a quasi-static run must prescribe the
displacement instead); `temperature` needs `physics.thermal.enabled`; `phase_field` needs
phase-field damage and values in [0, 1], and `phase_field_shear` (the shear field of
`pf_type: coupled`) a coupled run (see "Prescribed phase-field values" below). A velocity
and a displacement condition may not prescribe the same node component: `BCContextFactory`
refuses the overlap once the regions resolve to nodes and names both entries (on every
analysis; explicit dynamics assumed the two node sets disjoint and had no defined
precedence). Different components of one node, or one component on disjoint node sets, are
accepted. Every Dirichlet entry is active from `t = 0` until its release, so a hand-over on
one DOF (a displacement released before a velocity takes over, or the reverse) still
overlaps at the start and is refused; there is no activation time yet.

Prescribed phase-field values (`phase_field` and `phase_field_shear` Dirichlet):
`ComponentFactory` attaches a `PrescribedPhase` (`Sim_managers/strategies/_prescribed_phase.py`)
to each phase operator that has entries. `phase_field` targets the run's phase field, which
under `pf_type: coupled` is the spall field (`Phi`, written as `phi_spall`);
`phase_field_shear` targets the shear field of a coupled run (`Phi_shear`, written as
`phi_shear`), the name of its phase operator. A compact phase support maps the nodal values
through its node-to-dof map, and a prescribed node outside the support raises. Every phase
solve applies them:

- Linear history CG and the box solves (FISTA, PDAS, hybrid) on the quasi-static,
  staggered-thermal and explicit-PFF routes, and in `PFFSubSolver`, eliminate the prescribed
  dofs: `A x = b` becomes `(P A P + I - P) x = P (b - A t) + t`, with `P` the free-dof projector
  and `t` the held values (the held value minus the current phase for the history increment).
  The operator stays SPD; a diagonal preconditioner is left as assembled (its prescribed rows
  stay positive). On a prescribed dof the box bound decouples and returns the held value.
- The explicit forward-Euler sweep sets `phi = max(held, phi)` on the prescribed dofs after
  every sub-sweep.

Irreversibility: a prescribed value never heals. The held value is `max(phi_bar(t), floor)`,
the floor being the committed `Phi0` on the implicit routes and the swept phase on the
forward-Euler sweep, so a prescribed value below the current damage leaves that damage. In a
coupled run each field has its own floor.
`after_ramp: release` frees the nodes after the ramp (the scalar updater now clears the mask,
for temperature too, and a cut-back step restores it). Checked against the discrete 1-D AT2
column (`pff/test_prescribed_phase.py`) on the single-card history-CG and PDAS-CG routes
(with the degraded stress), the explicit phase-field route (also with both coupled fields
held at distinct histories), the thermo-mechanical stagger,
the grouped full-support and partial-support spall history routes with distinct cards,
release, and the single-card forward-Euler sweep. On the grouped explicit spall route (two
Johnson-Cook spall owners) the sweep pins the held nodes; it is checked against the
independent two-owner column (`pff/test_explicit_spall_shared_baseline.py`). That route
still refuses the entry with an owner that has no spall phase field and with erosion.

Velocity Dirichlet conditions under implicit dynamics: `MechanicalSubSolver` turns each
prescribed velocity into a prescribed displacement for the step. With the Newmark
predictors `u_pred = u_n + dt v_n + (1/2 - beta) dt^2 a_n` and
`v_pred = v_n + (1 - gamma) dt a_n`, a velocity-prescribed DOF is held at
`u_{n+1} = u_pred + (beta dt / gamma) (v_bar - v_pred)`, with `v_bar` the prescribed velocity at
the step end. The Newmark correctors `a = (u - u_pred) / (beta dt^2)` and
`v = v_pred + gamma dt a` then return `v_{n+1} = v_bar` exactly and
`a_{n+1} = (v_bar - v_pred) / (gamma dt)`, the acceleration the scheme assigns to that velocity
history; with average acceleration the displacement is the trapezoidal integral of the
prescribed velocity. The start state takes the prescribed velocity and its rate at `t = 0`
as `v_0` and `a_0` on those DOFs, so a linear velocity ramp from rest keeps the acceleration
at the ramp rate instead of alternating between 0 and twice that rate. The held value depends
only on the committed state and `v_bar`, so a cut-back step recomputes it, and
`after_ramp: release` frees the DOF when the velocity mask is cleared.
`hp_multigrid` treats velocity-prescribed DOFs as constrained. `solver.newmark.gamma = 0`
cannot prescribe a velocity and is refused by config validation. A kink in the prescribed
velocity history (a jump of its rate inside the run, e.g. a linear velocity ramp that then
holds) cannot be followed by the average-acceleration recursion
`a_{n+1} = 2 (v_{n+1} - v_n) / dt - a_n`: from the kink on, the acceleration of those DOFs
swings to either side of the new rate by about the jump every step, while velocity and
displacement stay as prescribed. A kink in a prescribed displacement history (a jump of its
velocity inside the run) does the same to the velocity, `v_{n+1} = 2 (u_{n+1} - u_n) / dt - v_n`,
and the acceleration then grows every step. With `gamma = 1/2` the run warns once at the start
for either (`PrescribedVelocityKinkWarning`; a displacement that already moves at `t = 0` is
left to `InconsistentImplicitStartWarning`); a cosine ramp has a continuous rate and does not
warn.

Nonlinear mechanical solver: `solver.mechanical.type` is `newton_krylov` or
`newton_raphson` on the implicit routes and `explicit_central_diff` on explicit dynamics.
`lbfgs` and `fr_ncg` are refused when the configuration is validated, on every route: they
minimise an energy through an objective and its gradient, and tifem assembles a residual and
a tangent only.

`hp_multigrid` and Dirichlet release: the AMG preconditioner copies the Dirichlet
mask to the host once when `ComponentFactory` wires it and builds its free-DOF
selection and constrained tangent from that copy. A displacement condition with
`after_ramp: release` later clears the mask on the device and nothing refreshes the
copy, so the combination is refused with `NotImplementedError` (on the grouped
routes `FEOperatorFactory` wraps it in a `RuntimeError`). One check,
`tifem.Sim_managers.config.predicates.hp_multigrid_release_refusal`, gives the
reason on the grouped elastic routes and at the wiring itself, which every
single-material and grouped mechanical route passes through. Explicit dynamics never
builds the preconditioner and is not refused.

Stateless anisotropic `Elastic` cards use their own `eval_pk2` objects and
original-order orientation gathers on a separate quasi-static or explicit
total-Lagrangian route in f64 on full-integration HEX8 with held constraints,
with a Newton–Krylov or Newton–Raphson solve, free Krylov and preconditioner
options and geometric stiffness on or off. Orientation assignments must belong to the card's elements;
valid ELSET subregions and repeated identical assignments are allowed. This holds for every deck
with several bulk cards that own elements: an element that no assignment covers takes entry 0 of its
own card's palette, or the identity if that card has no orientation. Isotropic `Elastic` cards may sit beside the
anisotropic ones on this route: each owner keeps its own TL stress path, the
St.-Venant–Kirchhoff kernel of its constant stiffness or its `eval_pk2` in the material
frame. Unsupported distinct-stiffness fallback routes raise instead of selecting the
first law. Under explicit dynamics, here and for a single anisotropic card, the
time-step estimate bounds each anisotropic card's wave speed by
`ticonstit.utils.elastic_tensor.max_wave_speed_bound`: the smaller of
`lambda_max(C_Mandel)` and `lambda_max(V)` with `V_jl = C_ijil`, over the density.
Both bound the acoustic-tensor eigenvalue in every propagation direction and are
unchanged by the material orientation, so per-element rotations need no extra
estimate; the bound exceeds the true maximum speed by at most a factor `sqrt(3)`.
Isotropic cards keep their exact P-wave speed, and the TL deformed-length rescaling
applies as for other cards. Implicit dynamics stays refused for anisotropic cards.

Every explicit analysis (plain, grouped, phase field, GTN, forward Euler, and explicit
mechanics on the thermal stagger) needs a finite positive P-wave speed from every bulk
material card that owns elements; a configured `solver.time.dt` is capped by the resulting
step, so no explicit run skips the estimate. The speed comes from a density (`Physical.rho`
or `Elastic.rho`) and moduli the strategy can read: `Elastic` `E` and `nu`, an anisotropic
`C_voigt` (bound above), `HyperElastic` `K` or `kappa` with `mu`, and the EOS reference
modulus `rho0 C0^2` when it is larger. A card that gives none is refused with a
configuration error naming it when the run starts; this includes `HyperElastic` `hgo`
(exponential fibre stiffening has no stretch-independent bound) and `Elastic` `field` (its
stiffness can be refilled during the run). There is no fallback step. Cohesive cards own
interface elements and are not part of this estimate.

`solver.time.cfl_factor` sets the explicit step at the start and after each deformed-mesh
rescale: `dt = C h / c`, `h` the smallest live element length `V / A_max`, `c`
the largest P-wave speed and `C = min(cfl_factor, 0.9 r)`. `r` is the largest Courant number
`dt c / h` at which the mesh is stable, `2 / omega_max` over `h / c`. It depends on the mesh:
0.73 for one free HEX8 cube at `nu = 0.3` (0.62 at 0.45), 0.80 to 0.89 for bars and plates one
element thick, about 0.96 (0.86) for a thick block. The strategy measures it at the start:
64 matrix-free products with the elastic stiffness of the unconstrained mesh (a Lanczos
recurrence from a random vector fixed by the node positions) and an upper bound of the largest
eigenvalue that fails with probability below 1e-6 (`strategies/_stable_courant.py`). For a
block of 8 million HEX8 elements this takes 22 s on a GB10 (CUDA, f64). With
element erosion `r` is at most the value of one free element: the smaller of the worst element of
the start mesh in its own shape (an upper bound of the eigenvalue of every element, one device pass
without fields) and the cube, which other bricks may become as they deform. Strongly sheared
elements lie below the cube: a parallelepiped with extents 1, 0.75, 0.5 and shears -1, -0.5, -1
allows 0.64 at `nu = 0.3`. The same value replaces `r`, with a warning, when `r` cannot be measured
(no device memory, or on CUDA free memory that cannot be read). If only the moduli of a card cannot
be read, its elements are bounded at both extremes of the Poisson ratio, 0 and 1/2. Without its
density there is no element bound, and the value of the cube at `nu = 1/2` (0.58) remains. Hourglass control keeps its own
element bound instead. Cohesive interface stiffness is not part of any of these limits.

On the total-Lagrangian route the strategy measures `h` on the
current mesh every 10 steps and cuts `dt` back to `C h / c` only once the running
step would exceed a Courant number of `min(0.9, 0.97 r)`. Between cuts the Courant number
therefore rises from `C` up to that value as elements shrink; this is the intended margin, not
a violation.

`r` falls when flat elements deform towards cubes, which the length `h` does not show. The largest
stable Courant number of a mesh of bricks of height 0.5, and after they have become cubes:

| mesh | `nu = 0.3` | `nu = 0.45` |
|---|---|---|
| plate one element thick (6 x 6 x 1) | 0.99, then 0.88 | 0.96, then 0.77 |
| bar one element wide (1 x 1 x 12) | 0.99, then 0.80 | 0.95, then 0.69 |
| thick block (5 x 5 x 5) | 1.00, then 0.95 | 0.99, then 0.86 |

The same check therefore compares the shape of every live element with its shape at the last
measurement. The change is the largest ratio of the stretches `s1 / s3` at the Gauss points, or
`s / s3` where an element shrank by more than the ratio `s` of the smallest element lengths; it is 1
for any rigid motion and uniform scaling. In numpy scans `r` never fell by a larger factor than this
change, so the step is stable while its Courant number times the change stays below the last measured
`r`. Otherwise `r` is measured again on the current positions and `dt` is cut if it needs to be. At a
step of `0.9 r` this happens at a shape change of 11 percent, closer to the limit sooner (3 percent
at `0.97 r`), and at `cfl_factor: 0.6` on a thick mesh only at 50 to 60 percent. A numeric
`solver.time.dt` follows the same rule: a step far below the limit is hardly ever measured. The new
value may be larger than the last one, never larger than that of the start mesh, and `dt` itself does
not rise. Each measurement logs a line with the change and the old and new values.

The measurement uses the moduli of the start with the gradients of the deformed mesh, and the masses
and Gauss weights of the start mesh, so that the P-wave speed is the one of `C h / c`. The geometric
stiffness of the stress, and the stiffening of an equation of state under compression, are in neither;
the distance to the limit (0.9 and 0.97) has to cover them. With element erosion the live elements are
bounded one by one, without matrix products. The first measurement on a deformed mesh allocates 73
bytes per node, kept to the end of the run. Without that memory the element bound of the deformed mesh
replaces `r`, with a warning. Checkpoints hold `r` and the displacement of the last measurement; one
from an earlier version restarts from the values of the start mesh. Runs with hourglass control keep
the element bound of the start mesh.

The small-strain route measures `h` on the reference mesh
only and keeps its step. After a collapse erosion (`damage.erosion.min_cfl_ratio`) the step is
raised back to the limit of the remaining mesh, never above the initial step. The
forward-Euler phase-field progress line prints the P-wave bound with `C` applied and
closes with the Courant number of the step taken, so a step that sits at Courant 0.9 with
`cfl_factor: 0.5` shows a P-wave bound 1.8 times below the step and `Courant number 0.900`.
With damage subcycling (see `workflows/forward-euler-damage-subcycling.md`) the mechanical
limit sets the step, so this drift is visible there.

Identity-oriented Neo-Hookean and St.-Venant–Kirchhoff cards, in any number and
with any moduli, can use the owner-bound stateless PK2 route in quasi-static,
implicit-dynamic or explicit total Lagrangian, in f64 on full-integration HEX8 with held
constraints, with a Newton–Krylov or Newton–Raphson solve, free Krylov and
preconditioner options and geometric stiffness on or off. Each owner supplies its own force and tangent. A shared device flag rejects
nonpositive signed Jacobians and nonfinite responses through an existing residual
observation; rejected trials restore accepted state before retry or termination.
Explicit steps read the same flag once per step and stop the run on a failure, since
they keep no trial snapshot. HGO, history laws, oriented cards, mixed `Elastic` cards
and coupled physics stay outside this envelope. The signed-Jacobian check applies to this guarded mixed
pair; successful equal-law legacy compatibility does not establish rejection of
invalid kinematics on those legacy routes.

Registered `log_strain_associative` state objects have a separate bounded
multi-owner route: isotropic J2 with nested `PowerLawModel`, global f64 full
HEX8, isothermal quasi-static total Lagrangian, geometric stiffness, symmetric
tangent setting, Newton–Krylov and no load predictor. Orientation and coupled
physics remain excluded. Failed material trials are observed through the
existing residual norm reduction; the transaction restores accepted state before
retrying or raising. Admission by a factory is distinct from capability
qualification for a particular loading, interface or solver composition.

In the explicit forward-Euler phase-field strategy, dead mechanical traction
enters the vector residual once. In-place assembly writes that residual to
`Sim.Force`. The scalar phase residual has no mechanical load context, and
the strategy applies any configured crack pins after advancing the phase.

With `solver.time.damage_subcycling.enabled` the same strategy sizes the step by the
mechanical limits (the spall diffusion limit leaves the base step) and advances the damage in
`N` sub-sweeps of `dt / N` at frozen displacement, stress and drive histories, spall then shear
in every sub-sweep. `PF_R` max-reduces the reaction tangent over all sub-sweeps; one host read
per step checks every sub-sweep's stability and, when a tangent grew past the estimate, redoes
only the damage sweeps from device copies with more sub-sweeps. The largest nodal damage rise of
the step caps the next step (`max_damage_increment`). The cap and the driver tangents are
checkpoint controls. The grouped per-material spall route refuses the option. See
`workflows/forward-euler-damage-subcycling.md`.

A bounded two-owner explicit route combines Johnson–Cook plasticity with Zhang
spall PF-CZM. Both owners have the same elastic moduli and their own
Johnson–Cook hardening, rate and thermal-softening parameters (with `m > 0`),
reference temperature, Taylor–Quinney fraction, fracture parameters and
density. With an EOS block the owners keep constant strength
(`B = C = 0`, `n = m = 1`) at room reference temperature. It uses global f64 full HEX8,
total-Lagrangian central differences, elastic phase drive and positive owner
crack-energy scales `Gf/(pi*b)`. The thermal PDE and phase constraints are
excluded from this non-EOS route.

Each element contributes once to shared force and mass assembly. The phase
operator uses each owner's constitutive object. It sums the energy-scaled
residual and lumps each owner's `pf_viscosity * Gf/(pi*b)` capacity into one
shared nodal field. A shared raw reaction maximum uses the smallest owner
capacity for a conservative rate bound. With global `pf_viscosity`, the largest
owner length controls the diffusion bound. Trial failure across
mechanical and phase updates is combined into one added status read per attempt.
Existing reaction and deformed-CFL observations remain separate. Retry restores
both device history and the cached reaction value; restart validates ownership
before restoring state across a changed element permutation.

The bounded two-active-owner non-EOS route accepts
`materials[].PF_model.explicit_time_viscosity` in seconds. Omitted or null
values inherit `physics.damage.pf_viscosity`. This changes that owner's
capacity and the conservative diffusion bound, which uses the largest
owner `b²/eta`. `PF_model.params.eta_d` is a separate parameter that no
solver applies as a viscosity (see the phase-field families page). Owner time-viscosity overrides require two active
non-EOS Johnson–Cook spall owners. The viscosity is not part of a card's
parameter row, so two cards that differ only in it run as one material and are
refused. Checkpoints bind the authored viscosities
by stable material ID and restore the raw reaction cache before continuation.
Erosion and partial phase support use the global time viscosity.

With `physics.damage.model: auto`, the bounded forward-Euler route can use
one Zhang-spall Johnson–Cook owner and one phase-inactive Johnson–Cook owner.
Both still contribute mechanical mass and force. The phase operator assembles
only the active original rows. A shared interface node receives capacity from
the active side. Nodes supported only by the inactive owner retain zero capacity,
phase and residual. The inactive mechanical owner uses its intact stress law
even when an interface node carries damage. Version 2 checkpoints record the
original active element and node support and restore across material reordering.
Capacity must be finite and positive on active nodes; unsupported nodes must
have zero capacity, phase and residual. All restored fields must be finite, phase
must lie in [0, 1], and the raw reaction limit must be nonnegative. The loader
checks these constraints before uploading fields. EOS and erosion remain unavailable on this partial route.

The non-EOS route also supports `delete` and `compression_only` erosion
with equal owner crack-energy scales and no external mechanical loads. The owner laws supply their own pressure and
density to one shared original-element erosion state. Mechanical and phase
support are rebuilt once per accepted event. A pressure-only element retains
mechanical support until it is deleted. The same HEX8 nodal wall can retain live
candidates, add surviving nodes at the activated plane and retire mechanical
orphans. The wall must activate before erosion removes its seed. Checkpoint v2
restores the accepted erosion and wall state, mechanical constraints, and the
cumulative energy ledger by original ownership. Restart writes a new erosion
CSV segment. EOS combined with erosion, mixed elements, and the collapse-triggered
erosion option stay outside this grouped route.

Two or more isotropic elastic cards with canonical AT2 spall laws can share one
full-active history channel. Each owner supplies its elastic degradation,
toughness, length and residual stiffness to the assembled mechanical and phase
operators. The bounded route requires effective global f64 full HEX8 and
small-strain quasi-static mechanics with Newton–Krylov or Newton–Raphson; the
mechanical Krylov method and load predictor are free, and the mechanical
preconditioner is identity, diagonal, block-Jacobi or `hp_multigrid` (the last two
read the shared element tangents every owner fills); additive Schwarz is refused.
The partial spall channel below keeps diagonal preconditioning. Cutback must be enabled: a failed
stagger, Newton or phase solve is rolled back only through the cutback snapshot.
Phase-field history uses
unpreconditioned CG or Kahan diagonal PCG and strict stagger convergence. The
diagonal PCG path uses the complete assembled nodal diagonal, with recurrence
scalars and trial workspace kept on-device. Its scalar operator has
natural boundaries and does not inherit vector mechanical constraints or loads.
History and damage stay irreversible through unloading. Failed trials restore
accepted state before retry.

A partial spall history channel uses `physics.damage.model: auto` with
`pf_type: spall`. Two distinct isotropic elastic cards carry canonical AT2 spall
laws and one plain isotropic elastic card contributes undamaged mechanical force
and stiffness. All three owners use the shared displacement field. The phase
space includes only nodes incident to active elements. Its natural boundary
condition is zero normal phase flux, including at the interface with the plain
elastic owner.

The partial route uses small-strain quasi-static f64 full HEX8, diagonal CG
for the mechanical Newton–Krylov solve, strict stagger convergence and cutback.
Phase history uses unpreconditioned Kahan CG or Kahan PCG with the assembled
compact nodal diagonal. Active history and phase tangent rows
follow the element permutation. Checkpoint v2 stores compact rows in original
element ID order and records the active node and element IDs. Restore validates
that support and every required field before uploading into the current
permutation.

Phase and history output expands to original mesh order. The
`phase_field_active_node` and `phase_field_active_gp` masks identify the values
defined on the phase support. A shared interface node can have a phase value
while the adjoining plain elastic element has an inactive GP mask. For the
integrator diagnostic `drive_at_gp(out)`, supply an original-element-order
destination with shape `(NELM, nGP)`.

Thermal property rows use material-list indices, not external IDs. The factory
broadcasts validated original-order element ownership to the GP row field once
at setup. The i32 row field preserves indices above 127. Fully active Fourier
and MCV operators gather each element's conductivity, volumetric heat capacity
and relaxation time from those rows. Reordering material cards must preserve
physical ownership and the resulting temperature solution.

## Phase-field history

On the history route (`physics.damage.solver_approach: history`, or any route with
`initial_damage`) the phase field is driven by the crack-driving history `History`
(`History_shear` for the ASB field of `pf_type: coupled`), per Gauss point in J/m^3. Its
committed copy `History0` (`History0_shear`) holds the value of the last accepted step.

- **Update.** Every PF pass sets `History = max(History0, drive)`, with the drive the residual
  assembles (spall: tensile volumetric energy, `K/2 <tr eps>+^2` on small strain and
  `K/2 <ln J>+^2` under TL; ASB: deviatoric energy of the effective stress; plus any plastic-work
  or EOS terms the material's drive selects). A stagger pass therefore replaces the previous
  pass's value: only the last iterate of an accepted step enters the irreversible maximum, and
  an unconverged iterate (for example the linearised first pass of a Total Lagrangian stagger)
  leaves nothing behind.
- **Same state.** The drive reads the strain, stress, displacement and temperature of one
  mechanical state, after that pass's mechanical solve. The quasi-static thermal stagger takes
  one linear mechanical solve per pass and evaluates the residual once more at the solved
  displacement before the PF update; with a thermal eigenstrain the drive is the mechanical
  part (`eps - eps*`, or `ln J - tr eps*` under TL) at the temperature that solve used.
- **Commit and rollback.** Step acceptance copies `History` into `History0` with the other
  old-state pairs. A rejected step (cutback, failed trial, the grouped device snapshot) restores both.
  The quasi-static thermal stagger rejects a step whose stagger, linear solve or local return
  fails, and the cut-back loop of the other implicit routes retries it. A phase-field
  solve that fails restores the live `Phi` and `History` it started from. The forward-Euler
  sweep (`solver_approach: explicit` with `initial_damage`) evaluates the
  drive once per accepted step and has no step archives: `History0` is the live field there, and
  the update is the running maximum.
- **Seeding and erosion.** `initial_damage` writes the seeded floor into both fields; erosion
  zeroes both for an eroded element.
- **Restart.** Checkpoints store `History0` with `History` (compact rows on a partial phase
  support). A checkpoint written before `History0` existed lacks it and is refused on restart.

## GTN local return tolerances

`GTN.local_tol_res` and `GTN.local_tol_inc` set the stopping tolerances of the classical
`GTN_Uni` local return, per material card, for both `update_flag` values. `local_tol_res`
bounds the dimensionless yield function $\Phi$ and is the plastic-onset threshold
$\Phi_{tr} > $ `local_tol_res`. The residual of the flow rule has a unit, so it is bounded
relative to its own terms: by 100 `local_tol_res`, at most 1e-4 in f64 and 1e-3 in f32.
`local_tol_inc` bounds the norm of the implicit return's Newton increment and is the band below
zero within which a porosity is taken as zero. Both must be finite and positive. Omitted, the
law keeps its precision defaults (1e-6 and 1e-10 in f64, 1e-4 and 1e-7 in f32). They are
compile-time constants of the law, fixed when the material is built. With `physics.mechanics.tl_tangent: consistent` the assembled tangent is exact only to
about `local_tol_res` (about 5e-7 at the default, 6e-10 at `local_tol_res: 1.0e-13` with
`local_tol_inc: 1.0e-16`); tighter values cost local iterations. The generalized GTN behaviour
does not take these keys and refuses them.

## GTN strength after coalescence

On the quasi-static and implicit routes a coalesced point flows on the yield surface of
`f* = 0.9/q1` and then loses that strength over the plastic strain
`GTN.coalescence_drop_strain` (default 0.05; the formula is in the ticonstit page). `tifem`
owns only the history: the plastic strain since coalescence is the Gauss-point pair
`CoalStrain` (trial) and `CoalStrain0` (committed).

- The residual and the tangent read `CoalStrain0`; each residual evaluation writes
  `CoalStrain`. Step acceptance copies it to `CoalStrain0`, and cut-back and the thermal
  stagger restore both like the porosity pair.
- The pair is allocated for the classical GTN law on these routes only. Explicit dynamics and
  the generalized GTN laws do not have it. Explicit dynamics reads the key without using it,
  and the generalized laws refuse a value other than the default.
- Checkpoints carry both fields. A checkpoint that does not list them (written before they
  existed) restarts from 0 with a warning: a point that had already coalesced starts to lose
  strength there. One that lists them in its metadata but lacks the arrays is incomplete and
  refused. The material hash leaves the key out at its default, so older checkpoints of a deck
  without the key are accepted.
- `gtn_strength` is the remaining share `g` as an output field: 1 before coalescence, 1e-5
  (1e-3 in single precision) when the drop is complete.
- The continuum tangent of the element dump gives a coalesced point the elastic stiffness, not
  the small one it has. The assembled tangent and the solve do not use that operator.
- The value is a compile-time constant of the law.

A softening band is one element wide, so the load curve past the first coalesced elements
depends on the mesh.

## GTN stress nucleation

`GTN.stress_nucleation: {enabled, f_N, s_N, sig_N}` switches on Chu–Needleman
stress-controlled nucleation in the classical `GTN_Uni` law. Over a step the law
adds `B(u) max(u - chi, 0)` to the porosity, where `u = sigma_bar + p` is the
matrix flow stress plus the mean stress at the end of the step (stress units,
tensile positive), `B` is a Gaussian in `u` with mean `sig_N`, deviation `s_N`
and total fraction `f_N`, and `chi` is the running maximum of `u` over the
accepted history. Porosity never decreases, and after unloading nothing is
nucleated until `u` passes its previous peak; nucleation then resumes in that
same step. Like the strain law, the increment is added in steps with plastic
flow; an elastic step still raises `chi`. With the block absent or
`enabled: false` the law and every route compute exactly what they computed
without it.

`tifem` owns only the history; the law (`ticonstit`) decides. The running
maximum is the Gauss-point field `SNUMX` (stress units, zero-initialised; the
law reads a zero history as the start-of-step value):

| Route | `chi_n` read from | Written | Committed / rolled back | Checkpoint |
|---|---|---|---|---|
| Explicit dynamic, one material (also coupled to the thermal PDE) | `SNUMX` | `SNUMX = out.chi` after the local sub-steps | the live field is the accepted state; vanished points hold their maximum and are switched off (`isnuc = 0`) | `SNUMX` |
| Explicit dynamic, grouped classical GTN | `SNUMX` | as above, per owner law | `SNUMX` is in the device step snapshot and is restored on a rejected trial | `SNUMX` |
| Quasi-static; thermal stagger with quasi-static or implicit-dynamic mechanics | committed `SNUMX0` in the residual and in the algorithmic tangent | trial `SNUMX = out.chi` at each residual evaluation | `SNUMX -> SNUMX0` at step acceptance; cut-back restores both | `SNUMX`, `SNUMX0` |

Explicit dynamics coupled to the thermal PDE takes the explicit GTN strategy's own step
inside the thermal stagger (`MechanicalSubSolver` holds an `ExplicitDynamicGTNStrategy`):
one constitutive update and one element-failure pass per step, and the live `SNUMX` is the
accepted state, as without the thermal PDE. (`implicit_dynamic` with GTN is reachable only through the
thermal stagger; the plain implicit-dynamic strategy refuses GTN.) Checkpoints carry
`SNUMX`, and on the implicit routes `SNUMX0`; an implicit GTN checkpoint written before
`SNUMX0` existed lacks it and is refused on restart.

The algorithmic tangent receives the same `chi_n` (and `isnuc = 1`) as the
residual, so its nucleation active set matches the step; the continuum tangent of
the element dump uses the end-of-step `SNUMX`. `IsNuc` is diagnostic when
stress nucleation is on: 1 on a step that raised the running maximum. With
stress nucleation on, the GTN strategies also publish `SNUMX` as the output
field `snumx`. The stress-nucleated part of the porosity is not stored
separately: `VolFrc` is the total.

## Capability boundary

TiFEM owns its provider metadata, schemas, authoring profiles, resources,
document operations, and structured runner under `tifem.capabilities`. The
leaf `nw-capabilities` library discovers that provider through package
metadata; it does not import TiFEM directly. NumerixWeave Studio is an
independent protocol client and contains no simulation or provider
implementation.

```mermaid
flowchart LR
  Provider["tifem.capabilities provider"] --> Discovery["entry-point discovery"]
  Discovery --> Service["nw-capabilities service"]
  Studio["independent Studio client"] --> Service
  Service --> Documents["parse, evaluate, render, save"]
  Service --> Resources["resources and operations"]
  Service --> Runs["run, stream, cancel, cleanup"]
```

The versioned service routes are the only supported GUI boundary. Provider
evaluation is the semantic authority; JSON Schema supplies structural editing.
See the repository-level
[Studio setup guide](../../capabilities/studio-setup.md).
