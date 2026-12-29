# Known issues and development history

This file lists issues from the project's development tracker. The source code, tests and documentation cite many of them (`#533`, `issue #977`, and so on). The numbers refer to that tracker, not to the issue tracker of this repository, which starts empty. Each cited number has an entry below under its original number, with a description written for outside readers. Open issues that the code does not cite are listed as well. Entries marked "Cited in the code: no" are open issues that nothing in the tree refers to yet.

New bug reports and feature requests belong in this repository's own issue tracker. If you find a limitation that matches an open entry here, mention its number in your report.

Entries are grouped by package, sorted by number. A package is the main one affected; cross-package entries name the others. Open entries come first, then closed entries, then the pull requests the code cites. `tools/check_issue_refs.py` checks that every number cited in the tree has an entry in this file.

## Open

### ticonstit (22)

#### #567 — Shared math and kernel library: running collection

Status: open. Package: ticonstit, tisolvers. Cited in the code: yes.

Collect-only inventory of `@ti.func` and `@ti.kernel` helpers that are duplicated across workspace members. Libraries are pure leaves, so code needed by both `ticonstit` and `tisolvers` is ported byte for byte with a keep-in-sync note. The inventory is meant to justify a future shared leaf library (working name `timath`).

NW_Engine adapters: `_nw_engine.py` (detection of `taichi.nw` and native/reference path choice) is copied byte for byte into `libs/ticonstit/src/ticonstit/` and `libs/tisolvers/src/tisolvers/`; `tests/cross_package/test_nw_engine_copies.py` checks that the copies are equal. The tensor-transform adapter lives only in `ticonstit.utils.native_tensor`, the inline tensor-helper adapters in `ticonstit.utils.math_utils` (`R4_contract_R2`) and `ticonstit.CompositeBoxelMandel` (`acoustic_mandel_ti`, `mandel_to_pattern2_ti`), and the field `axpy`/`dot_into` adapter only in `tisolvers.utils.native_field`.

#### #587 — Configurable elastic phase-field degradation

Status: open. Package: ticonstit. Cited in the code: yes.

The plastic route has per-component degradation (deviatoric, tensile hydrostatic, undegraded compression). The elastic path applies one scalar `g(d)` to the full stress and tangent. It needs configurable decisions: split type (spectral, volumetric-deviatoric, tensile-compressive, none), what degrades, and a consistent tangent. The unused placeholder `PFF_Elastic` module was removed in ticonstit 0.17.0; a configurable construct would start from the plastic route's per-component split.

#### #641 — Generate the five hand-authored hardening carriers from MechDSL

Status: open. Package: ticonstit. Cited in the code: yes.

Five of the six catalogue hardening laws (Johnson-Cook, tabulated isotropic, Zerilli-Armstrong, Armstrong-Frederick, Chaboche) were written by hand because the code generator's carrier contract covers only isotropic `R`/`H`/`Q`. Extend the contract (back-stress role, tabulated emitter path) so the catalogue is generated.

#### #642 — Crystal plasticity in FEM and FFT

Status: open. Package: ticonstit. Cited in the code: yes.

Wire the crystal-plasticity point model (`ticonstit.bricks.crystal_plasticity`) into `tifem` and `tifft`. Explicitly out of scope of the point-model work; not to be started before a new plan is approved.

#### #686 — Library-owned numerical tests for CubicAnisotropy and SPR

Status: open. Package: ticonstit, tiprpo. Cited in the code: no.

Two numerical coverage gaps after stale test bridges were removed: a `ticonstit` golden test for `CubicAnisotropy` independent of the implementation, and a compact `SPRRecovery` test in `tiprpo` (for example exact nodal recovery of a linear stress field).

#### #693 — Migrate factories to build_material and retire the Mat_Obj_builder shims

Status: open. Package: ticonstit. Cited in the code: no.

The four legacy builder entry points (`build_material_objects`, `build_gtn_objects`, `build_cohesive_objects`, `build_hyperelastic_objects`) remain as thin shims. Move the `tifem` and `tifft` material factories and their mock tests to `build_material` / `build_materials`, then drop or deprecate the shims.

#### #751 — Yld criteria: Metal compile failure blocks the GPU matrix

Status: open. Package: ticonstit. Cited in the code: yes.

On Apple Metal the default f32 value kernel of `Yld2004Criterion` and `Yld2011Criterion` fails to compile ("cannot extract entry point function from shader library"). CUDA and Vulkan were not available when this was found, so no GPU backend has been shown to compile a Yld kernel and the device-path guarantees are CPU-only.

#### #752 — Re-select Yld and Nixon derivative backends on GPU at SI scale

Status: open. Package: ticonstit. Cited in the code: yes.

The default derivative backends (`Yld2004Criterion` `source_numeric`, `Yld2011Criterion` `source_analytic`) were chosen from CPU-only warm-throughput benchmarks, and correctness at SI scale was not part of the decision. Re-benchmark and re-select on CUDA, Vulkan and Metal. Blocked by #751.

#### #777 — Reduce the Taichi compile cost of the finite-strain Hencky block

Status: open. Package: ticonstit. Cited in the code: no.

`eval_pk1` and `eval_pk2` of the Hencky block compile as one monolithic kernel (about 167 s each, half of it whole-kernel composition overhead). Done: raise the Taichi offline-cache cap (the default 100 MB LRU evicts the 1.3 MB kernels). Open: `advanced_optimization` handling and kernel staging.

#### #778 — Isotropic and wide-spectrum probe for the LogStrainJ2 and LogStrainHill wrappers

Status: open. Package: ticonstit. Cited in the code: no.

Neither finite-strain wrapper suite passes an isotropic (`F = s I`) or wide-spectrum (`diag(1e-3, 1e3, 1)`) stretch through the wrapper to assert finite `P`, `be` and `dP/dF`, so the `sym_eig3` fix of #769 is not exercised at the wrapper seam. The spectral path itself is covered by its own regression suite.

#### #779 — Numeric Hessian of Yld2004 and Yld2011 limits tangent-certification precision

Status: open. Package: ticonstit. Cited in the code: no.

The Yld criteria pair an analytic or finite-difference gradient with a finite-difference Hessian, which floors the precision of finite-strain tangent certification. Four tolerances were calibrated above their nominal values (tangent vs history-fixed FD 5e-4 instead of 3e-5, cross-backend 5e-6, oracle tangent 1e-5). An analytic Hessian would tighten them.

#### #889 — Fused Yld/Hencky kernel under Taichi cfg_optimization

Status: open. Package: ticonstit. Cited in the code: yes.

Compiling the fused Hencky PK1/PK2 plus consistent-tangent kernel (Yld2004, Yld2011, LogStrainHill, LogStrainJ2) with CFG optimisation on blows up in memory (past 12 GB) and time (hundreds of seconds), so the affected test modules pin `cfg_optimization=False`. Two questions remain: is the consistent tangent still wrong with CFG optimisation on (a Taichi miscompilation was observed on an optimiser-matrix probe), and how can these kernels compile with it on without the blowup. With `advanced_optimization=0` the same kernels compile in about a fifth of the time.

#### #975 — Pre-existing CUDA and CFG-off test failures in tifft and ticonstit

Status: open. Package: ticonstit, tifft. Cited in the code: no.

Test failures on Linux CUDA and on x64 with `TI_CFG_OPTIMIZATION=0`, identical on `main`: `tifft` tests that build CPU Torch tensors while Taichi runs on CUDA, tolerances that are too tight (`rtol=2e-12`) for CUDA, spectral-damage stress/tangent mismatches of up to about 1e10 Pa on CUDA (not rounding, to be looked at first), substepping dt-split cases and repeated-spectra derivative cases. Part test-harness defects, possibly a real CUDA defect.

#### #1051 — EOS.energy full with the crack_normal spall closure takes undegraded tensile work

Status: open. Package: ticonstit, tifem. Cited in the code: no.

With `EOS.energy: full` the internal-energy update takes the `-p dJ` work of the carried pressure. On the explicit VPF route with the `crack_normal` closure the stress return is called with `d_t = 0`, so the energy takes undegraded tensile work while the stress is degraded afterwards, and the stored energy is not the first-law state of the damaged material. Needed: the work of the carried normal traction for this closure, or a refusal of the combination.

#### #1089 — ticonstit: public code used only by its own tests

Status: open. Package: ticonstit. Cited in the code: no.

About 1,900 lines of public ticonstit code have no caller outside tests: the Full parameter palette in `constitutive_palette.py`, the `multi_flow`, `local_solvers` and `rk` bricks, `newton_scalar`, the device `Chen2021Law`, the `RadiationProperties` class, `sym_spectral_split`, NumPy twins kept in source as test oracles, and test hooks. Each group needs a decision: keep and document it as supported, move it into the tests, or remove it.

#### #1090 — ticonstit: likely-dead symbols to confirm and remove

Status: open. Package: ticonstit. Cited in the code: no.

About a dozen ticonstit symbols (for example `get_dsigma_dT_eos`, `Stress_Update_GTN`, `update_with_knot_diagnostics`, `get_rotation_GN`) occur only at their definition, but a static search cannot rule out duck-typed use. The phase-field protocol stubs, the `ElastoViscoPlastic_Single` shim with the deprecated `EVP_Uni` tuple wrappers, and a few never-read parameters also need a keep-or-remove decision.

#### #1091 — ticonstit: merge duplicated helpers

Status: open. Package: ticonstit. Cited in the code: no.

Several helpers exist more than once: the phase-field degradation trio in `EVP_Uni` and `GTN_Uni`, `_pk2_pullback` in the two log-strain laws, shared lines of the Yld2004 and Yld2011 criteria, copies of the Voigt index table, `_sym_outer`, `_component_name` and `condensed_tangent`. Each group should have one definition.

#### #1092 — Johnson-Cook exists hand-written and as a generated law; Chen-2021 is implemented four times

Status: open. Package: ticonstit. Cited in the code: yes.

`JohnsonCook` (hand-written) and `JohnsonCookGenerated` (generated-law carrier) implement the same formulas under different parameter names, and the Chen 2021 cohesive law has a device class, two host functions and a second device function. No test compares the copies. Requested: a numerical comparison recorded as tests, then one home per law and a decision on the Johnson-Cook parameter names.

#### #1115 — Measure kernel compile cost on the GTN and Yld routes

Status: open. Package: ticonstit, tifem. Cited in the code: no.

First-run compile time is long on a few routes: one compile of the generalized GTN update kernel takes 12 to 13 minutes on an arm64 CPU (once per porous material card and manager), the implicit GTN tangent-store kernel about 100 s, and the finite-strain tangent-store kernel 85 to 174 s per instance. A cold run of the generalized GTN test file needs about 5 hours on CUDA and about 10 minutes with a warm offline cache. To measure, without changing the source: the size of the slow kernels by part, which input changes miss the offline cache (parameter values, number of cards, mesh size, element type, dtype, backend, a new process), whether the offline cache is on by default and where it is stored, and compile time against the optimizer settings for one kernel. The result decides #1116 and #1117.

#### #1116 — First-run compile: tell the user, add a warm-up command, document compile times

Status: open. Package: ticonstit, tifem. Cited in the code: no.

Routes with long first-run compiles (generalized GTN, classical GTN implicit, Yld criteria) should print a line at build time that names the kernel being compiled and says the cost is paid once. A warm-up command should compile the routes of a configuration ahead of the run and fill the offline cache, and the documentation should give compile times per route, cold and warm. Depends on #1115 for the list of routes and for what invalidates the cache.

#### #1117 — After the beta: cut compile cost on the GTN and Yld routes

Status: open. Package: ticonstit, tifem. Cited in the code: no.

Longer-term reduction of compile time, with scope set by #1115: material parameters as runtime data on these routes so that a parameter change hits the offline cache, smaller kernels (non-inlined functions for the yield function and its derivatives where the backends allow it, runtime loops in place of unrolled ones, fewer evaluations per Newton step), and a fast-compile mode with lower optimizer settings only if the measurement shows the optimizer passes dominate. Earlier runs with reduced optimizer flags hit Taichi aborts and bitwise changes.

#### #1183 — Run-time material values on the routes that still compile them in

Status: open. Package: ticonstit. Cited in the code: no.

Follow-up of #892. Material values are run-time data on the Hill48, Yld2004, Yld2011, classical GTN and generalized GTN routes. Still compiled into the kernels: the values of the generated hardening laws, the parameters of the Nixon criterion, and anisotropic or field elasticity on the classical GTN route. A change of one of these values recompiles the affected kernels.

### tisolvers (7)

#### #528 — Dense coarsest solve in the multigrid V-cycle

Status: open. Package: tisolvers. Cited in the code: no.

`_CoarseDirectSolve` in `multigrid_vcycle.py` forms a dense inverse of the coarsest operator (O(n^2) memory, O(n^3) time). Fine for today's tiny coarsest level; replace with a stored LU and a device triangular solve, or a sparse or iterative coarsest solve, if 3-D coarsening stalls above a few thousand DOF.

#### #529 — Python loops in strength_of_connection and aggregate

Status: open. Package: tisolvers. Cited in the code: no.

`strength_of_connection()` and `aggregate()` in `smoothed_aggregation.py` still use O(nnz) and O(n) Python loops in the host AMG setup. `block_strength_of_connection` was already vectorized (about 45x). Worth doing only if AMG setup time becomes material.

#### #561 — De-scipy of two off-path modules

Status: open. Package: tisolvers. Cited in the code: no.

`two_level_schwarz.py` and `p_a1_assembly.py` import `scipy.sparse` lazily inside their methods so that `import tisolvers.linear` is scipy-free, but their algebra was not ported. Port them to NumPy, Taichi or the `NpCSR` shim to make `tisolvers` scipy-free in use.

#### #572 — hp-multigrid GPU port: CUDA validation, torch.sparse benchmark, tuning

Status: open. Package: tisolvers. Cited in the code: no.

The AMG preconditioner is complete on CPU. Open: validate `00_elastic_smoke` end to end on CUDA, benchmark the hand-written Taichi SpGEMM and BSR SpMV against `torch.sparse`, tune `block_dim`, layout and atomics, and revisit the scalar-CSR coarse format.

#### #930 — hp_multigrid refresh leaks memory and the hierarchy stays shallow

Status: open. Package: tisolvers, tifem. Cited in the code: no.

Every setup or numeric refresh of `SmoothedAggregationAMGPreconditioner` allocates fresh Taichi fields that are never freed: about 0.3 to 0.5 GB per refresh on a 43,992-row plate. The default hierarchy also stalls below level 1 (see #985). `hp_multigrid.refresh: frozen` and the revision gate limit the effect.

#### #985 — hp_multigrid smoothed aggregation barely coarsens below level 1

Status: open. Package: tisolvers. Cited in the code: no.

On fem/02 the hierarchy coarsens well at the first level and hardly after that, giving an operator complexity of about 4.8, so `refresh: on_change` is about 7x slower than `block_jacobi` (which the demo therefore keeps). To investigate: aggregation strength threshold and aggregate size per level on 3-DOF vector problems, whether the rigid-body near-null space is used below level 1, and the V-cycle cost against `block_jacobi` plus Krylov.

#### #1144 — Expose last_rhs_norm on GMRES and FGMRES

Status: open. Package: tisolvers, tipf. Cited in the code: no.

`MINRESSolver.last_rhs_norm` exposes the right-hand-side norm that MINRES already computes for its stopping rule, and the tipf IMEX integrators read it to record the relative residual of each linear solve at no extra cost. GMRES and FGMRES (and their fast and fused variants) expose nothing similar, so tipf IMEX runs with `linear_solver: gmres` or `fgmres` compute one more norm per step, which costs a dot-product kernel and a host synchronisation. Results are not affected. Requested: a read-only `last_rhs_norm` on those solvers with the same contract as MINRES (`None` before the first solve), and tipf reading it. Routing the GMRES and FGMRES reductions through the reduction provider for more than one rank is a separate matter; they still refuse more than one rank.

### tifem (47)

#### #333 — Corotational TL: optional spin-consistent tangent correction

Status: open. Package: tifem. Cited in the code: yes.

The tangent of the corotational Hughes-Winget plastic route is `K = K_mat + K_geo`. It omits the sensitivity of the objective stress rotation `R(u)` to the displacement (`sigma_end = R^2 sigma_hat R^2^T`). The proposed `K_spin = int B^T dS_spin/du dV0` stays in PK2 and keeps the explicit TL structure. Until then the operator factory warns when `tl_tangent='exact'` is requested on a route that does not implement it. Priority: low.

#### #339 — TL kinematic helpers recompute the reference Jacobian

Status: open. Package: tifem. Cited in the code: no.

`get_E`, `get_B`, `get_BNL` and `get_G` each recompute the reference Jacobian derivatives although reference coordinates are constant in the Gauss-point loop. Correctness-neutral, but wasted work in hot kernels. Plan: compute `dN_dxyz` and `Jdet` once per point and pass them to the helpers, keeping the current wrappers.

#### #530 — Full mixed-element end-to-end solve

Status: open. Package: tifem. Cited in the code: no.

The `hp_multigrid` preconditioner is element-agnostic through per-domain CSR assembly, but the solve itself still supports one element type per model. Lifting that restriction is a separate effort in the `tifem` core. See also #1006.

#### #533 — Hourglass stabilisation for reduced-integration HEX8

Status: open. Package: tifem. Cited in the code: yes.

The one-point HEX8 element (`Hexahedron8R`) has a rank-deficient tangent: the constrained tangent of an N x N x N block has a near-null space of dimension `4N - 1`, so coarse-grid direct solves and multigrid diverge. Since 2026-11-02 HEX8 defaults to full 2x2x2 integration, and `mesh.hourglass_control: deviatoric_fluctuation` with `integration: reduced` is an opt-in stabilisation with limited scope (#976). The issue stays open for the remaining stabilisation work (#931, #932).

#### #565 — GTN: live/dead partition to skip vanished-point stress updates

Status: open. Package: tifem. Cited in the code: yes.

Vanished Gauss points are frozen with zero rate of deformation and near-zero stress, so the return map takes the elastic exit and the only cost is one cheap elastic evaluation per dead point per step. A dynamic Taichi SNode partition into live and vanished pools would remove that cost, at the price of complexity and risk, so it is deferred until evaluations under heavy fragmentation become material.

#### #600 — (implicit_dynamic, gtn) strategy

Status: open. Package: tifem. Cited in the code: no.

The strategy key `(implicit_dynamic, gtn)` is intentionally unmapped and raises "Unsupported physics combination". It needs verification that the committed GTN history (`VolFrc0`) is archived correctly across the Newmark inner loop.

#### #766 — Grouped mechanical sub-operator allocates full-mesh TL scratch per group

Status: open. Package: tifem. Cited in the code: no.

`MechanicalIntegrator.__init__` allocates full-mesh Total-Lagrangian scratch unconditionally, so a composite of G groups allocates G times that scratch. The allocation site cannot know early enough whether the scratch is needed because the formulation is bound after construction. The grouped route is not on any default path.

#### #767 — GroupedMechanicalOperator: per-row parameters, external force and lumped mass

Status: open. Package: tifem. Cited in the code: no.

Before the grouped operator can be selected automatically it needs per-element parameter-row gather, external-force and cohesive parity, and lumped-mass fan-out. Today these are closed by fail-loud guards, and `FEOperatorFactory.create` never returns the grouped operator.

#### #931 — Flanagan-Belytschko hourglass control

Status: open. Package: tifem. Cited in the code: no.

Add the Flanagan-Belytschko gamma-vector hourglass control (Comput. Methods Appl. Mech. Eng. 1984) as an alternative to the existing stabilisation.

#### #932 — Continuation of the existing hourglass control

Status: open. Package: tifem. Cited in the code: no.

Open items for `deviatoric_fluctuation`: anisotropic control (it derives `C_dev` from one isotropic shear modulus, whereas oriented laws need the full stiffness tensor in a consistent frame and a declared volumetric-deviatoric split), a torsion benchmark beside the existing bending one, and further acceptance checks (rank, patch test, finite-difference tangent, frame-rotation invariance of the stabilisation energy).

#### #942 — Demo fem/03_notched_bar_pff retired

Status: open. Package: tifem. Cited in the code: yes.

Not validated for the current release and skipped by `tools/run_all_demos.py` (see `examples/retired_demos.toml`). Findings from reading the code: a compile crash on the hyperelastic plus phase-field path, a ramp that reaches about 1000 % strain on one reading, and a mesh without a notch. Done when the demo meets its acceptance criteria on CUDA x64 and macOS arm64 CPU (f64).

#### #943 — Demo fem/05_quench_block retired

Status: open. Package: tifem. Cited in the code: yes.

Retired because `thermal_expansion` is never applied, so the demo shows no thermo-mechanical response and its stress results do not hold. Done when the demo meets its acceptance criteria on CUDA x64 and macOS arm64 CPU (f64).

#### #944 — Demo fem/11_impdyn_tl_evp_thermorad retired

Status: open. Package: tifem. Cited in the code: yes.

Retired because Newton failed from step 14 of the implicit-dynamic Total-Lagrangian pull. Since then the demo runs with a consistent start (smooth ramp or `initial_velocity`, `InconsistentImplicitStartWarning`); the remaining step-size sensitivity at plastic onset is #1005. Stays open until the acceptance criteria are met.

#### #945 — Demo fem/13_qs_tl_powerlaw_volumetric_pff retired

Status: open. Package: tifem. Cited in the code: no.

Retired because the crack onset threshold is about 100 times the applied loading, so the plate never cracks (and the mesh has no notch, despite the name).

#### #946 — Demo fem/14_expdyn_jc_pff_seeded_penny retired

Status: open. Package: tifem. Cited in the code: no.

Retired because fracture never activates in the impacted bar with the seeded penny crack.

#### #947 — Demo fem/15_qs_two_ring_cracks_shear_tension retired

Status: open. Package: tifem. Cited in the code: no.

Retired because crack seeds outside the seeder grid gave damage up to about 11.7 at t = 0. The seed was redesigned (full rings); the full load ramp is not verified yet.

#### #948 — Demo fem/16_qs_tl_powerlaw_volumetric_pff retired

Status: open. Package: tifem. Cited in the code: no.

True Total-Lagrangian twin of demo 13; retired for the same reason: the crack onset threshold is about 100 times the loading, so it never cracks.

#### #949 — Demo fem/17_expdyn_jc_pff_seeded_penny retired

Status: open. Package: tifem. Cited in the code: no.

Explicit total-Lagrangian counterpart of demo 14; retired because fracture never activates.

#### #950 — Demo fem/18_qs_two_ring_cracks_shear_tension retired

Status: open. Package: tifem. Cited in the code: no.

True-TL twin of demo 15; retired because crack seeds outside the seeder grid gave damage up to about 11.7 at t = 0.

#### #976 — HEX8 hourglass stabilisation beyond elasticity and small-strain J2

Status: open. Package: tifem. Cited in the code: yes.

`mesh.hourglass_control: deviatoric_fluctuation` (with `integration: reduced`) is limited to isotropic elasticity and small-strain quasi-static J2; it refuses TL plasticity, phase field, GTN, thermal, EOS, multi-material and f32. Full integration costs 8x constitutive work and history storage and can lock near incompressibility. Scope to decide: a state-dependent stabilisation for TL plasticity, damage-degraded stabilisation stiffness, a B-bar or F-bar option for EOS, and which of GTN, thermal, multi-material and f32 are in scope. Not a release blocker: full integration is the safe default.

#### #984 — Demo fem/25: coupled spall and shear-band model

Status: open. Package: tifem. Cited in the code: yes.

The demo reproduces Zhang et al. (2023), Fig. 6, with the spall-only model. The coupled curve is not run because the copper adiabatic-shear-band parameters (`b_s`, `G_sf`, `a1`, `eta_s`) are not stated in the paper and the cited earlier work (Zhang et al., J. Appl. Phys. 129, 125903, 2021) was not available. To do: find the parameters, add `config_coupled.yaml`, compare free-surface velocities.

#### #1000 — Conserve physical heat across heterogeneous Maxwell-Cattaneo interfaces

Status: open. Package: tifem. Cited in the code: yes.

The implicit Maxwell-Cattaneo route solves a temperature-only weak form. A common relaxation time with different conductivities and heat capacities is handled, but unequal relaxation times across active domains need a conservative interface treatment: in an insulated three-layer test with relaxation times (0.2, 0.07, 0.2) the physical heat drifts. Proposed: the manager rejects unequal active `Thermal.tau_relaxation` values at setup.

#### #1001 — Grouped cohesive beyond the fixed-frame mode-I envelope

Status: open. Package: tifem. Cited in the code: no.

The grouped (multi-material) cohesive route is admitted only for a prescribed fixed-frame mode-I envelope. Known gaps: mixed-mode irreversibility (the mixed-mode law can reduce damage at unchanged maximum separation), the tangent omits derivatives of the interface frame and area, and solver suitability under free softening is not established.

#### #1003 — Checkpoints on five routes do not capture all state

Status: open. Package: tifem. Cited in the code: yes.

On five routes the checkpoint archive lacks state the solver needs: explicit dynamics with time-varying prescribed motion (boundary-condition history buffers), rigid-wall contact after the ramp, erosion on the single-material route (deletion latch, lumped mass, energy ledger), the cohesive interface block (damage and maximum separation) and TL explicit phase field with hourglass control. Writing a checkpoint works with a warning; `restart_from` is refused, because restarting would continue from wrong values. With a `type: Law` card the explicit route evaluates time-varying prescribed displacements and velocities again at the checkpoint's time, releases included, so the first of these does not refuse a restart there.

#### #1004 — More than about ten managers exceed Taichi's 512 SNode-tree limit

Status: open. Package: tifem. Cited in the code: yes.

Taichi 1.7.4 supports 512 SNode trees per program. Each `UnifiedSimManager` build adds about 45 and none are released when the manager is discarded, so a process that builds more than about ten managers without `ti.reset()` segfaults at the next field write. Seen as a deterministic crash in the 16th test of one test file that passes alone.

#### #1005 — Generalized-alpha (or HHT) integrator for implicit dynamics

Status: open. Package: tifem. Cited in the code: yes.

Implicit dynamics offers Newmark only. With average acceleration (`beta = 1/4`, `gamma = 1/2`) there is no numerical damping, so a velocity jump on modes much faster than the step is never damped: velocity alternates at a bounded amplitude and acceleration with growing amplitude (seen at the start of demo 11 and at plastic onset). A start-up fix exists (consistent start); a dissipative integrator is the general remedy.

#### #1006 — Connected mixed-element meshes

Status: open. Package: tifem. Cited in the code: no.

Mesh-selected mixed-element models refuse nodes shared between element types. Assembly itself does not need disjoint nodes (a HEX8 sharing four nodes with six TET4 assembles to 1e-16 against NumPy); the real restriction is conformity, for example a HEX8 quad face against two TET4 triangle faces. Needed: a conformity validator and transition elements.

#### #1007 — Traction and body-force loads on regions all, all_nodes and *

Status: open. Package: tifem. Cited in the code: no.

The special region names are not node sets, so a load on one of them resolved to nothing and was dropped without a message. Such loads are now refused with a configuration error. To do: make whole-body loads work (a body force on `all` is what users mean by gravity).

#### #1008 — SinglePhysicsStrategy is unreachable

Status: open. Package: tifem. Cited in the code: no.

`SinglePhysicsStrategy` could not be reached from any configuration (the orchestrator never returned it and it was not exported). Only tests constructed it. The deprecated strategy and its dedicated tests have since been removed.

#### #1009 — Time-varying traction and body-force loads

Status: open. Package: tifem. Cited in the code: no.

`traction` and `body_force` are constant in time; only `pressure` can vary, and only on explicit routes. A step load on a body at rest with an undamped integrator and light mass can invert the Newmark predictor. Needed: a time function (ramp or table) on both load types.

#### #1010 — Thermal expansion with per-card initial temperatures

Status: open. Package: tifem. Cited in the code: no.

`physics.mechanics.eigenstrains: [thermal]` is refused when material cards have different initial temperatures. Opening it needs the grouped mechanics-Fourier trial verified with eigenstrains bound (commit, rollback and checkpoint of `EigTemp`/`EigRot`) and an independent reference test.

#### #1011 — Thermal solve every k-th step (solver.n_T_skip > 1)

Status: open. Package: tifem. Cited in the code: no.

`solver.n_T_skip != 1` is refused when the thermal PDE is enabled: skipped steps used to lose their plastic heat. To build: accumulate `Heat_Source * dt` over skipped steps, step the thermal problem with `k * dt` (re-checking the explicit stability limit), and sync `El_Temp` from the nodal field only on thermal steps.

#### #1012 — GTN element deletion on implicit and quasi-static routes

Status: open. Package: tifem. Cited in the code: no.

Element deletion runs only on the explicit GTN routes. On implicit and quasi-static GTN nothing deletes an element: the failure pass reads fields no registry carries, the quasi-static strategy has no failure pass, and the implicit residual does not apply the deletion degradation.

#### #1013 — Forward-Euler phase field on explicit dynamics with the thermal PDE

Status: open. Package: tifem. Cited in the code: no.

`damage.solver_approach: explicit` is refused on `explicit_dynamic` when the thermal PDE is enabled, because the thermal stagger has no forward-Euler phase-field strategy. To build: run the sweep inside the staggered explicit step with the same time levels as the plain route, publish its outputs, and test bitwise equality with the plain route under inert thermal coupling.

#### #1014 — Multi-material widening, second pass

Status: open. Package: tifem. Cited in the code: no.

Variants of grouped per-material execution that stay refused: explicit rate form on HEX20 and TET (and with the compact plastic layout), three or more cards on grouped GTN and spall routes, the remaining generalized-GTN clauses, grouped phase-field history on HEX20, TET and f32, and grouped constant-elastic with reduced integration. Each needs an independent reference test before it is admitted.

#### #1018 — Generalized GTN: implicit FEM route and consistent TL tangent

Status: open. Package: tifem. Cited in the code: no.

`FE_integrator_Disp_Generalized_GTN` runs on explicit routes only, so `tl_tangent='consistent'` is refused there. Needed: an implicit route (committed history, residual at the trial state, cutback), Jacobians of the stress update in `ticonstit` with the same contract as `GTN_Uni`, and finite-difference verification.

#### #1019 — VPF: implicit FEM route and consistent TL tangent

Status: open. Package: tifem. Cited in the code: no.

The VPF integrator (EOS pressure with the F-bar volumetric term) runs on explicit routes only, so `tl_tangent='consistent'` is refused. Needed: an implicit route and a consistent tangent that also differentiates the element-level F-bar term (which couples all Gauss points of an element) and the EOS pressure's dependence on volume and energy history.

#### #1025 — Mushy-zone model, blocked by the melt refusal

Status: open. Package: tifem. Cited in the code: no.

A Gauss point that reaches the melt temperature is a failed trial (cutback or abort) on the classical and generalized GTN routes and on plastic laws whose thermal softening drives strength to zero at `T_melt`. A mushy-zone model (state between solidus and liquidus) needs the step to continue through that point, so the refusal must be replaced or made conditional first.

#### #1034 — Composite boxels with the Chen 2021 interface

Status: open. Package: tifem, tiprpo. Cited in the code: no.

Paused after the geometry and perfect-bond stages. Done: host/device parity test of the Chen (2021) local cohesive law along softening, unload and reload; `tiprpo` voxel-to-HEX8 mesh writer and per-element composite-boxel geometry; perfect-bond demo 27 (laminate column matches the closed form to 3.6e-16). Open: the interface law in `tifem`.

#### #1038 — Backward-Euler viscous phase field for the explicit dynamic route

Status: open. Package: tifem. Cited in the code: no.

Longer-term alternative to forward-Euler damage on the explicit route: solve per mechanical step and damage field `(eta_i s_i / dt) M0 (d^{n+1} - d^n) + R_i(d_t^{n+1}, d_s^{n+1}; H) = 0` with `d^n <= d^{n+1} <= 1`. This removes the explicit phase-field stability limit and keeps the viscosities. The constrained `tisolvers` solvers (PDAS-CG, FISTA) are the starting point, but the viscous mass term and the coupled reaction of the two channels must be part of the solve.

#### #1039 — Phase-field region on part of the mesh

Status: open. Package: tifem. Cited in the code: no.

A phase-field card beside cards without damage is refused under `damage.model: phase_field`. Wanted: a phase-field law with plasticity (coupled spall and shear band) on a small part of the mesh next to elastic and plastic cards, explicit and quasi-static, small strain and total Lagrangian, HEX8 and HEX20, f64, with phase and history stored on the region only. Deferred until after the release.

#### #1082 — Anisotropic yield criteria on the elasto-viscoplastic and classical-GTN routes

Status: open. Package: tifem. Cited in the code: yes.

A material-level `Criterion` (`hill48`, `yld2004_18p`, `yld2011_27p`, `nixon_j2j3`) is read only by the generalized-GTN integrator. On a `Plastic` card (`EVP_Uni`), a classical GTN card (`GTN_Uni`) or a `HyperElastic` card (which reads `HyperElastic.Criterion`) it was accepted and integrated as isotropic J2 on every formulation and analysis type; `SimConfig` now refuses it. Wanted: the anisotropic behaviour brick in the `evp` family with its history and consistent tangent through the plastic integrator, then the refusal lifted route by route with Hill parity tests against the independent oracle.

#### #1088 — tifem composite boxels: a separate material id per phase pair

Status: open. Package: tifem. Cited in the code: no.

On the composite-boxel route a pair element, cut by the interface plane and holding two phases, is bookkept under the lower-numbered phase's material card. Outputs and operations that group by material (volume fractions, per-material averages, per-material solver blocks) therefore count the whole element under one phase. Proposal: give each phase pair its own material id, which needs a decision on how pair ids are numbered and reported.

#### #1238 — HEX20 phase-field residual is not the gradient of an energy

Status: open. Package: tifem. Cited in the code: yes.

On HEX20 the lumped reaction term of the phase-field residual `PF_R` was evaluated at the Gauss-point damage and distributed with the weights `N_i^2 / sum N^2`, so `dR_i/dphi_j` was not symmetric and `PF_R` was not the gradient of any energy; an energy line search could not be made consistent with it. The residual now evaluates the reaction at the nodes with the same weights, which is the gradient of a lumped energy with a diagonal reaction Hessian, and `PF_K` takes the law's second derivatives for every element type (`apps/tifem/tests/unit/pff/test_pf_reaction_lumping_hex20.py`). Still open: the energy-based phase-field solve on HEX20, which needs the matching nodal energy kernel.

#### #1438 — GTN rate_tangent update depended on the load step outside explicit dynamics

Status: open. Package: tifem. Cited in the code: no.

On quasi-static and implicit-dynamic routes the GTN `update_flag: rate_tangent` (Peirce-Needleman rate tangent) gave a void fraction that did not converge with the load step on a notched bar (0.00314 / 0.00161 / 0.00109 at 30 / 60 / 120 increments, against 0.00217 / 0.00199 / 0.00191 with the implicit update). The schema now refuses it unless `analysis_type` is `explicit_dynamic`, and demo 04b uses `update_flag: implicit`. The demo's README gives the results of the implicit update, and its two regression run tests pass with it.

#### #1424 — TL reference force pass rounds strain and deformation gradient at the size of 1 and of the coordinates

Status: open. Package: tifem. Cited in the code: yes.

The reference total-Lagrangian St. Venant-Kirchhoff force pass forms `F = I + H` and then `E = (F^T F - I) / 2`, so H is rounded at the size of 1 and the strain loses about `1 / |E|` in relative accuracy: at `|H|` of about 1e-6 its error against the exact E was about 8.4e5 eps in f64 (relative 2e-10) and 9.4e5 eps in f32 (relative 0.11). It also forms `J = X^T dN` and `F = U^T dN_dX + I` from coordinates and displacements as stored, so on a mesh far from the origin J and H are rounded at the size of X and u. The native force pass on `ti.nw.elements` forms `E = (H + H^T + H^T H) / 2` and takes X and u relative to node 0, and is the more accurate at small strain and, ten cells from the origin, in the force; at the origin under a large rotation the two are about equally accurate. Wanted: the same two changes in the reference body. `apps/tifem/tests/integration/elements/test_svk_force_native_elements.py` reports the reference's error without asserting on it.

#### #1486 — Move a pressure load to the face exposed by element erosion

Status: open. Package: tifem. Cited in the code: yes.

A pressure load ends when element erosion deletes the element that carries it. The face exposed behind that element then has no load, which is right for a pressure plate and wrong for a gas or a fluid. Wanted: an option, off by default, that moves the load to the exposed faces that can be reached from the loaded side, with its work in the erosion energy ledger, for HEX8 and then HEX20, on one and on several GPUs.

### tifft (4)

#### #799 — launch_kernel segfaults in the aniso and wiring integration tiers

Status: open. Package: tifft. Cited in the code: no.

`TestPFFConvergedResidual` segfaults when run alone, and in multi-test runs `taichi launch_kernel` crashes on a different aniso or wiring test each time. Reproduced on the base before the change that exposed it; `TI_OFFLINE_CACHE=0` does not help. A full `apps/tifft/tests` run cannot complete in one invocation. Suspected accumulation of runtime state across fixtures.

#### #866 — refresh_pf_ell_ratio runs per re-linearisation under pff_lhs_mode=newton

Status: open. Package: tifft. Cited in the code: yes.

`refresh_pf_ell_ratio` and `pff_operator_builder` are documented as once per stagger, but under `pff_lhs_mode="newton"` the builder runs on every re-linearisation (up to `newton_inner_maxiter`, 30 by default). The documentation is wrong, and for anisotropic-ell decks the refresh costs a full-lattice host round trip each time. Inactive for scalar `ell`.

#### #1029 — AT1 damage onset loses the mechanical solve at one load level

Status: open. Package: tifft. Cited in the code: no.

On the standard `implicit_stag` route (CG), an 8x8x8 two-phase `random_spheres` deck with `eps_xx` ramped to 8.5e-3 fails in the third step: the first phase solve drives one voxel to damage 1.0 and the mechanical solve then fails with a `RuntimeError`, while a ramp to 1e-2 converges.

#### #1035 — Energy route has no stress output and no checkpoint/restart

Status: open. Package: tifft. Cited in the code: no.

`solver.route: variational_energy` (experimental) writes damage and strain only and cannot checkpoint or restart. Also open: `config/variational_energy.py` (the earlier pilot binding) is reachable only from its own unit test.

### tipf (3)

#### #951 — Demo pf/05_binary_allen_cahn_mixed_bc_3d retired

Status: open. Package: tipf. Cited in the code: no.

Retired because mobility times dt is about 1e-21, so the field never changes.

#### #952 — Demo pf/01a_three_phase_liquid_layer_gb_2d_binary_ac retired

Status: open. Package: tipf. Cited in the code: yes.

Retired because `config_binary_ac.yaml` has mobility times dt of about 1e-21, so the field never changes.

#### #977 — KKS concentration update is explicit

Status: open. Package: tipf, ticonstit. Cited in the code: yes.

`ImplicitFDStrategy` solves phi implicitly, but the KKS concentration update stays forward-Euler. Above about `dt * D_liq / dx^2 = 1.5` (several times `dt_c = dx^2 / (4 D_max)`) `c` develops a growing checkerboard oscillation, the undamped partition Newton overshoots `c_l = 1`, `log(1 - c_l)` gives NaN, and the fields blow up. Now guarded: `dt > dt_c` raises a "concentration update is explicit" error and non-finite state is reported. Open: sub-stepping `c` or a backward-Euler concentration update through `tisolvers` for large steps; documentation of the limit; and stagnation of the outer phi Newton at 12 to 50 times `dt_c`.

### tools/docs (2)

#### #1102 — Regenerate the tifem and tisolvers reference docs

Status: open. Package: tifem, tisolvers. Cited in the code: no.

The generation manifests of the `tifem` and `tisolvers` reference pages record a base from 2026-05-19. The generated API pages of both members are fact-checked against the current code and corrected by hand for the beta; a full regeneration, which also brings the manifests up to date, is still to do. No tool rewrites the manifest alone, so it needs a full documentation-generator run per member.

#### #1439 — Round-bar mesh of demos 04 and 04b had no notch at z = 10

Status: open. Package: tools, examples. Cited in the code: yes.

`tools/gen_fem_meshes.py` warped the quarter round bar so that the notch plane kept the full radius 5 mm and two grooves beside it ended in one-layer steps back to 5 mm. The generator now builds the documented semicircular groove (radius 2.5 mm centred at z = 10, root radius 2.5 mm), the demo mesh has a new digest, and a geometry test checks the profile. Both demos have been run on the corrected mesh, and their READMEs give those results.

## Closed

### ticonstit (24)

#### #10 — Unit tests for the psi_drive decomposition adapter

Status: closed 2026-04-24. Package: ticonstit. Cited in the code: yes.

Unit tests for `psi_drive` of the ASB, SPALL and COUPLED (`drive_mode` `dev` and `vol+`) decompositions: a one-element CPU f64 kernel is compared with a NumPy reference at `rtol=1e-10`, and the running maximum is checked against a synthetic history. Delivered together with the `psi_drive` signature fix.

#### #538 — One registry-dispatched material builder

Status: closed 2026-07-11. Package: ticonstit. Cited in the code: yes.

`Mat_Obj_builder` had separate builder functions per model family. They are unified into `build_material` / `build_materials`, dispatched through a material-family registry. The old entry points remain as thin shims (migration of callers: #693).

#### #551 — GTN adiabatic heating in the rate tangent

Status: closed 2026-06-24. Package: ticonstit. Cited in the code: yes.

Wires the adiabatic self-heating source `dT = chi * sigma:dEp / (rho cp)` (Taylor-Quinney factor `chi`) into the rate-tangent integrator, so thermal softening can feed back into localization.

#### #604 — Runge-Kutta brick for smooth ODE evolution

Status: closed 2026-07-04. Package: ticonstit. Cited in the code: yes.

A classical fourth-order Runge-Kutta `@ti.func` step for smooth internal-variable evolution, as a constitutive brick.

#### #605 — MultipleIsotropicMisesFlows brick

Status: closed 2026-07-05. Package: ticonstit. Cited in the code: yes.

Several isotropic von Mises mechanisms competing through one shared yield surface, as a constitutive brick with a flow-contribution contract.

#### #606 — Additional local-solve algorithms (config-gated)

Status: closed 2026-07-05. Package: ticonstit. Cited in the code: yes.

A config-gated dispatch over small fixed-size local solves (`N <= 4`) for constitutive updates.

#### #612 — Material-point harness, hardening-law catalogue and crystal-plasticity point model

Status: closed 2026-07-05. Package: ticonstit. Cited in the code: yes.

Umbrella for three pieces: an MTest-like material-point test harness, a catalogue of hardening laws, and an isolated crystal-plasticity point model. Delivered; the hand-authored carriers are tracked in #641 and the FEM/FFT integration in #642.

#### #615 — Crystal plasticity point model

Status: closed 2026-07-05. Package: ticonstit. Cited in the code: yes.

Small-strain single-crystal viscoplastic point model (`bricks/crystal_plasticity.py`) with slip systems, an implicit slip-increment Newton solve, interaction-matrix hardening and a consistent tangent. Delivered as a gated point model; production integration is #642.

#### #617 — ticonstit.registry

Status: closed 2026-07-01. Package: ticonstit. Cited in the code: yes.

A pure-Python registry (no Taichi or SymPy import) through which generated constitutive laws register on `import ticonstit`.

#### #733 — Anisotropic plasticity phase 3: generic small-strain plastic return

Status: closed 2026-07-19. Package: ticonstit. Cited in the code: yes.

J2 and Hill 1948 criteria, a coupled Newton return, the exact algorithmic tangent, local substepping and legacy Hill compatibility.

#### #734 — Anisotropic plasticity phase 4: Yld transformed-spectral models

Status: closed 2026-07-19. Package: ticonstit. Cited in the code: yes.

Yld2004 and Yld2011 yield criteria with derivative backends, benchmarked and integrated into the plastic return.

#### #736 — Anisotropic plasticity phase 1: base and independent oracles

Status: closed 2026-07-16. Package: ticonstit. Cited in the code: yes.

Base certification, convention freeze and extraction of independent reference implementations used as oracles.

#### #737 — Anisotropic plasticity phase 5: Nixon strength-differential model

Status: closed 2026-07-22. Package: ticonstit. Cited in the code: yes.

Nixon strength-differential criterion with rate hardening.

#### #739 — Anisotropic plasticity phase 8: finite-strain registered behaviour

Status: closed 2026-08-16. Package: ticonstit. Cited in the code: yes.

Registers the Hencky associative plasticity block, a single `log_strain_associative` table and the finite-strain compatibility wrappers. Closed with the follow-ups filed separately (#760, #768, #769, #778, #779).

#### #748 — Remediation of the anisotropic plasticity review

Status: closed 2026-07-20. Package: ticonstit. Cited in the code: yes.

Plan covering findings of three adversarial reviews of the anisotropic plasticity work: unit-locked MPa assumptions, silent convergence-control and tangent-failure contracts, untested GPU and SI-unit paths. Delivered in one remediation phase.

#### #749 — Remediation phase R of the anisotropic plasticity review

Status: closed 2026-07-20. Package: ticonstit. Cited in the code: yes.

The single phase of #748: correctness core, contract repairs, performance and hygiene, and a parameter decision.

#### #760 — NixonRateHardening: rate-free static_yield and m=0 over-rejection

Status: closed 2026-10-22. Package: ticonstit. Cited in the code: yes.

Two rate-semantics defects: `static_yield` is rate-free while `eval_components` is rate-dependent, which makes `dlam(w)` discontinuous at first yield, and the rate-floor normality check rejects valid `m = 0` cards. Both fixed.

#### #761 — Oracle golden test hard-coded one generation date

Status: closed 2026-09-29. Package: ticonstit. Cited in the code: yes.

A regression test asserted the same `generation_date` for three golden files that were generated on different dates. Test-data fix.

#### #764 — Yld exponent not re-checked after narrowing to the device dtype

Status: closed 2026-09-29. Package: ticonstit. Cited in the code: yes.

The Yld2004/Yld2011 constructors checked `a > 1` in host precision but only finiteness after narrowing, so an f32 exponent such as `1.00000001` became exactly 1 on the device and degenerated the criterion. The check now runs after narrowing.

#### #769 — sym_eig3 returned NaN for ordinary deformations

Status: closed 2026-08-16. Package: ticonstit. Cited in the code: yes.

Two defects in the closed-form symmetric 3x3 eigensolver made every finite-strain law (`LogStrainJ2`, `LogStrainHill`, the Hencky block) return non-finite results from a one percent isotropic expansion. The solver is now robust for degenerate and wide spectra.

#### #782 — sym_eig3 lost about 7 digits near a double root

Status: closed 2026-08-09. Package: ticonstit. Cited in the code: yes.

At a uniaxial stretch the trial elastic strain has a near-repeated eigenvalue pair and the device lost about 7 digits, refuting the documented "1e-9, harmless" bound. Two candidate solvers were compared on degenerate spectra and the surviving one adopted.

#### #892 — Runtime material constants as a production option

Status: closed 2026-11-27. Package: ticonstit. Cited in the code: no.

Production runs can store material values in fields instead of compiling them into the kernel, so a parameter sweep reuses one compiled kernel and the offline cache. Done in ticonstit 0.18.0 for the Hill48, Yld2004, Yld2011, classical GTN and generalized GTN routes (criterion parameters, elastic constants, heating values, Johnson-Cook, power-law and Voce hardening). The routes that still compile their values in are tracked in #1183.

#### #909 — CUDA failures of the anisotropic plasticity block

Status: closed 2026-11-02. Package: ticonstit. Cited in the code: yes.

Two Linux CUDA failures of the generalized anisotropic GTN qualification: a hydrostatic-apex Hessian assertion and a native abort in a Taichi-compiled kernel (a store of mismatched tensor shapes under CFG optimisation). Both were traced and fixed, and the anisotropic, Yld, Hill48 and generalized GTN test files run green on CUDA in the release gate.

#### #934 — CUDA_ERROR_MISALIGNED_ADDRESS in the Hencky associative block

Status: closed 2026-11-02. Package: ticonstit. Cited in the code: yes.

`HenckyAssociativePlasticityBlock.eval_pk1_state` raised a misaligned-address error on CUDA (and brought the whole process down), while CPU runs were green. Cause: tensor temporaries split across offloaded tasks by the compiler. Fixed by wrapping the affected temporaries; `tools/ti_diagnostics` captures such layouts.

### tisolvers (6)

#### #259 — projected_grad_norm allocated a Taichi field on every call

Status: closed 2026-05-21. Package: tisolvers. Cited in the code: yes.

The projected-gradient convergence check allocated a scalar field per call. As a workaround the tifft damage solver capped the inner `PFFSubSolver.max_stagger` at 1, which diverged from the configured solver. The workspace is now persistent and the cap is removed.

#### #273 — Block-Jacobi determinant floor was not dtype-aware

Status: closed 2026-05-21. Package: tisolvers. Cited in the code: yes.

`block_jacobi.py` used a fixed near-zero floor of `1e-300`, which only suits `ti.f64`. The floor now follows the dtype so that `1 / floor` stays representable.

#### #598 — Eleven failing tests after the de-scipy work

Status: closed 2026-07-11. Package: tisolvers. Cited in the code: yes.

Failures in `libs/tisolvers/tests` from an incomplete scipy-CSR drop-in (`NpCSR`) and preconditioner/Krylov convergence cascading into PDAS-VI. Fixed.

#### #695 — FISTASolver.estimate_lipschitz collapsed on a zero initial guess

Status: closed 2026-07-12. Package: tisolvers. Cited in the code: yes.

The power iteration was seeded from the caller's field, so a zero cold start gave a Lipschitz estimate of 0, a clamped step size of 1e12 and a badly wrong solution that still reported `converged=True`. It now falls back to a deterministic index-hashed pseudo-random seed (`_fill_power_seed`).

#### #806 — Box-constrained L-BFGS for monolithic energy minimisation

Status: closed 2026-09-28. Package: tisolvers. Cited in the code: yes.

A projected quasi-Newton solver with bounds (`phi` in `[phi_old, 1]`) for minimising the full phase-field energy with one outer loop. Implemented as the box-constrained L-BFGS adapter.

#### #1020 — Test failures on Linux CUDA in tisolvers, tipf and damage seeding

Status: closed 2026-11-19. Package: tisolvers. Cited in the code: yes.

Tolerance and harness problems that appeared only on Linux CUDA: a golden trajectory without an absolute floor, a boundary-exact spread in a clustered-pencil test, assertions about the default fused orthogonalization that cannot hold on a GPU, and residual limits at the edge of rounding. None was a wrong result.

### tiprpo (7)

#### #682 — Graduation phase 1: decompose the seeding monolith

Status: closed 2026-07-11. Package: tiprpo. Cited in the code: yes.

Splits the damage-seeding module into smaller units as part of the `tiprpo` graduation.

#### #683 — Graduation phase 2: contract surfaces toward ticonstit and tisolvers

Status: closed 2026-07-11. Package: tiprpo. Cited in the code: yes.

Adds a phase-field constitutive contract, a constrained-solver contract, cross-package contract tests and their documentation.

#### #684 — Graduation phase 3: config-driven explicit/implicit equilibrium swap

Status: closed 2026-07-12. Package: tiprpo. Cited in the code: yes.

Lets seeding switch between an explicit and an implicit equilibrium solve from configuration, in the `tifem` idiom.

#### #685 — Graduation phase 4: member housekeeping

Status: closed 2026-07-12. Package: tiprpo. Cited in the code: yes.

Tiered test layout, CI wiring, wheel build and documentation for `tiprpo` (version 0.2.0 alpha).

#### #801 — Pore patterns made method=taylor silently degenerate

Status: closed 2026-09-29. Package: tiprpo. Cited in the code: yes.

Pore patterns always carry an analytic gradient, which is zero at the window centre, so `seeder.run(method="taylor")` returned a uniform field with no pore instead of raising. Fixed.

#### #802 — Ellipsoid analytic gradient is the surface normal, not the gradient of the profile

Status: closed 2026-08-20. Package: tiprpo. Cited in the code: yes.

For ellipsoid and superellipsoid patterns the analytic `grad` was the unit pseudo-distance normal, which differs from the gradient of the evaluated profile by up to 70 percent in the decaying tail. Documented and corrected.

#### #803 — Equilibrium tests omitted surface_eps and fd_grad

Status: closed 2026-09-29. Package: tiprpo. Cited in the code: yes.

The library-side pore-pattern equilibrium tests did not pass the `surface_eps` and `fd_grad` keywords that the apps forward. Test coverage added.

### tifem (31)

#### #270 — Duplicated has_plasticity logic

Status: closed 2026-05-21. Package: tifem. Cited in the code: yes.

`has_plasticity` was derived separately in the quasi-static strategy, the staggered strategy and the field allocator. There is now one predicate, `tifem.Sim_managers.config.predicates.has_plasticity`.

#### #271 — Duplicated assemble_block_jacobi wrappers in the FE integrators

Status: closed 2026-05-21. Package: tifem. Cited in the code: yes.

The near-identical `assemble_block_jacobi()` wrappers of the elastic, plastic, phase-field and viscoplastic integrators were hoisted into one mixin (`BlockJacobiAssemblerMixin`).

#### #272 — Duplication between stiffness and tangent _full kernels

Status: closed 2026-05-21. Package: tifem. Cited in the code: yes.

The stiffness and tangent `_full` kernels of the integrator family repeated the same element loop. They now share a single mirror-template kernel.

#### #321 — History-approach phase-field solve crashed (CGPCGSolver has no set_rhs)

Status: closed 2026-05-22. Package: tifem. Cited in the code: yes.

With `physics.damage.solver_approach: history` the first phase-field solve raised `AttributeError: 'CGPCGSolver' object has no attribute 'set_rhs'`: the history path builds a linear solver, but the shared solve helper drove it through the constrained-damage interface. Fixed in the helper's dispatch.

#### #322 — Constrained damage_solver path: double irreversibility and warm-step right-hand side

Status: closed 2026-05-22. Package: tifem. Cited in the code: yes.

On the constrained path (FISTA, PDAS, hybrid) irreversibility was enforced twice (history variable `H = max(psi, H_old)` and the box constraint), and the warm-step right-hand side `-R` was only valid at `Phi = 0`. The solve now assembles `b = A Phi - R(Phi)` at the clean state.

#### #338 — TL tangent: skip G and the PK2 conversion when geometric_stiffness is off

Status: closed 2026-10-22. Package: tifem. Cited in the code: yes.

The Total-Lagrangian stiffness routes computed `get_G` and the PK2 conversion even when `geometric_stiffness` was disabled. Both are now evaluated only when the geometric term is compiled in. Results are unchanged.

#### #351 — Staggered two-variable phase field (spall and shear)

Status: closed 2026-05-29. Package: tifem. Cited in the code: yes.

Plan for a second nodal phase field so that spall (volumetric-tensile driven) and shear-band (deviatoric driven) damage are solved separately in a stagger instead of being summed into one field. Delivered. A routing regression found on the way (non-damage configs reaching the phase-field integrator) is also fixed.

#### #424 — Cohesive interface: in-plane shear tangent collapsed at zero shear opening

Status: closed 2026-06-11. Package: tifem. Cited in the code: yes.

`CohesiveInterface` assembled the in-plane shear block from the secant stiffness and the shear direction, both of which vanish at exactly `delta_s = 0` (pure mode I), so the block was zero although the elastic transverse stiffness is `(1 - d) K_s`. The tangent is now rank-deficient-safe: it falls back to the isotropic `K_s`. Regression test: `test_cohesive_interface.py`.

#### #427 — Stale material-factory tests

Status: closed 2026-06-18. Package: tifem. Cited in the code: no.

Four tests in `test_unified_material_factory.py` failed in isolation because they targeted a retired `PowerLawSimp` shim and an outdated `PlasticParams` type. Test drift only, no production defect; the tests were updated.

#### #443 — Phase-field stagger allocator crashed on a config without solver_approach

Status: closed 2026-06-18. Package: tifem. Cited in the code: yes.

The quasi-static allocator read `damage.solver_approach` unconditionally and raised `AttributeError` for configs that do not carry it. The allocator now tolerates the missing attribute.

#### #445 — Cohesive residual was not idempotent

Status: closed 2026-07-06. Package: tifem. Cited in the code: yes.

The irreversible cohesive history (`max_delta`, damage) was written on every force evaluation, including line-search and Jacobian-vector trial evaluations, so rejected trials changed the state. History is now transactional: residual probes never commit, accepted steps do. Regression test: `test_cohesive_history_transactional_commit.py`.

#### #446 — f32 simulations built the cohesive element in f64

Status: closed 2026-07-11. Package: tifem. Cited in the code: yes.

`component_factory` created `CohesiveInterface` without the workspace dtype, so an f32 simulation silently carried f64 cohesive fields. `ti_type` is now threaded through the component and material factories.

#### #448 — Hand-rolled tifem preconditioners replaced by tisolvers

Status: closed 2026-06-18. Package: tifem. Cited in the code: yes.

The phase-field block-Jacobi preconditioner of `tifem` stored per-element reciprocals and summed them at shared nodes (`sum(1/d_e)` instead of `1/sum(d_e)`), which is wrong on non-uniform meshes. All local preconditioners now use the `tisolvers` `PreconditionerBase` implementations.

#### #531 — GTN rate tangent: PHICHK-style corrector

Status: closed 2026-06-24. Package: tifem. Cited in the code: yes.

Aligns the inner phase corrector of the GTN rate tangent with the PHICHK reference: a step cap and an exact Newton iteration on the matrix flow stress. Available as `corrector: newton_sbar`, which widens the stable envelope for coarse, high-triaxiality steps.

#### #534 — hp_multigrid failed in an end-to-end tifem Newton-Krylov solve

Status: closed 2026-06-24. Package: tifem. Cited in the code: yes.

The `hp_multigrid` preconditioner passed its mock-based tests but failed on the first real tifem solve despite a correct AMG and an SPD operator; the cause was an integration defect in how the operator reached the preconditioner. Fixed; `test_hpmg_amg_convergence_win.py` guards it.

#### #537 — GTN element deletion and gradual nodal-force degradation

Status: closed 2026-06-24. Package: tifem. Cited in the code: yes.

Element deletion (an element vanishes when more than a configurable fraction of its Gauss points reach the failure porosity) and a linear ramp of the frozen nodal force over a configurable number of steps were inert. Both are implemented and configurable (`gp_failure_fraction`, ramp length).

#### #552 — GTN stress-nucleation loading detector

Status: closed 2026-06-24. Package: tifem. Cited in the code: yes.

The `isnuc` flag, which allows stress nucleation only at a new peak of `sigma_eq + p` (the running maximum per Gauss point), was an input that no driver set. The drivers now own the detector.

#### #553 — Stale config-schema tests

Status: closed 2026-06-23. Package: tifem. Cited in the code: yes.

Two schema tests were outdated: `velocity` is a legitimate Dirichlet field, and the rule that GTN requires explicit dynamics no longer applies. Runnable physics pairs are checked by the orchestrator, not by the schema.

#### #554 — Stale tests after the physics-combination rework

Status: closed 2026-07-10. Package: tifem. Cited in the code: yes.

A batch of 23 failing tests in `apps/tifem` (process meta-tests and orchestrator-combination drift) that were independent of ongoing GTN work. Triaged and fixed or removed.

#### #768 — Hyperelastic materials got f64 carriers in an f32 simulation

Status: closed 2026-08-16. Package: tifem. Cited in the code: yes.

`material_factory` built the hyperelastic family without `ti_type`, so f32 simulations received f64 carriers. The dtype is now threaded through. Models that are not f32-correct report so explicitly.

#### #899 — hp_multigrid ran out of host memory on a 43,662-DOF plate

Status: closed 2026-10-22. Package: tifem. Cited in the code: yes.

The `cg` + `hp_multigrid` route exceeded 24 GB of host memory on a small-strain plate with 43,662 free DOF while `cg` + `diagonal` ran in a few GB. Fixed by keying the AMG setup on the operator's tangent revision so unchanged tangents are not re-coarsened. Remaining leaks and the shallow hierarchy: #930, #985.

#### #929 — Corotational TL: K missed the Hughes-Winget midpoint-strain term

Status: closed 2026-10-22. Package: tifem. Cited in the code: yes.

The tangent of the corotational Hughes-Winget plastic route omitted the derivative of the midpoint strain `sym(H (I + H/2)^-1)`, so `K` differed from the finite-difference derivative of the residual by about `0.5 eps` (first order, no spin). Fixed with a pull-back stress modulus and the option `physics.mechanics.tl_tangent`. The spin term is #333.

#### #953 — Demo 24: legacy_control material block failed validation

Status: closed 2026-11-04. Package: tifem. Cited in the code: yes.

The `legacy_control` Voce material block of the anisotropic plasticity demo no longer validated against `MaterialConfig`, so the published modes and the run path had drifted apart. Fixed.

#### #958 — Explicit GTN: porosity started at 0 and went negative

Status: closed 2026-11-04. Package: tifem. Cited in the code: yes.

Without `VolFrc0` the explicit GTN path skipped seeding so porosity started at 0 instead of `f_0`, and it could reach negative values under compression. The live porosity is now seeded at `f_0` and bounded.

#### #961 — Intermittent segfault in demo 13 when demos 10-12 run first

Status: closed 2026-11-05. Package: tifem. Cited in the code: yes.

A mid-test `ti.reset()` with live objects segfaulted in a later demo's preconditioner (arm64 Taichi heap layout). Test helpers now collect the previous test's objects before resetting.

#### #995 — Newmark JVP constant test fails on main

Status: closed 2026-11-23. Package: tifem. Cited in the code: no.

A test of the Newmark Jacobian-vector-product constant was reported as failing on `main`. Re-checking on `main` (CPU, f64) showed that the matching tests pass, including the check of the Newmark effective tangent against a finite-difference directional derivative and the check that the adaptive-step error estimate vanishes for constant acceleration, so the issue was closed without a code change. CUDA was not checked.

#### #1016 — Implicit GTN: rate-dependent power-law matrix stalls just past yield

Status: closed 2026-12-01. Package: tifem, ticonstit. Cited in the code: yes.

With a rate-dependent power-law matrix (`m = 0.02`) the rate factor `max(edot/edot0, 1e-12)^m` is 0.575 at zero rate, and the lagged rate iteration of the local return (`GTN_Uni._Implicit_impl`) does not converge for Gauss points just past yield; the global residual stalls (step recovers only by cutback) with the default and the consistent tangent. The problem is in the residual, not the tangent. The rate factors are now 1 at zero rate (`(1 + x)^m`, `1 + C ln(1 + x)`), and the local return still fails at explicit time steps: with a Johnson-Cook matrix (`C` from 1e-3 to 0.05) it does not converge at `dt <= 1e-6` s just past yield, while the rate-tangent return does. Fixed in ticonstit: the return solves the closure `(1 - f0) d eps_M sigma_bar(d eps_M / dt) = p dEp + q dEq` at every iterate and its Newton matrix is the exact Jacobian, the one the consistent tangent uses; the lagged rate was a fixed-point iteration whose contraction factor grows as `1/dt`.

#### #1037 — Subcycle the forward-Euler phase-field update inside the mechanical step

Status: closed 2026-11-21. Package: tifem. Cited in the code: yes.

The explicit forward-Euler phase-field route sized the whole step by the damage limits, so the mechanics ran 6 to 40 times more often than its own CFL limit requires. The step is now sized by the mechanical limit with the damage fields advanced in sub-steps. A backward-Euler alternative is #1038.

#### #1055 — The erosion pass copies full fields between device and host

Status: closed 2026-11-23. Package: tifem. Cited in the code: no.

On explicit routes, a step in which an element eroded made about 22 full-field device/host copies (mass, velocity, acceleration, previous-step arrays, damage-mass rebuild, contact extension, and others); on a 3-million-node mesh an eroding step cost about 19 s against 0.125 s for an ordinary step. Since tifem 0.6.2 the erosion event runs on the device. Measured on a GPU, the subcycled fem/26 3-D run took 8,605 s against 24,472 s before.

#### #1017 — A GTN material card without physics.damage.model: gtn runs on the plain plastic integrator

Status: closed 2026-11-23. Package: tifem. Cited in the code: yes.

A card with a GTN block or a `GeneralizedAnisotropicGTN` behaviour is now refused at configuration validation unless `physics.damage: {enabled: true, model: gtn}` is set.

#### #1028 — L-BFGS and FR-NCG nonlinear solvers have no energy to minimise

Status: closed 2026-11-23. Package: tifem. Cited in the code: yes.

The energy minimisers (L-BFGS, FR-NCG) are refused at configuration validation on every tifem route, and the message names the solvers available for each analysis type.

### tifft (11)

#### #228 — Regression baseline for demo 01 against an independent FFT-Galerkin reference

Status: closed 2026-08-16. Package: tifft. Cited in the code: yes.

End-to-end regression test for the elastic phase-field demo 01 against reference output from an independent FFT-Galerkin code, with deterministic Torch settings and per-backend tolerance bands. Closed as no longer relevant: the reference file was never supplied. The skipped regression test was removed on 2026-10-19, so nothing is skipped any more.

#### #229 — Regression baseline for demo 02 against an independent FFT-Galerkin reference

Status: closed 2026-08-16. Package: tifft. Cited in the code: yes.

Same contract as #228, for the constrained-damage demo 02. Closed as no longer relevant; its skipped regression test was removed on 2026-10-19.

#### #239 — phi_solver.inner_method was not forwarded to the PDAS solver

Status: closed 2026-05-21. Package: tifft. Cited in the code: yes.

`SolverFactory.build_damage` never passed `inner_method` (`cg`, `minres`, `gmres`) to the PDAS-VI solver, so the schema choice had no effect. The option is now forwarded and documented.

#### #260 — Fail fast on a partial set of damage-provider overrides

Status: closed 2026-06-18. Package: tifft. Cited in the code: yes.

With damage enabled, supplying only some of the provider hooks (for example only `loading_fn`) skipped the production data bridge and failed later because the phase-field provider was missing. `UnifiedSimManager` now rejects an incomplete override set up front and lists the missing hooks.

#### #264 — AT1 degradation support

Status: closed 2026-05-21. Package: tifft. Cited in the code: yes.

Decision on whether the fracture workflow supports AT1. It does: `PFParams.xi` selects the crack geometric function (`xi=1` AT1, the default with `c_alpha = 8/3`; `xi=0` AT2; `xi=2` Wu PF-CZM), other values are rejected.

#### #462 — rotated, fd and central frequency schemes used the integer wavenumber

Status: closed 2026-06-14. Package: tifft. Cited in the code: yes.

The three non-standard frequency schemes fed the bare mode index into their trigonometric symbols instead of the phase `2*pi*k/N`, so they did not implement their stencils and gave grid-spacing-dependent results. The `standard` scheme was not affected. Fixed in `Operators/Frequencies.py`.

#### #483 — Unify small- and finite-strain stress and tangent through ticonstit

Status: closed 2026-07-11. Package: tifft. Cited in the code: yes.

tifft carried two constitutive conventions: hand-written small-strain kernels with a transposed double-contraction layout, and finite-strain laws called through `ticonstit`. Both small- and finite-strain paths now go through the `ticonstit` callables and the hand-written kernels are retired.

#### #579 — PFF demos 01 and 02 produced no damage

Status: closed 2026-06-25. Package: tifft. Cited in the code: yes.

Both demos were under-loaded: damage stayed zero at every load step, and loading harder to nucleation made the mechanical solve diverge. Fixed with a seeded-notch recipe and a residual stiffness floor in the demo configs.

#### #798 — Seeded-demo tests referenced a removed driver

Status: closed 2026-09-29. Package: tifft. Cited in the code: yes.

Two end-to-end tests pointed at a driver script that had been moved. The tests were repointed.

#### #865 — tau='auto' costs a device-host-device round trip per re-linearisation

Status: closed 2026-11-02. Package: tifft. Cited in the code: yes.

With the viscous regularisation set to automatic, each re-linearisation rebuilt the full right-hand side only to measure the minimum raw stiffness. Reworked to avoid the duplicated assembly.

#### #901 — from_sim_data classified fiber-modal tows as modal_amor

Status: closed 2026-10-22. Package: tifft. Cited in the code: yes.

`PureMaterialResponseProvider.from_sim_data` would have served the plain modal-Amor response instead of the fiber-modal law for a pure tow material. Latent; fixed.

### tipf (6)

#### #666 — ExplicitFDStrategy tied to KKS kernel names

Status: closed 2026-07-13. Package: tipf. Cited in the code: yes.

`ExplicitFDStrategy.step()` hard-coded the KKS kernel names and always read `model.c` and `model.T`, forcing single-field models to carry placeholder fields. The strategy is now model-agnostic (species-free models run without KKS-only kernels or phantom fields).

#### #669 — Neumann boundary variant of the stencil operators

Status: closed 2026-07-13. Package: tipf. Cited in the code: yes.

The matrix-free stencil Laplacian and Helmholtz operators supported periodic boundaries only. A Neumann variant was added (follow-up in #708).

#### #708 — 3-D Neumann and matrix-free Dirichlet boundary conditions

Status: closed 2026-07-16. Package: tipf. Cited in the code: yes.

Plan to give tipf mixed-face 3-D Neumann (no-flux) and exact Dirichlet conditions for Binary Allen-Cahn and KKS: per-field compiled boundary ownership, matrix-free exact lifting and conservative total species fluxes. Delivered.

#### #712 — Boundary conditions phase 4: exact matrix-free lifting

Status: closed 2026-07-15. Package: tipf. Cited in the code: yes.

Matrix-free exact lifting of Dirichlet values, part of #708.

#### #713 — Boundary conditions phase 5: Binary Allen-Cahn in 3-D and IMEX

Status: closed 2026-07-15. Package: tipf. Cited in the code: yes.

3-D Binary Allen-Cahn and its IMEX variant with the new boundary handling, part of #708.

#### #715 — Boundary conditions phase 7: manager integration, migration, examples and docs

Status: closed 2026-07-15. Package: tipf. Cited in the code: yes.

Wires the boundary conditions of #708 into the manager, adds a migration path for old cases, examples and documentation.

### tools/docs (8)

#### #245 — Onboarding pass for the demos and documentation

Status: closed 2026-06-18. Package: tools/docs. Cited in the code: yes.

Demo READMEs and the override-contract documentation were reworked so that a new user can install the project and run demo 01 with damage enabled in under 15 minutes, and knows where to look when something breaks.

#### #269 — Fragile repository-root lookup in a regression test

Status: closed 2026-05-21. Package: tools/docs. Cited in the code: yes.

A test located the repository root with a hard-coded `parents[4]`. Replaced by the shared helper `tools.repo_paths.repo_root()`.

#### #403 — Automated end-to-end tests for the configuration GUI

Status: closed 2026-07-19. Package: tools/docs. Cited in the code: yes.

Deferred item: end-to-end tests of the desktop configuration GUI on a Linux CI runner (the macOS web view exposes no WebDriver endpoint, so the real shell cannot be automated there). The GUI lives in the separate NW_Studio repository.

#### #404 — Bundled GUI app never booted its backend process

Status: closed 2026-07-19. Package: tools/docs. Cited in the code: yes.

The packaged desktop configuration GUI stayed on "waiting for backend": on a fresh launch the workspace-picker event was emitted before the front end listened for it. Fixed in the GUI repository.

#### #650 — Configuration GUI v2

Status: closed 2026-07-09. Package: tools/docs. Cited in the code: yes.

Plan to rebuild the tifem configuration GUI around a workflow generator that reads capabilities from source, schema, factories, demos and regression tests instead of hand-maintained rules. Delivered in the GUI repository.

#### #675 — Robustness fixes in development helper scripts

Status: closed 2026-09-29. Package: tools/docs. Cited in the code: yes.

Eight defensive fixes (null or non-dict JSON, unset variables, text encoding, API pagination) in helper scripts of the development tooling, which is not part of the public tree.

#### #678 — Baseline test-suite triage of 2026-07-10

Status: closed 2026-07-11. Package: tools/docs. Cited in the code: yes.

A serial full re-run of the member suites listed the baseline failures at that date: test pollution and an environment problem in `ticonstit`, a collection abort in `tifem` (optional web dependency), and parity drift in `tiprpo`. Each was fixed or filed separately.

#### #697 — Re-enable the tiprpo GitHub CI

Status: closed 2026-10-22. Package: tools/docs. Cited in the code: yes.

Taichi runtime failures on hosted runners had led to local-only verification for `tiprpo`. Tracked the triage and re-enabling of the hosted CI for it.

## Stale citations

Numbers cited in the tree whose tracker entry does not match the citation.

- #48 — Cited in `docs/libs/tiprpo/damage_seeding/DOCS.md` as an issue about host-device synchronisation in the damage-seeding bucket grid. The entry with this number in the tracker is an unrelated closed changelog task, so the number probably refers to another tracker.

## Pull requests cited in the code

| Number | Title | Merged |
|---|---|---|
| #20 | leftovers1: consume psi_drive shim fix + FISTA Lipschitz floor + remove two tifem workarounds (Phases 2+3+4) | 2026-04-26 |
| #28 | leftovers2: review-driven correctness pass (plan landed, execution incoming) | 2026-04-26 |
| #50 | feat(demos): generate the 7 unique HEX8 meshes for all 9 FEM demos | 2026-04-27 |
| #112 | Stabilize demo12 explicit dynamics and retire legacy staggered tests | 2026-05-06 |
| #152 | feat(tisolvers): AdditiveSchwarz preconditioner — plan, scaffold, Phase 1 | 2026-05-12 |
| #350 | ⚡ Bolt: Optimize np.unique array conversion | closed, not merged |
| #366 | perf(tisolvers): kill 100%-per-call JIT recompile in 14 axpy/scale kernels (6.4× speedup) | 2026-05-31 |
| #372 | krylov_dot_reduction: BiCGSTAB + MINRES + GMRES launch-count fusion (plan-final) | 2026-05-31 |
| #378 | Hex8 1->8 mesh refiner + refined-demo configs + deck-render scaffolding | 2026-06-01 |
| #426 | [coh] Phase 4: wiring (both solver paths via the operator) | 2026-06-10 |
| #447 | [coh] Cohesive law/element split + 3D delamination (Phases 2-5 + follow-ups) | 2026-06-11 |
| #486 | aniso Phase 3: tifem local material orientation wiring (orthotropic elastic + HGO + finite-strain Hill) | 2026-06-17 |
| #489 | tifft finite-strain FFT (phases 1–2): J2 elasto-plasticity, robust eigensolver, NewtonKrylov wiring (INV-IMP-4) | 2026-06-18 |
| #569 | GTN stress integration: two integrators (Implicit Aravas + Peirce–Needleman rate-tangent) + tifem wiring + V-1..V-6 oracle faithfulness | 2026-06-24 |
| #571 | hp-multigrid AMG: tifem integration + BSR/block-Jacobi/de-scipy → main (squash) | 2026-06-24 |
| #601 | Fix 5545 | 2026-06-28 |
| #632 | feat(mfront): MFront-mimic Cycle 0, ticonstit runtime seam and core bricks | 2026-07-04 |
| #635 | mfront-cycle1 Phase 3: additional local-solve algorithms (config-gated) [#606] | 2026-07-05 |
| #639 | Cycle 2 Phase 1: MTest-like material-point harness (scaffold) [#613] | 2026-07-05 |
| #640 | [mfront-cycle2] Phase 2 — Hardening-law catalog (six laws, R4 hand-authored) | 2026-07-05 |
| #643 | [mfront-cycle2] Phase 3 — Crystal plasticity point model (gated, #615) | 2026-07-06 |
| #647 | fix(tifem): cohesive residual idempotent — transactional history (#445) | 2026-07-06 |
| #674 | Tipf graduation phase 4 | 2026-07-10 |
| #677 | fix(tipf): make ExplicitFDStrategy model agnostic | 2026-07-10 |
| #690 | chore(tifft-constit-unify): close plan — graduate tests, close issues, changelog | 2026-07-11 |
| #691 | tiprpo: complete graduation phases 1 and 2 | 2026-07-12 |
| #692 | refactor(ticonstit): unify Mat_Obj_builder into registry-dispatched build_material (#538) | 2026-07-11 |
| #696 | tiprpo graduation Phase 3 — config-driven explicit⇄implicit equilibrium swap (#684) | 2026-07-12 |
| #698 | fix(tisolvers): FISTA estimate_lipschitz zero-seed fallback (#695) | 2026-07-12 |
| #700 | tiprpo graduation Phase 4 — tiered tests, CI/wheels, docs graduation, 0.2.0 Alpha (#685) | 2026-07-12 |
| #707 | fix(tipf): support Neumann IMEX operators | 2026-07-13 |
| #744 | feat(aniso): implement plasticity foundations through Phase 3 | 2026-07-19 |
| #745 | feat(ticonstit): add Yld transformed-spectral models | 2026-07-19 |
| #747 | Aniso blocks phase 5 | 2026-07-19 |
| #792 | Dtf (branch integration) | closed, not merged |
| #793 | policy: preserve linear commit history on main | closed, not merged |
| #794 | policy: linear main history and scoped required CI | closed, not merged |
| #795 | Integrate audited branches with linear history | 2026-08-16 |
| #828 | feat(tiprpo): thread per-axis voxel spacing through damage-seeding | 2026-09-01 |
| #830 | feat: anisotropic per-axis phase-field ell (Gc-preserving), ADR first | 2026-09-02 |
| #843 | feat(tifft,tiprpo): boxdamage PR-B, smeared_cohesive composite family | 2026-09-03 |
| #850 | fix(tisolvers,tifft): one gradient-unit stop rule for the bounded phi solvers | 2026-09-06 |
| #851 | feat(tifft): dimensionless atol_state (a0 units) and the bounded preset flip | 2026-09-06 |
| #859 | feat(tifft): Duvaut–Lions viscous regularisation of every damage channel | 2026-09-06 |
| #860 | docs(boxdamage): viscosity ADR §3.1, revised acceptance after the 5000-iteration baseline | 2026-09-06 |
| #862 | fix(tifft): viscous Picard RHS carried +mu d_n instead of -mu (d - d_n) | 2026-09-06 |
| #868 | Box-constrained L-BFGS as the true-energy minimiser of the damage channel subproblem (ADR lbfgs_b_channel_minimiser) | 2026-09-07 |
| #941 | Promote main to stable (2026-11-02) | 2026-11-03 |
| #960 | Ci941 fixes | 2026-11-03 |
| #964 | feat(tifem): HEX8 defaults to full integration (#533); bounded history phase-field route | 2026-11-03 |
| #1195 | test(tifem): restore the suite Taichi runtime after module fixtures that reset it | 2026-11-27 |
| #1249 | ticonstit: continuous J2 radial return; Johnson-Cook hardening as an exact value/slope pair from zero plastic strain | 2026-11-30 |
| #1260 | tifem staggered thermo-mechanics: explicit stagger-failure policy; plastic and phase-field tangents rebuilt on every pass | 2026-11-30 |
| #1262 | ticonstit generated hardening carriers: value and slope form an exact pair down to zero plastic strain | 2026-11-30 |
| #1267 | tifft: a linear mechanical step that meets its residual gate is accepted at the Krylov cap | 2026-11-30 |
| #1300 | ticonstit: rate factors are smooth below the reference rate (1 + C ln(1 + x), (1 + x)^m) | 2026-11-30 |
| #1311 | tisolvers eigen: scale maxima taken from f64 bits, one subnormal-scale rule per site | 2026-12-01 |
