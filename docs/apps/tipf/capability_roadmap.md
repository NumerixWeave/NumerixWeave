# `tipf` Capability Expansion Roadmap

Status: proposed roadmap

Scope: phase-field models, thermodynamic coupling, anisotropy, spatial operators,
time integration, boundary conditions, and verification

## Executive recommendation

Expand `tipf` as a capability matrix rather than as a collection of model
class names. The recommended model sequence is:

1. Generic multiphase Allen-Cahn.
2. Scalar Cahn-Hilliard.
3. Binary WBM.
4. Grand-potential alloy formulation.
5. Generalized KKS beyond the current three-phase, one-species specialization.
6. CALPHAD-backed thermodynamics.

Before implementing WBM or grand potential, revise the composition-coupling
contracts. The current `ConcentrationCouplingMixin` is shaped around KKS
partitioning and does not honestly describe either WBM's shared-composition
mixture rule or a grand-potential model whose primary diffusion variable is a
chemical potential.

The first delivery cycle should therefore combine architecture and physics:

1. Correct the coupling protocols and enrich model capability declarations.
2. Wire the existing cubic anisotropy implementation through configuration.
3. Complete a conservative, dimensionally consistent spatial-operator suite.
4. Implement and validate generic multiphase Allen-Cahn.
5. Implement and validate scalar Cahn-Hilliard.
6. Use those foundations to implement WBM.

## Current baseline

`tipf` currently exposes two concrete models:

- `multiphase_kks`: three phases, one species, multiphase non-conserved
  phase-field evolution with KKS partitioning and solute diffusion.
- `binary_allen_cahn`: one scalar order parameter, no species, double-well
  Allen-Cahn dynamics, primarily serving as an analytically verifiable
  reference model.

This means that the package has two concrete model implementations but only one
order-parameter conservation family: Allen-Cahn. There is no concrete
Cahn-Hilliard order-parameter model yet.

The codebase already contains explicit stubs for Allen-Cahn, Cahn-Hilliard,
WBM, Nestler-Wheeler, and Steinbach/grand-potential models under
`libs/ticonstit/src/ticonstit/Microstructure/multiphase/`.
These stubs are useful design markers, but their methods raise
`NotImplementedError` and they must not be counted as supported models.

## Architectural direction

### Keep physics in `ticonstit` and assembly in `tipf`

New pointwise phase-field and thermodynamic laws should live in `ticonstit`.
`tipf` should own:

- field allocation and layout;
- spatial operators and boundary conditions;
- model-to-grid binding;
- time-step orchestration;
- history and state management;
- output, restart, and diagnostics.

This preserves the monorepo dependency rules and prevents application-level
copies of constitutive or model equations.

### Replace the KKS-shaped coupling abstraction

Introduce distinct composition-coupling contracts:

#### `MixtureFreeEnergyCoupling`

For WBM-style models:

- one shared composition field `c`;
- phase free energies interpolated through `h(phi)`;
- no phase-local partition solve;
- chemical potential derived from the mixture free energy.

#### `PartitionEquilibriumCoupling`

For KKS-style models:

- total composition `c`;
- phase-local compositions `c_alpha`;
- local equilibrium or common-tangent constraints;
- pointwise partition solve;
- optional antitrapping and mobility corrections.

#### `GrandPotentialCoupling`

For grand-potential models:

- diffusion potential or chemical potential as the primary transported field;
- phase compositions derived as `c_alpha(mu, T)`;
- grand-potential densities `omega_alpha(mu, T)`;
- no artificial KKS-style `partition_concentrations` requirement.

### Enrich model capability declarations

The existing `ModelCapabilities` records phase count, species count, and an
anisotropy flag. Add declarative information for:

- scalar versus vector order parameter;
- conserved and non-conserved fields;
- required primary fields: `phi`, `c`, `mu`, `T`, displacement, or strain;
- supported dimensions;
- supported boundary-condition families;
- compatible time-integration strategies;
- supported anisotropy families;
- thermodynamic backend requirements;
- output fields exposed by the model;
- whether phase count and species count are fixed or configurable.

Factories should use these declarations instead of model-name checks.

## Model roadmap

### 1. Generic multiphase Allen-Cahn

Create a species-free `multiphase_allen_cahn` model by separating the
interfacial part of the current KKS implementation from its concentration
coupling.

Initial scope:

- arbitrary `n_phases >= 2`;
- pairwise interface energies and mobilities;
- multi-obstacle potential;
- Gibbs-simplex projection;
- isotropic interfacial energy;
- optional mechanical driving-force provider;
- 2-D and 3-D support;
- explicit and implicit time integration.

This model would support grain growth, curvature-driven interface motion, and
triple-junction evolution without forcing users to configure dummy species or
thermodynamics.

Verification gates:

- planar-interface stationarity;
- shrinking-circle or shrinking-sphere kinetics;
- monotone free-energy decay;
- Young-Herring triple-junction angles;
- simplex preservation and bounded phase fractions;
- convergence with grid and interface-width refinement.

### 2. Scalar Cahn-Hilliard

Implement the first genuinely conserved order-parameter model using the mixed
form:

$$
\mu = f'(c) - \kappa \nabla^2 c
$$
$$
\frac{\partial c}{\partial t} = \nabla \cdot (M \nabla \mu)
$$

Initial scope:

- scalar composition;
- constant positive mobility;
- symmetric double-well free energy;
- periodic and homogeneous no-flux boundaries;
- 2-D first, followed immediately by 3-D;
- energy-stable semi-implicit integration.

Avoid starting with a direct biharmonic stencil. The split `(c, mu)` form
reuses gradient, divergence, and Laplacian operators and gives clearer boundary
conditions.

Verification gates:

- total mass conserved to numerical tolerance;
- free energy decreases for the energy-stable scheme;
- linear spinodal growth rates match dispersion analysis;
- manufactured-solution convergence;
- grid-refinement convergence;
- late-time coarsening behavior.

Later extensions:

- composition-dependent mobility;
- degenerate mobility;
- multicomponent Cahn-Hilliard;
- anisotropic gradient energy;
- Cahn-Hilliard-Cook thermal noise.

### 3. Binary WBM

Implement a Wheeler-Boettinger-McFadden binary-alloy model after the scalar
Allen-Cahn and conserved-transport foundations are stable.

State variables:

- one scalar phase field `phi`;
- one shared composition field `c`;
- optional temperature field `T`.

Initial scope:

- two phases and one solute;
- mixture-rule chemical free energy;
- Allen-Cahn evolution for `phi`;
- conservative diffusion for `c`;
- analytic dilute or ideal-solution thermodynamics;
- isothermal planar solidification.

Verification gates:

- global solute conservation;
- equilibrium partition coefficient;
- stationary interface at equilibrium;
- planar-interface velocity under controlled undercooling;
- convergence toward a sharp-interface reference;
- explicit-versus-semi-implicit trajectory agreement at small time step.

### 4. Grand-potential alloy model

Implement this as a clearly named `GrandPotentialModel`. Do not make
"Steinbach" the sole identity of the formulation: Steinbach's multiphase work
is broader, while the defining implementation choice here is the
grand-potential functional and chemical-potential-primary transport.

Recommended sequence:

1. Two phases, one solute, analytic parabolic thermodynamics.
2. Equilibrium tie-line and planar-interface validation.
3. Multiple phases with one solute.
4. Multiple components with a symmetric positive-definite Onsager mobility.
5. Antitrapping and thin-interface corrections.
6. CALPHAD-generated thermodynamics.

Verification gates:

- phase compositions recovered correctly from `mu` and `T`;
- grand potential and composition remain thermodynamically consistent;
- equilibrium tie-lines match analytic values;
- mass is conserved after converting `mu` to total composition;
- interface kinetics converge as diffuse-interface width is reduced;
- equivalent KKS and grand-potential cases agree in their common regime.

### 5. Generalized KKS

The existing KKS implementation is not genuinely generic despite its N-phase
surface: its built-in thermodynamics and partition solve are specialized to
three phases and one species.

Generalization should proceed in controlled increments:

1. Two phases, one species.
2. Arbitrary phase count, one species.
3. Two phases, multiple species.
4. Arbitrary phases and species.
5. Replace dense inverse operations with robust pointwise linear solves.
6. Support analytic, generated, and tabulated thermodynamic backends.

Every extension must retain local partition residual and conditioning
diagnostics; a local Newton failure must not silently propagate NaNs into the
field update.

### 6. CALPHAD thermodynamics

Define a thermodynamics interface before implementing the existing
`libs/ticonstit/src/ticonstit/Microstructure/thermodynamics/pycalphad_bridge.py`:

- `f_alpha(c, T)`;
- `mu_alpha(c, T)`;
- free-energy Hessians;
- `omega_alpha(mu, T)`;
- `c_alpha(mu, T)`;
- valid composition and temperature ranges.

PyCALPHAD should operate offline or during preprocessing. It should generate
Taichi-compatible analytic expressions, polynomial/spline tables, or compact
lookup data. Simulation kernels should not call PyCALPHAD directly.

## Anisotropy roadmap

The model layer already has isotropic and cubic implementations, but only
isotropic anisotropy is currently wired through configuration.

### Phase A: expose existing cubic anisotropy

- Add schema fields for anisotropy strength, phase orientations, and optional
  temperature-cooling behavior.
- Construct `CubicAnisotropy` in the unified manager.
- Validate dimensional restrictions and required orientation data.
- Add deterministic Wulff-shape and dendrite-orientation tests.

### Phase B: add general weak anisotropy

- Generic 2-D `n`-fold harmonic surface-energy anisotropy.
- Twofold, fourfold, and sixfold presets.
- Separate surface-energy anisotropy `gamma(n)` from kinetic anisotropy `M(n)`.
- Allow phase-pair-specific orientations and strengths.

### Phase C: three-dimensional and strong anisotropy

- Cubic and hexagonal three-dimensional symmetry.
- Anisotropic diffusion tensors.
- Regularized faceted or cusped anisotropy.
- Surface-stiffness checks that reject ill-posed parameter combinations.

Strong anisotropy must not be represented merely by increasing a harmonic
coefficient until the surface stiffness becomes negative. Faceted models need
an explicit regularization strategy.

## Spatial operators and boundary conditions

The configuration schema names `3`, `5`, and `"compact"` stencil families,
but the available operator, dimensional, boundary-condition, and NumPy-debug
coverage is currently uneven.

### Complete an operator matrix

For each supported scheme, provide and validate:

- gradient;
- divergence;
- Laplacian;
- variable-coefficient `divergence(M * gradient(u))`;
- scalar, vector, and matrix-field variants where required;
- 2-D and 3-D implementations;
- matching NumPy reference wrappers.

Recommended schemes:

- centered three-point-wide operators;
- fourth-order five-point-wide operators;
- isotropic 2-D nine-point and 3-D 27-point operators;
- the existing Karma compact operators.

### Prioritize conservation over stencil count

Introduce conservative face-flux operators before adding more high-order
centered formulas. For diffusion and Cahn-Hilliard models, require:

- pairwise flux cancellation;
- discrete mass conservation;
- a discrete gradient/divergence adjoint relation;
- correct treatment of variable mobility;
- Fourier-symbol diagnostics for isotropy and stability.

### Boundary-condition families

Support and test:

- periodic;
- homogeneous Neumann/no-flux;
- Dirichlet;
- Robin or kinetic-interface conditions;
- wall wetting/contact-angle conditions.

Cahn-Hilliard requires clear paired conditions for both composition and
chemical potential, commonly `normal_gradient(c) = 0` and
`normal_gradient(mu) = 0` for a closed no-flux system.

## Time integration and nonlinear solution

The package already exposes explicit, fully implicit, and scalar IMEX
strategies. Extend them through model-declared operator splits rather than
model-name-specific branches.

Recommended additions:

- stabilized semi-implicit Euler;
- BDF2 and SBDF2;
- convex-splitting or another provably energy-stable Cahn-Hilliard scheme;
- block IMEX for coupled `(phi, c)` and `(phi, mu)` systems;
- adaptive time stepping based on energy change, nonlinear residual, and
  interface velocity;
- reusable preconditioners for Helmholtz and split Cahn-Hilliard operators;
- checkpoint-safe rollback of rejected adaptive steps.

Field-level iterative solvers remain `tisolvers` responsibilities. Models
provide residuals, operator actions, splits, and pointwise thermodynamic
evaluations.

## Additional coupled capabilities

After the core model ladder is established, the highest-value additions are:

### Thermal coupling

- Heat conduction with latent heat.
- Temperature-dependent mobility and thermodynamics.
- Directional solidification with a moving thermal gradient.
- Consistent nondimensionalization and energy accounting.

### Mechanical coupling

- Elastic transformation-strain driving force.
- Coherent and semicoherent precipitate evolution.
- Anisotropic elasticity.
- Staggered mechanics/phase-field iteration.
- Two-way state exchange through the existing mechanical driving-force seam.

### Many-grain performance

- Sparse active-phase sets per cell.
- Grain creation, deletion, and remapping.
- Orientation fields tied to grain identifiers.
- Load-balanced kernels for highly nonuniform active-phase counts.

## Verification strategy

Every model should enter through a validation ladder, not merely an import or
smoke test.

### Level 1: pointwise thermodynamics

- derivative checks against finite differences or symbolic references;
- equilibrium and common-tangent conditions;
- Hessian symmetry and expected definiteness;
- composition-domain guards.

### Level 2: discrete operators

- polynomial exactness;
- manufactured solutions;
- Fourier symbols;
- adjointness and conservation identities;
- convergence order in 2-D and 3-D.

### Level 3: one-dimensional interfaces

- equilibrium profile;
- surface energy;
- partition coefficient;
- traveling-front velocity;
- interface-width convergence.

### Level 4: canonical multidimensional problems

- shrinking circle or sphere;
- spinodal decomposition;
- grain-growth triple junction;
- anisotropic Wulff shape;
- dendritic tip selection;
- coherent precipitate benchmark.

### Level 5: cross-formulation comparisons

- explicit versus implicit small-step agreement;
- KKS versus grand-potential equilibrium agreement;
- stencil-family refinement agreement;
- CPU versus GPU trajectory tolerances;
- restart equivalence.

## Suggested delivery phases

### Phase 0: capability truthfulness

- Split mixture-rule, partition-equilibrium, and grand-potential coupling
  protocols.
- Consolidate duplicated app/library protocol definitions.
- Extend `ModelCapabilities`.
- Make strategy compatibility capability-driven.
- Publish a supported/experimental/stub model matrix.

### Phase 1: reusable numerics

- Wire cubic anisotropy.
- Complete 2-D/3-D operator coverage.
- Add conservative face-flux diffusion.
- Complete periodic and no-flux boundary conditions.
- Establish energy and mass invariant tooling.

### Phase 2: reference physics

- Generic multiphase Allen-Cahn.
- Scalar Cahn-Hilliard.
- Canonical analytic and convergence benchmarks.

### Phase 3: binary-alloy coupling

- WBM.
- Coupled Allen-Cahn/conserved-solute IMEX.
- Thin-interface and solute-conservation benchmarks.

### Phase 4: thermodynamic breadth

- Grand-potential model.
- Generalized KKS.
- Multiple species and Onsager mobilities.

### Phase 5: production alloy capability

- CALPHAD preprocessing and generated thermodynamic kernels.
- Quantitative antitrapping and thin-interface calibration.
- Thermal and mechanical coupling.
- Three-dimensional dendritic and polycrystalline benchmarks.

## Explicit non-goals for the first cycle

Avoid introducing these before the core invariants and operator suite are
stable:

- phase-field crystal models, which operate at a different spatial scale and
  require different numerics;
- additional named model stubs without working kernels and validation;
- direct runtime calls from Taichi kernels into PyCALPHAD;
- strong faceted anisotropy without surface-stiffness regularization;
- fully general multiphase/multicomponent/CALPHAD coupling as the first
  grand-potential increment;
- phase-field fracture inside `tipf`; mechanically driven fracture belongs in
  the mechanics application/library architecture.

## Primary roadmap decision

The final ordering should follow the dominant scientific use case:

- **Grain growth:** generic multiphase Allen-Cahn, many-grain active sets,
  anisotropy, and triple-junction validation first.
- **Spinodal decomposition and precipitation:** Cahn-Hilliard, variable
  mobility, elasticity coupling, and multicomponent thermodynamics first.
- **Quantitative alloy solidification:** WBM, conservative transport,
  grand potential, generalized KKS, antitrapping, and CALPHAD first.
- **Dendritic growth:** cubic/hexagonal anisotropy, thermal coupling,
  thin-interface calibration, and adaptive or semi-implicit integration first.

If alloy solidification remains `tipf`'s central mission, the recommended
sequence is WBM, then grand potential, then CALPHAD-backed generalized KKS.

## Primary references

- Wheeler, Boettinger, and McFadden, "Phase-field model for isothermal phase
  transitions in binary alloys," *Physical Review A* 45 (1992),
  [DOI 10.1103/PhysRevA.45.7424](https://doi.org/10.1103/PhysRevA.45.7424).
- Plapp, "Unified derivation of phase-field models for alloy solidification
  from a grand-potential functional," *Physical Review E* 84 (2011),
  [DOI 10.1103/PhysRevE.84.031601](https://doi.org/10.1103/PhysRevE.84.031601).
- Karma and Rappel, "Quantitative phase-field modeling of dendritic growth in
  two and three dimensions," *Physical Review E* 57 (1998),
  [DOI 10.1103/PhysRevE.57.4323](https://doi.org/10.1103/PhysRevE.57.4323).
- Li and Qiao, "On Second Order Semi-implicit Fourier Spectral Methods for 2D
  Cahn-Hilliard Equations," *Journal of Scientific Computing* 70 (2017),
  [DOI 10.1007/s10915-016-0251-4](https://doi.org/10.1007/s10915-016-0251-4).
