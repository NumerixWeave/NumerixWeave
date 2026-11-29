# tifft Public API

See [../document.md](../document.md) for contracts and examples.

## Runtime

| Symbol | Role |
|---|---|
| `UnifiedSimManager` | User-facing config-driven manager. |
| `ConfigLoader`, `load_config` | YAML/config loading. |
| `SimConfig` | Root Pydantic config model. |
| `StepResult` | Strategy step result returned by `run()`. |

## Factories

`GridFactory`, `MaterialFactory`, `MicrostructureFactory`, `FFTBackendFactory`,
`OperatorFactory`, `SolverFactory`, and `OutputFactory` are the semi-public
component assembly surface used by the manager and tested factory paths.

## FFT and Operators

| Symbol | Role |
|---|---|
| `FFTBackend`, `FFTBackendFactory` | Uniform FFT backend dispatch. |
| `FFT3D_PyTorch` | Production PyTorch FFT backend. |
| `FFT3D` | Taichi reference FFT backend. |
| `Frequencies`, `GOps` | Frequency vectors and Green-operator operations. |

## Capability provider

`tifft_capability_descriptor:registration` is the import-light entry point the
`nw-capabilities` service discovers. `tifft.capabilities.provider.TifftCapabilityProvider`
implements the provider contract over `SimConfig`. Both are consumed by the
service, not called directly by users — see
[capabilities-surface.md](capabilities-surface.md).

## Strategies

`MacroStrainStrategy` and `MacroDeformationGradientStrategy` are the implemented
macro-control paths. `MacroStressStrategy`, `MacroMixedStrategy` and
`MacroDisplacementStrategy` raise `NotImplementedError` on construction.

The experimental NW-ENERGY-01 strategy module
`tifft.Sim_managers.strategies.energy_plbfgs` binds the transactional energy
evaluator to `tisolvers.nonlinear.MixedProjectedLBFGS`. Its candidate calls
restore the same accepted anchor and local seed; optimizer completion never
commits physical histories. This module is an opt-in assembly seam and is not a
production default. It maps invalid local settlement, missing reduced branches,
and nonfinite candidate evaluations to the NW-ENERGY-01 failure taxonomy; the
independent certificate repeat returns actual `objective_evaluations` and
`gradient_evaluations` in `EnergyCertificate`. The binding declares worst-case
costs for budget reservation; a failed local repeat charges no global gradient.

The bounded CPU `CompositeEnergyReferenceBackend` accepts optional
`accepted_macro_strain` and `accepted_local_coordinates`, copied as immutable
anchor data for physical movement. Movement uses total strain, bulk damage,
interface history and supplied local coordinates. Omitted macro history claims
no prescribed-load movement. A genuinely new homogeneous load can certify with
zero optimizer displacement; an unchanged physical state cannot. Optional
legacy/cap diagnostic availability and finiteness are reported separately from
the V0/V1 acceptance gate.

`TransactionalEnergyEvaluator.commit_physical(evaluation, certificate, *, anchor,
next_macro_strain)` is the explicit accepted-state transition. It requires the
exact value-and-gradient evaluation and common certificate issued by that
evaluator; the certificate must pass with status `accepted`. A sibling, stale,
failed, changed-objective, wrong-history or value-only result, or optimizer
success flag, cannot commit. It returns `PhysicalCommitResult(anchor, seed)`.

The CPU reference backend stages accepted mechanical fluctuations, total macro
strain, bulk damage, fixed irreversible lower bounds, cohesive histories and
local coordinates before publishing through its existing snapshot store. A
failed publication rolls back all accepted state. The returned anchor has a new
identity, parent identity, history generation and transaction namespace; old
evaluations, gradients and frozen Hessians are invalid. Build the next candidate
token from that anchor and use its returned immutable local-coordinate seed.
The prescribed `next_macro_strain` may unload or reload; neither bulk damage nor
cohesive history can heal. The committed macro strain remains distinct from the
next target for movement checks. Optimizer acceptance alone still commits nothing.
This is a CPU reference transaction contract; production device batching and
durable checkpoint/restart integration are not implemented yet.

## Variational reference precision and fraction provenance

For full-scalar constituent energies, reference energy differences combine
projected first-order work before adding analytic local and fracture remainders.

`CompositeBulkPFClosure(..., partition_provenance=...)` optionally validates an
explicit FP32 representation contract. The default remains a strict `1e-12`
partition check. The opt-in contract requires exact FP32-representable values,
declared FP32 source/storage dtype, and an independent nearest-rounding partition
model. Each row is bounded by its summed half-ULPs plus FP64 summation error.
Values are never normalized or assigned a remainder. Unknown provenance and
errors outside the representation budget fail. Without an explicit provenance
the strict contract applies.


### Transactional trust-region energy binding

`Sim_managers.strategies.energy_trust_region.TransactionalTrustRegionProblem`
binds the existing transactional evaluator to the reusable `tisolvers` optimizer.
It freezes the candidate's condensed local factors, supplies their immutable HVP
generation, and delegates selectors, scalar box reductions and curvature probes
to the chosen backend. No global equilibrium solve occurs inside candidate
evaluation, and optimizer acceptance does not advance physical history.

Binding it to a CPU fixture is opt-in CPU qualification; it does
not enable CUDA or change solver defaults, material laws or caps.
