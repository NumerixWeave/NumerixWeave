# Anisotropic plasticity in tifem

`tifem` owns mesh fields, assembly, loading and history transactions. Material
construction delegates to `ticonstit`; iterative solvers come from `tisolvers`.
Choose a demonstrated combination below before adapting a material card.

## Material selection and conventions

The independent `Behaviour` and `Criterion` selectors live inside an existing
material family. Omitting both retains the legacy optimized J2-compatible
route. An anisotropic criterion does not create a new material family.
The canonical raw tensorial Voigt order is **(xx, yy, zz, xy, xz, yz)**;
strain shear entries are tensor components, not engineering shear. Keep the
material coefficients in their local frame. The application applies the
orientation; do not also rotate the criterion coefficients.

This fragment is refused by `SimConfig`. The FEM EVP factory still delegates to
the legacy `EVP_Uni` construction, and the classical GTN factory to `GTN_Uni`:
both integrate isotropic J2 whatever the material-level `Criterion` says, on
every formulation and analysis type. A `hill48`, `yld2004_18p`, `yld2011_27p`
or `nixon_j2j3` criterion on a `Plastic`, classical `GTN` or `HyperElastic`
card is therefore refused at validation
(`SimConfig._validate_anisotropic_criterion_is_wired`); wiring the criteria on
those routes is issue #1082. Use the registered finite-strain path
(`HyperElastic: {model: log_strain_associative, Criterion: ...}`, total
Lagrangian) or the explicit generalized-GTN path below for a live anisotropic
response. A `Criterion` on an elastic card has no return to act on and is not
refused.

```yaml
id: 0
regions: [1]
type: PowerLawSimp
Elastic: {E: 200000.0, nu: 0.3, rho: 7800.0}
Plastic: {sigma0: 100.0, K: 200.0, n: 0.2}
Criterion:
  model: hill48
  params: {F: 0.7, G: 0.45, H: 0.6, L: 1.4, M: 1.2, N: 1.6}
Behaviour:
  model: AssociativeAnisotropicPlasticity
```

Use consistent units for stress and hardening coefficients; density must agree
with the length/time system for dynamics. `MaterialConfig` validates the
outer structure. The library factory validates criterion payloads and behaviour
options at construction; schema acceptance alone is not numerical qualification.

## Supported paths and boundaries

| Combination | Demonstrated scope | Boundary |
|---|---|---|
| Small-strain plasticity | Legacy J2 workflow; grouped elastic assembly and separate criterion tests | A non-J2 material-level `Criterion` on a `Plastic` or classical GTN card is refused on every formulation and analysis type: the EVP and GTN returns are J2 (issue #1082) |
| Finite strain | Registered Hencky behaviour in total-Lagrangian assembly; ungrouped corotational dynamics | Updated Lagrangian is refused; grouped registered finite-strain dynamics remain unsupported |
| Multiple constitutive groups | Host groups own disjoint element sets and concrete constitutive blocks; cards with different values are separate groups | Multiple parameter rows within one FEM group are refused: the kernels do not gather a per-element parameter row |
| Phase field | Tested small-strain composition and finite-strain routes in their named suites | Do not infer every grouped/PF/dynamic combination |
| EOS | Tested small-strain composition | EOS support does not follow merely from selecting an anisotropic criterion |
| Generalized anisotropic GTN | Separate explicit FEM integrators for one card and for several cards (one group per distinct card), committed old damage, force and history checks | Quasi-static and implicit-global geometry paths are refused; exact pointwise material tangents do not qualify FE geometry tangents |

Card values (GTN coefficients, criterion coefficients, typed-law hardening
values, elastic moduli, the heating factor) are read from fields at run time on
the generalized GTN, classical GTN and registered Hencky routes, so a rerun with
changed values reuses the compiled kernels. A new mesh, an added card, heating
switched on or off, or another criterion or hardening law compiles new kernels;
see [First run and the kernel cache](../performance/kernel_cache.md). Still
compiled in: J2 `Plastic` cards, the GTN element-deletion settings
(`gp_failure_fraction`, `ramp_window`) and the classical GTN local tolerances.
Kernel reuse of a whole classical GTN deck is not covered by a test.

The oriented Hill-Hencky history route (`LogStrainHill` on the elastic
integrator) is not objective: its Hill metric is fixed in space, so its
$\partial\mathbf{S}/\partial\mathbf{E}$ is not minor-symmetric once plastic and the
default PK2 tangent is only an approximation (0.16-0.34 % of $\max|\mathbf{K}|$
on a single HEX8). `physics.mechanics.tl_tangent: exact` assembles the exact,
unsymmetric PK1 tangent from $\partial\mathbf{P}/\partial\mathbf{F}$ and needs a
nonsymmetric Krylov solver; see `MechanicsConfig.tl_tangent` in `document.md`.

The component factory builds an orientation palette and per-element indices.
Parameter selection and orientation selection are separate. Material axes are
fixed constitutive data; the generalized-GTN explicit integrator transports an
application-owned objective frame. This is not evolving constitutive texture.

## Failure and history semantics

Convergence flags are part of the constitutive result. A finite stress value is
not sufficient to accept a failed return. Supported transactions preserve
committed history on numerical failure; the generalized-GTN explicit path
stages all points and refuses a partial commit. Physical material failure is a
separate latched state and uses the existing force-ramp mechanism.

Phase-field evaluation uses the committed old damage at the constitutive
update. Do not reuse a newly degraded stress as undegraded material history.
Fresh generalized-GTN nucleation history uses the initial pressure and old-PF
strength; restart reconstruction is not qualified by that initializer.

## Backend and certification scope

CUDA qualification of the constitutive library is met: the anisotropic, Yld,
Hill48 and generalized GTN test files run green on CUDA in the release gate, and
the two library CUDA failures of issue 909 are fixed (the issue is closed). This
covers CPU and CUDA; it is not a certification of Metal or Vulkan. The
finite-strain routes keep their explicit UL, grouped-dynamics and finite-strain
Nixon restrictions.

The registered finite-strain route refuses to start under Taichi's default CFG
optimization: with `cfg_optimization`, `advanced_optimization` and
`opt_level >= 1` all on, the fused dP/dF comes back near zero but finite with
`converged == 1`, so a wrong tangent would go unnoticed (issue 889). Set
`TI_CFG_OPTIMIZATION=0` before starting a CPU or CUDA run, or pass
`cfg_optimization=False` to `ti.init`. Whole-kernel CSE and the other advanced
optimizer passes stay on. Demo 24 (`examples/fem/demos/24_anisotropic_plasticity`)
passes `cfg_optimization=False` (and also turns `advanced_optimization` off).

## Executable evidence and source map

Paths below are repository-relative and identify the implementation or test
that substantiates each claim.

- `apps/tifem/src/tifem/Sim_managers/config/schema.py` — material, orientation and mechanics schemas.
- `apps/tifem/src/tifem/Sim_managers/factories/operator_factory.py` — route selection, UL and generalized-GTN refusals, grouped parameter-row guard.
- `apps/tifem/src/tifem/FE_integrators/FE_integrator_Disp_Generalized_GTN.py` — staged explicit update and atomic history commit.
- `apps/tifem/tests/integration/orientation/test_multi_material_criteria_certification.py` — grouped assembly and criterion evidence, with explicit unwired-path limits.
- `apps/tifem/tests/integration/time_integration/test_finite_strain_dynamics.py` — finite-strain dynamics scope.
- `apps/tifem/tests/integration/orientation/test_oriented_hill_history_tl_route.py` — oriented Hill-Hencky history route against the oracle; PK1 tangent against a difference quotient of the internal force.
- `apps/tifem/tests/integration/gtn/test_generalized_gtn_explicit.py` — generalized-GTN selection, force, failure and history regressions.

The anisotropic FEM demo under
`examples/fem/demos/24_anisotropic_plasticity/` provides prescribed assembly
probes. Fresh runtime validation is pending; it does not establish a complete
equilibrium solve or dynamics trajectory, or a tested CUDA receipt.
