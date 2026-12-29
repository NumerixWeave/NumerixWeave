# ticonstit API reference

This page indexes the supported and compatibility surfaces. See the
[package manual](document.md) for contracts and scientific context.

## Material builders

| Symbol | Role |
|---|---|
| `Mat_Obj_builder.build_material` | Canonical one-material builder with registry-based family dispatch |
| `Mat_Obj_builder.build_materials` | Canonical plural builder; mixed material families are allowed |
| `Mat_Obj_builder.register_family` | Register a new material-family builder |
| `Mat_Obj_builder.list_families` | Return sorted registered family names |
| `Mat_Obj_builder.build_material_objects` | Compatibility GTN-or-EVP plural builder |
| `Mat_Obj_builder.build_gtn_objects` | Compatibility GTN plural builder |
| `Mat_Obj_builder.build_cohesive_objects` | Compatibility cohesive plural builder |
| `Mat_Obj_builder.build_hyperelastic_objects` | Compatibility hyperelastic plural builder |

Family resolution order is:

1. explicit `family=` argument;
2. material dictionary `family` key;
3. block inference: `GTN`, `Cohesive`, `HyperElastic`;
4. EVP default.

## Mechanical integration

| Surface | Status | Notes |
|---|---|---|
| `EVP_Uni.constitutive_model` | Active | Builder-backed small-strain elastic/EVP stress-update object |
| `ElastoViscoPlastic_Single.constitutive_model` | Compatibility | Legacy positional/tuple-returning path |
| `GTN_Uni.constitutive_model` | Active | GTN integrator with `Implicit` and `Rate_Tangent` algorithms, parameter palettes, per-element routing, and diagnostics |
| `GTN_Uni.GTNParamPalette` | Active | Grouped GTN parameter data with per-element indices. A model built with a palette reads its GTN values, isotropic elastic constants, heating values and the hardening row of the four typed laws from the palette row at run time (`param_row_names`); `ff_elem(elem)` gives the per-element coalescence cap |
| `HyperElastic.HyperElasticNeoHookean` | Active | Compressible Neo-Hookean finite-strain material |
| `Cohesive.CohesiveLaw` | Active | Cohesive-zone constitutive law; `dissipation(inp, start_n, start_s)` gives the incremental dissipation of a trial opening and its gradient; `start_n` and `start_s` are the normal opening and the shear magnitude at the last accepted step (viscous branch experimental). tifem keeps them in its checkpoints, so a cohesive checkpoint written with ticonstit before 0.20 does not load: start that run again from the beginning |
| `Cohesive.CohesiveLaw.dissipation_split`, `dissipation_split_at` | Experimental | Return total work, held-opening relaxation and signed driven work with their gradients. See [Cohesive incremental dissipation](document.md#cohesive-incremental-dissipation). |
| `Cohesive.require_incremental_dissipation` | Active | Returns a law that provides `dissipation`, refuses the others by name |

`ticonstit.GTN` is the hook package used by `GTN_Uni`; it exports effective
porosity, nucleation, porous-potential, and void-growth components. It does
not export a `GTN.constitutive_model`.

`Rate_Tangent` is an explicit-dynamic update. tifem admits it with
`analysis_type: explicit_dynamic` only and refuses it on quasi-static and
implicit-dynamic runs, which use the `Implicit` (Aravas) return map; see the
tifem demo guide.

## Stress-model components

- `StressModel`
- `ElasticIsotropic`
- `ElasticAnisotropic`
- `ThermalIsotropic`
- `JohnsonCook` (deprecated alias of the generated `JohnsonCookGenerated`; same results)
- `PowerLawModel`
- `PowerLawSimp`
- `VoceHardeningModel`
- `NixonRateHardening`
- `PureElastic`

Plasticity carriers expose a common
`eval_components(peeq, edot, temperature)` contract.

`NixonRateHardening` additionally accepts `yield_scale`. Its rate-independent
case (`m == 0`) returns exactly `H = 1` and `dH = 0`, even when the unused
`1e-7 / edot0` ratio is subnormal or rounds to zero. All material constants
must still satisfy the selected-dtype finite/normal admission rules; rate
inputs must remain finite. Positive `m` retains the ratio and minimum-rate-factor
normality checks. Its `static_yield` trial gate is the zero-increment resistance
`R * H(0) * Q`, with strain slope `dR * H(0) * Q`. For the clamped rate factor,
`get_dH` is zero below `1e-7`, `m * H / edot` above it, and the right derivative
`m * H / 1e-7` at equality. The value law, floor and reference-rate calibration
are unchanged. This Nixon-specific contract supersedes its historical rate-free
gate; other carriers retain their own trial-gate contracts.

## Fracture, EOS, thermal, and microstructure

| Area | Main surfaces |
|---|---|
| Phase-field fracture | `UniPF_Frac`, decomposition and driver adapters |
| EOS | Gruneisen EOS objects |
| Thermal | `ThermalBase`, `FourierConduction`, `RadiationProperties` |
| Microstructure | protocols, anisotropy kernels, `KKSCouplingPhysics`, `KKSMultiphase` |
| Generated laws | registry-backed laws under `ticonstit.generated` |

Protocol-only microstructure models may instantiate for interface checks but
raise `NotImplementedError` for unimplemented numerical methods. Their
presence is not a claim of a complete solver.
## Variational interface increment and derivative contracts

`CohesiveVariational.interface_energy_remainder(base, increment, z_n, params)`
returns the minimized V1 interface energy change minus the base traction work.
It supports mixed-mode direction changes and contact, initiation, history and
saturation crossings. `LocalLaminateEnergy.energy_density_change` uses this
remainder with exact quadratic constituent increments for full-scalar laws;
its optional `strain_increment` supplies the coordinate increment directly.
`energy_increment_terms` separates local work, macroscopic work, damage work and
the nonlinear remainder so callers can combine cancelling first-order terms
before floating-point summation.

`VariationalInterfaceState` explicitly reports `derivative_kind`, `contact_side`,
`envelope_side`, and all adjacent `generalized_tangents` at admissible continuous
contact/envelope ties. These tags form part of the branch signature used by
frozen derivative generations. The selected tangent is one limiting derivative;
it is not claimed to be an ordinary Hessian at a nonsmooth second derivative.
Condensation permits it only when every adjacent local factor is finite and
positive definite. Constituent split switches and singular/discontinuous local
minimizer changes retain their existing failure behavior.
