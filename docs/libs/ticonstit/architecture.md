# ticonstit Architecture

`ticonstit` is a leaf library. It must not import apps or other workspace
members. Consumers inject its objects into their own fields, kernels, and
solvers.

```mermaid
flowchart TD
  entry["build_material / build_materials"] --> registry["family registry (register_family)"]
  registry --> fevp["evp family"]
  registry --> fgtn["gtn family"]
  registry --> fcoh["cohesive family"]
  registry --> fhe["hyperelastic family"]
  shims["build_*_objects shims"] --> entry
  fevp --> sm["StressModel"]
  fgtn --> sm
  sm --> elastic["Elastic models"]
  sm --> thermal["ThermalIsotropic"]
  sm --> plastic["Plasticity models (law registry)"]
  sm --> eos["EOS optional"]
  sm --> pff["PFF optional (evp only)"]
  pff --> decomp["ASB/SPALL/COUPLED + StrainEnergyDecomposition"]
  fevp --> evp["EVP_Uni.constitutive_model"]
  fgtn --> gtn["GTN_Uni.constitutive_model"]
  fcoh --> coh["CohesiveLaw"]
  fhe --> he["Finite-strain laws (NeoHookean, StVK, LogStrainJ2, HGO, Hill)"]
  tipf["tipf consumer"] --> kks["KKSCouplingPhysics / KKSMultiphase"]
  kks --> mixins["mobility, simplex, anti-trapping"]
  kks --> anisotropy["Isotropic/Cubic anisotropy"]
```

`Mat_Obj_builder` dispatches through a material-family registry (issue #538):
`build_material(m)` routes by explicit `family=` kwarg, `"family"` dict key,
or block-presence inference (`GTN:`/`Cohesive:`/`HyperElastic:`, else evp) to
a registered per-family constructor; the legacy `build_material_objects` /
`build_gtn_objects` / `build_cohesive_objects` / `build_hyperelastic_objects`
entry points are thin compatibility shims over it. The TiFEM and TiFFT material
factories call `build_material` / `build_materials` directly. `tipf` consumes the microstructure protocols and KKS
physics with app-owned gradient/divergence callables.

See [document.md](document.md) for the full module inventory, relationships,
contracts, and algorithmic boxes.
