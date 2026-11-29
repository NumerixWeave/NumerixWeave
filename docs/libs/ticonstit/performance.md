# ticonstit Performance Notes

Performance-relevant facts of the package (the full reference is the
[package manual](document.md)):

- Most hot material methods are `@ti.func` methods intended for inlining inside
  consumer kernels.
- `FourierConduction` stores lookup tables in `ti.field` and uses small-table
  linear interpolation inside kernels.
- `RadiationProperties` stores per-face properties in `ti.field` and exposes
  flux/tangent `@ti.func` methods.
- `EVP_Uni` carries the active unified stress-update implementation and is the
  direct object returned by `build_material_objects` — itself a thin shim over
  the unified `build_material` / `build_materials` entry (issue #538).
- `ElastoViscoPlastic_Single` remains as a compatibility shim for direct legacy
  imports during the deprecation window.
- Tensorial Voigt (`is_eng=2`) is required for mechanical stress updates.
