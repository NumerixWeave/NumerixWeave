# ticonstit

`ticonstit` is NumerixWeave's constitutive-model library. It owns material
laws and point-wise constitutive kernels; it does not own meshes, time loops,
global solvers, file I/O, or application orchestration.

The canonical manual is
[`docs/libs/ticonstit/document.md`](https://github.com/NumerixWeave/NumerixWeave/blob/main/docs/libs/ticonstit/document.md).

## Canonical material builders

```python
from ticonstit.Mat_Obj_builder import build_material, build_materials
```

- `build_material(...)` builds one material's native constitutive object.
- `build_materials(...)` builds `{material_id: object}` and supports
  mixed-family material lists.
- Routing uses explicit `family=`, then a material `family` key, then
  block-presence inference for GTN, cohesive, hyperelastic, or EVP.

Compatibility builders remain available:

- `build_material_objects`
- `build_gtn_objects`
- `build_cohesive_objects`
- `build_hyperelastic_objects`

New integrations should use the canonical registry-dispatched builders.

## Other public areas

- `ticonstit.EVP_Uni` — current small-strain EVP stress-update surface.
- `ticonstit.GTN_Uni` — GTN stress integration and parameter palettes.
- `ticonstit.GTN` — swappable GTN hook objects.
- `ticonstit.Thermal` — thermal material carriers.
- `ticonstit.Microstructure` — phase-field protocols, anisotropy, and KKS
  point physics.
- `ticonstit.generated` — committed MechDSL-generated laws.

Mechanical stress updates use tensorial Voigt storage (`is_eng=2`).
