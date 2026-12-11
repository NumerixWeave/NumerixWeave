# ticonstit Object Construction Examples

These examples show how a consumer gets constitutive objects. They are not
standalone simulations and do not allocate consumer fields.

## Runnable constitutive-codegen demos

Unlike the object-construction snippets below, the **constitutive-codegen**
additions (the `bricks/`, `generated/` catalog, registry, and
crystal-plasticity point model) ship with *runnable* single-material-point
demos under
`examples/constit/`:

| Demo | Highlights |
|---|---|
| `01_mechdsl_law_catalog.py` | Registry discovery of the MechDSL-generated laws + Swift–Voce / Johnson–Cook flow curves R(p) |
| `02_j2_uniaxial_generated_law.py` | J2 return-map bricks + substepping driven by a generated Swift–Voce carrier |
| `03_single_crystal_orientation.py` | FCC crystal-plasticity point model — orientation-dependent flow stress |
| `04_anisotropic_material_point.py` | Registered Hill48 behaviour in identity and rotated material frames against an independent full-tensor reference |

```bash
uv run python examples/constit/01_mechdsl_law_catalog.py
```

See [Constitutive codegen](constitutive_codegen.md) for the full narrative (the
three cycles and the MechDSL consumption seam). The remaining sections on this
page use the
legacy `Mat_Obj_builder` object-construction API.

> **Canonical entry point (issue #538).** The unified, registry-dispatched
> `build_material` (build ONE object) and `build_materials` (build a dict) at
> in `Mat_Obj_builder.py` are the canonical construction surface;
> they route by explicit `family=` kwarg, an explicit `"family"` key, or
> block-presence inference. The `build_material_objects`,
> `build_hyperelastic_objects`, and `build_cohesive_objects` functions used in
> the snippets below are thin compatibility shims over `build_material` and
> still work unchanged.

## Small-Strain Elastic Object

```python
from ticonstit.Mat_Obj_builder import build_material_objects

objects = build_material_objects([{
    "id": 0,
    "type": "Elastic",
    "Elastic": {"model": "isotropic", "E": 210e9, "nu": 0.3, "rho": 7800.0},
}], is_eng=2)

cm = objects[0]
```

Consumer supplies stress state, strain-rate increment, `peeq`, temperature,
and `dt` inside its Taichi kernels.

## Plastic Closest-Point Projection Object

```python
objects = build_material_objects([{
    "id": 1,
    "type": "PowerLawSimp",
    "Elastic": {"model": "isotropic", "E": 210e9, "nu": 0.3, "rho": 7800.0},
    "Thermal": {"specific_heat": 500.0, "QT_factor": 0.9,
                "thermal_expansion": 1.2e-5, "k": 45.0},
    "Plastic": {"sigma0": 400e6, "K": 800e6, "n": 0.25, "p0": 1e-4},
}], Stress_Update_Flag="Closest_Point_Projection")

cm = objects[1]
```

## EOS-Coupled Object

```python
objects = build_material_objects([{
    "id": 2,
    "type": "JohnsonCook",
    "Elastic": {"model": "isotropic", "E": 210e9, "nu": 0.3, "rho": 7800.0},
    "Thermal": {"specific_heat": 500.0, "QT_factor": 0.9,
                "thermal_expansion": 1.2e-5, "k": 45.0},
    "Plastic": {"A": 300e6, "B": 500e6, "n": 0.35, "C": 0.02,
                "edot0": 1.0, "m": 1.0, "T_ref": 293.15, "T_melt": 1800.0},
    "EOS": {"eos_type": "Gruneisen",
            "params": {"rho0": 7800.0, "C0": 5000.0, "S1": 1.5, "Gamma0": 2.0}},
}])

cm = objects[2]
```

Consumer also supplies `Jn`, internal energy, and temperature increment for
EOS-coupled stress updates.

## PFF-Coupled Object

```python
objects = build_material_objects([{
    "id": 3,
    "type": "Elastic",
    "Elastic": {"model": "isotropic", "E": 210e9, "nu": 0.3, "rho": 7800.0},
    "PF_model": {"pf_type": "spall",
                 "params": {"Gc": 1.0, "ell": 0.01, "kappa": 1e-6, "xi": 1.0,
                            "a1": 2.0, "a2": -0.5}},
}])

cm = objects[3]
```

Consumer owns damage fields, history fields, and phase-field equation assembly.

## Hyperelastic Object

```python
from ticonstit.Mat_Obj_builder import build_hyperelastic_objects

objects = build_hyperelastic_objects([{
    "id": 4,
    "HyperElastic": {"model": "neo_hookean", "mu": 80e6, "kappa": 160e6},
}])

he = objects[4]
```

Consumer supplies deformation gradients and decides how stress/tangent are
assembled.

## Thermal Property Objects

```python
from ticonstit.Thermal.FourierConduction import FourierConduction
from ticonstit.Thermal.RadiationProperties import RadiationProperties

conduction = FourierConduction(nphases=2)
conduction.set_properties_from_dict(0, {"k": 45.0, "rho": 7800.0, "Cp": 500.0})

radiation = RadiationProperties(n_faces=64)
radiation.set_uniform_properties(emissivity=0.8, T_ambient=293.15)
```

## KKS Microstructure Object

```python
from ticonstit.Microstructure.multiphase.kks import KKSMultiphase
from ticonstit.Microstructure.multiphase.kks_coupling import KKSCouplingPhysics

coupling = KKSCouplingPhysics(
    Driving_force_function=None,
    gradient=gradient,          # app-supplied @ti.func
    divergence=divergence,      # app-supplied @ti.func
    nphases=3,
    n_species=1,
    k_ij=k_ij,
    omega_ij=omega_ij,
    M_ij=M_ij,
    D_alpha_ij=D_alpha_ij,
    slope_alpha_i=slope_alpha_i,
    Tm_pure=Tm_pure,
    eps=eps,
    Mobility_correction_phases_ij=mobility_flags,
    Antitrapping_correction_phases_ij=antitrapping_flags,
    dims=2,
    dtype=ti.f64,
    R=R,
    Vm=Vm,
    max_iter=20,
    tol_norm=1e-10,
    tol_res=1e-10,
)
model = KKSMultiphase(coupling)
```
