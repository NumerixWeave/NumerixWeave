# tipf Models Registry

The model registry maps a config-facing `physics.model` name to a lazily
resolved model type and a Taichi-free capability descriptor.

| Registry name | Class | Capabilities |
|---|---|---|
| `multiphase_kks` | `tipf.Models.kks.KKSModel` | `n_phases=3`, `n_species=1`, `supports_anisotropy=True`. |
| `binary_allen_cahn` | `tipf.Models.binary_ac.BinaryAllenCahn` | `n_phases=1`, `n_species=0`, `supports_anisotropy=False`. |

## Why Capabilities Are Separate

`SimConfig` validation needs to reject impossible model/material combinations
without importing Taichi-heavy model modules. `capabilities_of(name)` reads the
registry descriptor only. `resolve(name)` imports the concrete model class only
when the manager is constructing a live simulation.

## Adding a Model

Use one of the registry APIs:

```python
from tipf.Models.registry import ModelCapabilities, preregister

preregister(
    "new_model",
    module="tipf.Models.new_model",
    attr="NewModel",
    capabilities=ModelCapabilities(n_phases=2, n_species=1),
)
```

Small import-light models can use `@register_model(...)` directly, but
Taichi-heavy production models should prefer `preregister(...)`.
