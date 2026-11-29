# ticonstit Validation Map

This map names the test sources of each area. Paths describe coverage in
source, not the result of a test run. Most tests
live under tier directories; `tests/composite_boxel/` remains a separate
collection and `tests/constitutive_harness/` contains shared harness code.

## Main Test Areas

| Area | Representative tests |
|---|---|
| EOS | `libs/ticonstit/tests/unit/eos/test_gruneisen_eos.py` |
| EVP dataclass surface | `libs/ticonstit/tests/unit/evp/test_stress_update_io_dataclasses.py` |
| Tangent metric symmetry | `libs/ticonstit/tests/regression/evp/test_evp_cep_metric_symmetry.py` |
| Elasticity | `libs/ticonstit/tests/unit/elastic/test_pure_elastic.py`, `libs/ticonstit/tests/unit/elastic/test_elastic_anisotropic.py` |
| Hyperelasticity | `libs/ticonstit/tests/unit/hyperelastic/test_neo_hookean.py`, `libs/ticonstit/tests/unit/hyperelastic/test_stvenant_kirchhoff.py`, `libs/ticonstit/tests/unit/hyperelastic/test_hgo_fibre_reinforced.py` |
| Plasticity carriers | `libs/ticonstit/tests/unit/plasticity/test_hardening_models.py`, `libs/ticonstit/tests/unit/plasticity/test_hill_plasticity_small_strain.py` |
| PFF and decomposition | `libs/ticonstit/tests/integration/builder/test_phase_field_builder.py`, `libs/ticonstit/tests/unit/pff/test_unipf_frac.py`, `libs/ticonstit/tests/unit/pff/test_strain_energy_decomposition.py`, `libs/ticonstit/tests/unit/pff/test_decomposition_adapter.py` |
| Microstructure protocols/stubs | `libs/ticonstit/tests/unit/microstructure/test_microstructure_protocols.py` |
| Thermal carriers | `libs/ticonstit/tests/unit/thermal/test_thermal_base_and_isotropic.py` |
| Utilities | `libs/ticonstit/tests/unit/utils/test_math_utils.py`, `libs/ticonstit/tests/unit/mechbase/test_get_rotation_j_polar_decomposition.py` |
| Linear composite boxels | `libs/ticonstit/tests/composite_boxel/`, [composite_boxel.md](composite_boxel.md) |

Full package check (includes compile-heavy Taichi tests):

```bash
uv run pytest libs/ticonstit/tests -x
```

For documentation-only audits, inspect source and test assertions without
claiming a numerical pass. The full package command above is a separate
validation step, not a cheap documentation check.
