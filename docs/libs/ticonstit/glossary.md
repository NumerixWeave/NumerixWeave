# ticonstit Glossary

| Term | Meaning |
|---|---|
| Tensorial Voigt | Storage `[11, 22, 33, 12, 13, 23]` with physical shear components, not engineering doubled shear. |
| `is_eng=2` | Required mechanical convention in `MechBase`; consumers apply the Voigt metric explicitly. |
| Voigt metric `G` | `diag(1, 1, 1, 2, 2, 2)` for double contraction. |
| `StressModel` | Container joining elastic, thermal, plastic, optional PFF, and optional EOS objects. |
| `peeq` | Equivalent plastic strain. |
| `edot` | Plastic multiplier rate, usually `dlambda / dt`. |
| `QT` | Taylor-Quinney factor for plastic work converted to heat. |
| ASB | Adiabatic shear-band damage path using deviatoric driving energy. |
| Spall | Tensile volumetric damage path. |
| PFF | Phase-field fracture. |
| EOS | Equation of state; currently Gruneisen pressure in `EOS_functions`. |
| KKS | Kim-Kim-Suzuki phase-field concentration partitioning model. |
| Gibbs simplex | Constraint `phi_i >= 0`, `sum_i phi_i = 1`. |
| Protocol stub | Class that satisfies a runtime-checkable protocol surface but raises `NotImplementedError` for behavior. |

See [document.md](document.md) for equations and API contracts.
