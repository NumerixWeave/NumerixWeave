# tipf Data Types and Symbols

| Name | Meaning |
|---|---|
| `phis` | Phase/order-parameter field. Multiphase KKS uses a vector field; binary Allen-Cahn uses one independent order parameter. |
| `c` | Shared concentration field for species-coupled models. |
| `c_i` | Phase-local concentration field used by KKS partitioning. |
| `T` | Temperature field or scalar temperature context, depending on model path. |
| `dt` | Time step. |
| `dx` / `space_step` | Uniform grid spacing. |
| `gamma_ij` | Interface energy for phase pair `i,j`. |
| `M_ij` | Phase-field mobility for phase pair `i,j`. |
| `delta_f(a, b)` | Mechanical driving-force provider field for ordered phase pair `(a, b)`. |
| `handoff_label` | Integer label-array final-state output compatible with voxel-file consumers: the lowest phase index within `LABEL_TIE_ATOL = 1e-9` of the cell maximum. |
| `handoff_continuous` | Continuous-field final-state output for `order_parameter_voxel` consumers. |
