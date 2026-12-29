# tifem Data Types and Symbols

| Term | Code identifiers | Type/shape | Meaning |
|---|---|---|---|
| Simulation config | `SimConfig` | Pydantic model | Root validated configuration. |
| Mesh config | `MeshConfig` | Pydantic model | Mesh file, element type, dimension, coordinate scale. |
| Physics config | `PhysicsConfig` | Pydantic model | Mechanics/thermal/damage activation and coupling mode. |
| Element count | `NELM` | integer | Number of finite elements. |
| Node count | `Nnodes` | integer | Number of mesh nodes. |
| Connectivity | `ICON` | Taichi field `(NELM, nverts)` | Element-to-node map. |
| Position | `position` | Taichi vector field | Nodal reference coordinates. |
| Reference volume | `Vol0` | Taichi field `(NELM, nGP)` | Raw determinant of reference Jacobian per Gauss point. |
| Displacement | `Displacement`, `dU` | Taichi fields | Mechanical nodal state and increment. |
| Temperature | `Temperature`, `Temperature0`, `dTemperature` | Taichi fields | Thermal scalar state. |
| Phase field | `Phi` | Taichi field | Damage/fracture scalar where enabled. |
| Domain | `DomainManager`, `DomainInfo` | Python objects plus Taichi fields | Grouping by element type, material and physics ids. |
| Solver layout | `Layout`, `LayoutSpec`, `tisolvers.nonlinear.BlockLayout` | Python descriptors | DOF shapes passed to operators/solvers. |
| Output manifest | `manifest.json` | JSON | FastDump manifest consumed by `tifem-to-vtu`. |

Symbols and shapes are source-derived. Units are user-configured and must remain
consistent across mesh, material, load, and time parameters.
