# tifem Units, Frames, and Indexing Conventions

The source does not enforce a global unit registry at runtime. Configuration and
examples must keep units consistent across mesh coordinates, material
parameters, loads, time, and output interpretation.

## Frames

- Mesh coordinates are loaded into `position` and treated as the reference
  configuration for total-Lagrangian paths.
- `UnifiedSimManager.Fill_Vol0` stores raw reference Jacobian determinants in
  `Vol0[element, GPi]`; quadrature weights are applied by downstream
  integrators.
- The unified manager currently allocates fields with `dim=3`, while
  `MeshConfig.dim` allows `2` or `3`.

## Indexing

- Element connectivity is stored in `ICON[element, local_node]`.
- Nodal vector fields use node-major storage.
- Gauss-point fields use element/Gauss-point indexing.
- Domain maps group elements by element type, material and physics identifiers.

## Signs and Values

- Mechanical formulation is selected in config by
  `physics.mechanics.formulation`: `total_lagrangian` (the default) or
  `small_strain`; `updated_lagrangian` is schema-accepted but refused when the
  manager is built.
- Thermal initial temperature defaults to `293.15` K when the thermal block is
  enabled and no other value is supplied.
- Damage phase-field conventions are governed by the active damage config and
  solver; detailed equations are not restated unless explicit in source.
