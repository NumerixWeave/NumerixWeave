# Mechanical Coupling

`tipf` exposes a one-way mechanical driving-force seam. A provider implements
`MechanicalDrivingForce.delta_f(phase_a, phase_b)` and returns a per-cell
Taichi field containing the elastic-energy-density difference to add to the
phase-field driving force.

`delta_f(phase_a, phase_b)` is an ordered-pair accessor. The returned field must
have the same spatial node shape as the phase-field model:
`round(domain_i / space_step + 1)` per axis. The field is added for the
`phase_b -> phase_a` transformation. KKS requests off-diagonal pairs only;
diagonal pairs are zero by convention. Reciprocal KKS providers should use
`delta_f(a, b) == -delta_f(b, a)`. Binary Allen-Cahn consumes only `(1, 0)`.
`UnifiedSimManager` validates both the shape and the dtype of every consumed
pair at construction: provider fields are read inside the model kernels and
must match the run's working dtype (`optimization.ti_type`).

`physics.mechanical_coupling.enabled` is disabled by default. When it is true,
`UnifiedSimManager` requires an injected provider object:

```python
manager = UnifiedSimManager(config, mechanical_driving_force=provider)
```

`physics.mechanical_coupling.provider` is metadata for traceability, not a
factory. Future providers should adapt stress/work exports from `tifem` or
elastic homogenization results from `tifft` through data files or library
interfaces, without production app-to-app imports inside `tipf`.

If a provider object is injected while `physics.mechanical_coupling.enabled` is
false, `UnifiedSimManager` raises rather than silently discarding it.

Two-way coupling is a separate plan. This seam does not feed phase-field state
back into mechanics during the same time step.
