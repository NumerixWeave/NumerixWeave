# Device bulk phase-field operator

`tifft.domains.composite_bulk_pf_device.DeviceBulkPFLinearOperator` is the
matrix-free adapter for the shipped heterogeneous phase-field operator.
`CompositeBulkPFOperator` must first install the frozen mixture coefficient
`K_b` on the live `SimData` object. The adapter keeps the local frozen tangent
`M` in its own Taichi field and delegates the gradient leg to
`SimData.PF_Grad_Form_Het`, which is the authoritative spectral
`D_h^* diag(K_b) D_h` chain.

```python
from tifft.domains.composite_bulk_pf import CompositeBulkPFOperator
from tifft.domains.composite_bulk_pf_device import DeviceBulkPFLinearOperator

bulk_oracle = CompositeBulkPFOperator(sim_data, closure, voxel_volume)
operator = DeviceBulkPFLinearOperator(sim_data, mass=k_mass)
solver.set_operator(operator.apply_A)

# At each frozen outer update, refresh only the local tangent M. The bulk
# coefficient K_b remains installed and owned by SimData through the composite
# operator.
operator.refresh(mass=k_mass)
result = solver.solve(..., lipschitz=operator.L_used)
```

The production callback performs three device-side steps: `PF_Grad_Form_Het`
writes `sim_data.res1`, a Taichi kernel reads `res1[I][0, 0]`, and it writes
`y[I] = mass[I] * x[I] + res1[I][0, 0]`. No full field is converted to NumPy
or uploaded inside `apply`; only the local mass is uploaded during construction
or `refresh`. `K_b` remains owned by `SimData` and must be refreshed through
`CompositeBulkPFOperator`/`SimData.set_pf_bulk_gradient_coefficient` before
the adapter's mass refresh.

The production spectral factor is obtained from
`SimData.prepare_pf_spectral_bound()`. That method performs a device reduction
of the exact `GOps.phase_frequency` callback used by `PF_Grad_Form_Het`, so the
bound follows the configured spacing, scheme, and Nyquist convention without a
parallel production formula.

For T08 Standard phase differentiation, the independent reference symbol is

\[
q_i(k) = \frac{2\pi w_i(k)}{N_i h_i},
\qquad
L_{safe} = \max_I M_I + \max_I K_{b,I}\,\max_k |q(k)|^2.
\]

Natural FFT ordering is used. Under the configured component or plane
Nyquist pin, the largest retained mode on an odd axis is `floor(N_i/2)` and
on an even axis is `N_i/2 - 1`; therefore the exact lattice maximum is

\[
\max_k |q(k)|^2 =
\sum_i \left(\frac{2\pi w_{i,\max}}{N_i h_i}\right)^2.
\]

The closed-form expression above is a test oracle for the Standard scheme;
other supported phase callbacks use the same live device reduction rather than
that expression. `operator.diagnostics()` exposes `L_used`, `L_safe`,
coefficient maxima, the phase convention, and the latest scalar-only
Rayleigh/power/symmetry checks. The focused tests compare the device result to
`CompositeBulkPFOperator.gradient_form_action`, its existing NumPy-returning
oracle, on real CPU `SimData` instances at f64 and f32.

Every frozen T08 solve calls `refresh(mass=k_mass)` with the exact mass array
assembled for that quadratic. The refresh reduces that array, reads the maximum
of the installed `K_b`, combines both with the cached discrete-symbol maximum,
and returns the diagnostics object whose `L_used` is passed directly to FISTA.
Changing the frozen mass therefore changes and records the bound before the
next solve; FISTA remains independent of the AT1/Wu/material construction.
Power iteration is retained only as a scalar verification diagnostic for this
adapter, not as the production step-size source.
