# Provider callables

`UnifiedSimManager` accepts eleven override callables. `SimDataBridge`
supplies all of them by default; the override path exists so a caller can own
the whole coupled loop instead.

This is an **in-process Python surface**. It is unrelated to the
`nw-capabilities` provider that serves the Studio GUI — see
[../api/capabilities-surface.md](../api/capabilities-surface.md) for that one.

| Callable | Signature | Role |
|---|---|---|
| `loading_fn` | `(step_idx: int) -> ndarray[3,3]` | Macroscopic loading for a step |
| `mech_step` | `(step_idx, applied_strain, dt, *, reequilibrate=False) -> dict` | Mechanical solve |
| `mech_reequilibrate` | `(step_idx, dt) -> dict` | Re-solve mechanics at fixed macro load after damage changes |
| `pff_state_provider` | `(step_idx) -> dict` | Live phase-field state |
| `pff_operator_builder` | `(stress, strain, phi) -> apply_A` | Build the phase-field linear operator |
| `pff_rhs_builder` | `(stress, strain, phi) -> rhs` | Build the phase-field RHS |
| `pff_lipschitz_provider` | `(stress, strain, phi) -> float` | Lipschitz constant for the analytic FISTA path |
| `field_provider` | `(step_idx) -> dict[str, field]` | Resolve configured output fields |
| `begin_load_step_fn` | `() -> None` | Open the load-step transaction |
| `rollback_load_step_fn` | `() -> None` | Roll the load step back |
| `commit_load_step_fn` | `() -> None` | Commit the load step |

## Override rules

Passing any override skips automatic `SimDataBridge` construction.

When `damage.enabled=true`, these nine providers are mandatory as a set:

- `mech_step`
- `mech_reequilibrate`
- `field_provider`
- `pff_state_provider`
- `pff_operator_builder`
- `pff_rhs_builder`
- `begin_load_step_fn`
- `rollback_load_step_fn`
- `commit_load_step_fn`

`pff_lipschitz_provider` joins that mandatory set when — and only when —
`solver.damage.phi_solver.type` is `fista` and its `lipschitz_mode` is
`analytic`.

`solver.damage.phi_solver.atol_state_units: a0` has no override hook: the PF
residual scale comes from the production bridge
(`SimDataBridge.pff_residual_scale_provider`), and the manager refuses that
setting in override mode — use `atol_state_units: absolute` there. See
[config-reference.md](../api/config-reference.md#stop_units-the-same-tolerance-for-every-bounded-solver).
For mixed-mode cohesive channels, the provider refreshes its cached primary
scale after History changes `gc_scale` and after candidate or load rollback.
The composite and yarn field maxima are reduced together on the device, so a
stale generation reads back only the scalar maximum and an invalid-value flag;
repeated calls in the same generation perform no device-to-host transfer.

Supply the whole set or none. A partial set raises `ValueError` before
execution, naming exactly which hooks are missing. `loading_fn` remains
optional and falls back to the built-in constant-rate driver.

When damage is disabled, the completeness check does not apply: any single
hook is enough to take the override path.

`formulation: displacement_jfft` owns its vector mechanics operator and its
load-step transaction state, so combining it with **any** override callable
raises `ValueError`.

## Example

```python
from tifft.Sim_managers.unified_manager import UnifiedSimManager
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge

bridge = SimDataBridge(sim_data=sim_data)

manager = UnifiedSimManager(
    config=config,
    mech_step=my_mechanical_step,
    mech_reequilibrate=bridge.mech_reequilibrate,
    pff_state_provider=bridge.pff_state_provider,
    pff_operator_builder=bridge.pff_operator_builder,
    pff_rhs_builder=bridge.pff_rhs_builder,
    field_provider=bridge.field_provider,
    begin_load_step_fn=bridge.begin_load_step_transaction,
    rollback_load_step_fn=bridge.rollback_load_step_transaction,
    commit_load_step_fn=bridge.commit_load_step_transaction,
    # loading_fn omitted: use the built-in driver
)
```

## Troubleshooting

`ValueError: Incomplete damage-provider override set`

: Supply every damage-coupled provider listed above, or remove every override
  and let `SimDataBridge` construct them. The message names the missing hooks.

`ValueError: displacement_jfft owns its vector mechanics operator ...`

: `displacement_jfft` cannot be combined with override callables. Use the
  bridge path, or switch to `strain_galerkin`.

`ValueError: Precision invariant`

: The configured Taichi precision, simulation fields, and FFT backend dtype
  disagree.

NaN mechanical residual

: Enable `debug.check_nan_inf` to scan fields around the configured solve
  path.
