# GMRES implementations

`GMRESSolver` implements restarted GMRES with a fixed left preconditioner.
The two compatibility classes select options on the same implementation.

| Constructor | Restart | Reorthogonalization | Small solve |
|---|---:|---|---|
| `GMRESSolver` | 20 | Off (selective DGKS when enabled) | Auto |
| `GMRESSolverFused` | 30 | Always | Host |
| `GMRESSolverFusedV2` | 30 | Always | Auto |

Set `reorth=True` and choose `reorth_policy="dgks"` to repeat the projection
when the norm falls below 70% of its initial value, or `"always"` to repeat
every projection. Both passes use the selected reduction mode.
`GMRESSolverFused(use_two_phase=True)` selects Kahan reductions.

`small_solve_backend="auto"` selects device Givens rotations and triangular
substitution on supported CPU and CUDA engines and host arithmetic elsewhere.
Convergence is checked against the true residual on either backend.

## Flexible GMRES

`FGMRESSolver` in `fgmres.py` is a separate right-flexible implementation.
It retains `Z[j] = M_j(V[j])`, uses two-pass classical Gram–Schmidt, and
forms candidates with `x + Z y`. All numerical decisions, including true
residual acceptance and signed triangular back-substitution, are on device.
By default (`host_stop_check=True`) the only host read during the launch
schedule is one `i32` flag between restart blocks, so a solve stops launching
further blocks once it reads clear — `maxiter` bounds the work rather than
fixing it. `host_stop_check=False` opts back into the fully device-resident,
fixed `maxiter` launch schedule. Either way, one compact diagnostic is
exported at the end. Verification occurs once per restart block, including a
partial final block. Legacy callbacks may still execute on sanitized zero
input after useful work ends, within the remainder of the current block by
default or through the whole schedule when `host_stop_check=False`.

This doubles the leading basis storage relative to ordinary GMRES, and a
fixed schedule can cost more than early host termination for expensive
unmasked operators. It is opt-in.
See `docs/libs/tisolvers/fgmres.md` for the exact contracts.
