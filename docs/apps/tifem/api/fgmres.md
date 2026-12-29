# Flexible GMRES in mechanical solves

Select `solver.mechanical.linear_solver: fgmres` to use the shared
`tisolvers.linear.FGMRESSolver` in the direct mechanical fallback or as the
inner solver of Newton–Krylov. Mechanical defaults remain unchanged.

The existing `nk_krylov_restart` setting is reused: its default remains 30,
with the factory's existing restart-range handling. Under `solver.path:
arc_length` the path solver's cycle and basis capacity are
`solver.arc_length.krylov_restart` / `krylov_restart_max`, which have no upper
bound; `nk_krylov_restart` is only their fallback (see `document.md`). FGMRES stores both the
orthonormal basis and the separately preconditioned vectors. This permits
variable/nonlinear preconditioners without treating them as fixed left
preconditioners.

`preconditioner: hp_multigrid` is supported with FGMRES, as well as CG
(and MINRES outside Newton; under Newton MINRES accepts only `none` or
`diagonal`). The existing multigrid geometry, smoother, and
configuration checks remain active. A resolved diagonal preconditioner is
attached to FGMRES for the direct fallback as well as to Newton–Krylov.
The quasi-static thermal stagger passes the configured preconditioner to every
mechanical solve, with FGMRES and with the other Krylov solvers.
Thermal and damage/PDAS solver alphabets are unchanged.

The solver performs its numerical decisions on device and exports one compact
terminal result. By default it also reads one device flag between restart
blocks and stops launching further blocks once that flag clears, so
`krylov_maxiter` / `nk_krylov_maxiter` bound the work rather than fix it;
passing `host_stop_check=False` to the underlying `FGMRESSolver` restores the
fully device-resident fixed schedule. Stateful preconditioners must implement
`apply_masked` to avoid changing state in inactive launch slots. Legacy
callbacks still execute on zero input in those slots; this can cost work even
without host readback. See
[the library reference](../../tisolvers-documentation/fgmres.md) for the full
callback, certification, and memory contracts. CPU checks do not establish
GPU performance or qualify all multigrid problem configurations.
