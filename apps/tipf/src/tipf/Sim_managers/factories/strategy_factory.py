""":class:`StrategyFactory` maps ``config.solver.kind`` to a concrete strategy.

Strategy classes are imported inside each branch so the manager never imports one;
a new ``solver.kind`` means a new branch here plus the strategy class. ``imex_fd``
needs a model exposing a scalar ``imex_split()``; vector-φ KKS raises
``NotImplementedError``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.strategies.base import Strategy


class _FinalWritebackApplicator:
    """Expose the bound boundary plan's ``final_writeback`` as the strategy's ``apply()`` hook.

    A plan without Dirichlet faces makes it an exact no-op.
    """

    def __init__(self, boundary_plan: Any) -> None:
        self._boundary_plan = boundary_plan

    def apply(self) -> None:
        self._boundary_plan.final_writeback()


class StrategyFactory:
    """Creates the time-integration :class:`Strategy` from configuration."""

    @staticmethod
    def create(
        config: SimConfig,
        model: Any,
        *,
        output_managers: tuple[Any, ...] | None = None,
        dtype: Any = None,
        halo_exchange: Any | None = None,
        step_boundary: Any | None = None,
        context: Any | None = None,
        check_halos: bool = False,
    ) -> Strategy:
        """Return the strategy selected by ``config.solver.kind``.

        ``output_managers`` is the ``(viz, handoff)`` pair; ``dtype`` defaults to ``ti.f64``.
        ``halo_exchange``, ``step_boundary``, ``context`` and ``check_halos`` are the hooks of
        a distributed run: ``explicit_fd`` takes ``halo_exchange`` and ``step_boundary``,
        ``imex_fd`` takes ``context``, ``step_boundary`` and ``check_halos`` (its operator
        builds its own exchange), ``implicit_fd`` takes ``halo_exchange``, ``step_boundary``
        and ``context`` together, and every other combination is refused. ``explicit_fd`` and
        ``implicit_fd`` get check mode through their ``halo_exchange``, so ``check_halos`` is
        refused there and on a serial run, which has no exchange to check.
        """
        import taichi as ti

        kind = config.solver.kind
        dtype = dtype if dtype is not None else ti.f64

        if check_halos and (kind != "imex_fd" or context is None):
            raise ValueError(
                f"check_halos applies only to an x-slab imex_fd run (got solver.kind={kind!r}"
                f"{'' if context is not None else ' without a context'}); explicit_fd and "
                "implicit_fd take check mode from their halo_exchange."
            )

        # None only for runtime-free test models: explicit/implicit then skip writeback, imex rejects it.
        boundary = getattr(model, "boundary", None)

        if kind == "explicit_fd":
            from tipf.Sim_managers.strategies import ExplicitFDStrategy

            return ExplicitFDStrategy(
                model=model,
                dirichlet_applicator=(
                    _FinalWritebackApplicator(boundary) if boundary is not None else None
                ),
                output_managers=output_managers,
                halo_exchange=halo_exchange,
                step_boundary=step_boundary,
            )

        if kind == "imex_fd" and halo_exchange is None:
            from tipf.Sim_managers.config.schema import ImexOptions

            opts = config.solver.imex or ImexOptions()
            return StrategyFactory._create_imex(
                model,
                opts,
                output_managers,
                dtype,
                context=context,
                step_boundary=step_boundary,
                check_halos=check_halos,
            )

        hooks = (halo_exchange, step_boundary, context)
        given = sum(hook is not None for hook in hooks)
        if given and (kind != "implicit_fd" or given != len(hooks)):
            raise ValueError(
                f"solver.kind={kind!r} has no distributed implementation with these hooks; "
                "explicit_fd takes halo_exchange/step_boundary, imex_fd "
                "context/step_boundary and implicit_fd halo_exchange/step_boundary/context."
            )

        if kind == "implicit_fd":
            from tipf.Sim_managers.config.schema import ImplicitOptions
            from tipf.Sim_managers.strategies import ImplicitFDStrategy

            opts = config.solver.implicit or ImplicitOptions()
            subcycle = None
            if opts.concentration_update == "subcycled":
                from tipf.integrators.subcycle import SubcyclePolicy

                sub = opts.subcycle
                subcycle = (
                    SubcyclePolicy(
                        substeps=sub.substeps,
                        safety=sub.safety,
                        max_substeps=sub.max_substeps,
                        cut_factor=sub.cut_factor,
                        retry_on_partition_nonconvergence=sub.retry_on_partition_nonconvergence,
                    )
                    if sub is not None
                    else SubcyclePolicy()
                )
            concentration_linear = None
            if opts.concentration_update == "linearly_implicit":
                from tipf.integrators.implicit_c import ImplicitConcentrationOptions

                lin = opts.concentration_linear
                concentration_linear = (
                    ImplicitConcentrationOptions(rtol=lin.tol, maxiter=lin.maxiter)
                    if lin is not None
                    else ImplicitConcentrationOptions()
                )
            return ImplicitFDStrategy(
                model=model,
                newton_max_iter=opts.newton_max_iter,
                krylov=opts.krylov,
                newton_tol=opts.newton_tol,
                boundary_plan=boundary,
                output_managers=output_managers,
                dtype=dtype,
                frozen_gate=opts.phi_gate == "frozen",
                lagged_prefactor=opts.lagged_prefactor,
                concentration_update=opts.concentration_update,
                subcycle=subcycle,
                concentration_linear=concentration_linear,
                context=context,
                halo_exchange=halo_exchange,
                step_boundary=step_boundary,
            )

        raise ValueError(  # pragma: no cover
            f"Unknown solver.kind {kind!r}. Expected one of "
            "'explicit_fd', 'imex_fd', 'implicit_fd'."
        )

    @staticmethod
    def _create_imex(
        model: Any,
        opts: Any,
        output_managers: tuple[Any, ...] | None,
        dtype: Any,
        *,
        context: Any | None = None,
        step_boundary: Any | None = None,
        check_halos: bool = False,
    ) -> Strategy:
        """Wire :class:`ImexFDStrategy` from the model's ``imex_split()`` and ``model.boundary``.

        ``imex_split()`` returns ``state`` (scalar φ), ``dims``, ``dx``, ``stiff_coeff`` (``M·C``),
        ``state_sync`` and optionally ``rate_callback``; its ``bc`` key is not read. An x-slab
        run passes ``context``, ``step_boundary`` and ``check_halos`` through to the strategy.

        Raises:
            NotImplementedError: the model has no ``imex_split``.
            ValueError: no ``model.boundary`` or no callable ``state_sync``.
        """
        from tipf.Sim_managers.strategies import ImexFDStrategy

        split_hook = getattr(model, "imex_split", None)
        if not callable(split_hook):
            phis = getattr(model, "phis", None)
            vec_dim = int(getattr(phis, "n", 1)) if phis is not None else 0
            raise NotImplementedError(
                "solver.kind='imex_fd' requires a model exposing a scalar IMEX "
                "split (model.imex_split()); "
                f"{type(model).__name__} does not. IMEXIntegrator advances a "
                "single scalar phase field, so the "
                f"multiphase-KKS model (vector φ, vec_dim={vec_dim}) is out of "
                "scope -- its monolithic multiphase-KKS IMEX split is not "
                "implemented. Use solver.kind='implicit_fd' or 'explicit_fd' for "
                "multiphase_kks, or construct ImexFDStrategy directly for a scalar "
                "single-order-parameter model."
            )

        boundary = getattr(model, "boundary", None)
        if boundary is None:
            raise ValueError(
                "solver.kind='imex_fd' model-driven construction requires the "
                "model's resolved field-bound boundary runtime (model.boundary, "
                "a BoundBoundaryPlan); "
                f"{type(model).__name__} exposes none. The factory never assumes "
                "a boundary policy and no longer consumes the legacy "
                "imex_split()['bc'] transport string — inject "
                "BoundaryPlan.compile(...).bind(...) at model construction, or "
                "construct ImexFDStrategy directly with an explicit "
                "boundary_plan=BoundBoundaryPlan."
            )

        split = split_hook()
        state_sync = split.get("state_sync")
        if not callable(state_sync):
            raise ValueError(
                "model.imex_split() must supply the device-side 'state_sync' "
                "callback (solve state -> model.phis); without it the physical "
                "field silently goes stale for every output/handoff/comparison "
                f"consumer. Got {type(state_sync).__name__}."
            )
        return ImexFDStrategy(
            state=split["state"],
            dims=split["dims"],
            dx=split["dx"],
            dt=float(model.dt[None]),
            stiff_coeff=split["stiff_coeff"],
            boundary_plan=boundary,
            field_name="phis",
            rate_callback=split.get("rate_callback"),
            state_sync=state_sync,
            physical_state=model.phis,
            linear=opts.linear,
            tol=opts.tol,
            output_managers=output_managers,
            dtype=dtype,
            context=context,
            step_boundary=step_boundary,
            check_halos=check_halos,
        )


__all__ = ["StrategyFactory"]
