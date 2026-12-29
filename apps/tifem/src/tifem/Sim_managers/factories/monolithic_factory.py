"""Wiring of ``physics.coupling_mode: monolithic`` (experimental).

:func:`build_monolithic_solver` connects the coupled assembly of
:class:`~tifem.FE_integrators.FE_integrator_Monolithic_PF.MonolithicPFAssembler` with the
``tisolvers`` block Newton solver and its sparse direct linear solver.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import taichi as ti

__all__ = ["MonolithicSolver", "build_block_operator", "build_monolithic_solver"]


@dataclass
class MonolithicSolver:
    """The coupled solver of one simulation.

    Attributes:
        assembler: element kernels of the coupled system.
        operator: ``tisolvers.nonlinear.BlockOperator`` over the fields ``u`` and ``d``.
        solver: ``tisolvers.nonlinear.BoundedBlockNewton``.
        state: ``Displacement`` and ``Phi`` as one block vector; a solve writes into them.
        references: the reference of the damage tolerance, for ``solver.solve``. That of the
            force tolerance comes from each step.
    """

    assembler: Any
    operator: Any
    solver: Any
    state: Any
    references: dict[str, float]


def _device_source(tangent: Any, domain_manager: Any, nnodes: int) -> Any | None:
    """The matrix values built on the device: on CUDA. ``None`` on a CPU (host CSR).

    Raises:
        NotImplementedError: on CUDA, the engine has no assembly of CSR values. The staggered
            damage run with a direct solver is refused there too.
    """
    from tifem.fe_operators.tangent_device import (
        CSR_ASSEMBLY_OPERATIONS,
        QUALIFIED,
        DeviceTangentAssembly,
        device_tangent_assembly_available,
    )
    from tisolvers.linear import sparse_direct
    from tisolvers.linear.engine_rap import engine_path

    if sparse_direct._current_arch() != ti.cuda:
        return None
    _path, reason = engine_path(
        CSR_ASSEMBLY_OPERATIONS, QUALIFIED, ti.f64, device_tangent_assembly_available(bsr=False)
    )
    if reason is not None:
        raise NotImplementedError(
            "physics.coupling_mode 'monolithic' on CUDA builds the matrix values on the device "
            f"only: {reason}. Run it on the CPU backend."
        )
    from tifem.FE_integrators.FE_integrator_Monolithic_PF import NODE_DOFS

    return DeviceTangentAssembly(tangent, domain_manager, nnodes, NODE_DOFS, bsr=False)


def build_block_operator(assembler: Any, domain_manager: Any, nnodes: int) -> Any:
    """``BlockOperator`` of ``assembler``: fields ``u`` and ``d``, four dofs per node."""
    from tifem.FE_integrators.FE_integrator_Monolithic_PF import NODE_DOFS
    from tifem.fe_operators.tangent_csr import assemble_global_tangent_csr
    from tisolvers.nonlinear import BlockField, BlockLayout, BlockOperator

    layout = BlockLayout(
        [BlockField("u", (nnodes,), 3), BlockField("d", (nnodes,))], interleaved=True
    )
    source = _device_source(assembler.tangent, domain_manager, nnodes)

    def host_matrix() -> Any:
        return assemble_global_tangent_csr(
            assembler.tangent.to_numpy(), domain_manager, nnodes, NODE_DOFS
        )

    return BlockOperator(
        layout,
        residual=lambda R, x: assembler.residual(R["u"], R["d"], x["u"], x["d"]),
        blocks=assembler.blocks(),
        linearize=lambda x: assembler.assemble_tangent(x["u"], x["d"]),
        csr=None if source is not None else host_matrix,
        device_source=source,
    )


def _options(config: Any) -> Any:
    """The ``solver.monolithic`` block, or its defaults when the deck has none."""
    from tifem.Sim_managers.config.schema import MonolithicSolverConfig

    return config.solver.monolithic or MonolithicSolverConfig()


def _settings(config: Any) -> Any:
    """``BlockNewtonSettings`` from ``solver.mechanical.rtol`` and ``solver.monolithic``."""
    from tisolvers.nonlinear import BlockNewtonSettings

    options = _options(config)
    force = options.force_atol
    return BlockNewtonSettings(
        max_iters=options.max_iters,
        rtol={"u": float(config.solver.mechanical.rtol), "d": float(options.damage_rtol)},
        atol={} if force is None else {"u": float(force)},
        max_backtracks=options.max_backtracks,
    )


def build_monolithic_solver(
    *, config: Any, sim: Any, mesh: Any, fe_operators: dict[str, Any], bc_context: Any
) -> MonolithicSolver:
    """Build the coupled solver on the fields and conditions of ``sim``.

    Each field is scaled by its mean diagonal stiffness in the state ``sim`` holds now. The
    damage residual is measured against ``Gc / (c_alpha ell) int N dV``, the force residual
    against the load increment of the step: the free residual with the new prescribed values.
    """
    from tifem.FE_integrators.FE_integrator_Monolithic_PF import MonolithicPFAssembler
    from tifem.Sim_managers.factories.solver_factory import _create_direct_solver
    from tisolvers.nonlinear import BlockVector, BoundedBlockNewton

    nnodes = int(sim.Nnodes)
    law = fe_operators["phase_field"].integrator._constitutive
    assembler = MonolithicPFAssembler(sim, law)
    operator = build_block_operator(assembler, mesh.domain_manager, nnodes)
    state = BlockVector(operator.layout, {"u": sim.Displacement, "d": sim.Phi})

    operator.linearize(state)
    linear = _create_direct_solver(operator.layout.flat_layout(), ti.f64, "MonolithicDirect")
    fallback = _options(config).fallback.settings()

    def field_solver(name: str, layout: Any) -> Any:
        return _create_direct_solver(layout, ti.f64, f"MonolithicDirect_{name}")

    solver = BoundedBlockNewton(
        operator,
        linear,
        scales=operator.diagonal_scales(),
        settings=_settings(config),
        fallback=fallback,
        field_solver=field_solver if fallback.active else None,
    )
    constraints = getattr(bc_context, "constraints", None)
    if constraints is not None:
        solver.set_fixed("u", constraints.mask, constraints.xD)
    solver.set_bounds("d", sim.Phi0, 1.0)

    load = BlockVector(operator.layout)
    assembler.fracture_load(load["d"])
    reference = float(np.linalg.norm(load["d"].to_numpy()))
    return MonolithicSolver(assembler, operator, solver, state, {"d": reference})
