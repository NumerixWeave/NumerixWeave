"""Boundary conditions: the :class:`BCConfig` schema, the neighbor-map builder for
periodic/Neumann faces, and :class:`DirichletApplicator` for write-back faces.

:class:`DirichletApplicator` holds device state only when ``bc_cfg.has_dirichlet()``: the
per-face values, plus the full-size lifting state once a lifted solve asks for it.
"""

from tipf.bcs.schema import (
    BCConfig,
    BCKind,
    FaceBCConfig,
    FaceName,
    FieldBCConfig,
)


def __getattr__(name: str):
    """Lazily resolve the Taichi-backed runtime helpers.

    Keeps ``tipf.bcs.schema`` importable for config validation without importing Taichi.
    """
    if name == "DirichletApplicator":
        from tipf.bcs.apply import DirichletApplicator

        return DirichletApplicator
    if name == "build_neighbor_map":
        from tipf.bcs.neighbor_builder import build_neighbor_map

        return build_neighbor_map
    if name in {"BoundaryPlan", "BoundBoundaryPlan"}:
        from tipf.bcs.runtime import BoundaryPlan, BoundBoundaryPlan

        return {"BoundaryPlan": BoundaryPlan, "BoundBoundaryPlan": BoundBoundaryPlan}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BCConfig",
    "BCKind",
    "BoundBoundaryPlan",
    "BoundaryPlan",
    "DirichletApplicator",
    "FaceBCConfig",
    "FaceName",
    "FieldBCConfig",
    "build_neighbor_map",
]
