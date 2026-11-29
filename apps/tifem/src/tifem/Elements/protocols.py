"""Structural (``typing.Protocol``) interfaces for element classes.

Protocols, not ABCs, keep Taichi data-oriented classes inheritance-free; use
``isinstance`` checks only at setup, never in hot paths or kernels.
"""

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ElementProtocol(Protocol):
    """Structural protocol for continuum FEM element classes."""

    nverts: int
    ndof: int

    def get_DefGrad(self, *args: Any, **kwargs: Any) -> Any:
        """Compute deformation gradient at a Gauss point."""
        ...

    def get_E(self, *args: Any, **kwargs: Any) -> Any:
        """Compute Green-Lagrange strain at a Gauss point."""
        ...

    def get_B(self, *args: Any, **kwargs: Any) -> Any:
        """Compute strain-displacement (B) matrix at a Gauss point."""
        ...

    def get_BNL(self, *args: Any, **kwargs: Any) -> Any:
        """Compute nonlinear B matrix at a Gauss point."""
        ...


@runtime_checkable
class CohesiveElementProtocol(Protocol):
    """Structural protocol for cohesive interface element classes.

    Cohesive elements deliberately do not satisfy ``ElementProtocol`` (no ``get_DefGrad``,
    ``get_E``, ``get_B``, ``get_BNL`` or ``nverts``); ``nnodes == 2 * nface`` and ``ndof``
    is per node (3). ``max_delta`` and ``damage`` are per-GP history fields.
    """

    nface: int
    nnodes: int
    ndof: int
    nGP: int
    max_delta: Any
    damage: Any

    def Calc_Inner_Force_Cohesive(self, *args: Any, **kwargs: Any) -> Any:
        """Compute and scatter cohesive inner (traction) forces."""
        ...

    def Calc_Element_Stiffness_Cohesive(self, *args: Any, **kwargs: Any) -> Any:
        """Assemble cohesive tangent stiffness contribution."""
        ...
