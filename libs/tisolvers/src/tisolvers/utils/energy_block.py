"""Abstract mixed mechanics/damage vector contract for energy solvers.

Entry points: :class:`EnergyVectorSpace`, :class:`EnergyBlockVector`. Only
scalar reductions may synchronize with the host; concrete Taichi storage is
:mod:`tisolvers.utils.energy_block_ti` (see lesson L342).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class EnergyVectorSpace:
    """Identity of one scaled, weighted mixed-vector space.

    Equality of the whole record is the compatibility test for binary vector
    operations; ``voxel_weights_id`` names the device weight field.
    """

    layout_id: str
    metric_id: str
    voxel_weights_id: str
    tensor_convention: Literal["symmetric_tensor_3x3", "mandel_symmetric_3d"]
    strain_scale: float
    energy_density_scale: float

    def __post_init__(self) -> None:
        if not self.layout_id or not self.metric_id or not self.voxel_weights_id:
            raise ValueError("vector-space identity fields must be nonempty")
        if not math.isfinite(self.strain_scale) or self.strain_scale <= 0.0:
            raise ValueError("strain_scale must be finite and positive")
        if not math.isfinite(self.energy_density_scale) or self.energy_density_scale <= 0.0:
            raise ValueError("energy_density_scale must be finite and positive")


@dataclass(frozen=True)
class EnergyBlockNorms:
    """Host-visible scalar diagnostics from one mixed-vector reduction."""

    mechanical_max: float
    damage_max: float


class EnergyBlockVector(ABC):
    """One dimensionless compatible-strain field plus scalar damage.

    The mechanical block stores ``strain / space.strain_scale``, so :meth:`dot`
    applies only volume weights. ``self`` may alias an input; binary operations
    call :meth:`require_compatible` first.

    On a grid that is split between ranks :attr:`collective` is the
    :class:`~tisolvers.utils.collective.CollectiveSpace` of the entries this rank owns.
    :meth:`dot`, :meth:`rms_norm`, :meth:`block_max_norms`, :meth:`all_finite` and
    :meth:`project_damage` are then collectives over the owned entries of all ranks: every rank
    calls them in the same order and gets the same result.
    """

    mechanical: Any
    damage: Any
    space: EnergyVectorSpace
    collective: Any = None

    @property
    def layout_id(self) -> str:
        """Layout identity of :attr:`space`."""
        return self.space.layout_id

    def require_compatible(self, other: EnergyBlockVector) -> None:
        """Reject a layout, metric, convention, weight, or scale mismatch."""
        if self.space != other.space:
            raise ValueError(
                f"incompatible energy vector spaces: {self.space!r} != {other.space!r}"
            )

    @abstractmethod
    def copy_from(self, other: EnergyBlockVector) -> None:
        """Copy both blocks after verifying the complete vector-space identity."""

    @abstractmethod
    def zero(self) -> None:
        """Set both blocks to zero."""

    @abstractmethod
    def axpy(self, alpha: float, other: EnergyBlockVector) -> None:
        """Apply ``self += alpha * other`` after a compatibility check."""

    @abstractmethod
    def scale(self, alpha: float) -> None:
        """Scale both blocks in place."""

    @abstractmethod
    def dot(self, other: EnergyBlockVector) -> float:
        """Return the declared volume-weighted, scaled metric pairing."""

    @abstractmethod
    def rms_norm(self) -> float:
        """Return ``sqrt(self.dot(self))`` in the fixed mixed metric."""

    @abstractmethod
    def block_max_norms(self) -> EnergyBlockNorms:
        """Return separate mechanical and damage maximum norms."""

    @abstractmethod
    def all_finite(self) -> bool:
        """Return false if either raw block contains NaN or infinity."""

    @abstractmethod
    def project_mechanics(self) -> None:
        """Project the mechanical block into the compatible zero-mean space."""

    @abstractmethod
    def project_damage(self, lower: Any, upper: Any) -> None:
        """Project damage onto the fixed accepted-anchor box."""

    @abstractmethod
    def apply_damage_mask(self, mask: Any) -> None:
        """Zero damage entries outside the current free selector."""
