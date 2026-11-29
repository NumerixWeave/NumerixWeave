"""Grid factory: ``GridConfig`` -> ``GridMetadata``."""

from __future__ import annotations

from dataclasses import dataclass

from tifft.Sim_managers.config.schema import GridConfig


@dataclass(frozen=True)
class GridMetadata:
    """Resolved grid metadata; ``spacing`` is always a 3-tuple (scalar config is broadcast)."""

    dims: tuple[int, int, int]
    spacing: tuple[float, float, float]
    periodic: bool


class GridFactory:
    """Build :class:`GridMetadata` from a typed :class:`GridConfig`."""

    @staticmethod
    def build(cfg: GridConfig) -> GridMetadata:
        spacing = cfg.spacing
        if isinstance(spacing, float):
            spacing_tuple = (spacing, spacing, spacing)
        else:
            spacing_tuple = tuple(float(s) for s in spacing)  # type: ignore[assignment]
        return GridMetadata(
            dims=cfg.dims,
            spacing=spacing_tuple,
            periodic=cfg.periodic,
        )
