"""Translate a :class:`MicrostructureConfig` into a runtime phase-ID array.

Entry point: :class:`MicrostructureFactory` (``build`` / ``build_bundle``), dispatching on
the config's ``type`` to the tiprpo generators.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from tiprpo.pre import (
    CompositeBoxelBundleParams,
    MicrostructureConfig,
    RandomSpheresParams,
    VoxelFileParams,
    random_spheres,
    voxel_file,
)
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    CompositeBoxelBundle,
    assemble_composite_boxel_bundle,
)

if TYPE_CHECKING:
    from pathlib import Path

    from tifft.Sim_managers.factories.grid_factory import GridMetadata


class MicrostructureFactory:
    """Build a phase-array ndarray from a typed :class:`MicrostructureConfig`."""

    @staticmethod
    def build_bundle(
        cfg: MicrostructureConfig,
        grid: GridMetadata | None = None,
        *,
        config_dir: Path | None = None,
    ) -> CompositeBoxelBundle:
        """Assemble the four-phase composite-boxel bundle; dims must match ``grid`` if given."""
        params = cfg.params
        if not isinstance(params, CompositeBoxelBundleParams):
            raise ValueError(
                "MicrostructureFactory.build_bundle requires "
                "microstructure.type='composite_boxel_bundle'; "
                f"got params type {type(params).__name__}"
            )
        bundle = assemble_composite_boxel_bundle(params, config_dir=config_dir)
        if grid is not None and tuple(bundle.coarse_shape_xyz) != tuple(grid.dims):
            raise ValueError(
                f"GridMetadata dims {grid.dims} do not match composite-boxel "
                f"coarse shape {bundle.coarse_shape_xyz}."
            )
        return bundle

    @staticmethod
    def build(
        cfg: MicrostructureConfig,
        grid: GridMetadata | None = None,
        *,
        config_dir: Path | None = None,
    ) -> np.ndarray:
        """Dispatch on ``cfg.type`` and return the integer runtime-ID array.

        Args:
            grid: Optional consistency check on dims (``random_spheres`` and
                ``composite_boxel_bundle`` only).
            config_dir: Base for relative paths in ``composite_boxel_bundle`` decks.
        """
        params = cfg.params
        if isinstance(params, RandomSpheresParams):
            if grid is not None and tuple(params.dims) != tuple(grid.dims):
                raise ValueError(
                    f"GridMetadata dims {grid.dims} do not match "
                    f"MicrostructureConfig.params.dims {params.dims}."
                )
            return random_spheres(
                dims=params.dims,
                nphases=params.nphases,
                volume_fraction=params.volume_fraction,
                r_min=params.r_min,
                r_max=params.r_max,
                seed=params.seed,
            )
        if isinstance(params, VoxelFileParams):
            return voxel_file(params.path)
        if isinstance(params, CompositeBoxelBundleParams):
            return MicrostructureFactory.build_bundle(
                cfg, grid=grid, config_dir=config_dir
            ).runtime_material_id
        # Unreachable while the schema union is closed; fail loudly for new params types.
        raise ValueError(f"Unsupported MicrostructureConfig.params type: {type(params).__name__}")
