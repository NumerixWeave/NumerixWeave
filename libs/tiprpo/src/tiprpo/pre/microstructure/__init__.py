"""tiprpo.pre.microstructure — phase-array generators and configuration.

Entry points: :class:`MicrostructureConfig` (discriminated union over
``random_spheres``, ``voxel_file``, ``order_parameter_voxel`` and
``composite_boxel_bundle``), the generators :func:`random_spheres`,
:func:`voxel_file`, :func:`order_parameter_voxel`,
:func:`interface_area_density` for cut-boxel interface areas, and
:func:`composite_boxel_hex8_mesh` / :func:`composite_boxel_geometry` for a
voxel HEX8 mesh with per-element composite-boxel geometry.
"""

from __future__ import annotations

from tiprpo.pre.microstructure.composite_boxel_mesh import (
    CompositeBoxelGeometry,
    composite_boxel_geometry,
    composite_boxel_hex8_mesh,
    load_composite_boxel_geometry,
    write_composite_boxel_geometry,
)
from tiprpo.pre.microstructure.generators import (
    random_spheres,
    voxel_file,
    voxel_file_spacing,
)
from tiprpo.pre.microstructure.interface_area import (
    interface_area_density,
    plane_box_cut,
)
from tiprpo.pre.microstructure.order_parameter_voxel import order_parameter_voxel
from tiprpo.pre.microstructure.schema import (
    CompositeBoxelBundleParams,
    FinePhaseLabels,
    MicrostructureConfig,
    OrderParameterVoxelParams,
    PairResultEntry,
    RandomSpheresParams,
    VoxelFileParams,
)

__all__ = [
    "CompositeBoxelBundleParams",
    "CompositeBoxelGeometry",
    "FinePhaseLabels",
    "MicrostructureConfig",
    "OrderParameterVoxelParams",
    "PairResultEntry",
    "RandomSpheresParams",
    "VoxelFileParams",
    "composite_boxel_geometry",
    "composite_boxel_hex8_mesh",
    "interface_area_density",
    "load_composite_boxel_geometry",
    "order_parameter_voxel",
    "plane_box_cut",
    "random_spheres",
    "voxel_file",
    "voxel_file_spacing",
    "write_composite_boxel_geometry",
]
