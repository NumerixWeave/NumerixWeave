"""BC-blind finite-difference stencils as free ``@ti.func`` on resolved neighbor indices.

The ``neighbor_map`` argument encodes periodic/Neumann policy at grid construction;
Dirichlet and inhomogeneous-Neumann faces are handled by :mod:`tipf.bcs.apply`.
Configs reach only the 3-point family; the 5-point and compact variants serve the
cached ``*_numpy`` wrappers and the debug CLI.
"""

from tipf.stencils.divergence import (
    antitrapping_face_divergence_2d_row,
    antitrapping_face_divergence_3d_row,
    divergence,
    divergence_3pt,
    divergence_3pt_3d_row,
    divergence_5pt,
    divergence_numpy,
    iso_divergence_3pt,
)
from tipf.stencils.gradient import (
    gradient,
    gradient_3pt,
    gradient_3pt_3d_component,
    gradient_5pt,
    gradient_numpy,
    iso_gradient_3pt,
    one_sided_gradient_max_face_3d,
    one_sided_gradient_max_face_3d_component,
    one_sided_gradient_min_face_3d,
    one_sided_gradient_min_face_3d_component,
)
from tipf.stencils.iso_divergence import (
    divergence_on_gradient_compact_face_centered,
    iso_divergence_on_gradient_19pt_3d,
    iso_divergence_on_gradient_compact_karma,
)
from tipf.stencils.laplacian import (
    iso_laplacian_19pt_3d,
    iso_laplacian_19pt_3d_scalar,
    iso_laplacian_compact_karma,
    laplacian,
    laplacian_3pt,
    laplacian_5pt,
    laplacian_compact,
    laplacian_compact_face_centered,
    laplacian_numpy,
)

__all__ = [
    "antitrapping_face_divergence_2d_row",
    "antitrapping_face_divergence_3d_row",
    "divergence",
    "divergence_3pt",
    "divergence_3pt_3d_row",
    "divergence_5pt",
    "divergence_numpy",
    "divergence_on_gradient_compact_face_centered",
    "gradient",
    "gradient_3pt",
    "gradient_3pt_3d_component",
    "gradient_5pt",
    "gradient_numpy",
    "iso_divergence_3pt",
    "iso_divergence_on_gradient_19pt_3d",
    "iso_divergence_on_gradient_compact_karma",
    "iso_gradient_3pt",
    "iso_laplacian_19pt_3d",
    "iso_laplacian_19pt_3d_scalar",
    "iso_laplacian_compact_karma",
    "laplacian",
    "laplacian_3pt",
    "laplacian_5pt",
    "laplacian_compact",
    "laplacian_compact_face_centered",
    "laplacian_numpy",
    "one_sided_gradient_max_face_3d",
    "one_sided_gradient_max_face_3d_component",
    "one_sided_gradient_min_face_3d",
    "one_sided_gradient_min_face_3d_component",
]
