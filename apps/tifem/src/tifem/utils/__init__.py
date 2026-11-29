"""TiFEM utilities: Voigt/tensor math, field kernels, YAML I/O, GPU-fallback warnings, sync audit."""

from . import sync_audit
from .common import (
    gather_element_scalars,
    gather_element_vectors,
    get_radius_angle,
)
from .field_ops import elementwise_max_field, negate_field
from .gpu_warnings import GPUCPUFallbackWarning, warn_gpu_cpu_fallback
from .io_utils import read_yaml
from .math_utils import (
    R4_contract_R2,
    R4_ijkl_R4_ijpq,
    R4_innerT,
    R4_rotate,
    from_voigt,
    mult_mat_Voigt,
    mult_voigt,
    mult_voigt_4,
    swap_indices,
    to_voigt,
)
from .misc import (
    get_snode_structure_and_count,
)
from .numerics import check_nan_inf, nan_inf_guard

__all__ = [
    "GPUCPUFallbackWarning",
    "R4_contract_R2",
    "R4_ijkl_R4_ijpq",
    "R4_innerT",
    "R4_rotate",
    "check_nan_inf",
    "elementwise_max_field",
    "from_voigt",
    "gather_element_scalars",
    "gather_element_vectors",
    "get_radius_angle",
    "get_snode_structure_and_count",
    "mult_mat_Voigt",
    "mult_voigt",
    "mult_voigt_4",
    "nan_inf_guard",
    "negate_field",
    "read_yaml",
    "swap_indices",
    "sync_audit",
    "to_voigt",
    "warn_gpu_cpu_fallback",
]
