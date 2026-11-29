"""Material-point constitutive bricks: composable ``@ti.func`` units of a stress update.

Covers J2 radial return, substepping, implicit local Newton solves (``newton_scalar``,
``newton_system`` N <= 4), RK4 for smooth ODEs (never a return map), multi-flow J2,
local-solver dispatch, crystal plasticity and anisotropic/finite-strain behaviours. Bricks
stay at material-point level: global iterative solvers belong in ``tisolvers`` (INV-IMP-4).
"""

from .anisotropic_plasticity import AssociativeAnisotropicPlasticityBlock
from .anisotropic_substepping import (
    anisotropic_substepped,
    anisotropic_substepped_with_tangent,
    substep_retry_status,
)
from .behaviour_contracts import (
    EVP_BEHAVIOUR_CONTRACT,
    FINITE_STRAIN_BEHAVIOUR_CONTRACT,
    SPATIAL_POROUS_BEHAVIOUR_CONTRACT,
    BehaviourCompatibility,
    EVPBehaviour_v1,
    FiniteStrainBehaviour_v1,
    SpatialPorousBehaviour_v1,
)
from .behaviour_factory import (
    DEFAULT_EVP_BEHAVIOUR_BY_CRITERION,
    build_evp_behaviour,
    build_finite_strain_behaviour,
    build_spatial_porous_behaviour,
    infer_evp_behaviour_name,
)
from .crystal_plasticity import (
    FCC_SLIP_SYSTEMS,
    H_DEFAULT,
    CrystalParams,
    CrystalPlasticityBrick,
    SlipSystem,
    resolved_shear,
)
from .generalized_gtn_behaviour import GeneralizedAnisotropicGTNBehaviour
from .implicit_local import (
    condensed_tangent,
    jacobian_is_singular,
    newton_scalar,
    newton_system,
)
from .j2_behaviour import J2RadialReturnBehaviour
from .j2_small_strain import (
    elastic_predictor,
    j2_consistent_tangent,
    j2_newton_return,
    radial_return_residual,
)
from .local_solvers import (
    BROYDEN,
    LEVENBERG_MARQUARDT,
    NEWTON_ANALYTIC,
    NEWTON_NUMERICAL,
    POWELL_DOGLEG,
    local_solve,
)
from .multi_flow import (
    FlowLaw,
    J2MisesFlow,
    NortonCreepFlow,
    assemble_multiflow_residual,
    multiflow_return,
)
from .rk import assert_smooth_rhs, is_return_map, mark_return_map, rk4_step
from .substepping import SubstepPolicy, apply_substepped, j2_substepped

__all__ = [
    "BROYDEN",
    "DEFAULT_EVP_BEHAVIOUR_BY_CRITERION",
    "EVP_BEHAVIOUR_CONTRACT",
    "FCC_SLIP_SYSTEMS",
    "FINITE_STRAIN_BEHAVIOUR_CONTRACT",
    "H_DEFAULT",
    "LEVENBERG_MARQUARDT",
    "NEWTON_ANALYTIC",
    "NEWTON_NUMERICAL",
    "POWELL_DOGLEG",
    "SPATIAL_POROUS_BEHAVIOUR_CONTRACT",
    "AssociativeAnisotropicPlasticityBlock",
    "BehaviourCompatibility",
    "CrystalParams",
    "CrystalPlasticityBrick",
    "EVPBehaviour_v1",
    "FiniteStrainBehaviour_v1",
    "FlowLaw",
    "GeneralizedAnisotropicGTNBehaviour",
    "J2MisesFlow",
    "J2RadialReturnBehaviour",
    "NortonCreepFlow",
    "SlipSystem",
    "SpatialPorousBehaviour_v1",
    "SubstepPolicy",
    "anisotropic_substepped",
    "anisotropic_substepped_with_tangent",
    "apply_substepped",
    "assemble_multiflow_residual",
    "assert_smooth_rhs",
    "build_evp_behaviour",
    "build_finite_strain_behaviour",
    "build_spatial_porous_behaviour",
    "condensed_tangent",
    "elastic_predictor",
    "infer_evp_behaviour_name",
    "is_return_map",
    "j2_consistent_tangent",
    "j2_newton_return",
    "j2_substepped",
    "jacobian_is_singular",
    "local_solve",
    "mark_return_map",
    "multiflow_return",
    "newton_scalar",
    "newton_system",
    "radial_return_residual",
    "resolved_shear",
    "rk4_step",
    "substep_retry_status",
]
