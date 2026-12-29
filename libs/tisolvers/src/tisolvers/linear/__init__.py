from ._csr import NpCSR, as_npcsr, constrain_coo
from .additive_schwarz import AdditiveSchwarzPartition, AdditiveSchwarzPreconditioner
from .base import (
    BlockJacobiPreconditioner,
    DiagonalPreconditioner,
    HostScipyNumericRefresh,
    IdentityPreconditioner,
    LayoutSpec,
    LinearSolverBase,
    NonfiniteOperator,
    NumericRefreshBackend,
    PreconditionerBase,
    SmoothedAggregationAMGPreconditioner,
    TaichiRAPNumericRefresh,
)
from .batched_band_operator import BatchedBandOperator
from .bicgstab import BiCGSTABSolver
from .block_jacobi import BlockJacobiCholesky
from .bsr import BSR3Operator, scalar_csr_to_bsr_arrays
from .cg_pcg import CGPCGSolver
from .chebyshev_jacobi import ChebyshevJacobi
from .chebyshev_semi_iteration import (
    PreconditionedChebyshevSemiIteration,
    chebyshev_coefficients,
)
from .deflation import (
    CoarseSpace,
    DeflatedPreconditioner,
    PieceCoarseSpace,
    PieceDeflatedPreconditioner,
    RitzCoarseSpaceBuilder,
)
from .dense_block_operator import PackedTriangularBlockOperator, pack_triangles
from .engine_rap import EngineSpGEMMNumericRefresh, engine_spgemm_available
from .fgmres import FGMRESSolver
from .fixed_multicycle import CholeskyCoarseSolve, FixedMulticycle
from .gmres import GMRESSolver, GMRESSolverFused, GMRESSolverFusedV2
from .minres import MINRESSolver
from .multigrid_vcycle import (
    MultigridVCyclePreconditioner,
    block_chebyshev_smoother_factory,
    build_vcycle_preconditioner,
    default_chebyshev_smoother_factory,
)
from .p_a1_assembly import SparseA1Operator
from .p_rap import PRapCoarseOperator
from .p_transfer import PTransferRegistry, get_p_table, get_p_vector_form, get_r_table
from .scaled_preconditioner import SymmetricallyScaledPreconditioner
from .smoothed_aggregation import (
    AMGLevel,
    aggregate,
    block_strength_of_connection,
    build_hierarchy,
    operator_complexity,
    rigid_body_modes,
    smooth_prolongator,
    strength_of_connection,
    tentative_prolongator,
    tentative_prolongator_nullspace,
)
from .sparse_direct import (
    DIRECT_CERTIFIED,
    DIRECT_NO_SOLUTION,
    DIRECT_UNCERTIFIED,
    EngineDirectBackend,
    SparseDirectBackend,
    SparseDirectSolver,
    SparseDirectUnsupported,
    TaichiLUBackend,
)
from .spgemm import galerkin_rap, spgemm_csr, spgemm_product
from .supernode_aggregation import (
    build_supernode_hierarchy,
    build_supernode_vcycle_preconditioner,
    estimate_jacobi_lambda_max,
    restrict_modes,
    supernode_strength_of_connection,
    supernode_tentative_prolongator,
)
from .supernode_aggregation import rigid_body_modes as rigid_body_modes_3d
from .two_level_schwarz import TwoLevelSchwarzPreconditioner

__all__ = [
    "DIRECT_CERTIFIED",
    "DIRECT_NO_SOLUTION",
    "DIRECT_UNCERTIFIED",
    "AMGLevel",
    "AdditiveSchwarzPartition",
    "AdditiveSchwarzPreconditioner",
    "BSR3Operator",
    "BatchedBandOperator",
    "BiCGSTABSolver",
    "BlockJacobiCholesky",
    "BlockJacobiPreconditioner",
    "CGPCGSolver",
    "ChebyshevJacobi",
    "CholeskyCoarseSolve",
    "CoarseSpace",
    "DeflatedPreconditioner",
    "DiagonalPreconditioner",
    "EngineDirectBackend",
    "EngineSpGEMMNumericRefresh",
    "FGMRESSolver",
    "FixedMulticycle",
    "GMRESSolver",
    "GMRESSolverFused",
    "GMRESSolverFusedV2",
    "HostScipyNumericRefresh",
    "IdentityPreconditioner",
    "LayoutSpec",
    "LinearSolverBase",
    "MINRESSolver",
    "MultigridVCyclePreconditioner",
    "NonfiniteOperator",
    "NpCSR",
    "NumericRefreshBackend",
    "PRapCoarseOperator",
    "PTransferRegistry",
    "PackedTriangularBlockOperator",
    "PieceCoarseSpace",
    "PieceDeflatedPreconditioner",
    "PreconditionedChebyshevSemiIteration",
    "PreconditionerBase",
    "RitzCoarseSpaceBuilder",
    "SmoothedAggregationAMGPreconditioner",
    "SparseA1Operator",
    "SparseDirectBackend",
    "SparseDirectSolver",
    "SparseDirectUnsupported",
    "SymmetricallyScaledPreconditioner",
    "TaichiLUBackend",
    "TaichiRAPNumericRefresh",
    "TwoLevelSchwarzPreconditioner",
    "aggregate",
    "as_npcsr",
    "block_chebyshev_smoother_factory",
    "block_strength_of_connection",
    "build_hierarchy",
    "build_supernode_hierarchy",
    "build_supernode_vcycle_preconditioner",
    "build_vcycle_preconditioner",
    "chebyshev_coefficients",
    "constrain_coo",
    "default_chebyshev_smoother_factory",
    "engine_spgemm_available",
    "estimate_jacobi_lambda_max",
    "galerkin_rap",
    "get_p_table",
    "get_p_vector_form",
    "get_r_table",
    "operator_complexity",
    "pack_triangles",
    "restrict_modes",
    "rigid_body_modes",
    "rigid_body_modes_3d",
    "scalar_csr_to_bsr_arrays",
    "smooth_prolongator",
    "spgemm_csr",
    "spgemm_product",
    "strength_of_connection",
    "supernode_strength_of_connection",
    "supernode_tentative_prolongator",
    "tentative_prolongator",
    "tentative_prolongator_nullspace",
]
