"""SimData builders for phase-field operator tests on a 4^3 lattice.

``make_simdata`` builds the production domain manager -> GOps -> SimData chain
with an explicit mechanical frequency scheme and voxel spacing, so a test can
drive ``PF_LHS_Hom`` / ``PF_LHS_Het`` and the phase gradient kernels directly.
"""

from __future__ import annotations

import numpy as np
import taichi as ti

from tifft.domains import MaterialDomainManager
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    CoupledPFParams,
    MaterialConfig,
    PFModelParams,
    PFParams,
)
from tifft.SimManager.SimData import SimData

DIMS = (4, 4, 4)
NDIM = 3
DX = 1.0 / DIMS[0]


def build_manager(phases: np.ndarray, materials: list[MaterialConfig]) -> MaterialDomainManager:
    mgr = MaterialDomainManager(phases=phases, materials=materials)
    mgr.build_domains()
    mgr.build_pff_dof_map()
    mgr.build_plastic_dof_map()
    return mgr


def make_simdata(
    manager: MaterialDomainManager,
    materials_dict: dict,
    solver: str = "Basic",
    mechanical_frequency: str = "Standard",
    spacing=DX,
) -> SimData:
    gops = GOps(
        DIMS,
        len(manager._materials),
        spacing,
        freq=mechanical_frequency,
        ndim=NDIM,
        default_fp=ti.f64,
    )
    return SimData(
        steps=1,
        dx=DX,
        ndim=NDIM,
        dims=DIMS,
        Solver=solver,
        domain_manager=manager,
        materials=materials_dict,
        GOps=gops,
        output_folder="/tmp/tifft_test_output_pf_operator_simdata",
        sim_name="pf_operator_simdata",
        delete_files=True,
        default_fp=ti.f64,
    )


def make_pff_material(
    mat_id: int,
    pf_type: str,
    Gc: float = 1.0,
    ell: float = 0.5,
    K: float = 10.0,
    G: float = 4.0,
) -> MaterialConfig:
    if pf_type == "coupled":
        params = CoupledPFParams(
            asb=PFParams(Gc=Gc, ell=ell, xi=1.0, a1=1.0, a2=0.0),
            spall=PFParams(Gc=Gc, ell=ell, xi=1.0, a1=1.0, a2=0.0),
        )
    else:
        params = PFParams(Gc=Gc, ell=ell, xi=1.0, a1=1.0, a2=0.0)
    return MaterialConfig(
        id=mat_id,
        type="Elastic",
        Elastic=BulkShearElasticParams(K=K, G=G),
        PF_model=PFModelParams(pf_type=pf_type, params=params),
    )
