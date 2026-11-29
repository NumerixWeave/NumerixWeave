"""Direct-SimData builders for 2x2x2 finite-strain composite-boxel unit tests."""

# NOTE: no ``from __future__ import annotations`` -- hands laws to ti.template() consumers.

import numpy as np
import taichi as ti
from combo_finite_campaign import neo_hookean_config

from tifft.domains.composite_boxel_fields import (
    attach_composite_compact_fields,
    attach_composite_finite_caches,
    descriptors_from_models,
    pad_material_configs_for_composite,
)
from tifft.domains.material_domain_manager import MaterialDomainManager
from tifft.Sim_managers.config.schema import FFTSolverConfig
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.material_factory import (
    MaterialFactory,
    generate_composite_boxel_runtime_configs,
)
from tifft.Sim_managers.factories.operator_factory import OperatorFactory
from tifft.SimManager.SimData import SimData

DIMS = (2, 2, 2)
DX = 0.5

#: Boxel-average deformation gradient: non-symmetric, every phase Jacobian positive.
F_BAR = np.array([[1.08, 0.03, 0.0], [0.02, 0.95, 0.01], [0.0, 0.01, 1.02]], dtype=np.float64)

FOUR_PHASE_LAME = ((1.2, 0.8), (2.4, 1.6), (0.6, 0.4), (1.8, 1.1))


def four_phases(lame=FOUR_PHASE_LAME):
    """Four log-J Neo-Hookean phase configs from ``(lam, mu)`` pairs."""
    return [neo_hookean_config(i, lam=lam, mu=mu) for i, (lam, mu) in enumerate(lame)]


def finite_models(phys):
    return MaterialFactory.create(
        phys,
        ti_type=ti.f64,
        formulation="finite_strain",
        composite_materials=generate_composite_boxel_runtime_configs(finite=True),
    )


def attached_manager(phys, models, phases, bundle, *, finite_caches=True):
    """Domain manager with the finite compact attach (and, by default, the caches)."""
    padded = pad_material_configs_for_composite(phys, phases)
    dm = MaterialDomainManager(phases=phases, materials=padded, ti_type=ti.f64)
    dm.build_domains()
    dm.build_pff_dof_map()
    dm.build_plastic_dof_map()
    pairs, mixture = descriptors_from_models(models)
    attach_composite_compact_fields(dm, bundle, {}, pairs, ti.f64, mixture_descriptor=mixture)
    if finite_caches:
        attach_composite_finite_caches(dm, ti.f64)
    return dm


def finite_simdata(dm, models):
    grid = GridMetadata(dims=list(DIMS), spacing=[DX, DX, DX], periodic=True)
    gops = OperatorFactory.build(
        cfg=FFTSolverConfig(backend="pytorch"),
        grid=grid,
        nphases=11,
        default_fp=ti.f64,
        formulation="finite_strain",
    )
    return SimData(
        steps=1,
        dx=DX,
        ndim=3,
        dims=DIMS,
        Solver="Basic",
        domain_manager=dm,
        materials=models,
        GOps=gops,
        default_fp=ti.f64,
    )


def set_uniform_F(sd, F=F_BAR):
    sd.strain.from_numpy(np.broadcast_to(F, (*DIMS, 3, 3)).copy())
