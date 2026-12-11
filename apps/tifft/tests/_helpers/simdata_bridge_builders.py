"""SimDataBridge builders shared by the wiring tests, plus fixture wrappers.

The ``build_*`` functions return a fully constructed :class:`SimDataBridge`;
the ``make_*`` fixtures hand those functions to a test so it can build as many
bridges as it needs. ``unit/wiring/conftest.py`` and
``integration/wiring/conftest.py`` import the fixtures from here.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import taichi as ti

from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    CoupledPFParams,
    DamageSolverConfig,
    MaterialConfig,
    MechanicalSolverConfig,
    PFModelParams,
    PFParams,
    PhiSolverConfig,
)
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.Sim_managers.factories.solver_factory import SolverFactory
from tifft.Sim_managers.strategies.sub_solvers.phase_field import PFFSubSolver
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tisolvers.utils.layout import Layout


def _zero_loading(_step_idx: int) -> np.ndarray:
    return np.zeros((3, 3), dtype=np.float64)


def build_bridge(
    *,
    material_configs: list[MaterialConfig],
    phases: np.ndarray,
    dims: tuple[int, int, int],
    damage_enabled: bool = False,
    output_field_names: list[str] | None = None,
    sim_name: str = "bridge",
    output_folder: str | None = None,
    loading_fn: Callable[[int], np.ndarray] | None = None,
    rtol: float = 1e-6,
    maxiter: int = 200,
    irreversibility_mode: str | None = None,
    irreversibility_via_bounds: bool | None = None,
    history_threshold: float = 0.95,
    spacing: tuple[float, float, float] | None = None,
    lipschitz_safety: float = 1.05,
    freq: str = "Standard",
    preconditioner: str = "none",
) -> SimDataBridge:
    """A periodic CG-mechanics bridge over ``phases``.

    ``freq`` selects the Green-operator frequency scheme: ``"Standard"`` has a
    real ``xi``, ``"Rotated"`` a complex one.
    """
    if spacing is None:
        dx = 1.0 / dims[0]
        spacing = (dx, dx, dx)
    grid = GridMetadata(dims=dims, spacing=spacing, periodic=True)
    materials = MaterialFactory.create(material_configs, ti_type=ti.f64)
    dx_arg = grid.spacing[0] if len(set(grid.spacing)) == 1 else grid.spacing
    gops = GOps(dims, len(material_configs), dx_arg, freq=freq, ndim=3, default_fp=ti.f64)
    mech_cfg = MechanicalSolverConfig(
        type="implicit_stag",
        linear_solver="cg",
        preconditioner=preconditioner,
        rtol=rtol,
        maxiter=maxiter,
    )
    layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
    bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
    return SimDataBridge(
        grid=grid,
        materials=materials,
        material_configs=material_configs,
        microstructure_phases=phases,
        gops=gops,
        mech_solver_bundle=bundle,
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=damage_enabled,
        sim_name=sim_name,
        output_folder=output_folder or f"/tmp/tifft_test_output_{sim_name}",
        loading_fn=loading_fn or _zero_loading,
        output_field_names=output_field_names,
        irreversibility_mode=irreversibility_mode,
        irreversibility_via_bounds=irreversibility_via_bounds,
        history_threshold=history_threshold,
        lipschitz_safety=lipschitz_safety,
    )


def build_single_material_bridge(
    K: float = 17.3e3,
    G: float = 8.0e3,
    dims: tuple[int, int, int] = (4, 4, 4),
    damage_enabled: bool = False,
    output_field_names: list[str] | None = None,
    freq: str = "Standard",
    sim_name: str = "single_material",
    loading_fn: Callable[[int], np.ndarray] | None = None,
    rtol: float = 1e-6,
    maxiter: int = 200,
) -> SimDataBridge:
    """One elastic material (K = 17.3e3, G = 8e3 by default)."""
    configs = [MaterialConfig(id=0, type="Elastic", Elastic=BulkShearElasticParams(K=K, G=G))]
    return build_bridge(
        material_configs=configs,
        phases=np.zeros(dims, dtype=np.int32),
        dims=dims,
        damage_enabled=damage_enabled,
        output_field_names=output_field_names,
        sim_name=sim_name,
        loading_fn=loading_fn,
        rtol=rtol,
        maxiter=maxiter,
        freq=freq,
    )


def build_two_material_bridge(
    K_a: float = 10.0,
    G_a: float = 4.0,
    K_b: float = 30.0,
    G_b: float = 12.0,
    dims: tuple[int, int, int] = (4, 4, 4),
    split: str = "half",
    freq: str = "Standard",
    damage_enabled: bool = False,
    output_field_names: list[str] | None = None,
    sim_name: str = "two_material",
    loading_fn: Callable[[int], np.ndarray] | None = None,
    rtol: float = 1e-6,
    maxiter: int = 200,
    preconditioner: str = "none",
) -> SimDataBridge:
    """Two elastic materials.

    ``split="half"`` puts material 1 in the upper half along axis 0,
    ``"alternating"`` on odd flat indices, ``"inclusion"`` in a centred box.
    """
    configs = [
        MaterialConfig(id=0, type="Elastic", Elastic=BulkShearElasticParams(K=K_a, G=G_a)),
        MaterialConfig(id=1, type="Elastic", Elastic=BulkShearElasticParams(K=K_b, G=G_b)),
    ]
    phases = np.zeros(dims, dtype=np.int32)
    if split == "half":
        phases[dims[0] // 2 :, :, :] = 1
    elif split == "alternating":
        phases.reshape(-1)[1::2] = 1
    elif split == "inclusion":
        lo = [n // 4 for n in dims]
        hi = [n - n // 4 for n in dims]
        phases[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = 1
    else:
        raise ValueError(f"unknown split={split!r}; expected 'half', 'alternating' or 'inclusion'")
    return build_bridge(
        material_configs=configs,
        phases=phases,
        dims=dims,
        damage_enabled=damage_enabled,
        output_field_names=output_field_names,
        sim_name=sim_name,
        loading_fn=loading_fn,
        rtol=rtol,
        maxiter=maxiter,
        freq=freq,
        preconditioner=preconditioner,
    )


def build_single_pff_bridge(
    K: float = 10.0,
    G: float = 4.0,
    Gc: float = 1.0,
    ell: float = 0.5,
    dims: tuple[int, int, int] = (4, 4, 4),
    pf_type: str = "spall",
    mechanical_degradation: str = "isotropic",
    damage_enabled: bool = False,
    sim_name: str = "single_pff",
    loading_fn: Callable[[int], np.ndarray] | None = None,
    rtol: float = 1e-6,
    maxiter: int = 200,
    pf_params: PFParams | None = None,
    asb_params: PFParams | None = None,
    spall_params: PFParams | None = None,
    irreversibility_mode: str | None = None,
    irreversibility_via_bounds: bool | None = None,
    history_threshold: float = 0.95,
    spacing: tuple[float, float, float] | None = None,
    lipschitz_safety: float = 1.05,
) -> SimDataBridge:
    """One elastic + phase-field material (AT1, SPALL drive by default)."""
    if pf_type == "coupled":
        params = CoupledPFParams(
            asb=asb_params or pf_params or PFParams(Gc=Gc, ell=ell, xi=1.0, a1=1.0, a2=0.0),
            spall=spall_params or pf_params or PFParams(Gc=Gc, ell=ell, xi=1.0, a1=1.0, a2=0.0),
        )
    elif pf_type in ("asb", "spall"):
        params = pf_params or PFParams(Gc=Gc, ell=ell, xi=1.0, a1=1.0, a2=0.0)
    else:
        raise ValueError(f"unknown pf_type={pf_type!r}; expected 'spall', 'asb' or 'coupled'")
    configs = [
        MaterialConfig(
            id=0,
            type="Elastic",
            Elastic=BulkShearElasticParams(K=K, G=G),
            PF_model=PFModelParams(
                pf_type=pf_type,
                mechanical_degradation=mechanical_degradation,
                params=params,
            ),
        )
    ]
    return build_bridge(
        material_configs=configs,
        phases=np.zeros(dims, dtype=np.int32),
        dims=dims,
        damage_enabled=damage_enabled,
        output_field_names=["stress", "strain", "damage"],
        sim_name=sim_name,
        loading_fn=loading_fn,
        rtol=rtol,
        maxiter=maxiter,
        irreversibility_mode=irreversibility_mode,
        irreversibility_via_bounds=irreversibility_via_bounds,
        history_threshold=history_threshold,
        spacing=spacing,
        lipschitz_safety=lipschitz_safety,
    )


def build_two_pff_material_bridge(
    K_a: float = 10.0,
    G_a: float = 4.0,
    Gc_a: float = 1.0,
    ell_a: float = 0.5,
    K_b: float = 10.0,
    G_b: float = 4.0,
    Gc_b: float = 2.0,
    ell_b: float = 0.25,
    dims: tuple[int, int, int] = (4, 4, 4),
    damage_enabled: bool = False,
    sim_name: str = "two_pff",
    loading_fn: Callable[[int], np.ndarray] | None = None,
    rtol: float = 1e-6,
    maxiter: int = 200,
) -> SimDataBridge:
    """Two distinct SPALL phase-field materials (heterogeneous PF assembly), half-and-half."""

    def _pf_material(mat_id, K, G, Gc, ell):
        return MaterialConfig(
            id=mat_id,
            type="Elastic",
            Elastic=BulkShearElasticParams(K=K, G=G),
            PF_model=PFModelParams(
                pf_type="spall", params=PFParams(Gc=Gc, ell=ell, xi=1.0, a1=1.0, a2=0.0)
            ),
        )

    configs = [_pf_material(0, K_a, G_a, Gc_a, ell_a), _pf_material(1, K_b, G_b, Gc_b, ell_b)]
    phases = np.zeros(dims, dtype=np.int32)
    phases[dims[0] // 2 :, :, :] = 1
    return build_bridge(
        material_configs=configs,
        phases=phases,
        dims=dims,
        damage_enabled=damage_enabled,
        output_field_names=["stress", "strain", "damage_full"],
        sim_name=sim_name,
        loading_fn=loading_fn,
        rtol=rtol,
        maxiter=maxiter,
    )


def build_pff_subsolver(
    bridge: SimDataBridge,
    fista_rtol: float = 1e-8,
    fista_maxiter: int = 300,
    max_stagger: int = 1,
) -> PFFSubSolver:
    """A FISTA :class:`PFFSubSolver` on the bridge's lattice, wired to its PF builders."""
    layout = Layout(ndim=3, dims=bridge.sim_data.dims, kind="scalar")
    cfg = DamageSolverConfig(
        type="staggered_iteration",
        max_stagger=max_stagger,
        stagger_tol=fista_rtol,
        phi_solver=PhiSolverConfig(
            type="fista", rtol=fista_rtol, maxiter=fista_maxiter, preconditioner="none"
        ),
    )
    bundle = SolverFactory.build_damage(cfg.phi_solver, layout=layout, dtype=ti.f64)
    # Finalize eagerly: other kernels run between construction and the first solve.
    bundle.solver.finalize()
    pff = PFFSubSolver(bundle, cfg)
    pff.set_operator_builder(bridge.pff_operator_builder)
    pff.set_rhs_builder(bridge.pff_rhs_builder)
    return pff


@pytest.fixture
def make_single_material_bridge():
    return build_single_material_bridge


@pytest.fixture
def make_two_material_bridge():
    return build_two_material_bridge


@pytest.fixture
def make_single_pff_bridge():
    return build_single_pff_bridge


@pytest.fixture
def make_two_pff_material_bridge():
    return build_two_pff_material_bridge


@pytest.fixture(name="build_pff_subsolver")
def _build_pff_subsolver_fixture():
    return build_pff_subsolver
