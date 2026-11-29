"""FieldAllocator.allocate builds the physics-gated FieldSet in global, compact and adaptive
modes from a validated DomainManager; build_compact_element_map maps global to compact
element indices."""

from __future__ import annotations

import gc
import os
import weakref
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import taichi as ti

from tifem.Mesh.DomainManager import DomainManager
from tifem.Sim_managers.allocation.dof_maps import build_compact_element_map
from tifem.Sim_managers.allocation.field_allocator import (
    PHYS_GTN,
    PHYS_PFF,
    PHYS_PLASTIC,
    FieldAllocator,
    FieldSetMetadata,
    _resolve_dtype,
    _resolve_element_shape,
)
from tifem.Sim_managers.allocation.field_registry import FieldShape
from tifem.Sim_managers.config.schema import (
    BCConfig,
    DamageConfig,
    DamageSolverConfig,
    ElasticParams,
    MaterialConfig,
    MechanicsConfig,
    MeshConfig,
    PhysicsConfig,
    PowerLawSimpleParams,
    SimConfig,
    SolverConfig,
    ThermalConfig,
    ThermalMaterialParams,
    ThermalSolverConfig,
    TimeConfig,
)

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

NELM = 10
NNODES = 27
NGP = 8
NVERTS = 8
DIM = 3


@pytest.fixture(autouse=True)
def _fresh_taichi():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)


def _material(plastic: bool) -> MaterialConfig:
    if plastic:
        return MaterialConfig(
            id=0,
            regions=[1],
            type="PowerLawSimp",
            Elastic=ElasticParams(E=210000, nu=0.3, rho=7850),
            Plastic=PowerLawSimpleParams(sigma0=200.0, K=1000.0, n=0.2),
            Thermal=ThermalMaterialParams(specific_heat=460.0),
        )
    return MaterialConfig(
        id=0,
        regions=[1],
        type="Elastic",
        Elastic=ElasticParams(E=210000, nu=0.3, rho=7850),
    )


def _make_config(
    analysis_type="quasi_static",
    damage_model=None,
    thermal=False,
    plastic=False,
) -> SimConfig:
    physics = PhysicsConfig(mechanics=MechanicsConfig(analysis_type=analysis_type))
    solver_kwargs: dict = {}
    if damage_model is not None:
        physics.damage = DamageConfig(enabled=True, model=damage_model)
        solver_kwargs["damage"] = DamageSolverConfig()
    if thermal:
        physics.thermal = ThermalConfig(enabled=True)
        solver_kwargs["thermal"] = ThermalSolverConfig()
    return SimConfig(
        name="test",
        mesh=MeshConfig(file="test.inp", element_type="hex8"),
        physics=physics,
        materials=[_material(plastic)],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(time=TimeConfig(total=1.0, dt=0.01), **solver_kwargs),
    )


def _allocate(config, **kwargs):
    return FieldAllocator.allocate(config, NELM, NNODES, NGP, NVERTS, DIM, **kwargs)


@dataclass
class FakeDomainInfo:
    did: int
    etype: int
    mat: int
    phys: int
    start: int
    end: int

    @property
    def nelem(self) -> int:
        return self.end - self.start

    def has_physics(self, flag: int) -> bool:
        return (self.phys & flag) != 0


def _mock_domain_mgr(plastic_elements=None, pff_elements=None, gtn_elements=None, pff_ndof=10):
    """MagicMock DomainManager exposing the domains/physics/DOF-map surface."""
    domains = [FakeDomainInfo(did=0, etype=0, mat=0, phys=0x01, start=0, end=NELM)]
    for span, flag in (
        (plastic_elements, PHYS_PLASTIC),
        (pff_elements, PHYS_PFF),
        (gtn_elements, PHYS_GTN),
    ):
        if span:
            domains.append(
                FakeDomainInfo(
                    did=len(domains), etype=0, mat=0, phys=0x01 | flag, start=span[0], end=span[1]
                )
            )

    def build_dof_map(field_name, predicate, create_ti_fields=False):
        node2dof = np.full(NNODES, -1, dtype=np.int32)
        node2dof[:pff_ndof] = np.arange(pff_ndof)
        dof2node = np.arange(pff_ndof, dtype=np.int32)
        return SimpleNamespace(
            field_name=field_name,
            ndof=pff_ndof,
            nodes=dof2node.copy(),
            node2dof=node2dof,
            dof2node=dof2node,
            conn_dof=np.full((NELM, NVERTS), -1, dtype=np.int32),
            node2dof_ti=None,
            conn_dof_ti=None,
        )

    mock = MagicMock()
    mock.domains = domains
    mock.get_domains_with_physics = lambda flag: [d for d in domains if d.has_physics(flag)]
    mock.build_dof_map = build_dof_map
    return mock


def _real_domain_manager(phys_bitmask: int = DomainManager.PHYS_ELASTIC) -> DomainManager:
    dm = DomainManager(
        conn_per_type={0: np.zeros((NELM, NVERTS), dtype=np.int32)},
        etype_id=np.zeros(NELM, dtype=np.int32),
        mat_id=np.zeros(NELM, dtype=np.int32),
        phys_id=np.full(NELM, phys_bitmask, dtype=np.int32),
        centroids=np.zeros((NELM, 3), dtype=np.float64),
        enable_permutation=False,
        enable_morton_sort=False,
        nnodes=NNODES,
    )
    dm.build_domains()
    return dm


class TestCompactElementMap:
    def test_build_from_single_domain(self):
        domain = FakeDomainInfo(did=0, etype=0, mat=0, phys=0x02, start=2, end=5)
        cmap = build_compact_element_map([domain], nelm=10, create_ti_field=True)

        assert cmap.n_compact == 3
        assert [cmap.global_to_compact[i] for i in (0, 2, 3, 4, 5)] == [-1, 0, 1, 2, -1]
        assert cmap.ti_field is not None

    def test_build_from_multiple_domains(self):
        d1 = FakeDomainInfo(did=0, etype=0, mat=0, phys=0x02, start=0, end=3)
        d2 = FakeDomainInfo(did=1, etype=0, mat=0, phys=0x02, start=7, end=10)
        cmap = build_compact_element_map([d1, d2], nelm=10, create_ti_field=False)

        assert cmap.n_compact == 6
        assert cmap.global_to_compact[0] == 0
        assert cmap.global_to_compact[7] == 3
        assert cmap.global_to_compact[5] == -1
        assert cmap.ti_field is None

    @pytest.mark.parametrize("nelm", [0, 10])
    def test_empty_domains(self, nelm, monkeypatch):
        def unexpected_field(*args, **kwargs):
            pytest.fail("An empty selection must not allocate a Taichi field")

        monkeypatch.setattr(ti, "field", unexpected_field)
        cmap = build_compact_element_map([], nelm=nelm, create_ti_field=True)
        assert cmap.n_compact == 0
        assert cmap.ti_field is None
        np.testing.assert_array_equal(cmap.global_to_compact, np.full(nelm, -1))


class TestShapeAndDtypeResolution:
    def test_resolve_element_shapes(self):
        assert _resolve_element_shape("ICON", 10, 8, 3) == (10, 8)
        assert _resolve_element_shape("Ktangent", 10, 8, 3) == (10, 24, 24)
        assert _resolve_element_shape("KPF", 10, 4, 3) == (10, 4, 4)
        assert _resolve_element_shape("Frac", 10, 8, 3) == (10,)

    def test_force_snapshot_carries_a_gauss_point_axis(self):
        assert _resolve_element_shape("Force_snapshot", 10, 8, 3, 8) == (10, 8, 8, 3)
        assert _resolve_element_shape("Force_snapshot", 7, 8, 3, 1) == (7, 1, 8, 3)
        assert _resolve_element_shape("Force_snapshot", 5, 20, 3, 27) == (5, 27, 20, 3)
        assert _resolve_element_shape("Force_snapshot", 10, 8, 3) == (10, 8, 8, 3)

    def test_unknown_element_field_raises(self):
        with pytest.raises(ValueError, match="Unknown element-level field"):
            _resolve_element_shape("UnknownField", 10, 8, 3)

    def test_resolve_dtype(self):
        assert _resolve_dtype(FieldShape.SCALAR, ti.f64) is ti.f64
        assert _resolve_dtype(FieldShape.SCALAR, ti.f32) is ti.f32
        assert _resolve_dtype(FieldShape.I8, ti.f64) is ti.i8
        assert _resolve_dtype(FieldShape.I32, ti.f64) is ti.i32


class TestGlobalAllocation:
    def test_elastic_quasi_static(self):
        fs = _allocate(_make_config())

        assert fs.metadata.mode == "global"
        assert fs.metadata.nelm == NELM
        assert fs.metadata.nnodes == NNODES
        for name in ("Stress", "Strain", "Displacement", "Force", "GlobalDiag", "ICON"):
            assert fs.has_field(name)
        for name in ("Velocity", "Acceleration", "Mass", "PEEQ", "Phi", "Temperature"):
            assert not fs.has_field(name)

    def test_finalized_tree_wrappers_are_released_while_fields_remain_usable(self, monkeypatch):
        finalize = ti.FieldsBuilder.finalize
        wrappers = []

        def track_finalize(builder, *args, **kwargs):
            tree = finalize(builder, *args, **kwargs)
            wrappers.append(weakref.ref(tree))
            return tree

        monkeypatch.setattr(ti.FieldsBuilder, "finalize", track_finalize)
        fields = _allocate(_make_config())
        gc.collect()

        assert wrappers
        assert all(wrapper() is None for wrapper in wrappers)
        fields.Vol0.fill(2.0)
        np.testing.assert_array_equal(fields.Vol0.to_numpy(), np.full((NELM, NGP), 2.0))

    def test_core_field_shapes_and_zero_initialisation(self):
        fs = _allocate(_make_config())

        assert fs.Displacement.shape == (NNODES,) and fs.Displacement.n == 3
        assert fs.GlobalDiag.shape == (NNODES,) and fs.GlobalDiag.n == 3
        assert fs.Stress.shape == (NELM, NGP) and fs.Stress.n == 6
        assert fs.Vol0.shape == (NELM, NGP)
        assert fs.ICON.shape == (NELM, NVERTS)
        assert fs.Ktangent.shape == (NELM, NVERTS * DIM, NVERTS * DIM)
        for name in ("Stress", "Displacement", "GlobalDiag"):
            assert np.all(getattr(fs, name).to_numpy() == 0)

    def test_explicit_dynamic(self):
        fs = _allocate(_make_config(analysis_type="explicit_dynamic"))
        for name in ("Velocity", "Acceleration", "Mass", "Time"):
            assert fs.has_field(name)
        assert fs.Time.shape == ()

    @pytest.mark.parametrize(
        "analysis_type, has_old_state",
        [("quasi_static", True), ("explicit_dynamic", False)],
    )
    def test_plastic_old_state_only_for_implicit(self, analysis_type, has_old_state):
        fs = _allocate(_make_config(plastic=True, analysis_type=analysis_type))
        for name in ("PEEQ", "EPrate", "El_Temp"):
            assert fs.has_field(name)
        for name in ("PEEQ0", "EPrate0", "El_Temp0"):
            assert fs.has_field(name) is has_old_state
            if has_old_state:
                assert getattr(fs, name).shape == (NELM, NGP)

    def test_phase_field_damage(self):
        fs = _allocate(_make_config(damage_model="phase_field"))
        for name in ("Phi", "dPhi", "Phi0", "History", "KPF", "PF_GlobalDiag"):
            assert fs.has_field(name)
        assert fs.KPF.shape == (NELM, NVERTS, NVERTS)

    def test_gtn_damage(self):
        fs = _allocate(_make_config(analysis_type="explicit_dynamic", damage_model="gtn"))
        for name in ("Hydro", "VolFrc", "Frac"):
            assert fs.has_field(name)
        assert not fs.has_field("Phi")

    def test_thermal(self):
        fs = _allocate(_make_config(thermal=True))
        for name in ("Temperature", "dTemperature", "K_thermal", "Heat_Source"):
            assert fs.has_field(name)

    def test_f32_allocation(self):
        fs = _allocate(_make_config(), ti_type=ti.f32)
        assert fs.Stress.shape == (NELM, NGP)
        assert fs.Vol0.dtype == ti.f32


class TestFieldSetAccess:
    def test_lookup_surface(self):
        fs = _allocate(_make_config())

        assert fs.get("Stress") is fs.Stress
        assert fs.get("Phi", None) is None
        assert isinstance(fs.field_names, frozenset)
        assert {"Stress", "Displacement"} <= fs.field_names
        assert isinstance(fs.metadata, FieldSetMetadata)
        assert fs.metadata.dim == DIM

    def test_missing_field_raises_attribute_error(self):
        fs = _allocate(_make_config())
        with pytest.raises(AttributeError, match="FieldSet has no field"):
            _ = fs.NonexistentField


class TestDomainManagerContract:
    def test_real_domain_manager_allocates_zeroed_orient_id(self):
        fs = _allocate(_make_config(), domain_mgr=_real_domain_manager())

        assert fs.metadata.mode == "global"
        assert fs.has_field("Stress")
        assert fs.orient_id.shape == (NELM,)
        np.testing.assert_array_equal(fs.orient_id.to_numpy(), np.zeros(NELM, dtype=np.int32))

    @pytest.mark.parametrize(
        "stub",
        [
            pytest.param(SimpleNamespace(NELM=NELM, Nnodes=NNODES, nGP=NGP), id="raw-mesh"),
            pytest.param(
                SimpleNamespace(NELM=NELM, get_domains_with_physics=lambda flag: []),
                id="only-get_domains_with_physics",
            ),
            pytest.param(
                SimpleNamespace(domains=[], get_domains_with_physics=lambda flag: []),
                id="missing-build_dof_map",
            ),
        ],
    )
    def test_incomplete_domain_manager_rejected(self, stub):
        with pytest.raises(TypeError, match="DomainManager"):
            _allocate(_make_config(), domain_mgr=stub)

    def test_compact_requires_domain_mgr(self):
        with pytest.raises(ValueError, match="compact mode requires domain_mgr"):
            _allocate(_make_config(), mode="compact")


class TestCompactAllocation:
    def test_phase_field_nodal_fields_sized_by_dof_map(self):
        dm = _real_domain_manager(DomainManager.PHYS_ELASTIC | DomainManager.PHYS_PFF)
        fs = _allocate(_make_config(damage_model="phase_field"), domain_mgr=dm, mode="compact")

        assert fs.metadata.mode == "compact"
        dofmap = fs.compact_dof_maps["phase_field"]
        assert fs.Phi.shape == (max(dofmap.ndof, 1),)
        assert fs.Displacement.shape == (NNODES,)

    def test_mock_dof_map_size_reaches_phi(self):
        dm = _mock_domain_mgr(pff_elements=(0, 3), pff_ndof=10)
        fs = _allocate(_make_config(damage_model="phase_field"), domain_mgr=dm, mode="compact")

        assert fs.compact_dof_maps["phase_field"].ndof == 10
        assert fs.Phi.shape == (10,)

    def test_plastic_old_state_fields_are_compact_gp_scalars(self):
        dm = _mock_domain_mgr(plastic_elements=(0, 4))
        fs = _allocate(_make_config(plastic=True), domain_mgr=dm, mode="compact")

        assert "plasticity" in fs.compact_elem_maps
        for name in ("PEEQ0", "EPrate0", "El_Temp0"):
            assert getattr(fs, name).shape == (4, NGP)


class TestAdaptiveMode:
    def test_without_domain_mgr_falls_back_to_global(self):
        assert _allocate(_make_config(), mode="adaptive").metadata.mode == "global"

    def test_low_active_ratio_selects_compact(self):
        config = _make_config(damage_model="phase_field")
        config.optimization.compact_threshold = 0.5
        dm = _mock_domain_mgr(pff_elements=(0, 2), pff_ndof=5)

        assert _allocate(config, domain_mgr=dm, mode="adaptive").metadata.mode == "compact"
