"""Per-scope storage rows: ``ScopeSupport`` and the compact layout ``FieldAllocator`` builds on it.

A scope (rate-form plastic state, GTN damage state) stores one row per owning element, the
owners of one material card in one contiguous block, in ascending original element order.
"""

from __future__ import annotations

import gc

import numpy as np
import pytest
import taichi as ti

from tifem.Mesh.DomainManager import DomainManager
from tifem.Sim_managers.allocation.field_allocator import FieldAllocator
from tifem.Sim_managers.allocation.scope_support import ScopeSupport, scope_owner_mask
from tifem.Sim_managers.config.schema import (
    BCConfig,
    DamageConfig,
    ElasticParams,
    MaterialConfig,
    MechanicsConfig,
    MeshConfig,
    PhysicsConfig,
    PowerLawSimpleParams,
    SimConfig,
    SolverConfig,
    ThermalMaterialParams,
    TimeConfig,
)

NGP, NVERTS, DIM, NNODES = 8, 8, 3, 40
_E, _P, _G = DomainManager.PHYS_ELASTIC, DomainManager.PHYS_PLASTIC, DomainManager.PHYS_GTN
# Material list index of each element: 0 = elastic (card 30), 1 = plastic (card 20),
# 2 = plastic with GTN (card 10). Rows follow the card IDs, not the list order.
_MATERIAL = np.array([2, 0, 1, 2, 0, 1, 0, 2, 1, 0], dtype=np.int32)
_PHYSICS = np.array([_E, _E | _P, _E | _P | _G], dtype=np.int32)[_MATERIAL]
_CARD_IDS = np.array([30, 20, 10])[_MATERIAL]
NELM = len(_MATERIAL)


@pytest.fixture(autouse=True)
def _fresh_taichi():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False, log_level=ti.WARN)


def _domain_manager(*, morton: bool = False) -> DomainManager:
    manager = DomainManager(
        conn_per_type={0: np.arange(NELM * NVERTS, dtype=np.int32).reshape(NELM, NVERTS) % NNODES},
        etype_id=np.zeros(NELM, dtype=np.int32),
        mat_id=_MATERIAL.copy(),
        phys_id=_PHYSICS.copy(),
        centroids=np.random.default_rng(3).random((NELM, 3)),
        enable_permutation=True,
        enable_morton_sort=morton,
        nnodes=NNODES,
        min_domain_size=0,
    )
    manager.build_domains()
    manager.validate_all()
    return manager


def _config(*, gtn: bool = False, analysis: str = "explicit_dynamic") -> SimConfig:
    elastic = ElasticParams(E=210000, nu=0.3, rho=7850)
    plastic = {
        "type": "PowerLawSimp",
        "Elastic": elastic,
        "Plastic": PowerLawSimpleParams(sigma0=200.0, K=1000.0, n=0.2),
        "Thermal": ThermalMaterialParams(specific_heat=460.0),
    }
    physics = PhysicsConfig(mechanics=MechanicsConfig(analysis_type=analysis))
    if gtn:
        physics.damage = DamageConfig(enabled=True, model="gtn")
    return SimConfig(
        name="scopes",
        mesh=MeshConfig(file="test.inp", element_type="hex8"),
        physics=physics,
        materials=[
            MaterialConfig(id=30, regions=[1], type="Elastic", Elastic=elastic),
            MaterialConfig(id=20, regions=[2], **plastic),
            MaterialConfig(id=10, regions=[3], **plastic),
        ],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(time=TimeConfig(total=1.0, dt=0.01)),
    )


def _allocate(config, mode, manager=None):
    return FieldAllocator.allocate(
        config,
        NELM,
        NNODES,
        NGP,
        NVERTS,
        DIM,
        domain_mgr=_domain_manager() if manager is None else manager,
        mode=mode,
    )


def test_rows_are_blocks_per_material_in_ascending_element_order():
    owners = _MATERIAL > 0
    support = ScopeSupport.from_owners("plasticity", ("PEEQ",), owners, _CARD_IDS)

    np.testing.assert_array_equal(support.row_original_ids, [0, 3, 7, 2, 5, 8])
    assert support.material_rows == {10: (0, 3), 20: (3, 3)}
    assert support.n_rows == 6 and support.partial
    np.testing.assert_array_equal(support.original_ids, [0, 2, 3, 5, 7, 8])
    np.testing.assert_array_equal(support.original_to_row, [0, -1, 3, 1, -1, 4, -1, 2, 5, -1])
    np.testing.assert_array_equal(support.original_to_storage.to_numpy(), support.original_to_row)
    np.testing.assert_array_equal(support.owner_mask(), owners.astype(np.int8))


def test_group_base_requires_one_contiguous_block_in_launch_order():
    support = ScopeSupport.from_owners("plasticity", ("PEEQ",), _MATERIAL > 0, _CARD_IDS)

    assert support.group_base(np.array([2, 5, 8])) == 3
    assert support.group_base(np.array([0, 3, 7])) == 0
    assert support.group_base(np.array([3, 7])) == 1
    # Wrong order, an element outside the scope, and a set that spans two blocks.
    assert support.group_base(np.array([5, 2, 8])) is None
    assert support.group_base(np.array([1])) is None
    assert support.group_base(np.array([0, 2, 3, 5, 7, 8])) is None
    assert support.group_base(np.array([], dtype=np.int32)) is None


def test_row_orders_round_trip_and_expand_with_zero_fill():
    support = ScopeSupport.from_owners("plasticity", ("PEEQ",), _MATERIAL > 0, _CARD_IDS)
    stored = 100.0 + support.row_original_ids[:, None] + np.arange(NGP) / 10.0

    by_element = support.to_original(stored)
    np.testing.assert_array_equal(by_element[:, 0], 100.0 + support.original_ids)
    np.testing.assert_array_equal(support.from_original(by_element), stored)

    full = support.expand(stored)
    assert full.shape == (NELM, NGP)
    np.testing.assert_array_equal(full[support.original_ids], by_element)
    np.testing.assert_array_equal(full[_MATERIAL == 0], 0.0)


def test_full_coverage_is_not_partial_and_empty_ownership_is_rejected():
    full = ScopeSupport.from_owners("plasticity", ("PEEQ",), np.ones(NELM, bool), _CARD_IDS)
    assert not full.partial and full.n_rows == NELM
    assert full.material_rows == {10: (0, 3), 20: (3, 3), 30: (6, 4)}
    with pytest.raises(ValueError, match="nonempty element ownership"):
        ScopeSupport.from_owners("plasticity", ("PEEQ",), np.zeros(NELM, bool), _CARD_IDS)


def test_owner_mask_needs_validated_element_physics():
    manager = _domain_manager()
    np.testing.assert_array_equal(scope_owner_mask(manager, "plasticity"), _MATERIAL > 0)
    np.testing.assert_array_equal(scope_owner_mask(manager, "gtn_damage"), _MATERIAL == 2)
    manager._validated = False
    assert scope_owner_mask(manager, "plasticity") is None


@pytest.mark.parametrize("morton", [False, True], ids=["domain_order", "morton"])
def test_compact_plastic_state_is_stored_on_its_owners_only(morton):
    """The rows follow the card IDs, not the execution permutation or the card order."""
    fields = _allocate(_config(), "compact", _domain_manager(morton=morton))

    view = fields.gp_view("PEEQ")
    assert isinstance(view, ScopeSupport) and fields.metadata.mode == "compact"
    np.testing.assert_array_equal(view.row_original_ids, [0, 3, 7, 2, 5, 8])
    for name in ("PEEQ", "EPrate", "El_Temp"):
        assert fields.gp_view(name) is view
        assert fields.get(name).shape == (6, NGP)
    assert fields.Stress.shape == fields.Strain.shape == (NELM, NGP)
    assert fields.gp_view("Stress") is None

    stored = (1.0 + np.arange(6))[:, None] * np.ones(NGP)
    fields.PEEQ.from_numpy(stored)
    expanded = fields.to_original_numpy("PEEQ")
    np.testing.assert_array_equal(expanded[:, 0], [1, 0, 4, 2, 0, 5, 0, 3, 6, 0])
    np.testing.assert_array_equal(fields.owner_masks["plastic_state_owner"], _MATERIAL > 0)
    # The temperature of an element without plastic state is its card's initial temperature.
    fields.El_Temp.fill(400.0)
    temperature = fields.to_original_numpy("El_Temp")
    np.testing.assert_array_equal(temperature[_MATERIAL > 0], 400.0)
    np.testing.assert_array_equal(temperature[_MATERIAL == 0], 293.15)


def test_compact_gtn_state_follows_the_gtn_rows_inside_the_plastic_scope():
    fields = _allocate(_config(gtn=True), "compact")

    plastic, gtn = fields.gp_view("PEEQ"), fields.gp_view("VolFrc")
    assert plastic is not gtn and plastic.n_rows == 6 and gtn.n_rows == 3
    np.testing.assert_array_equal(gtn.row_original_ids, [0, 3, 7])
    for name in ("VolFrc", "Fstar", "Hydro", "SNUMX", "IsNuc", "is_vanished", "ramp_counter"):
        assert fields.gp_view(name) is gtn
        assert fields.get(name).shape == (3, NGP)
    assert fields.gp_view("Frac") is gtn and fields.Frac.shape == (3,)
    assert fields.gp_view("Force_snapshot") is gtn
    assert fields.Force_snapshot.shape == (3, NGP, NVERTS, DIM)

    fields.Frac.from_numpy(np.array([1, 2, 3], dtype=np.int8))
    np.testing.assert_array_equal(fields.to_original_numpy("Frac"), [1, 0, 0, 2, 0, 0, 0, 3, 0, 0])
    assert fields.to_original_numpy("Force_snapshot").shape == (NELM, NGP, NVERTS, DIM)
    assert set(fields.owner_masks) == {"plastic_state_owner", "gtn_state_owner"}
    np.testing.assert_array_equal(fields.owner_masks["gtn_state_owner"], _MATERIAL == 2)


def test_global_layout_reports_the_same_ownership_and_values():
    fields = _allocate(_config(gtn=True), "global")

    assert fields.gp_view("PEEQ") is None and fields.PEEQ.shape == (NELM, NGP)
    assert fields.Force_snapshot.shape == (NELM, NGP, NVERTS, DIM)
    np.testing.assert_array_equal(fields.owner_masks["plastic_state_owner"], _MATERIAL > 0)
    np.testing.assert_array_equal(fields.owner_masks["gtn_state_owner"], _MATERIAL == 2)
    fields.El_Temp.fill(400.0)
    fields.PEEQ.fill(0.5)
    np.testing.assert_array_equal(fields.to_original_numpy("PEEQ")[_MATERIAL == 0], 0.0)
    temperature = fields.to_original_numpy("El_Temp")
    np.testing.assert_array_equal(temperature[_MATERIAL > 0], 400.0)
    np.testing.assert_array_equal(temperature[_MATERIAL == 0], 293.15)


def test_a_scope_on_every_element_has_no_mask():
    manager = _domain_manager()
    manager.phys_id_orig[:] = _E | _P
    fields = _allocate(_config(), "compact", manager)

    assert fields.gp_view("PEEQ").n_rows == NELM and not fields.owner_masks


def test_payload_bytes_scale_with_the_owners_of_each_scope():
    """Measured bytes per scope: 8 bytes per f64 scalar, 1 per i8, on owners only."""
    compact = _allocate(_config(gtn=True), "compact").payload_bytes()
    reference = _allocate(_config(gtn=True), "global").payload_bytes()

    # PEEQ, EPrate, El_Temp per Gauss point.
    assert reference["plasticity"] == NELM * NGP * 3 * 8
    assert compact["plasticity"] == 6 * NGP * 3 * 8
    # Hydro, SNUMX, VolFrc, Fstar, ramp_counter (f64) and IsNuc, is_vanished (i8) per Gauss
    # point; Frac (i8) and the force snapshot (nGP x nverts x dim f64) per element.
    per_element = NGP * (5 * 8 + 2) + 1 + NGP * NVERTS * DIM * 8
    assert reference["gtn_damage"] == NELM * per_element
    assert compact["gtn_damage"] == 3 * per_element
    for category in reference.keys() - {"plasticity", "gtn_damage"}:
        assert compact[category] == reference[category], category
