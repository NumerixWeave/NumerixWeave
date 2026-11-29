"""Material-dependent initialization follows validated original-order ownership."""

from types import SimpleNamespace

import numpy as np
import pytest

from tifem.Mesh.DomainManager import DomainManager
from tifem.Sim_managers.allocation.mat_phys_id_builder import _compute_phys_bitmask
from tifem.Sim_managers.allocation.material_initialization import initial_porosity


def test_initial_porosity_distinguishes_interleaved_owners_and_reordered_cards():
    cards = [
        SimpleNamespace(id=7, GTN=SimpleNamespace(initial_void_fraction=0.02)),
        SimpleNamespace(id=101, GTN=SimpleNamespace(initial_void_fraction=0.07)),
        SimpleNamespace(id=900, GTN=None),
    ]
    owners = np.array([0, 1, 0, 2, 1])
    expected = np.array([0.02, 0.07, 0.02, 0.0, 0.07])
    np.testing.assert_array_equal(initial_porosity(cards, owners), expected)
    np.testing.assert_array_equal(initial_porosity(cards[::-1], 2 - owners), expected)
    assert initial_porosity(cards, np.array([], dtype=int)).shape == (0,)


@pytest.mark.parametrize("owners", [[0, 3], [-1], [0.5], [[0]]])
def test_initial_porosity_rejects_invalid_ownership(owners):
    with pytest.raises(ValueError, match="Material ownership"):
        initial_porosity([SimpleNamespace(GTN=None)], owners)


@pytest.mark.parametrize(
    ("pf_type", "channels"),
    [
        ("spall", DomainManager.PHYS_SPALL),
        ("asb", DomainManager.PHYS_ASB),
        ("coupled", DomainManager.PHYS_SPALL | DomainManager.PHYS_ASB),
    ],
)
def test_metadata_keeps_legacy_flags_and_describes_composed_traits(pf_type, channels):
    card = SimpleNamespace(
        GTN=object(),
        EOS=object(),
        PF_model=SimpleNamespace(pf_type=pf_type),
        Thermal=SimpleNamespace(enabled=True),
    )
    result = _compute_phys_bitmask(card, thermal_enabled=True)
    assert result == (
        DomainManager.PHYS_ELASTIC
        | DomainManager.PHYS_PLASTIC
        | DomainManager.PHYS_GTN
        | DomainManager.PHYS_EOS
        | DomainManager.PHYS_PFF
        | DomainManager.PHYS_THERMAL
        | channels
    )
    card.Thermal.enabled = False
    assert not (_compute_phys_bitmask(card, thermal_enabled=True) & DomainManager.PHYS_THERMAL)
    assert DomainManager.PHYS_GTN == 0x40
    assert DomainManager.PHYS_PFF == 0x20


def test_gauss_point_parameter_rows_preserve_indices_above_signed_byte_range():
    import taichi as ti

    from tifem.Sim_managers.allocation.field_allocator import _create_bare_field
    from tifem.Sim_managers.allocation.field_registry import FIELD_REGISTRY
    from tifem.Sim_managers.factories._material_kernels import initialize_material_rows

    descriptor = next(field for field in FIELD_REGISTRY["mesh"] if field.name == "material")
    rows = _create_bare_field(descriptor.shape, ti.f64)
    builder = ti.FieldsBuilder()
    builder.dense(ti.ij, (3, 2)).place(rows)
    builder.finalize()
    owners = ti.field(ti.i32, shape=3)
    expected = np.array([0, 129, 256], dtype=np.int32)
    owners.from_numpy(expected)
    initialize_material_rows(rows, owners)
    np.testing.assert_array_equal(rows.to_numpy(), np.repeat(expected[:, None], 2, axis=1))
