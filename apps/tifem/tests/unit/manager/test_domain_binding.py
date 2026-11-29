"""Material bindings preserve ownership across explicit element index spaces."""

from types import SimpleNamespace

import numpy as np
import pytest

from tifem.Mesh.DomainManager import DomainManager
from tifem.Sim_managers.config.schema import MaterialConfig
from tifem.Sim_managers.factories.domain_binding import bind_group_execution, build_domain_bindings
from tifem.Sim_managers.factories.material_factory import _material_config_to_dict


def _fixture(permutation=True):
    dm = DomainManager(
        {0: np.arange(32, dtype=np.int32).reshape(4, 8)},
        np.zeros(4, dtype=np.int32),
        np.array([0, 1, 0, 1], dtype=np.int32),
        np.ones(4, dtype=np.int32),
        enable_permutation=permutation,
        enable_morton_sort=False,
        min_domain_size=0,
    )
    dm.build_domains()
    materials = {7: object(), 101: object()}
    cards = [
        SimpleNamespace(id=7, Cohesive=None, PF_model=None, Thermal=None),
        SimpleNamespace(
            id=101,
            Cohesive=None,
            PF_model=SimpleNamespace(pf_type="coupled"),
            Thermal=None,
        ),
    ]
    config = SimpleNamespace(
        materials=cards,
        physics=SimpleNamespace(
            thermal=SimpleNamespace(enabled=False),
            damage=SimpleNamespace(enabled=True, model="phase_field"),
        ),
        mesh=SimpleNamespace(element_type="hex8"),
    )
    sim = SimpleNamespace(domain_manager=dm)
    return sim, config, materials


def test_bindings_resolve_material_objects_and_original_state():
    sim, config, materials = _fixture()
    bindings = build_domain_bindings(sim=sim, config=config, materials=materials)
    first, second = bindings
    assert first.constitutive is materials[7]
    assert second.constitutive is materials[101]
    np.testing.assert_array_equal(first.elements.original, [0, 2])
    np.testing.assert_array_equal(second.elements.original, [1, 3])
    np.testing.assert_array_equal(first.elements.per_type, [0, 2])
    with pytest.raises(ValueError):
        first.elements.original[0] = 9


def test_missing_material_fails_before_binding():
    sim, config, materials = _fixture()
    del materials[101]
    with pytest.raises(ValueError, match="no material object for ID 101"):
        build_domain_bindings(sim=sim, config=config, materials=materials)


def test_interleaved_runs_reuse_the_actual_material_and_survive_card_reorder():
    sim, config, materials = _fixture(permutation=False)
    bindings = build_domain_bindings(sim=sim, config=config, materials=materials)
    assert [b.material_id for b in bindings] == [7, 101, 7, 101]
    assert bindings[0].constitutive is bindings[2].constitutive is materials[7]
    before = {int(b.elements.original[0]): b.constitutive for b in bindings}
    config.materials.reverse()
    sim.domain_manager.mat_id_orig[:] = 1 - sim.domain_manager.mat_id_orig
    sim.domain_manager.build_domains()
    reordered = build_domain_bindings(sim=sim, config=config, materials=materials)
    assert {int(b.elements.original[0]): b.constitutive for b in reordered} == before


def _group_fixture(*, equivalent=False):
    sim, config, materials = _fixture(permutation=False)
    config.materials = [
        MaterialConfig(
            id=material_id,
            regions=[material_id],
            type="Elastic",
            Elastic={"E": modulus, "nu": 0.3, "rho": 7800.0},
        )
        for material_id, modulus in ((7, 200.0), (101, 200.0 if equivalent else 350.0))
    ]
    bindings = build_domain_bindings(sim=sim, config=config, materials=materials)
    rows = tuple(_material_config_to_dict(card) for card in config.materials)
    groups = [SimpleNamespace(param_rows=(row,), constitutive=materials[row["id"]]) for row in rows]
    group_ids = [np.array([0, 2], dtype=np.int32), np.array([1, 3], dtype=np.int32)]
    return config.materials, bindings, groups, group_ids


def test_group_execution_consumes_objects_and_ids_from_binding_ownership():
    materials, bindings, groups, group_ids = _group_fixture()
    resolved = bind_group_execution(groups, group_ids, bindings, materials, 4)
    for (constitutive, ids), binding, original in zip(
        resolved, bindings[:2], group_ids, strict=True
    ):
        assert constitutive is binding.constitutive
        assert ids is original


def test_group_execution_accepts_equal_parameter_cards_in_one_group():
    materials, bindings, groups, _ = _group_fixture(equivalent=True)
    ids = np.arange(4, dtype=np.int32)
    ((constitutive, actual_ids),) = bind_group_execution(groups[:1], [ids], bindings, materials, 4)
    assert constitutive is bindings[0].constitutive
    assert actual_ids is ids


@pytest.mark.parametrize("defect", ["object", "parameters", "ownership", "overlap", "coverage"])
def test_group_execution_rejects_inconsistent_source(defect):
    materials, bindings, groups, group_ids = _group_fixture()
    if defect == "object":
        groups[0].constitutive = groups[1].constitutive
        message = "constitutive object differs.*7"
    elif defect == "parameters":
        wrong_row = dict(groups[1].param_rows[0], id=7)
        groups[0].param_rows = (wrong_row,)
        message = "parameter row differs.*7"
    elif defect == "ownership":
        group_ids.reverse()
        message = "material ID 7 does not match original element owners"
    elif defect == "overlap":
        group_ids[1] = np.array([1, 2, 3], dtype=np.int32)
        message = "at most one group"
    else:
        group_ids[0] = group_ids[0][:1]
        message = "does not cover every original element"
    with pytest.raises(ValueError, match=message):
        bind_group_execution(groups, group_ids, bindings, materials, 4)
