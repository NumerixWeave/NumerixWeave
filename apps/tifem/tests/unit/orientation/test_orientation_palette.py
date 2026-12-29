"""OrientationConfig builds a rotation palette; ``_populate_orientation_fields`` uploads it as
``R_palette`` plus a per-element ``orient_id``.

Laws are built in the material frame; the FE integrator is the single rotation source.
"""

from __future__ import annotations

import math
import types
from typing import ClassVar

import numpy as np
import pytest
import taichi as ti
from pydantic import ValidationError

from tifem.Sim_managers.allocation.mat_phys_id_builder import ConfigError
from tifem.Sim_managers.config.schema import OrientationConfig
from tifem.Sim_managers.factories.component_factory import _populate_orientation_fields

_LSH_PARAMS = {
    "K": 200e3,
    "mu": 80e3,
    "H": 1000.0,
    "tauy0": 300.0,
    "F": 0.5,
    "G": 0.5,
    "Hc": 0.5,
    "L": 1.5,
    "M": 1.5,
    "N": 1.5,
}
_HGO_PARAMS = {
    "mu": 80e3,
    "kappa": 200e3,
    "fibers": [{"a0": [1.0, 0.0, 0.0], "k1": 1000.0, "k2": 10.0}],
}


def _R_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def _z_rotation(angle: float) -> dict:
    return {"input_form": "axis_angle", "axis": [0, 0, 1], "angle": angle}


def _two_region_orientation(angle0: float = 0.0, region1: int = 1) -> OrientationConfig:
    return OrientationConfig(
        palette=[_z_rotation(angle0), _z_rotation(1.0)],
        assignments=[{"orient_id": 0, "regions": [0]}, {"orient_id": 1, "regions": [region1]}],
    )


def _sim_stub(nelm: int | None = 6):
    """Sim with a domain manager and a one-type mesh whose regions 0/1 split the elements."""
    sim = types.SimpleNamespace()
    if nelm is None:
        return sim

    class _MeshStub:
        NELM = nelm
        el_type_names: ClassVar[list] = ["hex8"]
        El_dict: ClassVar[dict] = {
            "hex8": {
                "global_offset": 0,
                "num_els": nelm,
                "cell_sets": {0: list(range(nelm // 2)), 1: list(range(nelm // 2, nelm))},
            }
        }

    sim.domain_manager = types.SimpleNamespace(NELM=nelm)
    sim._mesh_ref = _MeshStub()
    return sim


def _populate(sim, orientation: OrientationConfig | None):
    config = types.SimpleNamespace(
        materials=[
            types.SimpleNamespace(id=0 if orientation is None else 1, orientation=orientation)
        ]
    )
    _populate_orientation_fields(sim=sim, config=config, ti_type=ti.f64)
    return sim


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        (_z_rotation(0.5), _R_z(0.5)),
        (
            {
                "input_form": "quaternion",
                "q": [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)],
            },
            _R_z(math.pi / 2),
        ),
        ({"input_form": "euler_xyz", "ax": 0.0, "ay": 0.0, "az": 0.3}, _R_z(0.3)),
        ({"input_form": "two_vectors", "e1": [1.0, 0.0, 0.0], "e2": [0.0, 1.0, 0.0]}, np.eye(3)),
        ({"input_form": "explicit_R", "R": _R_z(0.7).tolist()}, _R_z(0.7)),
    ],
    ids=["axis_angle", "quaternion", "euler_xyz", "two_vectors", "explicit_R"],
)
def test_palette_entry_forms_give_rotation(entry, expected):
    (R,) = OrientationConfig(palette=[entry]).get_R_matrices()
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-10)
    np.testing.assert_allclose(R, expected, atol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"palette": [{"input_form": "axis_angle", "axis": [0.0, 0.0, 0.0], "angle": 1.0}]},
        {"palette": [{"input_form": "explicit_R", "R": np.diag([2.0, 1.0, 1.0]).tolist()}]},
        {"palette": [{"input_form": "explicit_R", "R": np.diag([-1.0, 1.0, 1.0]).tolist()}]},
        {"palette": [{"input_form": "quaternion", "q": [0.0, 0.0, 0.0, 0.0]}]},
        {"palette": [{"input_form": "two_vectors", "e1": [1.0, 0.0, 0.0], "e2": [2.0, 0.0, 0.0]}]},
        {"palette": [_z_rotation(0.0)], "assignments": [{"orient_id": 5, "regions": [0]}]},
    ],
    ids=[
        "zero_axis",
        "non_orthonormal",
        "reflection",
        "zero_quaternion",
        "collinear",
        "orient_id_range",
    ],
)
def test_degenerate_orientation_rejected_at_load(kwargs):
    with pytest.raises((ValidationError, ValueError)):
        OrientationConfig(**kwargs)


def test_regions_map_to_palette_entries():
    sim = _populate(_sim_stub(nelm=6), _two_region_orientation())
    assert sim.R_palette.shape == (2,)
    np.testing.assert_allclose(sim.R_palette[0].to_numpy(), np.eye(3), atol=1e-10)
    np.testing.assert_allclose(sim.R_palette[1].to_numpy(), _R_z(1.0), atol=1e-10)
    np.testing.assert_array_equal(sim.orient_id.to_numpy(), [0, 0, 0, 1, 1, 1])


def test_no_orientation_gives_identity_palette_and_zero_ids():
    sim = _populate(_sim_stub(nelm=8), None)
    assert sim.R_palette.shape == (1,)
    np.testing.assert_allclose(sim.R_palette[0].to_numpy(), np.eye(3), atol=1e-12)
    np.testing.assert_array_equal(sim.orient_id.to_numpy(), np.zeros(8))


def test_no_domain_manager_still_uploads_identity_palette():
    sim = _populate(_sim_stub(nelm=None), None)
    np.testing.assert_allclose(sim.R_palette[0].to_numpy(), np.eye(3), atol=1e-12)
    assert hasattr(sim, "orient_id")


def test_non_identity_palette_entry_zero_raises():
    with pytest.raises(ConfigError, match="palette index 0"):
        _populate(_sim_stub(), _two_region_orientation(angle0=0.5))


def _several_cards(*orientations, owners=(0, 0, 0, 1, 1, 1)):
    """Per element the rotation ``_populate_orientation_fields`` gives cards ``owners`` names."""
    sim = _sim_stub(nelm=len(owners))
    sim.domain_manager.mat_id_orig = np.array(owners)
    sim.domain_manager._validated = True
    sim._mesh_ref.empty_regions = {99: "99"}
    cards = [
        types.SimpleNamespace(id=10 + i, regions=[], orientation=o)
        for i, o in enumerate(orientations)
    ]
    config = types.SimpleNamespace(materials=cards)
    _populate_orientation_fields(sim=sim, config=config, ti_type=ti.f64)
    return sim.R_palette.to_numpy()[sim.orient_id.to_numpy()]


def _one_rotation(angle, *regions):
    assignments = [{"orient_id": 0, "regions": list(regions)}] if regions else []
    return OrientationConfig(palette=[_z_rotation(angle)], assignments=assignments)


@pytest.mark.parametrize(
    ("orientations", "owners", "angles"),
    [
        ((_one_rotation(0.5, 0), None), (0, 0, 0, 1, 1, 1), (0.5, 0.0)),
        ((None, _one_rotation(0.5, 1)), (0, 0, 0, 1, 1, 1), (0.0, 0.5)),
        ((_one_rotation(0.5), _one_rotation(0.9)), (0, 0, 0, 1, 1, 1), (0.5, 0.9)),
        ((_one_rotation(0.5), None), (1, 1, 1, 1, 1, 1), (0.0, 0.0)),
        ((None, _one_rotation(0.9)), (1, 1, 1, 1, 1, 1), (0.9, 0.9)),
        ((_one_rotation(0.5, 99), _one_rotation(0.9)), (1, 1, 1, 1, 1, 1), (0.9, 0.9)),
    ],
    ids=["first", "second", "without-assignments", "unused-first", "owner-alone", "unused-region"],
)
def test_an_element_takes_the_orientation_of_its_own_card(orientations, owners, angles):
    rotations = _several_cards(*orientations, owners=owners)
    expected = [_R_z(angle) for angle in np.repeat(angles, 3)]
    np.testing.assert_allclose(rotations, expected, atol=1e-12)


def test_a_card_without_elements_may_not_name_an_unknown_region():
    with pytest.raises(ConfigError, match="region_id=98"):
        _several_cards(_one_rotation(0.5, 98), _one_rotation(0.9), owners=(1,) * 6)


def test_an_assignment_may_not_reach_another_card():
    with pytest.raises(ConfigError, match="Material ID 10 orientation assigns region 1"):
        _several_cards(_one_rotation(0.5, 0, 1), None)


def test_unknown_region_raises():
    with pytest.raises(ConfigError, match="region_id=99"):
        _populate(_sim_stub(), _two_region_orientation(region1=99))


def test_orient_id_is_a_registered_element_field():
    from tifem.Sim_managers.allocation.field_registry import (
        FIELD_REGISTRY,
        FIELD_TYPES,
        FieldLevel,
        FieldShape,
    )

    fd = FIELD_TYPES["orient_id"]
    assert (fd.level, fd.shape) == (FieldLevel.ELEMENT, FieldShape.I32)
    assert "orient_id" in {f.name for f in FIELD_REGISTRY["mesh"]}


@pytest.mark.parametrize("R", [None, _R_z(np.pi / 2)], ids=["no_R", "R_z90"])
def test_oriented_hyperelastic_builders_stay_in_material_frame(R):
    from ticonstit.Mat_Obj_builder import _build_hgo, _build_log_strain_hill

    np.testing.assert_allclose(_build_hgo(_HGO_PARAMS, R=R).a0_np[0], [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(_build_log_strain_hill(_LSH_PARAMS, R=R).R, np.eye(3), atol=1e-12)


@pytest.mark.parametrize(
    ("model", "params", "cls_path"),
    [
        ("hgo", _HGO_PARAMS, ("ticonstit.HyperElastic", "HyperElasticHGO")),
        ("log_strain_hill", _LSH_PARAMS, ("ticonstit.LogStrainHill", "LogStrainHill")),
    ],
)
def test_material_factory_routes_oriented_hyperelastic_models(model, params, cls_path):
    import importlib

    from tifem.Sim_managers.factories.material_factory import MaterialFactory

    he_dump = {"model": model, **params}

    class _MatCfg:
        id = 0
        regions: ClassVar[list] = [0]
        HyperElastic = types.SimpleNamespace(model=model, model_dump=lambda: he_dump)
        Plastic = Cohesive = Thermal = PF_model = GTN = EOS = orientation = None

        def model_dump(self, exclude_none=False):
            return {"id": 0, "regions": [0], "type": model, "HyperElastic": he_dump}

    result = MaterialFactory.create([_MatCfg()])
    cls = getattr(importlib.import_module(cls_path[0]), cls_path[1])
    assert isinstance(result[0], cls)
