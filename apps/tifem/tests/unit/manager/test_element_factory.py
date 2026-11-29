"""ElementFactory builds the reference Element for each element type and formulation, with
the HEX8 Gauss-point count set by ``MeshConfig.integration``."""

import gc

import pytest
import taichi as ti
from pydantic import ValidationError

from tifem.Elements import Element
from tifem.Sim_managers.config.schema import MechanicsConfig, MeshConfig, PhysicsConfig
from tifem.Sim_managers.factories.element_factory import ElementFactory


@pytest.fixture(scope="module", autouse=True)
def _init_taichi():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _physics(formulation: str = "total_lagrangian") -> PhysicsConfig:
    return PhysicsConfig(mechanics=MechanicsConfig(formulation=formulation))


@pytest.mark.parametrize("formulation", ["total_lagrangian", "small_strain"])
@pytest.mark.parametrize(
    "element_type, nverts", [("hex8", 8), ("hex20", 20), ("tet4", 4), ("tet10", 10)]
)
def test_builds_element_for_each_type(element_type, nverts, formulation):
    elem = ElementFactory.create(
        MeshConfig(file="mesh.inp", element_type=element_type), _physics(formulation)
    )
    assert isinstance(elem, Element)
    assert elem.nverts == nverts


def test_small_strain_uses_the_total_lagrangian_class():
    mesh = MeshConfig(file="mesh.inp", element_type="hex8")
    elem_ss = ElementFactory.create(mesh, _physics("small_strain"))
    elem_tl = ElementFactory.create(mesh, _physics("total_lagrangian"))
    assert type(elem_ss) is type(elem_tl)


def test_custom_ti_type():
    mesh = MeshConfig(file="mesh.inp", element_type="tet4")
    assert isinstance(ElementFactory.create(mesh, _physics(), ti_type=ti.f32), Element)


def test_updated_lagrangian_not_implemented():
    mesh = MeshConfig(file="mesh.inp", element_type="hex8")
    with pytest.raises(NotImplementedError, match="Updated Lagrangian"):
        ElementFactory.create(mesh, _physics("updated_lagrangian"))


def test_available_types_and_formulations():
    assert {"hex8", "hex20", "tet4", "tet10"} <= set(ElementFactory.available_types())
    assert {"total_lagrangian", "updated_lagrangian", "small_strain"} <= set(
        ElementFactory.available_formulations()
    )


@pytest.mark.parametrize(
    "mesh_kwargs, ngp",
    [
        pytest.param({"element_type": "hex8"}, 8, id="full-default"),
        pytest.param({"element_type": "hex8", "integration": "reduced"}, 1, id="reduced"),
        pytest.param({"element_type": "hex8", "integration": "full"}, 8, id="full"),
        pytest.param({"element_type": "hex8_full"}, 8, id="hex8_full-alias"),
    ],
)
def test_hex8_gauss_point_count(mesh_kwargs, ngp):
    elem = ElementFactory.create(MeshConfig(file="mesh.inp", **mesh_kwargs), _physics())
    assert elem.nGP == ngp


def test_integration_field_rejects_unknown():
    with pytest.raises(ValidationError):
        MeshConfig(file="mesh.inp", element_type="hex8", integration="ultra")  # type: ignore[arg-type]


def test_mesh_config_without_integration_attribute_gets_full_hex8():
    """A config object without ``integration`` falls back to the schema default (issue #533)."""
    from types import SimpleNamespace

    elem = ElementFactory.create(SimpleNamespace(element_type="hex8"), _physics())
    assert elem.nGP == 8
