"""Every load kind needs a nonempty named node set; whole-body aliases are refused; every
number of a load value is finite.

The schema refuses ``all``, ``all_nodes`` and ``*`` on every load. The builders resolve each
load region through ``resolve_load_nodes``, which refuses the aliases with the same message
(for configs that bypass the schema) and an empty or missing node set, where a traction or body
force used to be dropped without a word. Dirichlet conditions keep the aliases.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from pydantic import ValidationError

from tifem.Sim_managers.config.load_regions import WHOLE_BODY_REGIONS
from tifem.Sim_managers.config.schema import DirichletBC, LoadBC
from tifem.Sim_managers.factories.bc_factory import BCContextFactory

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime")

_VALUES = {
    "traction": [0.0, 0.0, 1.0],
    "body_force": [0.0, 0.0, 1.0],
    "pressure": 1.0e6,
    "heat_flux": 1.0e3,
    "radiation": {"emissivity": 0.5, "ambient_temperature": 300.0},
}
_ALIASES = sorted(WHOLE_BODY_REGIONS)


def _unit_cube_mesh(point_sets):
    """One HEX8 element (unit cube) with the given named node sets."""
    base = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    return SimpleNamespace(
        Nnodes=8,
        XYZnp=np.vstack([base, base + np.array([0.0, 0.0, 1.0])]),
        El_dict={"hexahedron": {"connectivity": np.arange(8).reshape(1, 8)}},
        point_sets=point_sets,
        get_nodes_by_region=point_sets.get,
        get_region_names=lambda: sorted(point_sets),
    )


def _boundary(*loads):
    return SimpleNamespace(
        boundary_conditions=SimpleNamespace(dirichlet=[], initial_velocity=[], loads=list(loads))
    )


def _build(load, mesh):
    """Run the builder that owns this load kind."""
    config = _boundary(load)
    if load.type == "heat_flux":
        return BCContextFactory.create_heat_flux(config, mesh, None, ti.f64)
    if load.type == "radiation":
        return BCContextFactory.create_radiation(config, mesh, ti.f64)
    return BCContextFactory.create(config, mesh, nnodes=mesh.Nnodes, dim=3, ti_type=ti.f64)


@pytest.mark.parametrize("region", _ALIASES)
@pytest.mark.parametrize("load_type", list(_VALUES))
def test_schema_refuses_whole_body_load_regions(load_type, region):
    with pytest.raises(ValidationError, match="whole-body loads are not supported yet"):
        LoadBC(type=load_type, region=region, value=_VALUES[load_type])


@pytest.mark.parametrize("region", _ALIASES)
def test_dirichlet_keeps_whole_body_regions(region):
    assert DirichletBC(field="displacement", region=region, value=0.0).region == region


@pytest.mark.parametrize("region", _ALIASES)
@pytest.mark.parametrize("load_type", list(_VALUES))
def test_builders_refuse_whole_body_load_regions(load_type, region):
    load = LoadBC.model_construct(type=load_type, region=region, value=_VALUES[load_type])
    with pytest.raises(ValueError, match=rf"{load_type} load on region .*whole-body loads"):
        _build(load, _unit_cube_mesh({"top": np.arange(4, 8)}))


@pytest.mark.parametrize("missing", [True, False])
@pytest.mark.parametrize("load_type", list(_VALUES))
def test_builders_refuse_empty_or_missing_node_sets(load_type, missing):
    point_sets = {"top": np.arange(4, 8)} if missing else {"top": np.arange(4, 8), "hole": []}
    load = LoadBC(type=load_type, region="hole", value=_VALUES[load_type])
    mesh = _unit_cube_mesh(point_sets)
    with pytest.raises(ValueError, match=r"(not found in mesh|must resolve to a nonempty named)"):
        _build(load, mesh)


@pytest.mark.parametrize("load_type", ["traction", "body_force"])
def test_nodal_load_on_a_named_set_is_built(load_type):
    load = LoadBC(type=load_type, region="top", value=[0.0, 0.0, 2.5])
    context, _ = _build(load, _unit_cube_mesh({"top": np.arange(4, 8)}))
    fext = ti.Vector.field(3, ti.f64, shape=8)
    context.assemble_fext(None, fext)
    expected = np.zeros((8, 3))
    expected[4:, 2] = 2.5
    np.testing.assert_array_equal(fext.to_numpy(), expected)


def test_mixed_element_route_uses_the_same_check():
    from tifem.Sim_managers.mixed_element import resolve_mesh_selected_loads

    mesh = _unit_cube_mesh({"top": np.arange(4, 8), "hole": []})
    alias = LoadBC.model_construct(type="traction", region="all", value=[0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="traction load on region 'all': whole-body loads"):
        resolve_mesh_selected_loads(_boundary(alias), mesh)
    empty = LoadBC(type="body_force", region="hole", value=[0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="body_force load region 'hole' must resolve"):
        resolve_mesh_selected_loads(_boundary(empty), mesh)
    named = LoadBC(type="traction", region="top", value=[0.0, 0.0, 1.0])
    assert resolve_mesh_selected_loads(_boundary(named), mesh) == (
        ("traction", "top", [4, 5, 6, 7]),
    )


_RAMP = {"type": "ramp", "start": 0.0, "end": 1.0e6, "t_start": 0.0, "t_end": 1.0}


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")], ids=str)
@pytest.mark.parametrize(
    ("kind", "value", "part"),
    [
        ("pressure", "BAD", "the value"),
        ("pressure", {**_RAMP, "end": "BAD"}, "end"),
        ("pressure", {**_RAMP, "t_end": "BAD"}, "t_end"),
        ("pressure", {**_RAMP, "start": "BAD"}, "start"),
        ("pressure", {"type": "tabular", "table": [[0.0, 0.0], [1.0, "BAD"]]}, "a table row"),
        ("pressure", {"type": "cyclic", "frequency": 1.0, "amplitude": "BAD"}, "amplitude"),
        ("traction", [0.0, "BAD", 1.0], "entry 1"),
        ("body_force", ["BAD", 0.0, 1.0], "entry 0"),
        ("heat_flux", "BAD", "heat_flux on 'top' requires a finite scalar value"),
    ],
)
def test_a_load_value_that_is_not_finite_is_refused(kind, value, part, bad):
    """NaN and infinity are refused at validation, in constants and in time-varying values,
    for every load type (a radiation value refuses them in its own fields)."""

    def put(item):
        if item == "BAD":
            return bad
        if isinstance(item, list):
            return [put(x) for x in item]
        if isinstance(item, dict):
            return {k: put(x) for k, x in item.items()}
        return item

    with pytest.raises(ValidationError, match=part):
        LoadBC(type=kind, region="top", value=put(value))
    with pytest.raises(ValidationError):
        LoadBC(
            type="radiation", region="top", value={"emissivity": bad, "ambient_temperature": 300.0}
        )
