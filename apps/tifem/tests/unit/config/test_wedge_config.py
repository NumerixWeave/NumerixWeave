"""``mesh.element_type: wedge6``: what validates, and every refusal by its path.

The 6-node wedge exists only as an installed table (``mesh.table_element``) and runs with one
``type: Law`` card, small strain, f64, on explicit dynamics or quasi-statics. Everything the
wedge cannot do yet, or that reads the faces or the cells of a hexahedron, is refused at
validation, before a mesh is read or a field allocated. No Taichi runtime is needed.
"""

from __future__ import annotations

from copy import deepcopy

import pytest
from _helpers.law_package import HEX8_TABLE, install_elements
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import SimConfig

LAW = {"name": "Chaboche", "params": {"sigma0": 200.0e6, "Q": 100.0e6, "b": 10.0,
                                      "backstress": [{"C": 60.0e9, "gamma": 600.0}]}}  # fmt: skip
_ROLLER = {"name": "nose", "axis": [0, 1, 0], "radius": 3.0, "center": [0.0, 0.0, 5.0],
           "region": "top", "penalty": 1.0e6, "travel": [0, 0, -1.0], "seat": True}  # fmt: skip


def _law_card(**extra):
    return {"id": 0, "regions": [0], "type": "Law", "Physical": {"rho": 7850.0},
            "Elastic": {"E": 200.0e9, "nu": 0.3}, "Law": deepcopy(LAW), **extra}  # fmt: skip


@pytest.fixture
def raw(tmp_path, monkeypatch):
    install_elements(tmp_path / "site", monkeypatch)
    mesh = tmp_path / "wedges.inp"
    mesh.write_text("")
    return {
        "name": "wedge_card",
        "allow_experimental": True,
        "mesh": {"file": str(mesh), "element_type": "wedge6", "table_element": "wedge6"},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "explicit_dynamic",
                "geometric_stiffness": False,
            }
        },
        "materials": [_law_card()],
        "boundary_conditions": {"dirichlet": [], "loads": []},
        "solver": {
            "time": {"total": 1.0e-6, "dt": 1.0e-8},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {"directory": str(tmp_path / "out"), "fields": [], "format": "npz"},
        "optimization": {"ti_type": "f64"},
    }


def _quasi_static(raw):
    raw["physics"]["mechanics"] = {"enabled": True, "formulation": "small_strain",
                                   "analysis_type": "quasi_static"}  # fmt: skip
    raw["solver"] = {"time": {"total": 1.0, "dt": 0.1, "n_steps": 10},
                     "mechanical": {"type": "newton_krylov", "linear_solver": "gmres",
                                    "preconditioner": "diagonal"}}  # fmt: skip
    return raw


def _refused(raw) -> str:
    with pytest.raises(ValidationError) as info:
        SimConfig(**raw)
    return str(info.value)


def _set(raw, path, value):
    target = raw
    *head, last = path.split(".")
    for key in head:
        target = target.setdefault(key, {})
    target[last] = value


@pytest.mark.parametrize("route", ["explicit_dynamic", "quasi_static"])
def test_a_law_card_on_wedges_validates_with_full_integration(raw, route):
    if route == "quasi_static":
        _quasi_static(raw)
    config = SimConfig(**raw)
    assert config.mesh.element_type == "wedge6" and config.mesh.table_element == "wedge6"
    # the table's rules decide the points; the recorded value is the one a Law card needs
    assert config.mesh.integration == "full"


def test_wedge6_needs_the_experimental_opt_in(raw):
    raw.pop("allow_experimental")
    text = _refused(raw)
    assert "mesh.element_type='wedge6'" in text and "allow_experimental: true" in text


def test_wedge6_without_a_table_is_refused(raw):
    raw["mesh"].pop("table_element")
    assert "mesh.element_type='wedge6' needs mesh.table_element naming an installed wedge" in (
        _refused(raw)
    )


def test_a_table_whose_cell_is_not_the_cell_of_the_mesh_is_refused(raw):
    raw["mesh"]["table_element"] = HEX8_TABLE
    assert "mesh.element_type must be 'hex8' for the 8-node hex table" in _refused(raw)
    raw["mesh"].update(element_type="hex8", table_element="wedge6")
    assert "mesh.element_type must be 'wedge6' for the 6-node wedge table" in _refused(raw)


def test_a_mixed_mesh_is_refused(raw):
    raw["mesh"]["element_type"] = "mesh"
    text = _refused(raw)
    assert "mesh.element_type must be 'hex8' or 'wedge6' with a Law card on a table element " in (
        text
    )


def test_any_material_other_than_a_law_card_is_refused(raw):
    raw["materials"] = [{"id": 0, "regions": [0], "type": "Elastic", "Physical": {"rho": 7850.0},
                         "Elastic": {"E": 200.0e9, "nu": 0.3}}]  # fmt: skip
    assert "runs with type: Law cards only; materials ids [0] are not Law cards" in _refused(raw)


@pytest.mark.parametrize(
    ("path", "value", "named"),
    [
        ("contact", {"rollers": [_ROLLER]}, "contact.rollers needs element_type 'hex8'"),
        ("mesh.cohesive_block", "interface", "mesh.cohesive_block is refused with a Law card"),
        ("mesh.precrack_block", "crack", "precrack_block"),
        ("parallel.decomposition", "centroid_slab", "type='Law'"),
        (
            "physics.damage",
            {
                "enabled": True,
                "model": "phase_field",
                "pf_type": "spall",
                "erosion": {"enabled": True},
            },
            "damage.erosion requires physics.mechanics.formulation='total_lagrangian'",
        ),
        (
            "physics.damage",
            {"enabled": True, "model": "phase_field", "pf_type": "spall"},
            "physics.damage",
        ),
        # a dump that validates on its own; only the Law card refuses it
        (
            "output.element_dump",
            {"enabled": True, "every": 1, "quantities": ["F"]},
            "output.element_dump is refused with a Law card (no tested combination)",
        ),
        ("mesh.integration", "reduced", "mesh.integration must be 'full' with a Law card"),
        ("mesh.hourglass_control", "deviatoric_fluctuation", "hourglass_control"),
        ("mesh.volumetric", "fbar", "volumetric='fbar'"),
        ("physics.mechanics.formulation", "total_lagrangian", "physics.mechanics.formulation"),
        ("optimization.ti_type", "f32", "optimization.ti_type"),
    ],
    ids=lambda v: v if isinstance(v, str) and len(v) < 40 else None,
)
def test_every_route_the_wedge_cannot_run_is_refused_by_name(raw, path, value, named):
    _set(raw, path, value)
    text = _refused(raw)
    assert named in text, text


def test_heating_and_phase_field_are_refused(raw):
    heated = deepcopy(raw)
    heated["physics"]["thermal"] = {"enabled": True, "coupling": "staggered"}
    heated["physics"]["coupling_mode"] = "staggered"
    heated["solver"]["thermal"] = {"type": "implicit", "linear_solver": "cg"}
    assert "physics.thermal is refused with a Law card" in _refused(heated)
    for block in ({"PF_model": {"pf_type": "spall"}}, {"Thermal": {"specific_heat": 460.0}}):
        card = deepcopy(raw)
        card["materials"] = [_law_card(**block)]
        assert f"{next(iter(block))} is refused beside Law" in _refused(card)


@pytest.mark.parametrize("route", ["explicit_dynamic", "quasi_static"])
@pytest.mark.parametrize("kind", ["heat_flux", "radiation"])
def test_heat_flux_and_radiation_are_refused_on_wedges(raw, route, kind):
    if route == "quasi_static":
        _quasi_static(raw)
    value = {"emissivity": 0.5, "ambient_temperature": 300.0} if kind == "radiation" else 1.0e6
    raw["boundary_conditions"]["loads"] = [{"type": kind, "region": "top", "value": value}]
    text = _refused(raw)
    assert f"boundary_conditions.loads[0]: a {kind} load on 'top' is refused with the wedge" in (
        text
    )


@pytest.mark.parametrize("route", ["explicit_dynamic", "quasi_static"])
def test_pressure_validates_on_wedges_in_both_routes(raw, route):
    if route == "quasi_static":
        _quasi_static(raw)
    ramp = {"type": "tabular", "table": [[0.0, 0.0], [1.0, 1.0e6]]}
    raw["boundary_conditions"]["loads"] = [{"type": "pressure", "region": "top", "value": ramp}]
    assert SimConfig(**raw).boundary_conditions.loads[0].type == "pressure"


def test_pressure_stays_refused_on_hex8_quasi_statics(raw):
    _quasi_static(raw)
    raw["mesh"] = {"file": raw["mesh"]["file"], "element_type": "hex8"}
    raw["boundary_conditions"]["loads"] = [{"type": "pressure", "region": "top", "value": 1.0}]
    assert "pressure load on 'top' requires analysis_type='explicit_dynamic'" in _refused(raw)


def test_nodal_loads_are_accepted_on_wedges(raw):
    _quasi_static(raw)
    raw["boundary_conditions"]["loads"] = [
        {"type": "traction", "region": "top", "value": [0.0, 0.0, -1.0]},
        {"type": "body_force", "region": "top", "value": [0.0, 1.0, 0.0]},
    ]
    assert len(SimConfig(**raw).boundary_conditions.loads) == 2


@pytest.mark.parametrize("route", ["explicit_dynamic", "quasi_static"])
@pytest.mark.parametrize("output_format", ["vtu", "npz", None], ids=["vtu", "npz", "default"])
def test_every_output_format_validates_on_wedges(raw, route, output_format):
    if route == "quasi_static":
        _quasi_static(raw)
    raw["output"].pop("format")
    if output_format is not None:
        raw["output"]["format"] = output_format
    assert SimConfig(**raw).output.format == (output_format or "vtu")


@pytest.mark.parametrize("suffix", [".med", ".xdmf", ".abq"])
def test_a_mesh_format_without_an_established_wedge_order_is_refused(raw, tmp_path, suffix):
    mesh = tmp_path / f"wedges{suffix}"
    mesh.write_text("")
    raw["mesh"]["file"] = str(mesh)
    assert f"files only (got '{suffix}')" in _refused(raw)


@pytest.mark.parametrize("suffix", [".inp", ".msh"])
def test_the_two_mesh_formats_validate(raw, tmp_path, suffix):
    mesh = tmp_path / f"wedges{suffix}"
    mesh.write_text("")
    raw["mesh"]["file"] = str(mesh)
    assert SimConfig(**raw).mesh.file == mesh


@pytest.mark.parametrize("suffix", [".vtk", ".vtu", ".VTU"])
def test_vtk_mesh_files_without_element_sets_are_refused(raw, tmp_path, suffix):
    mesh = tmp_path / f"wedges{suffix}"
    mesh.write_text("")
    raw["mesh"]["file"] = str(mesh)
    text = _refused(raw)
    assert f"a {suffix.lower()} file carries no element sets" in text
    assert "(a Law card needs a region); write the mesh as .inp or .msh" in text


def test_all_problems_are_reported_together(raw):
    raw["boundary_conditions"]["loads"] = [
        {"type": "heat_flux", "region": "top", "value": 1.0},
        {"type": "radiation", "region": "top",
         "value": {"emissivity": 0.5, "ambient_temperature": 300.0}},
    ]  # fmt: skip
    raw["mesh"]["file"] = str(raw["mesh"]["file"]).replace(".inp", ".med")
    assert "3 problem(s) with mesh.table_element" in _refused(raw)
