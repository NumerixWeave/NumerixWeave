"""The ``type: Law`` card: its own checks, the refusal of every other route by name, and the
experimental opt-in. No Taichi runtime is needed: validation runs before ``ti.init``."""

from __future__ import annotations

from copy import deepcopy

import pytest
from _helpers.law_package import HEX8_TABLE, SWIFT_LAW, install_elements, install_swift
from pydantic import ValidationError

from tifem.Sim_managers.config.predicates import has_plasticity, has_user_law, is_user_law_card
from tifem.Sim_managers.config.schema import SimConfig

LAW = {
    "name": "Chaboche",
    "params": {
        "sigma0": 200.0e6,
        "Q": 100.0e6,
        "b": 10.0,
        "backstress": [{"C": 60.0e9, "gamma": 600.0}, {"C": 2.0e9, "gamma": 10.0}],
    },
}


@pytest.fixture
def raw(tmp_path):
    mesh = tmp_path / "one.inp"
    mesh.write_text("")
    return {
        "name": "law_card",
        "allow_experimental": True,
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "explicit_dynamic",
                "geometric_stiffness": False,
            }
        },
        "materials": [
            {
                "id": 1,
                "regions": [1],
                "type": "Law",
                "Physical": {"rho": 7850.0},
                "Elastic": {"E": 200.0e9, "nu": 0.3},
                "Law": deepcopy(LAW),
            }
        ],
        "boundary_conditions": {"dirichlet": [], "loads": []},
        "solver": {
            "time": {"total": 1.0e-6, "dt": 1.0e-8},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {"directory": str(tmp_path / "out"), "fields": []},
        "optimization": {"ti_type": "f64"},
    }


def _refused(raw) -> str:
    with pytest.raises(ValidationError) as info:
        SimConfig(**raw)
    return str(info.value)


def test_the_reference_card_validates_and_is_a_user_law(raw):
    config = SimConfig(**raw)
    card = config.materials[0]
    assert card.Law.name == "Chaboche"
    assert is_user_law_card(card)
    assert has_user_law(config)
    assert not has_plasticity(config)


def test_the_law_block_needs_the_experimental_opt_in(raw):
    raw.pop("allow_experimental")
    text = _refused(raw)
    assert "materials[0].Law" in text and "allow_experimental: true" in text


def test_numeric_text_from_yaml_is_accepted(raw):
    raw["materials"][0]["Law"]["params"]["sigma0"] = "200.0e6"
    assert SimConfig(**raw).materials[0].Law.params["sigma0"] == "200.0e6"


def test_every_parameter_problem_is_reported_together_with_its_path(raw):
    raw["materials"][0]["Law"]["params"] = {
        "sigma0": -1.0,
        "Q": "abc",
        "backstress": [{"C": -1.0}],
        "extra": 1,
    }
    text = _refused(raw)
    for expected in (
        "6 problem(s) with a Law card",
        "materials[id=1]: Law.params has unknown key(s) ['extra']",
        "materials[id=1]: Law.params.sigma0 must be > 0",
        "materials[id=1]: Law.params.Q must be a number; got the text 'abc'",
        "materials[id=1]: Law.params.b is missing",
        "materials[id=1]: Law.params.backstress[1].C must be >= 0",
    ):
        assert expected in text, expected
    assert "backstress[1].gamma is missing" in text


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("Plastic", {"sigma0": 1.0e8, "Q_inf": 0.0, "b": 1.0, "edot0": 1.0, "m": 0.0}),
        ("HyperElastic", {"model": "neo_hookean", "K": 1.0e9, "mu": 1.0e9}),
        ("GTN", {"q1": 1.5}),
        ("Cohesive", {"law": "bilinear"}),
        ("EOS", {"C0": 4000.0}),
        ("PF_model", {"pf_type": "spall"}),
        ("Thermal", {"specific_heat": 460.0}),
        ("Behaviour", {"model": "J2"}),
        ("Criterion", {"model": "hill48"}),
        ("orientation", {"palette": []}),
        ("yield_scatter_std", 0.1),
        ("yield_scatter_halfwidth", 0.1),
    ],
)
def test_every_other_constitutive_block_is_refused_by_name(raw, key, value):
    raw["materials"][0][key] = value
    text = _refused(raw)
    assert f"materials[id=1].{key} is refused beside Law" in text


def test_several_refused_blocks_are_reported_together(raw):
    raw["materials"][0].update(Thermal={"specific_heat": 460.0}, EOS={"C0": 1.0})
    raw["materials"][0]["Physical"]["taylor_quinney"] = 0.9
    text = _refused(raw)
    assert "3 problem(s)" in text
    for name in ("Thermal", "EOS", "Physical.taylor_quinney"):
        assert f"materials[id=1].{name} is refused beside Law" in text


def test_type_and_block_go_together(raw):
    no_block = deepcopy(raw)
    no_block["materials"][0].pop("Law")
    assert "type 'Law' needs a Law block" in _refused(no_block)
    other_type = deepcopy(raw)
    other_type["materials"][0]["type"] = "VoceHardening"
    assert "type must be 'Law' with a Law block (got 'VoceHardening')" in _refused(other_type)


def test_an_unregistered_law_lists_the_registered_ones(raw):
    raw["materials"][0]["Law"]["name"] = "Nope"
    text = _refused(raw)
    assert "Law.name='Nope' is not a registered law" in text and "'Chaboche'" in text


def test_an_installed_law_is_accepted_and_its_parameters_are_checked(raw, tmp_path, monkeypatch):
    install_swift(tmp_path / "site", monkeypatch)
    raw["materials"][0]["Law"] = deepcopy(SWIFT_LAW)
    raw["output"]["fields"] = ["stress", "p", "X2"]
    assert SimConfig(**raw).materials[0].Law.name == "SwiftJ2"
    raw["materials"][0]["Law"]["params"]["n"] = 2.0
    text = _refused(raw)
    assert "materials[id=1]: Law.params.n must be > 0.0 and <= 1.0; got 2.0" in text


def test_a_broken_package_is_a_problem_of_the_card_that_names_it(raw, tmp_path, monkeypatch):
    target = install_swift(tmp_path / "site", monkeypatch)
    (target / "swift.py").write_text("changed\n")
    assert SimConfig(**raw).materials[0].Law.name == "Chaboche"
    raw["materials"][0]["Law"] = deepcopy(SWIFT_LAW)
    raw["materials"][0].pop("Elastic")
    text = _refused(raw)
    assert "materials[id=1].Elastic is required with Law" in text
    assert "materials[id=1]: Law 'SwiftJ2' of nw-example-swift 0.1.0: SwiftJ2: sha256" in text
    assert "file 'swift.py' has sha256" in text


def test_elastic_and_density_are_required(raw):
    no_elastic = deepcopy(raw)
    no_elastic["materials"][0].pop("Elastic")
    assert "materials[id=1].Elastic is required with Law" in _refused(no_elastic)
    aniso = deepcopy(raw)
    aniso["materials"][0]["Elastic"] = {
        "model": "anisotropic",
        "C_voigt": [[2.0e11 if i == j else 0.0 for j in range(6)] for i in range(6)],
    }
    assert "Elastic.model must be 'isotropic' with Law" in _refused(aniso)
    no_rho = deepcopy(raw)
    no_rho["materials"][0].pop("Physical")
    assert "materials[id=1].Physical.rho is required with Law" in _refused(no_rho)


def _set(raw, path, value):
    *head, last = path.split(".")
    node = raw
    for key in head:
        node = node.setdefault(key, {})
    node[last] = value


@pytest.mark.parametrize(
    ("path", "value", "named"),
    [
        ("physics.mechanics.analysis_type", "implicit_dynamic", "physics.mechanics.analysis_type"),
        ("physics.mechanics.formulation", "total_lagrangian", "physics.mechanics.formulation"),
        ("optimization.ti_type", "f32", "optimization.ti_type"),
        ("mesh.element_type", "hex20", "mesh.element_type"),
        ("mesh.element_type", "tet4", "mesh.element_type"),
        ("mesh.integration", "reduced", "mesh.integration"),
        ("mesh.volumetric", "fbar", "mesh.volumetric"),
        ("physics.mechanics.eigenstrains", ["thermal"], "physics.mechanics.eigenstrains"),
        ("output.element_dump", {"enabled": True, "every": 1}, "output.element_dump"),
    ],
)
def test_every_other_route_is_refused_by_name(raw, path, value, named):
    _set(raw, path, value)
    if path == "physics.mechanics.analysis_type":
        raw["solver"]["mechanical"]["type"] = "newton_krylov"
    text = _refused(raw)
    assert named in text, text
    assert "with a Law card" in text, text


@pytest.mark.parametrize(
    "restart", [{"checkpoint_frequency": 5}, {"restart_from": "ckpt", "restart_step": 3}]
)
def test_checkpoints_and_restarts_are_accepted(raw, restart):
    from tifem.Sim_managers.config.schema import SimConfig

    raw["restart"] = restart
    config = SimConfig(**raw)
    assert config.restart.checkpoint_frequency == restart.get("checkpoint_frequency", 0)
    assert config.restart.restart_step == restart.get("restart_step")


def test_thermal_damage_and_staggered_coupling_are_refused(raw):
    thermal = deepcopy(raw)
    thermal["physics"]["thermal"] = {"enabled": True, "coupling": "staggered"}
    thermal["physics"]["coupling_mode"] = "staggered"
    thermal["solver"]["thermal"] = {"type": "implicit", "linear_solver": "cg"}
    text = _refused(thermal)
    assert "physics.thermal is refused with a Law card" in text
    assert "physics.coupling_mode must be 'single_physics'" in text
    damage = deepcopy(raw)
    damage["physics"]["damage"] = {"enabled": True, "model": "phase_field", "pf_type": "spall"}
    assert "physics.damage" in _refused(damage)


def test_hourglass_control_is_refused(raw):
    raw["mesh"].update(integration="reduced", hourglass_control="deviatoric_fluctuation")
    text = _refused(raw)
    assert "mesh.hourglass_control must be 'none' with a Law card" in text


# Settings an older validator refuses first, before the Law scope check runs. The refusal
# still names the setting (and, for the decomposition, the Law card).
_ROLLER = {
    "name": "nose",
    "axis": [0, 1, 0],
    "radius": 3.0,
    "center": [0.0, 0.0, 5.0],
    "region": "top_face",
    "penalty": 1.0e6,
    "travel": [0, 0, -1.0],
    "seat": True,
}


@pytest.mark.parametrize(
    ("path", "value", "named"),
    [
        ("parallel.decomposition", "centroid_slab", "type='Law'"),
        ("contact", {"rollers": [_ROLLER]}, "contact is refused with a Law card"),
        ("mesh.precrack_block", "crack", "precrack_block"),
        ("solver.path", "arc_length", "arc_length"),
        ("composite_boxel", {"unit_cell": "x"}, "composite_boxel"),
    ],
)
def test_settings_refused_before_the_scope_check_still_fail(raw, path, value, named):
    _set(raw, path, value)
    assert named in _refused(raw)


def test_a_second_card_is_refused(raw):
    raw["materials"].append(
        {
            "id": 2,
            "regions": [2],
            "type": "Elastic",
            "Physical": {"rho": 7850.0},
            "Elastic": {"E": 200.0e9, "nu": 0.3},
        }
    )
    text = _refused(raw)
    assert "a Law card runs as the only card (got 2)" in text
    assert "materials: ids [2] beside the Law card are refused" in text


def test_scope_problems_are_reported_together(raw):
    raw["optimization"]["ti_type"] = "f32"
    raw["mesh"]["integration"] = "reduced"
    raw["physics"]["mechanics"]["eigenstrains"] = ["thermal"]
    text = _refused(raw)
    for expected in ("optimization.ti_type", "mesh.integration", "physics.mechanics.eigenstrains"):
        assert expected in text, expected


# Settings the explicit route would ignore or misuse; each is refused only with a Law card.


@pytest.mark.parametrize("dt", [0.0, -1.0e-9, float("inf"), float("nan")])
def test_the_step_must_be_finite_and_positive(raw, dt):
    raw["solver"]["time"]["dt"] = dt
    assert "needs a finite dt > 0" in _refused(raw)


@pytest.mark.parametrize("dt", ["auto", 1.0e-9])
def test_an_automatic_or_positive_step_is_accepted(raw, dt):
    raw["solver"]["time"]["dt"] = dt
    SimConfig(**raw)


@pytest.mark.parametrize(
    ("integrator", "named"),
    [
        ({"type": "newmark_average_accel"}, "integrator.type must be 'central_difference'"),
        ({"type": "explicit_newmark", "explicit_gamma": 0.7}, "explicit_gamma must be 0.5"),
        ({"rayleigh_alpha_M": 10.0}, "rayleigh_alpha_M is refused"),
        ({"rayleigh_alpha_K": 1.0e-9}, "rayleigh_alpha_K is refused"),
    ],
    ids=["newmark", "explicit-gamma", "rayleigh-mass", "rayleigh-stiffness"],
)
def test_time_integrators_and_damping_the_route_ignores_are_refused(raw, integrator, named):
    raw["solver"]["time"]["integrator"] = integrator
    assert named in _refused(raw)


def test_explicit_newmark_without_damping_is_accepted(raw):
    raw["solver"]["time"]["integrator"] = {"type": "explicit_newmark", "explicit_gamma": 0.5}
    SimConfig(**raw)


def test_adaptive_stepping_is_refused(raw):
    raw["solver"]["time"]["adaptive"] = {"enabled": True, "dt_min": 1e-12, "dt_max": 1e-10}
    assert "solver.time.adaptive is refused with a Law card" in _refused(raw)


def _dirichlet(value, field="displacement", **extra):
    return {"field": field, "region": "top", "components": ["z"], "value": value, **extra}


def _pressure(value):
    return {"type": "pressure", "region": "top", "value": value}


def test_a_velocity_ramp_into_a_contact_wall_is_refused(raw):
    ramp = {"type": "ramp", "start": -1.0, "end": 0.0, "t_start": 0.0, "t_end": 1.0e-7}
    raw["boundary_conditions"]["dirichlet"] = [_dirichlet(ramp, "velocity", after_ramp="contact")]
    assert "after_ramp='contact' is refused with a Law card" in _refused(raw)


@pytest.mark.parametrize(
    "value",
    [
        1.0e-7,
        {"type": "ramp", "start": 1.0e-7, "end": 2.0e-7, "t_start": 0.0, "t_end": 1.0e-6},
        {"type": "tabular", "table": [[0.0, 1.0e-7], [1.0e-6, 0.0]]},
    ],
    ids=["constant", "ramp", "tabular"],
)
def test_a_nonzero_displacement_at_the_start_is_accepted(raw, value):
    # The start force of the explicit route is evaluated with U(0).
    raw["boundary_conditions"]["dirichlet"] = [_dirichlet(value)]
    SimConfig(**raw)


@pytest.mark.parametrize(
    ("value", "field"),
    [
        (0.0, "displacement"),
        ({"type": "tabular", "table": [[0.0, 0.0], [1.0e-6, 1.0e-7]]}, "displacement"),
        ({"type": "cyclic", "frequency": 1.0e5, "amplitude": 1.0e-7}, "displacement"),
        (2.0, "velocity"),
    ],
    ids=["held", "tabular-from-zero", "cyclic", "start-velocity"],
)
def test_motion_starting_from_the_start_state_is_accepted(raw, value, field):
    raw["boundary_conditions"]["dirichlet"] = [_dirichlet(value, field)]
    SimConfig(**raw)


@pytest.mark.parametrize(
    ("value", "named"),
    [
        ({"type": "tabular"}, "a tabular value needs table rows"),
        ({"type": "tabular", "table": []}, "a tabular value needs table rows"),
        ({"type": "cyclic", "amplitude": 1.0e-7}, "a cyclic value needs a finite frequency > 0"),
        (
            {"type": "cyclic", "frequency": 0.0, "amplitude": 1.0e-7},
            "a cyclic value needs a finite frequency > 0",
        ),
        ({"type": "cyclic", "frequency": 1.0e5}, "a cyclic value needs a finite amplitude"),
        (
            {"type": "tabular", "table": [[0.0], [1.0e-6, 1.0e-7]]},
            "every table row is a finite pair [time, value]",
        ),
        (
            {"type": "tabular", "table": [[0.0, 0.0], [1.0e-6, 1.0e-7, 2.0]]},
            "every table row is a finite pair [time, value]",
        ),
        (
            {"type": "tabular", "table": [[0.0, 0.0], [float("nan"), 1.0e-7]]},
            "every table row is a finite pair [time, value]",
        ),
        (
            {"type": "tabular", "table": [[0.0, 0.0], [2.0e-6, 1.0e-7], [1.0e-6, 0.0]]},
            "the table times must not decrease",
        ),
    ],
    ids=[
        "tabular-none",
        "tabular-empty",
        "cyclic-no-frequency",
        "cyclic-zero",
        "cyclic-no-amp",
        "tabular-short-row",
        "tabular-long-row",
        "tabular-nan",
        "tabular-time-back",
    ],
)
@pytest.mark.parametrize("kind", ["dirichlet", "pressure"])
def test_curves_without_their_data_are_refused(raw, value, named, kind):
    if kind == "dirichlet":
        raw["boundary_conditions"]["dirichlet"] = [_dirichlet(value)]
        where = "boundary_conditions.dirichlet[0] (region 'top')"
    else:
        raw["boundary_conditions"]["loads"] = [_pressure(value)]
        where = "boundary_conditions.loads[0] (pressure on 'top')"
        if "nan" in str(value):  # the check of every load, before those of a Law card
            where, named = "pressure load on 'top'", "every number of"
    text = _refused(raw)
    assert f"{where}: {named}" in text


@pytest.mark.parametrize(
    "value",
    [
        1.0e6,
        {"type": "ramp", "start": 0.0, "end": 1.0e6, "t_start": 0.0, "t_end": 1.0e-6},
        {"type": "cosine_ramp", "end": 1.0e6, "t_end": 1.0e-6},
        {"type": "cyclic", "frequency": 1.0e5, "amplitude": 1.0e6},
        {"type": "tabular", "table": [[0.0, 0.0], [1.0e-6, 1.0e6], [1.0e-6, 0.0]]},
        {"type": "tabular", "table": [[0.0, 2.0e6]]},
    ],
    ids=["constant", "ramp", "cosine-ramp", "cyclic", "tabular-step", "tabular-one-row"],
)
def test_valid_pressure_curves_are_accepted(raw, value):
    raw["boundary_conditions"]["loads"] = [_pressure(value)]
    SimConfig(**raw)


def test_output_names_the_route_cannot_write_are_refused_with_those_it_can(raw):
    raw["output"]["fields"] = ["p", "PEEQ", "peeq", "von_mises", "energy", "X3"]
    text = _refused(raw)
    assert "output.fields ['PEEQ', 'peeq', 'von_mises', 'energy', 'X3'] cannot be written" in text
    assert (
        "['displacement', 'velocity', 'acceleration', 'stress', 'strain', 'p', 'X1', 'X2']" in text
    )


def test_the_law_state_names_and_the_nodal_fields_are_accepted(raw):
    raw["output"]["fields"] = ["displacement", "velocity", "acceleration", "stress", "strain"]
    raw["output"]["fields"] += ["p", "X1", "X2"]
    SimConfig(**raw)


# mesh.table_element: an installed element, for Law cards only


def test_an_installed_table_element_is_accepted_beside_a_law_card(raw, tmp_path, monkeypatch):
    install_elements(tmp_path / "site", monkeypatch)
    raw["mesh"]["table_element"] = HEX8_TABLE
    config = SimConfig(**raw)
    assert config.mesh.table_element == HEX8_TABLE
    assert (
        SimConfig(**{**raw, "mesh": {**raw["mesh"], "table_element": None}}).mesh.table_element
        is None
    )


def test_a_table_element_is_refused_with_any_other_card(raw, tmp_path, monkeypatch):
    install_elements(tmp_path / "site", monkeypatch)
    raw["mesh"]["table_element"] = HEX8_TABLE
    raw["materials"][0] = {"id": 4, "regions": [1], "type": "Elastic",
                           "Elastic": {"E": 200.0e9, "nu": 0.3, "rho": 7850.0}}  # fmt: skip
    text = _refused(raw)
    assert "mesh.table_element='hex8_table' runs with type: Law cards only" in text
    assert "materials ids [4] are not Law cards" in text


def test_the_opt_in_names_the_table_element(raw, tmp_path, monkeypatch):
    from nw_capabilities.experimental import experimental_options_in_use

    install_elements(tmp_path / "site", monkeypatch)
    raw["mesh"]["table_element"] = HEX8_TABLE
    labels = experimental_options_in_use(SimConfig(**raw))
    assert "mesh.table_element" in labels
    raw.pop("allow_experimental")
    text = _refused(raw)
    assert "mesh.table_element" in text and "allow_experimental: true" in text


def test_a_table_that_fails_the_static_check_is_refused(raw, tmp_path, monkeypatch):
    def wrong_gradient(table):
        table["rules"]["stiffness"]["dN"][0][0][0] += 1.0e-3

    install_elements(tmp_path / "site", monkeypatch, change=wrong_gradient)
    raw["mesh"]["table_element"] = HEX8_TABLE
    text = _refused(raw)
    assert "Element 'hex8_table' of nw-example-elements 0.1.0" in text
    assert "table.rules.stiffness.dN: dN[0][0][0]" in text


def test_an_unknown_element_name_lists_the_installed_ones(raw, tmp_path, monkeypatch):
    install_elements(tmp_path / "site", monkeypatch)
    raw["mesh"]["table_element"] = "hex8_tabel"
    text = _refused(raw)
    assert "mesh.table_element='hex8_tabel' is not an installed element" in text
    assert "installed: ['hex8_table', 'wedge6']" in text


@pytest.mark.parametrize("value", ["elements/hex8_table.json", "./hex8_table", "hex8_table.json"])
def test_a_card_cannot_name_a_file(raw, value):
    raw["mesh"]["table_element"] = value
    assert "not a file or a path" in _refused(raw)


def test_a_cell_the_mesh_readers_do_not_know_is_refused():
    from types import SimpleNamespace

    from tifem.Sim_managers.config.table_elements import runnable_problems

    tet = SimpleNamespace(name="tet4_table", cell="tet", n_nodes=4, vtk=(10, (0, 1, 2, 3)))
    (problem,) = runnable_problems(tet, "tet4")
    assert "'tet4_table' is a 4-node tet; a table element runs on 8-node hex, 6-node wedge" in (
        problem
    )


def test_a_table_whose_cell_is_not_the_cell_of_the_mesh_is_refused(raw, tmp_path, monkeypatch):
    install_elements(tmp_path / "site", monkeypatch)
    raw["mesh"]["table_element"] = "wedge6"
    assert "mesh.element_type must be 'wedge6' for the 6-node wedge table" in _refused(raw)
    raw["mesh"].update(element_type="wedge6", table_element=HEX8_TABLE)
    assert "mesh.element_type must be 'hex8' for the 8-node hex table" in _refused(raw)


def test_a_node_order_other_than_vtk_is_refused(raw, tmp_path, monkeypatch):
    def rotated(table):
        # the same element with its nodes numbered from another corner of each face
        order = [1, 2, 3, 0, 5, 6, 7, 4]
        table["node_coords"] = [table["node_coords"][a] for a in order]
        inverse = [order.index(a) for a in range(8)]
        for rule in table["rules"].values():
            rule["N"] = [[row[a] for a in order] for row in rule["N"]]
            rule["dN"] = [[row[a] for a in order] for row in rule["dN"]]
        table["faces"] = [{**f, "nodes": [inverse[a] for a in f["nodes"]]} for f in table["faces"]]
        table["edges"] = [[inverse[a] for a in e] for e in table["edges"]]
        for key in ("vtk", "abaqus"):
            table[key]["permutation"] = inverse

    install_elements(tmp_path / "site", monkeypatch, change=rotated)
    raw["mesh"]["table_element"] = HEX8_TABLE
    assert "lists its nodes in another order than VTK" in _refused(raw)


def test_an_element_named_as_a_law_is_told_it_is_an_element(raw, tmp_path, monkeypatch):
    install_elements(tmp_path / "site", monkeypatch)
    raw["materials"][0]["Law"] = {"name": HEX8_TABLE, "params": {}}
    assert "'hex8_table' is an element (element/1), not a law" in _refused(raw)


def test_the_element_factory_refuses_a_table_beside_another_card(raw, tmp_path, monkeypatch):
    """Also for a configuration that skipped validation."""
    from tifem.Sim_managers.factories.element_factory import ElementFactory

    install_elements(tmp_path / "site", monkeypatch)
    raw["materials"][0] = {"id": 4, "regions": [1], "type": "Elastic",
                           "Elastic": {"E": 200.0e9, "nu": 0.3, "rho": 7850.0}}  # fmt: skip
    raw.pop("allow_experimental")
    config = SimConfig(**raw)
    config.mesh.table_element = HEX8_TABLE
    with pytest.raises(ValueError, match="runs with type: Law cards only"):
        ElementFactory.for_config(config)
