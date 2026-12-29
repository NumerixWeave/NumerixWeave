"""``physics.mechanics.element_tangent``: the default, the opt-in, the refusals and the identity."""

import copy

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.strategies.checkpoint import hashed_config_dict

_ELASTIC = {
    "id": 0,
    "regions": [1],
    "type": "Elastic",
    "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
}


@pytest.fixture
def cfg() -> dict:
    """A quasi-static small-strain elastic HEX8 config with the stored tangent."""
    return {
        "name": "tangent",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {"mechanics": {"formulation": "small_strain", "analysis_type": "quasi_static"}},
        "materials": [copy.deepcopy(_ELASTIC)],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "z0", "components": ["x", "y", "z"], "value": 0}
            ]
        },
        "solver": {
            "time": {"total": 1.0, "dt": 1.0},
            "mechanical": {"linear_solver": "cg", "preconditioner": "diagonal"},
        },
    }


def _quadrature(raw):
    raw["physics"]["mechanics"]["element_tangent"] = "quadrature"
    raw["allow_experimental"] = True
    return raw


def test_the_default_is_stored_and_leaves_no_trace_in_the_checkpoint_identity(cfg):
    config = SimConfig.model_validate(cfg)
    assert config.physics.mechanics.element_tangent == "stored"
    assert "element_tangent" not in config.model_dump()["physics"]["mechanics"]
    assert "element_tangent" not in hashed_config_dict(config)["physics"]["mechanics"]
    explicit = copy.deepcopy(cfg)
    explicit["physics"]["mechanics"]["element_tangent"] = "stored"
    assert hashed_config_dict(SimConfig.model_validate(explicit)) == hashed_config_dict(config)


def test_the_option_survives_a_dump(cfg):
    config = SimConfig.model_validate(_quadrature(cfg))
    again = SimConfig.model_validate(config.model_dump())
    assert again.physics.mechanics.element_tangent == "quadrature"


def test_the_option_needs_the_experimental_opt_in(cfg):
    _quadrature(cfg)
    del cfg["allow_experimental"]
    with pytest.raises(ValidationError, match="allow_experimental: true") as error:
        SimConfig.model_validate(cfg)
    assert "element_tangent" in str(error.value)


def _finite(raw):
    raw["physics"]["mechanics"]["formulation"] = "total_lagrangian"


def _implicit_dynamic(raw):
    raw["physics"]["mechanics"]["analysis_type"] = "implicit_dynamic"


def _hourglass(raw):
    raw["mesh"]["hourglass_control"] = "deviatoric_fluctuation"


def _block_jacobi(raw):
    raw["solver"]["mechanical"]["preconditioner"] = "block_jacobi"


@pytest.mark.parametrize(
    "change", [_finite, _implicit_dynamic, _hourglass, _block_jacobi], ids=lambda f: f.__name__
)
def test_the_supported_settings_are_accepted(cfg, change):
    change(cfg)
    config = SimConfig.model_validate(_quadrature(cfg))
    assert config.physics.mechanics.element_tangent == "quadrature"


def _plastic(raw):
    raw["materials"][0].update(
        type="PowerLawSimp",
        Plastic={"sigma0": 250.0, "K": 500.0, "n": 0.25},
        Physical={"cp": 460.0},
    )


def _tangent(name, element="hex8", integration="full"):
    def change(raw):
        _plastic(raw)
        _finite(raw)
        raw["mesh"].update(element_type=element, integration=integration)
        raw["physics"]["mechanics"]["tl_tangent"] = name
        raw["solver"]["mechanical"]["linear_solver"] = "gmres"

    return change


_LOG_STRAIN = {
    "log_strain_j2": {"H": 1.0, "tauy0": 0.5},
    "log_strain_hill": {
        "H": 1.0,
        "tauy0": 0.5,
        **{"F": 0.3, "G": 0.9, "Hc": 0.6, "L": 3.0, "M": 1.0, "N": 2.0},
    },
    "log_strain_associative": {
        "Plastic": {"type": "PowerLawSimp", "sigma0": 1.0, "K": 1.0, "n": 1.0},
        "Criterion": {
            "model": "hill48",
            "F": 0.3,
            "G": 0.9,
            "H": 0.6,
            "L": 3.0,
            "M": 1.0,
            "N": 2.0,
        },
    },
}


def _log_strain(model, tangent="symmetric", element="hex8", beside=None):
    """One card of ``model``; ``beside`` adds a second card of a model."""

    def card(name, index):
        return {
            "id": index,
            "regions": [index + 1],
            "type": "HyperElastic",
            "HyperElastic": {"model": name, "K": 100.0, "mu": 30.0, **_LOG_STRAIN[name]},
            "Physical": {"rho": 7850.0},
        }

    def change(raw):
        _finite(raw)
        raw["mesh"].update(
            element_type=element, integration="full" if element == "hex8" else "reduced"
        )
        raw["materials"] = [card(n, i) for i, n in enumerate((model, beside)) if n is not None]
        if tangent != "symmetric":
            raw["physics"]["mechanics"]["tl_tangent"] = tangent
            raw["solver"]["mechanical"]["linear_solver"] = "gmres"

    return change


def _two_j2_behaviours(raw):
    """The pair of different ``log_strain_associative`` cards that has a route."""
    _log_strain("log_strain_associative", beside="log_strain_associative")(raw)
    for card, sigma0 in zip(raw["materials"], (1.0, 2.0), strict=True):
        card["Elastic"] = {"E": 78.0, "nu": 0.3, "rho": 7850.0}
        card["HyperElastic"]["Criterion"] = {"model": "j2"}
        card["HyperElastic"]["Plastic"] = {
            "type": "PowerLawModel",
            "sigma0": sigma0,
            **{"eps0": 1.0e-3, "n": 0.3, "edot0": 1.0, "m": 0.0, "k": 0.0, "T_melt": 1793.0},
        }


def _gtn(raw):
    raw["materials"][0].update(
        type="PowerLawModel",
        Plastic={"sigma0": 250.0, "eps0": 1.0e-3, "n": 0.2, "edot0": 1.0, "m": 0.0, "k": 0.0},
        Thermal={"specific_heat": 460.0},
        GTN={"q1": 1.5, "q2": 1.0, "fc": 0.15, "ff": 0.25, "initial_void_fraction": 0.01},
    )
    _finite(raw)
    raw["physics"]["damage"] = {"enabled": True, "model": "gtn"}


@pytest.mark.parametrize(
    "change",
    [
        _plastic,
        _tangent("symmetric"),
        _tangent("exact"),
        _tangent("consistent", "tet10", "reduced"),
        _tangent("consistent", "hex20", "reduced"),
        _gtn,
    ],
    ids=["small", "symmetric", "exact", "consistent-tet10", "consistent-hex20", "gtn"],
)
def test_rate_form_plastic_and_gtn_cards_are_accepted(cfg, change):
    change(cfg)
    config = SimConfig.model_validate(_quadrature(cfg))
    assert config.physics.mechanics.element_tangent == "quadrature"


@pytest.mark.parametrize("analysis", ["quasi_static", "implicit_dynamic"])
@pytest.mark.parametrize(
    "change",
    [
        _log_strain("log_strain_j2"),
        _log_strain("log_strain_hill"),
        _log_strain("log_strain_hill", "exact", "tet10"),
        _log_strain("log_strain_associative"),
        _log_strain("log_strain_j2", beside="log_strain_j2"),
        _log_strain("log_strain_associative", beside="log_strain_associative"),
    ],
    ids=[
        "j2",
        "hill",
        "hill-exact-tet10",
        "associative",
        "two-cards-of-one-j2-law",
        "two-cards-of-one-associative-law",
    ],
)
def test_log_strain_cards_are_accepted(cfg, change, analysis):
    change(cfg)
    cfg["physics"]["mechanics"]["analysis_type"] = analysis
    config = SimConfig.model_validate(_quadrature(cfg))
    assert config.physics.mechanics.element_tangent == "quadrature"


def test_two_different_associative_cards_are_accepted(cfg):
    _two_j2_behaviours(cfg)
    config = SimConfig.model_validate(_quadrature(cfg))
    assert config.materials[0].HyperElastic != config.materials[1].HyperElastic


def _multigrid(raw):
    raw["solver"]["mechanical"].update(preconditioner="hp_multigrid", hp_multigrid={})


def _direct(raw):
    raw["solver"]["mechanical"].update(linear_solver="direct", preconditioner="none")


def _explicit(raw):
    raw["physics"]["mechanics"].update(analysis_type="explicit_dynamic", geometric_stiffness=False)


def _factored(raw):
    raw["mesh"].update(hourglass_control="deviatoric_fluctuation", hourglass_tangent="factored")


def _behaviour(raw):
    _plastic(raw)
    raw["materials"][0]["Behaviour"] = {"model": "J2RadialReturn"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_multigrid, "preconditioner='hp_multigrid' needs element matrices"),
        (_direct, "linear_solver='direct' factorises element matrices"),
        (_explicit, "an implicit mechanical analysis is needed"),
        (_factored, "mesh.hourglass_tangent='factored'"),
        (_behaviour, r"materials: cards \[0\] do not run with it"),
        (
            _log_strain("log_strain_j2", "exact"),
            "tl_tangent='exact' on full HEX8 .* 648 values, more than the 576",
        ),
        (_tangent("consistent"), "648 values, more than the 576 of the element matrix"),
    ],
    ids=lambda value: getattr(value, "__name__", None),
)
def test_what_reads_element_matrices_is_refused_by_name(cfg, change, message):
    """Each setting is valid with the stored tangent, so the refusal is the option's own."""
    change(cfg)
    cfg["allow_experimental"] = True
    SimConfig.model_validate(copy.deepcopy(cfg))
    with pytest.raises(ValidationError, match=message) as error:
        SimConfig.model_validate(_quadrature(cfg))
    assert "physics.mechanics.element_tangent='quadrature'" in str(error.value)


def test_every_problem_is_listed_at_once(cfg):
    _multigrid(cfg)
    _factored(cfg)
    with pytest.raises(ValidationError, match=r"2 problem\(s\) with"):
        SimConfig.model_validate(_quadrature(cfg))
