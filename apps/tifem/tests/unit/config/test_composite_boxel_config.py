"""The ``composite_boxel`` block: tifft's interface spelling, the opt-in and every refused deck."""

from __future__ import annotations

import copy

import pytest
from _helpers.composite_boxel_column import composite_deck, uniaxial_strain_bcs
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import SimConfig


@pytest.fixture
def deck(tmp_path):
    return composite_deck(tmp_path, dirichlet=uniaxial_strain_bcs(1.0e-6))


def test_valid_deck_parses_with_tifft_interface_defaults(deck):
    cfg = SimConfig(**deck)
    iface = cfg.composite_boxel.interface
    assert iface.model == "chen2021"
    assert (iface.eta_shape, iface.mu_interface) == (0.99, 0.0)
    assert (iface.residual, iface.bulk_coupling) == ("nonlinear", "none")


def test_interface_keys_match_tifft():
    from tifem.Sim_managers.config.composite_boxel import CompositeBoxelInterfaceConfig

    assert set(CompositeBoxelInterfaceConfig.model_fields) == {
        "model",
        "t0n",
        "t0t",
        "GIc",
        "GIIc",
        "eta_shape",
        "mu_interface",
        "residual",
        "bulk_coupling",
    }


def test_block_requires_allow_experimental(deck):
    deck["allow_experimental"] = False
    with pytest.raises(ValidationError, match="composite_boxel"):
        SimConfig(**deck)


_ISO_C = [
    [2.0, 1.0, 1.0, 0.0, 0.0, 0.0],
    [1.0, 2.0, 1.0, 0.0, 0.0, 0.0],
    [1.0, 1.0, 2.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
]


def _set(path, value):
    def mutate(raw):
        node = raw
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return mutate


def _card(index, **changes):
    def mutate(raw):
        raw["materials"][index].update(changes)

    return mutate


REFUSALS = [
    (_set(("physics", "mechanics", "analysis_type"), "explicit_dynamic"), "quasi-static only"),
    (_set(("physics", "mechanics", "formulation"), "total_lagrangian"), "small-strain law"),
    (_set(("mesh", "element_type"), "hex20"), "3-D HEX8"),
    (_set(("mesh", "integration"), "reduced"), "eight Gauss points"),
    (_set(("optimization", "ti_type"), "f32"), "f64 only"),
    (_set(("solver", "mechanical", "linear_solver"), "cg"), "unsymmetric"),
    (_set(("solver", "mechanical", "linear_solver"), "minres"), "unsymmetric"),
    (_card(0, regions=[0, 4]), "pair region"),
    (_card(1, regions=[1, 10]), "three or more phases"),
    (
        _card(0, Elastic={"model": "anisotropic", "C_voigt": _ISO_C, "rho": 1.0}),
        "isotropic Elastic card",
    ),
    (
        _set(
            ("physics", "damage"),
            {"enabled": True, "model": "phase_field", "solver_approach": "history"},
        ),
        "bulk damage",
    ),
    (_set(("physics", "thermal"), {"enabled": True}), "isothermal"),
]


@pytest.mark.parametrize(("mutate", "reason"), REFUSALS)
def test_unsupported_decks_are_refused_with_the_reason(deck, mutate, reason):
    raw = copy.deepcopy(deck)
    mutate(raw)
    with pytest.raises(ValidationError, match=reason):
        SimConfig(**raw)


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("residual", "condensed_linear", "linear-FFT shortcut"),
        ("bulk_coupling", "constituent_degradation", "bulk phase field"),
        ("mu_interface", 0.3, "frictionless"),
        ("eta_shape", 1.0, "less than 1"),
        ("t0n", 0.0, "greater than 0"),
    ],
)
def test_interface_values_outside_the_route_are_refused(deck, key, value, reason):
    deck["composite_boxel"]["interface"][key] = value
    with pytest.raises(ValidationError, match=reason):
        SimConfig(**deck)


def test_interface_block_is_required(deck):
    del deck["composite_boxel"]["interface"]
    with pytest.raises(ValidationError, match="interface"):
        SimConfig(**deck)


def _replaced(model, dotted: str, value):
    """``model`` with the attribute at ``dotted`` set to ``value`` (no re-validation)."""
    head, _, rest = dotted.partition(".")
    if not rest:
        return model.model_copy(update={head: value})
    return model.model_copy(update={head: _replaced(getattr(model, head), rest, value)})


class _Enabled:
    enabled = True


@pytest.mark.parametrize(
    ("dotted", "value", "reason"),
    [
        ("physics.mechanics.eigenstrains", ["thermal"], "eigenstrains are not applied"),
        ("mesh.dim", 2, "3-D HEX8"),
        ("mesh.hourglass_control", "deviatoric_fluctuation", "without hourglass control"),
        ("mesh.volumetric", "fbar", "volumetric='fbar' is not wired"),
        ("mesh.cohesive_block", "interface", "no cohesive elements"),
        ("solver.mechanical.type", "lbfgs", "needs newton_krylov"),
        ("output.element_dump", _Enabled(), "element_dump reads the TL plastic"),
        ("solver.mechanical.preconditioner", "block_jacobi", "symmetric positive"),
        ("solver.mechanical.preconditioner", "additive_schwarz", "symmetric positive"),
        ("solver.mechanical.preconditioner", "hp_multigrid", "symmetric positive"),
    ],
)
def test_scope_refusals_name_the_reason(deck, dotted, value, reason):
    """Each refusal on its own (decks that would also fail other schema checks)."""
    from tifem.Sim_managers.config.composite_boxel import scope_problems

    cfg = SimConfig(**deck)
    assert scope_problems(cfg) == []
    problems = scope_problems(_replaced(cfg, dotted, value))
    assert len(problems) == 1 and reason in problems[0], problems


@pytest.mark.parametrize(
    "block",
    [
        "Plastic",
        "HyperElastic",
        "PF_model",
        "GTN",
        "EOS",
        "Cohesive",
        "Behaviour",
        "Criterion",
        "orientation",
    ],
)
def test_phase_cards_with_inelastic_or_oriented_blocks_are_refused(deck, block):
    from tifem.Sim_managers.config.composite_boxel import scope_problems

    cfg = SimConfig(**deck)
    card = cfg.materials[0].model_copy(update={block: object()})
    problems = scope_problems(cfg.model_copy(update={"materials": [card, *cfg.materials[1:]]}))
    assert len(problems) == 1 and f"carries ['{block}']" in problems[0], problems
    assert "linear elastic in the local laminate solve" in problems[0]


def test_restart_from_a_checkpoint_is_refused(tmp_path):
    from types import SimpleNamespace

    from tifem.Sim_managers.config.schema import RestartConfig
    from tifem.Sim_managers.strategies.checkpoint import CheckpointManager

    layout = SimpleNamespace(identity={}, uncaptured=("composite-boxel interface damage",))
    restart = RestartConfig(restart_from=tmp_path, checkpoint_directory=tmp_path)
    with pytest.raises(ValueError, match="do not contain composite-boxel interface damage"):
        CheckpointManager(restart, frozenset(), layout=layout)
