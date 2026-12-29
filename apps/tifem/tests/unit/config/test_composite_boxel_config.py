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
        ("mesh.precrack_block", "crack", "mesh.precrack_block: the grouped operator has no"),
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
    ],
)
def test_phase_cards_with_inelastic_blocks_are_refused(deck, block):
    from tifem.Sim_managers.config.composite_boxel import scope_problems

    cfg = SimConfig(**deck)
    card = cfg.materials[0].model_copy(update={block: object()})
    problems = scope_problems(cfg.model_copy(update={"materials": [card, *cfg.materials[1:]]}))
    assert len(problems) == 1 and f"carries ['{block}']" in problems[0], problems
    assert "linear elastic in the local laminate solve" in problems[0]


def test_restart_is_not_refused_for_the_interface_state(deck):
    """The interface state is in the checkpoint (``strategies/_composite_checkpoint.py``)."""
    from tifem.Sim_managers.strategies.checkpoint import uncaptured_checkpoint_state

    assert uncaptured_checkpoint_state(SimConfig(**deck), None, False) == ()


# ---------------------------------------------------------------- per-pair interface cards

_STRONG = {"t0n": 60.0e6, "t0t": 60.0e6, "GIc": 300.0, "GIIc": 300.0}


def _pairs(deck, cards):
    deck["composite_boxel"]["interface"] = cards
    return SimConfig(**deck).composite_boxel


def test_single_card_governs_every_pair(deck):
    from tifem.Sim_managers.config.composite_boxel import CompositeBoxelInterfaceConfig

    block = SimConfig(**deck).composite_boxel
    assert type(block.interface) is CompositeBoxelInterfaceConfig
    for pair in ((0, 1), (1, 0), (2, 3)):
        assert block.interface_card(*pair) is block.interface


def test_list_gives_each_unordered_pair_its_card(deck):
    weak = dict(deck["composite_boxel"]["interface"])
    block = _pairs(deck, [dict(weak, pair=[1, 0]), dict(_STRONG, pair=[1, 2])])
    assert block.interface_card(0, 1).t0n == weak["t0n"]
    assert block.interface_card(1, 0).t0n == weak["t0n"]
    assert block.interface_card(2, 1).t0n == _STRONG["t0n"]
    assert block.interface_card(2, 1).eta_shape == 0.99  # the single card's default


def test_default_card_covers_unlisted_pairs(deck):
    weak = dict(deck["composite_boxel"]["interface"])
    block = _pairs(deck, [dict(_STRONG, pair="default"), dict(weak, pair=[0, 1])])
    assert block.interface_card(0, 1).t0n == weak["t0n"]
    assert block.interface_card(3, 1).t0n == _STRONG["t0n"]


def test_unlisted_pair_without_default_is_named(deck):
    block = _pairs(deck, [dict(_STRONG, pair=[0, 1])])
    with pytest.raises(ValueError, match=r"no card for phase pair \[1, 2\] and no 'default'"):
        block.interface_card(2, 1)


@pytest.mark.parametrize(
    ("pairs", "name"),
    [
        ([[0, 1], [1, 0]], r"\[0, 1\]"),
        ([[2, 3], [2, 3]], r"\[2, 3\]"),
        (["default"] * 2, "default"),
    ],
)
def test_duplicate_pairs_are_refused(deck, pairs, name):
    with pytest.raises(ValidationError, match=f"lists pair '?{name}'? more than once"):
        _pairs(deck, [dict(_STRONG, pair=pair) for pair in pairs])


@pytest.mark.parametrize("pair", [[-1, 2], [0, 32767]])
def test_pair_must_join_phase_ids_within_the_tiprpo_limit(deck, pair):
    with pytest.raises(ValidationError, match=r"must join phase ids in 0\.\.32766"):
        _pairs(deck, [dict(_STRONG, pair=pair)])


def test_pairs_of_phases_beyond_four_are_valid_keys(deck):
    """Any phase pair is a key; which pairs exist is checked against the geometry at build."""
    block = _pairs(deck, [dict(_STRONG, pair=[7, 4]), dict(_STRONG, pair=[0, 32766])])
    assert [card.pair_key for card in block.interface] == [(4, 7), (0, 32766)]


def test_the_phase_id_limit_is_tiprpos():
    from tifem.Sim_managers.config.composite_boxel import MAX_PHASE_ID
    from tiprpo.pre.microstructure.composite_boxel_mesh import MAX_PHASES

    assert MAX_PHASE_ID == MAX_PHASES - 1


def test_a_same_phase_pair_is_a_valid_key(deck):
    """[p, p] keys the interfaces between touching bodies of phase p (body-labelled geometry)."""
    block = _pairs(deck, [dict(_STRONG, pair=[1, 1])])
    assert block.interface[0].pair_key == (1, 1)
    assert block.interface_card(1, 1).t0n == _STRONG["t0n"]


def test_list_cards_keep_the_card_rules(deck):
    with pytest.raises(ValidationError, match="mu_interface=0"):
        _pairs(deck, [dict(_STRONG, pair=[0, 1], mu_interface=0.3)])
    with pytest.raises(ValidationError, match="pair"):
        _pairs(deck, [dict(_STRONG)])  # a list entry must name its pair
    with pytest.raises(ValidationError, match="at least one card"):
        _pairs(deck, [])
    deck["composite_boxel"]["interface"] = dict(_STRONG, pair=[0, 1])
    with pytest.raises(ValidationError, match="pair"):
        SimConfig(**deck)  # the single card has no pair key


def test_list_form_still_needs_allow_experimental(deck):
    deck["allow_experimental"] = False
    with pytest.raises(ValidationError, match="composite_boxel"):
        _pairs(deck, [dict(_STRONG, pair="default")])


def test_unused_pair_cards_are_the_listed_pairs_not_present(deck):
    weak = dict(deck["composite_boxel"]["interface"])
    present = [(1, 0), (2, 1)]
    single = SimConfig(**deck).composite_boxel
    assert single.unused_pair_cards(present) == []
    only_default = _pairs(deck, [dict(weak, pair="default")])
    assert only_default.unused_pair_cards([]) == []
    block = _pairs(
        deck,
        [dict(weak, pair=[1, 0]), dict(weak, pair=[3, 0]), dict(_STRONG, pair="default")],
    )
    assert block.unused_pair_cards(present) == [(0, 3)]


# ---------------------------------------------------------------- anisotropic phase cards

_IDENTITY = {"palette": [{"input_form": "axis_angle", "axis": [0, 0, 1], "angle": 0.0}]}


def _aniso(deck, index=0, orientation=None, C=_ISO_C):
    card = deck["materials"][index]
    card["Elastic"] = {"model": "anisotropic", "C_voigt": C, "rho": 1000.0}
    if orientation is not None:
        card["orientation"] = orientation
    return deck


def test_anisotropic_phase_cards_with_one_orientation_are_accepted(deck):
    """The total-Lagrangian-only rule for anisotropic elasticity does not apply on this route."""
    cfg = SimConfig(**_aniso(deck, orientation=_IDENTITY))
    assert cfg.materials[0].Elastic.model == "anisotropic"
    cfg = SimConfig(**_aniso(copy.deepcopy(deck), index=1))  # no orientation: identity
    assert cfg.materials[1].orientation is None


def test_anisotropic_elastic_outside_the_route_keeps_the_small_strain_refusal(deck):
    raw = _aniso(deck)
    del raw["composite_boxel"]
    with pytest.raises(
        ValidationError, match=r"not supported with physics\.mechanics\.formulation"
    ):
        SimConfig(**raw)


def test_orientation_refusals_name_the_reason(deck):
    from tifem.Sim_managers.config.composite_boxel import scope_problems

    two = {"palette": [_IDENTITY["palette"][0]] * 2}
    raw = copy.deepcopy(deck)
    with pytest.raises(ValidationError, match="2 palette entries"):
        SimConfig(**_aniso(raw, orientation=two))
    foreign = dict(_IDENTITY, assignments=[{"orient_id": 0, "regions": [0, 4]}])
    with pytest.raises(ValidationError, match=r"assigns region\(s\) \[4\]"):
        SimConfig(**_aniso(copy.deepcopy(deck), orientation=foreign))
    raw = copy.deepcopy(deck)
    raw["materials"][0]["orientation"] = _IDENTITY  # isotropic card
    with pytest.raises(ValidationError, match="only an anisotropic Elastic card uses"):
        SimConfig(**raw)
    cfg = SimConfig(**deck)
    field = cfg.materials[0].Elastic.model_copy(update={"model": "field"})
    card = cfg.materials[0].model_copy(update={"Elastic": field})
    problems = scope_problems(cfg.model_copy(update={"materials": [card, *cfg.materials[1:]]}))
    assert len(problems) == 1 and "isotropic or anisotropic Elastic card" in problems[0]
