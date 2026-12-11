"""Which phase-field families the unbounded ``phi_solver.type='cg'`` route accepts.

``cg`` solves the linearised phase equation once per stagger without bounds, which is exact only
for a quadratic convex local energy (AT2 with ``omega = (1-d)^2``). Every other family is refused at
validation time, and the default phase solver is the bound-constrained ``pdas_cg``.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from tifft_reference_deck import reference_deck

from tifft.Sim_managers.config.schema import DamageSolverConfig, PhiSolverConfig, SimConfig


def _deck(phi_solver: dict | None, *params_updates: dict) -> dict:
    """Reference two-phase deck; ``params_updates[i]`` is merged into material ``i``'s PF params."""
    deck = reference_deck()
    if phi_solver is None:
        deck["solver"]["damage"].pop("phi_solver")
    else:
        deck["solver"]["damage"]["phi_solver"] = phi_solver
    for material, update in zip(deck["materials"], params_updates, strict=False):
        if update.get("model", "canonical") != "canonical":
            for key in ("xi", "a1", "a2"):  # the preset derives them
                material["PF_model"]["params"].pop(key, None)
        material["PF_model"]["params"].update(update)
    return deck


def test_default_phase_solver_is_bound_constrained() -> None:
    assert PhiSolverConfig().type == "pdas_cg"
    assert DamageSolverConfig().resolved_irreversibility == "bounds"
    cfg = SimConfig.model_validate(_deck(None))
    assert cfg.solver.damage.phi_solver.type == "pdas_cg"
    assert cfg.solver.damage.resolved_irreversibility == "bounds"


def test_explicit_phase_solver_type_is_kept() -> None:
    cfg = SimConfig.model_validate(_deck({"type": "fista"}))
    assert cfg.solver.damage.phi_solver.type == "fista"


@pytest.mark.parametrize(
    ("update", "family"),
    [
        ({}, "model='canonical', xi=1"),
        ({"xi": 0.0}, "model='canonical', xi=0"),
        ({"model": "wu_pfczm", "ft": 100.0}, "model='wu_pfczm'"),
    ],
    ids=["canonical_at1", "canonical_xi0_rational_omega", "wu_pfczm"],
)
def test_cg_is_refused_for_non_quadratic_families(update: dict, family: str) -> None:
    deck = _deck({"type": "cg"}, update, {"model": "at2_miehe"})
    with pytest.raises(ValidationError) as excinfo:
        SimConfig.model_validate(deck)
    message = str(excinfo.value)
    assert f"material 0 ({family})" in message
    assert "material 1" not in message
    assert "pdas_cg" in message and "fista" in message


def test_cg_is_accepted_for_at2_miehe() -> None:
    cfg = SimConfig.model_validate(
        _deck({"type": "cg"}, {"model": "at2_miehe"}, {"model": "at2_miehe"})
    )
    assert cfg.solver.damage.phi_solver.type == "cg"
    assert cfg.solver.damage.resolved_irreversibility == "history"


def test_cg_is_accepted_for_canonical_coefficients_that_spell_at2_miehe() -> None:
    quadratic = {"xi": 0.0, "m": 2.0, "a1": 2.0, "a2": -0.5, "a3": 0.0}
    cfg = SimConfig.model_validate(_deck({"type": "cg"}, quadratic, quadratic))
    assert cfg.solver.damage.phi_solver.type == "cg"


def test_cg_checks_both_branches_of_a_coupled_material() -> None:
    deck = _deck({"type": "cg"}, {}, {"model": "at2_miehe"})
    deck["materials"][0]["PF_model"] = {
        "pf_type": "coupled",
        "params": {
            "asb": {"model": "at2_miehe", "Gc": 4.7, "ell": 0.125},
            "spall": {"Gc": 4.7, "ell": 0.125, "xi": 1.0, "a1": 1.0, "a2": 0.0},
        },
    }
    with pytest.raises(ValidationError, match=r"material 0 spall \(model='canonical', xi=1\)"):
        SimConfig.model_validate(deck)
    deck["materials"][0]["PF_model"]["params"]["spall"] = {
        "model": "at2_miehe",
        "Gc": 4.7,
        "ell": 0.125,
    }
    SimConfig.model_validate(deck)


def test_cg_with_damage_disabled_is_not_checked() -> None:
    deck = _deck({"type": "cg"})
    deck["physics"]["damage"] = {"enabled": False, "model": "none"}
    SimConfig.model_validate(deck)
