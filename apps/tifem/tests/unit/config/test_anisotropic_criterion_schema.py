"""A material-level anisotropic ``Criterion`` is refused where the return integrates J2.

The ``evp`` family (``EVP_Uni``) and the classical ``gtn`` family (``GTN_Uni``) ignore the
criterion on every formulation and analysis type; the generalized-GTN behaviour reads it, and
an elastic card has no return. See ``SimConfig._validate_anisotropic_criterion_is_wired``.
"""

from __future__ import annotations

import warnings

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import SimConfig

_CRITERIA = ("hill48", "yld2004_18p", "yld2011_27p", "nixon_j2j3")
_ROUTES = (
    ("small_strain", "quasi_static", "newton_krylov"),
    ("small_strain", "implicit_dynamic", "newton_krylov"),
    ("small_strain", "explicit_dynamic", "explicit_central_diff"),
    ("total_lagrangian", "quasi_static", "newton_krylov"),
    ("total_lagrangian", "explicit_dynamic", "explicit_central_diff"),
)


def _config(material: dict, *, formulation="small_strain", analysis="quasi_static", solver=None):
    return {
        "name": "criterion_schema",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {"mechanics": {"formulation": formulation, "analysis_type": analysis}},
        "materials": [material],
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "bottom",
                    "components": ["x", "y", "z"],
                    "value": 0.0,
                }
            ]
        },
        "solver": {
            "time": {"total": 1.0, "dt": 0.001},
            "mechanical": {"type": solver or "newton_krylov"},
        },
    }


def _plastic_card(criterion: str | None) -> dict:
    card = {
        "id": 0,
        "regions": [1],
        "type": "PowerLawSimp",
        "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
        "Plastic": {"sigma0": 100.0, "K": 200.0, "n": 0.2},
        "Physical": {"cp": 460.0},
    }
    if criterion is not None:
        card["Criterion"] = {"model": criterion}
    return card


def _validate(cfg: dict) -> SimConfig:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return SimConfig(**cfg)


@pytest.mark.parametrize("criterion", _CRITERIA)
@pytest.mark.parametrize(("formulation", "analysis", "solver"), _ROUTES)
def test_anisotropic_criterion_on_a_plastic_card_is_refused(
    criterion, formulation, analysis, solver
):
    cfg = _config(
        _plastic_card(criterion), formulation=formulation, analysis=analysis, solver=solver
    )
    with pytest.raises(ValidationError) as excinfo:
        _validate(cfg)
    message = str(excinfo.value)
    assert "An anisotropic Criterion is not wired on this route" in message
    assert f"material id=0 (PowerLawSimp plastic card, Criterion.model='{criterion}')" in message
    assert "log_strain_associative" in message
    assert "GeneralizedAnisotropicGTN" in message


@pytest.mark.parametrize(("formulation", "analysis", "solver"), _ROUTES)
def test_j2_or_absent_criterion_on_a_plastic_card_validates(formulation, analysis, solver):
    for criterion in (None, "j2"):
        cfg = _config(
            _plastic_card(criterion), formulation=formulation, analysis=analysis, solver=solver
        )
        _validate(cfg)


def test_anisotropic_criterion_on_a_classical_gtn_card_is_refused():
    card = _plastic_card("hill48")
    card["type"] = "Elastic"
    del card["Plastic"]
    card["GTN"] = {"fc": 0.1, "ff": 0.3}
    cfg = _config(card, formulation="total_lagrangian", analysis="explicit_dynamic")
    cfg["solver"]["mechanical"]["type"] = "explicit_central_diff"
    cfg["physics"]["damage"] = {"enabled": True, "model": "gtn"}
    with pytest.raises(ValidationError, match=r"classical GTN card, Criterion.model='hill48'"):
        _validate(cfg)
    del card["Criterion"]
    _validate(cfg)


def test_anisotropic_criterion_on_an_elastic_card_is_not_refused():
    card = {
        "id": 0,
        "regions": [1],
        "type": "Elastic",
        "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
        "Criterion": {"model": "hill48"},
    }
    _validate(_config(card))


def test_thermal_only_run_is_not_refused():
    cfg = _config(_plastic_card("hill48"))
    cfg["physics"]["mechanics"]["enabled"] = False
    cfg["physics"]["thermal"] = {"enabled": True}
    cfg["boundary_conditions"] = {}
    cfg["solver"]["thermal"] = {"type": "explicit"}
    cfg["materials"][0]["Thermal"] = {"conductivity": 45.0, "specific_heat": 460.0}
    assert _validate(cfg).physics.mechanics.enabled is False
