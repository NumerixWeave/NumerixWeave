"""What TiFFT cannot run is refused at its field, and what it accepts survives normalization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from composite_boxel_decks import combo_params_payload
from tifft_reference_deck import reference_deck

from nw_capabilities.contracts import DocumentEnvelope, EvaluationResult
from tifft.capabilities.documents import (
    DOCUMENT_VERSION,
    SCHEMA_ID,
    evaluate_document,
    normalize_document,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
_VOIGT = ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")
_AT1 = {"model": "canonical", "Gc": 1.0e-2, "ell": 1.0, "xi": 1.0, "a1": 2.0, "a2": -0.5}
_LAW = {"t0n": 5.0, "t0t": 5.0, "GIc": 10.0, "GIIc": 10.0}
_YARN = {"normal": [0.0, 1.0, 0.0], "sigma_n": 60.0}


def _envelope(authored: Any) -> DocumentEnvelope:
    return DocumentEnvelope(
        app_id="tifft", schema_id=SCHEMA_ID, schema_version=DOCUMENT_VERSION, authored=authored
    )


def _evaluate(authored: Any) -> EvaluationResult:
    return evaluate_document(_envelope(authored))


def _pointers(authored: Any) -> list[str]:
    evaluation = _evaluate(authored)
    assert not evaluation.valid
    return [diagnostic.pointer for diagnostic in evaluation.diagnostics]


def _assert_survives_reload(authored: Any) -> None:
    evaluation = _evaluate(authored)
    assert evaluation.valid, evaluation.diagnostics
    first = normalize_document(_envelope(authored), repository_root=REPO_ROOT).normalized
    again = yaml.safe_load(yaml.safe_dump(first, sort_keys=False))
    reloaded = _evaluate(again)
    assert reloaded.valid, reloaded.diagnostics
    assert normalize_document(_envelope(again), repository_root=REPO_ROOT).normalized == first


def _composite_deck(composite_boxel: dict[str, Any]) -> dict[str, Any]:
    """Small-strain composite-boxel deck with AT1 damage and the matched modal-Amor split."""
    return {
        "name": "composite_document",
        "allow_experimental": True,
        "grid": {"dims": [3, 2, 2], "spacing": 1.0},
        "physics": {
            "mechanics": {"formulation": "small_strain"},
            "damage": {"enabled": True, "model": "phase_field", "coupling": "staggered"},
        },
        "materials": [
            {
                "id": index,
                "type": "Elastic",
                "Elastic": {"E": 100.0, "nu": 0.25, "rho": 1.0},
                "PF_model": {
                    "pf_type": "modal_amor",
                    "mechanical_degradation": "modal_amor",
                    "combo_scalar_fallback": True,
                    "params": dict(_AT1),
                },
            }
            for index in range(4)
        ],
        "microstructure": combo_params_payload("planar_x"),
        "loading": {
            "control": "strain",
            "components": [{"field": name, "value": 0.0} for name in _VOIGT],
        },
        "solver": {
            "time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
            "fft": {"backend": "pytorch"},
            "mechanical": {"linear_solver": "cg"},
            "damage": {"phi_solver": {"type": "fista"}},
        },
        "composite_boxel": composite_boxel,
    }


def _bulk_pf_deck(bulk_pf: dict[str, Any]) -> dict[str, Any]:
    interface = {**_LAW, "bulk_coupling": "constituent_degradation"}
    return _composite_deck({"interface": interface, "bulk_pf": bulk_pf})


def test_every_shipped_config_survives_normalization_and_reload() -> None:
    paths = sorted((REPO_ROOT / "examples/fft").glob("**/config*.yaml"))
    assert len(paths) >= 12
    for path in paths:
        _assert_survives_reload(yaml.safe_load(path.read_text(encoding="utf-8")))


@pytest.mark.parametrize(
    "bulk_pf",
    [{}, {"coupling": "schur", "newton": {"trust_radius": 0.1}}],
    ids=["default", "schur"],
)
def test_a_bulk_phase_field_survives_normalization_and_reload(bulk_pf: dict[str, Any]) -> None:
    _assert_survives_reload(_bulk_pf_deck(bulk_pf))


@pytest.mark.parametrize("coupling", ["picard", "schur", "monolithic"])
def test_the_staggered_fallback_is_refused_by_name(coupling: str) -> None:
    deck = _bulk_pf_deck({"coupling": coupling, "newton": {"fallback": {"kind": "none"}}})
    assert _evaluate(deck).valid

    deck = _bulk_pf_deck({"coupling": coupling, "newton": {"fallback": {"kind": "staggered"}}})
    assert _pointers(deck) == ["/composite_boxel/bulk_pf/newton/fallback/kind"]
    assert "coupling='picard' is the staggered solve" in _evaluate(deck).diagnostics[0].message


def test_newton_settings_are_refused_with_picard() -> None:
    evaluation = _evaluate(_bulk_pf_deck({"newton": {"trust_radius": 0.1}}))

    assert not evaluation.valid
    assert "applies to schur/monolithic" in evaluation.diagnostics[0].message


@pytest.mark.parametrize(
    ("composite_boxel", "pointer"),
    [
        (
            {"interface": [{**_LAW, "pair": "default"}, {**_LAW, "bodies": [3, 2]}]},
            "/composite_boxel/interface/1/bodies",
        ),
        (
            {
                "pf": {
                    "model": "smeared_cohesive",
                    "Gc": 0.2,
                    "ell": 1.0,
                    "sigma_n": 60.0,
                    "E": 1.0e5,
                    "yarn_cohesive": _YARN,
                }
            },
            "/composite_boxel/pf/yarn_cohesive",
        ),
        ({"pf": {**_AT1, "ell_axes": [1.0, 1.0, 2.0]}}, "/composite_boxel/pf/ell_axes"),
    ],
    ids=["bodies", "yarn_cohesive", "ell_axes"],
)
def test_a_composite_option_without_a_run_path_is_refused_at_its_field(
    composite_boxel: dict[str, Any], pointer: str
) -> None:
    assert _pointers(_composite_deck(composite_boxel)) == [pointer]


def test_a_split_law_under_finite_strain_is_refused_at_its_field() -> None:
    deck = reference_deck()
    deck["physics"]["mechanics"]["formulation"] = "finite_strain"
    deck["loading"] = {
        "control": "deformation_gradient",
        "components": [
            {"field": f"F_{row}{column}", "value": float(row == column)}
            for row in "xyz"
            for column in "xyz"
        ],
    }
    deck["output"]["fields"] = ["P", "F"]
    evaluation = _evaluate(deck)
    assert evaluation.valid, evaluation.diagnostics

    deck["materials"][1]["PF_model"].update(pf_type="spectral", mechanical_degradation="spectral")
    assert _pointers(deck) == ["/materials/1/PF_model/mechanical_degradation"]


@pytest.mark.parametrize(("device", "precision"), [("cpu", "f64"), ("mps", "f32")])
def test_cufft_on_another_tensor_device_is_refused_at_its_field(
    device: str, precision: str
) -> None:
    deck = reference_deck()
    deck["allow_experimental"] = True
    deck["solver"]["fft"]["backend"] = "cufft"
    deck["optimization"] = {"ti_type": precision, "torch_device": device}

    assert _pointers(deck) == ["/solver/fft/backend"]


@pytest.mark.parametrize(
    ("fft", "device"),
    [
        ({"backend": "cufft"}, "auto"),
        ({"backend": "cufft"}, "cuda"),
        ({"backend": "auto"}, "cpu"),
        ({"backend": "pytorch", "mechanical_backend": "cufft_fields"}, "cpu"),
    ],
)
def test_fft_choices_that_depend_on_the_run_stay_valid(fft: dict[str, str], device: str) -> None:
    deck = reference_deck()
    deck["solver"]["fft"].update(fft)
    deck["optimization"]["torch_device"] = device
    evaluation = _evaluate(deck)

    assert evaluation.valid, evaluation.diagnostics
