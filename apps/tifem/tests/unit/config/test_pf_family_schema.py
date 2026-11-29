"""``PFParams.model`` presets: validation, dumps, and the coefficients each route's law receives.

``at2_miehe`` and ``wu_pfczm`` fix ``xi`` and derive ``m``, ``a1``-``a3``, ``c_alpha`` in
``ticonstit.PFF.normalize_pf_params``; the schema rejects a hand-set coefficient instead of letting
the normaliser drop it, and every builder that reads ``PF_model`` (degraded-elastic, J2 plastic,
power-law, coupled ASB + spall) must hand ``UniPF_Frac`` the preset's coefficients.
"""

from __future__ import annotations

import gc
import math
import warnings

import pytest
import taichi as ti
from pydantic import ValidationError

from tifem.Sim_managers.config.material_traits import is_plain_spall_at2
from tifem.Sim_managers.config.schema import MaterialConfig, PFParams, SimConfig
from tifem.Sim_managers.factories.material_factory import MaterialFactory

E = 210.0e9
NU = 0.3
AT2 = {"model": "at2_miehe", "Gc": 2.7e3, "ell": 1.0e-3}
WU = {"model": "wu_pfczm", "Gc": 2.7e3, "ell": 1.0e-3, "ft": 4.0e8}
JC_PLASTIC = {
    "A": 350.0e6,
    "B": 525.0e6,
    "n": 0.5,
    "C": 0.01,
    "m": 1.0,
    "edot0": 1.0,
    "T_ref": 293.0,
    "T_melt": 1800.0,
}


def _card(pf_model: dict, **extra) -> dict:
    card = {
        "id": 0,
        "regions": [0],
        "type": "Elastic",
        "Elastic": {"E": E, "nu": NU, "rho": 7850.0},
        "PF_model": pf_model,
    }
    card.update(extra)
    return card


@pytest.mark.parametrize(("params", "xi"), [(AT2, 0.0), (WU, 2.0)])
def test_preset_forces_xi_and_dumps_reparse(params, xi):
    p = PFParams(**params)
    assert p.xi == xi
    dumped = p.model_dump(exclude_none=True)
    assert not {"m", "a1", "a2", "a3", "c_alpha"} & dumped.keys()
    assert PFParams(**dumped) == p


def test_zhang_preset_forces_pfczm_xi():
    p = PFParams(model="zhang_spall_pfczm", Gf=1.0, ft=1.0, b=1.0e-3)
    assert p.xi == 2.0
    assert PFParams(**p.model_dump(exclude_none=True)) == p


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({**AT2, "a1": 2.0}, "derives its low-level coefficients; remove: a1"),
        ({**WU, "m": 2.0, "c_alpha": 3.0}, "remove: c_alpha, m"),
        ({**AT2, "xi": 1.0}, "requires xi=0"),
        ({**WU, "xi": 0.0}, "requires xi=2"),
        ({"model": "wu_pfczm", "Gc": 1.0, "ell": 1.0}, "requires: ft"),
        ({"model": "at2_miehe", "Gc": 1.0}, "requires: ell"),
        ({**AT2, "ft": 1.0}, "PFParams.ft requires"),
        ({"model": "canonical", "Gc": 1.0, "ell": 1.0, "ft": 1.0}, "PFParams.ft requires"),
        ({**AT2, "softening": "linear"}, "softening requires model='wu_pfczm'"),
        ({**WU, "b": 1.0e-3}, "does not read b"),
        ({"model": "canonical", "Gc": 1.0, "ell": 1.0, "xi": 0.5}, r"one of \{0, 1, 2\}"),
        ({"model": "canonical", "Gc": 1.0, "ell": 1.0, "xi": 3.0}, "less than or equal to 2"),
        (
            {"model": "zhang_spall_pfczm", "Gf": 1.0, "ft": 1.0, "b": 1.0, "a1": 4.0},
            "remove: a1",
        ),
    ],
)
def test_preset_refusals(params, match):
    with pytest.raises(ValidationError, match=match):
        PFParams(**params)


def test_canonical_keeps_raw_coefficients():
    p = PFParams(
        model="canonical", Gc=1.0, ell=1.0, xi=2.0, m=2.0, a1=7.0, a2=-0.5, c_alpha=math.pi
    )
    dumped = p.model_dump(exclude_none=True)
    assert (dumped["xi"], dumped["a1"], dumped["c_alpha"]) == (2.0, 7.0, math.pi)


@pytest.mark.parametrize("model", ["anisotropic", "field"])
def test_wu_refuses_a_card_without_scalar_young_modulus(model):
    c6 = [[0.0] * 6 for _ in range(6)]
    for i in range(6):
        c6[i][i] = 1.0e11
    card = _card({"pf_type": "spall", "params": dict(WU)})
    card["Elastic"] = {"model": model, "C_voigt": c6, "rho": 7850.0}
    with pytest.raises(ValidationError, match="needs the scalar Young's modulus"):
        MaterialConfig(**card)


def test_wu_inside_coupled_params_is_checked_too():
    card = _card({"pf_type": "coupled", "params": {"asb": dict(AT2), "spall": dict(WU)}})
    card["Elastic"] = {
        "model": "anisotropic",
        "C_voigt": [[1.0e11 * (i == j) for j in range(6)] for i in range(6)],
    }
    card["Physical"] = {"rho": 7850.0}
    with pytest.raises(ValidationError, match="wu_pfczm"):
        MaterialConfig(**card)


def test_at2_miehe_counts_as_plain_spall_at2():
    preset = MaterialConfig(**_card({"pf_type": "spall", "params": {**AT2, "eta_d": 0.0}}))
    canonical = MaterialConfig(
        **_card(
            {
                "pf_type": "spall",
                "params": {
                    "model": "canonical",
                    "Gc": 2.7e3,
                    "ell": 1.0e-3,
                    "xi": 0.0,
                    "m": 2.0,
                    "a1": 2.0,
                    "a2": -0.5,
                    "a3": 0.0,
                    "c_alpha": 2.0,
                    "eta_d": 0.0,
                },
            }
        )
    )
    assert is_plain_spall_at2(preset) and is_plain_spall_at2(canonical)
    assert not is_plain_spall_at2(
        MaterialConfig(**_card({"pf_type": "spall", "params": {**WU, "eta_d": 0.0}}))
    )


def _sim_raw(card: dict, *, solver_approach: str, phi_solver: str, pf_type: str) -> dict:
    return {
        "name": "pf_family",
        "mesh": {"file": "unused.inp", "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {"enabled": True, "formulation": "small_strain"},
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": pf_type,
                "solver_approach": solver_approach,
            },
        },
        "materials": [card],
        "boundary_conditions": {"dirichlet": []},
        "solver": {
            "time": {"total": 1.0, "dt": 0.1},
            "mechanical": {"type": "newton_krylov"},
            "damage": {"type": "staggered_iteration", "phi_solver": {"type": phi_solver}},
        },
        "output": {"directory": "unused"},
    }


def test_history_cg_warning_names_wu_and_spares_at2():
    wu = _sim_raw(
        _card({"pf_type": "spall", "params": dict(WU)}),
        solver_approach="history",
        phi_solver="cg",
        pf_type="spall",
    )
    with pytest.warns(UserWarning, match=r"model=wu_pfczm, xi=2.*phi_solver.type='fista'"):
        SimConfig(**wu)
    at2 = _sim_raw(
        _card({"pf_type": "spall", "params": dict(AT2)}),
        solver_approach="history",
        phi_solver="cg",
        pf_type="spall",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        SimConfig(**at2)
    wu["solver"]["damage"]["phi_solver"]["type"] = "fista"
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        SimConfig(**wu)


@pytest.fixture(scope="module")
def taichi_env():
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu, offline_cache=False, log_level=ti.WARN)
    yield
    gc.collect()  # see lesson L507
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False, log_level=ti.WARN)


def _params_of(model) -> dict:
    p = model.Params
    return {k: float(getattr(p, k)) for k in ("xi", "m", "a1", "a2", "a3", "c_alpha", "kappa")}


_AT2_EXPECTED = {"xi": 0.0, "m": 2.0, "a1": 2.0, "a2": -0.5, "a3": 0.0, "c_alpha": 2.0}


def _wu_expected(softening: str) -> dict:
    m, a2, a3 = {
        "linear": (2.0, -0.5, 0.0),
        "exponential": (2.5, 2.0 ** (5.0 / 3.0) - 3.0, 0.0),
        "cornelissen": (2.0, 1.3868, 0.6567),
    }[softening]
    a1 = 4.0 * E * WU["Gc"] / (math.pi * WU["ell"] * WU["ft"] ** 2)
    return {"xi": 2.0, "m": m, "a1": a1, "a2": a2, "a3": a3, "c_alpha": math.pi}


@pytest.mark.parametrize(
    "extra",
    [
        {"type": "Elastic"},
        {"type": "JohnsonCook", "Plastic": JC_PLASTIC},
        {"type": "PowerLawSimp", "Plastic": {"sigma0": 3.0e8, "K": 1.0e8, "n": 0.2}},
    ],
    ids=["elastic", "johnson_cook", "power_law"],
)
@pytest.mark.parametrize("pf_type", ["asb", "spall"])
@pytest.mark.parametrize("softening", ["linear", "exponential", "cornelissen"])
def test_builders_receive_preset_coefficients(taichi_env, extra, pf_type, softening):
    card = _card({"pf_type": pf_type, "params": {**WU, "softening": softening}}, **extra)
    card["Thermal"] = {"specific_heat": 460.0, "QT_factor": 0.9}
    law = MaterialFactory.create([MaterialConfig(**card)])[0]
    pf = law.PF_ASB if pf_type == "asb" else law.PF_Spall
    got = _params_of(pf)
    for key, value in _wu_expected(softening).items():
        assert got[key] == pytest.approx(value, rel=1e-14), key

    card = _card({"pf_type": pf_type, "params": dict(AT2)}, **extra)
    card["Thermal"] = {"specific_heat": 460.0, "QT_factor": 0.9}
    law = MaterialFactory.create([MaterialConfig(**card)])[0]
    pf = law.PF_ASB if pf_type == "asb" else law.PF_Spall
    got = _params_of(pf)
    assert {k: got[k] for k in _AT2_EXPECTED} == _AT2_EXPECTED


def test_coupled_card_mixes_presets(taichi_env):
    card = _card(
        {"pf_type": "coupled", "params": {"asb": dict(AT2), "spall": dict(WU)}},
        type="JohnsonCook",
        Plastic=JC_PLASTIC,
    )
    card["Thermal"] = {"specific_heat": 460.0, "QT_factor": 0.9}
    law = MaterialFactory.create([MaterialConfig(**card)])[0]
    asb, spall = _params_of(law.PF_ASB), _params_of(law.PF_Spall)
    assert {k: asb[k] for k in _AT2_EXPECTED} == _AT2_EXPECTED
    for key, value in _wu_expected("linear").items():
        assert spall[key] == pytest.approx(value, rel=1e-14), key
