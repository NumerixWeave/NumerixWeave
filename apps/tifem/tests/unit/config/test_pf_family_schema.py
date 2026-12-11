"""``PFParams.model`` presets: validation, dumps, and the coefficients each route's law receives.

``at2_miehe`` and ``wu_pfczm`` fix ``xi`` and derive ``m``, ``a1``-``a3``, ``c_alpha`` in
``ticonstit.PFF.normalize_pf_params``; the schema rejects a hand-set coefficient instead of letting
the normaliser drop it, and every builder that reads ``PF_model`` (degraded-elastic, J2 plastic,
power-law, coupled ASB + spall) must hand ``UniPF_Frac`` the preset's coefficients.
"""

from __future__ import annotations

import gc
import json
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from pydantic import ValidationError

from ticonstit.PFF.normalize_pf_params import PFCZMLengthScaleWarning
from tifem.Sim_managers.config.material_traits import is_plain_spall_at2
from tifem.Sim_managers.config.schema import MaterialConfig, PFParams, SimConfig
from tifem.Sim_managers.factories.material_factory import MaterialFactory

E = 210.0e9
NU = 0.3
AT2 = {"model": "at2_miehe", "Gc": 2.7e3, "ell": 1.0e-3}
WU = {"model": "wu_pfczm", "Gc": 2.7e3, "ell": 1.0e-3, "ft": 4.0e8}
# A canonical card stating the coefficients that were the defaults before they became required.
OLD_DEFAULTS = {"model": "canonical", "Gc": 1.0, "ell": 1.0, "xi": 1.0, "a1": 1.0, "a2": 0.0}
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
        ({**OLD_DEFAULTS, "ft": 1.0}, "PFParams.ft requires"),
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


@pytest.mark.parametrize(
    "missing",
    [("xi",), ("a1",), ("a2",), ("xi", "a1", "a2")],
    ids=lambda keys: "-".join(keys),
)
@pytest.mark.parametrize("model_key", [True, False], ids=["canonical", "no_model"])
def test_canonical_card_must_state_its_coefficients(missing, model_key):
    params = dict(OLD_DEFAULTS)
    if not model_key:
        params.pop("model")
    for key in missing:
        params.pop(key)
    with pytest.raises(ValidationError) as caught:
        PFParams(**params)
    message = str(caught.value)
    assert f"does not state {', '.join(missing)}." in message
    assert "coefficient pass-through and does not select a law" in message
    assert "m = 2, a1 = 2, a2 = -0.5, a3 = 0" in message
    for preset in ("at2_miehe", "wu_pfczm", "zhang_spall_pfczm"):
        assert f"model: {preset} is" in message
    assert "smeared_cohesive" not in message  # not a tifem preset


def test_coupled_card_checks_each_driver_for_its_coefficients():
    asb = dict(OLD_DEFAULTS)
    spall = {k: v for k, v in OLD_DEFAULTS.items() if k != "a2"}
    card = _card(
        {"pf_type": "coupled", "params": {"asb": asb, "spall": spall}},
        type="JohnsonCook",
        Plastic=JC_PLASTIC,
    )
    with pytest.raises(ValidationError) as caught:
        MaterialConfig(**card)
    # params is a PFParams | CoupledPFParams union: the coupled member reports the spall driver
    (error,) = [e for e in caught.value.errors() if "does not state" in e["msg"]]
    assert "spall" in error["loc"] and "asb" not in error["loc"]
    assert "does not state a2." in error["msg"]


def test_explicit_canonical_coefficients_reach_the_normaliser_unchanged():
    """Stating the former defaults gives the argpack the default produced (bit for bit)."""
    from ticonstit.PFF.normalize_pf_params import normalize_pf_params

    dumped = PFParams(**OLD_DEFAULTS).model_dump(exclude_none=True)
    dumped.pop("drive", None)
    got = normalize_pf_params(dumped)
    expected = {
        "Gc": 1.0,
        "ell": 1.0,
        "kappa": 1e-8,  # the tifem schema default
        "xi": 1.0,
        "m": 2.0,
        "a1": 1.0,
        "a2": 0.0,
        "a3": 0.0,
        "eta_d": 1e-6,  # the tifem schema default
        "c_alpha": 0.0,
        "dev_degradation_beta": 1.0,
    }
    assert {k: got[k].hex() for k in expected} == {k: v.hex() for k, v in expected.items()}
    assert PFParams(**PFParams(**OLD_DEFAULTS).model_dump()) == PFParams(**OLD_DEFAULTS)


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
        # WU's ell is above l_ch/4; that advisory is tested below
        warnings.simplefilter("ignore", PFCZMLengthScaleWarning)
        SimConfig(**wu)


def _pfczm_warnings(build) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build()
    return [str(w.message) for w in caught if issubclass(w.category, PFCZMLengthScaleWarning)]


def _wu_sim(ell: float, **top) -> dict:
    # l_ch = E Gc/ft^2 = 3.544e-3: floor ell <= 2.256e-3, advisory ell <= 8.86e-4
    card = _card({"pf_type": "spall", "params": {**WU, "ell": ell}})
    raw = _sim_raw(card, solver_approach="history", phi_solver="fista", pf_type="spall")
    return {**raw, **top}


def test_pfczm_floor_is_an_error_naming_the_override():
    with pytest.raises(ValidationError) as caught:
        SimConfig(**_wu_sim(4.0e-3))
    message = str(caught.value)
    assert "material id=0 PF_model.params (model=wu_pfczm, softening=linear)" in message
    assert "a1 = 4 l_ch/(pi ell) = 1.128" in message and "m + a2 + 1/2 = 2" in message
    assert "ell <= 0.002256" in message and "allow_pfczm_nonconvex_onset: true" in message


def test_pfczm_floor_override_warns_once():
    (message,) = _pfczm_warnings(
        lambda: SimConfig(**_wu_sim(4.0e-3, allow_pfczm_nonconvex_onset=True))
    )
    assert message.startswith("material id=0 PF_model.params (model=wu_pfczm, softening=linear)")
    assert "damage jumps from 0" in message
    assert message.endswith("Allowed by allow_pfczm_nonconvex_onset: true.")


def test_pfczm_advisory_above_a_quarter_of_l_ch_and_silence_below():
    (message,) = _pfczm_warnings(lambda: SimConfig(**_wu_sim(1.5e-3)))
    assert "ell is above l_ch/4 = 0.0008859" in message and "0.1 and 0.38 of l_ch" in message
    assert _pfczm_warnings(lambda: SimConfig(**_wu_sim(5.0e-4))) == []


def test_pfczm_floor_reads_the_zhang_volumetric_tangent():
    # K = E/(3(1-2nu)) = 1.75e11 and l_ch = K Gf/ft^2 = 4.725e-4; b = 3.6e-4 gives a1 = 1.67
    zhang = {"model": "zhang_spall_pfczm", "Gf": 2.7e3, "ft": 1.0e9, "b": 3.6e-4}
    params = {"asb": dict(AT2), "spall": {**zhang, "volumetric_tangent": "elastic_bulk"}}
    card = _card(
        {"pf_type": "coupled", "params": params},
        type="JohnsonCook",
        Plastic=JC_PLASTIC,
        Physical={"cp": 460.0},
    )
    raw = _sim_raw(card, solver_approach="history", phi_solver="fista", pf_type="coupled")
    with pytest.raises(
        ValidationError, match=r"PF_model\.params\.spall \(model=zhang_spall_pfczm\)"
    ):
        SimConfig(**raw)
    (message,) = _pfczm_warnings(lambda: SimConfig(**raw, allow_pfczm_nonconvex_onset=True))
    assert "m + a2 + 1/2 = 3.175" in message and "b <= 0.0001895" in message


QUADRATIC = {"m": 2.0, "a1": 2.0, "a2": -0.5, "a3": 0.0}


def _canonical_sim(params: dict, pf_type: str = "spall", **top) -> dict:
    card = _card({"pf_type": pf_type, "params": params})
    raw = _sim_raw(card, solver_approach="history", phi_solver="fista", pf_type=pf_type)
    return {**raw, **top}


def test_canonical_card_below_its_floor_is_an_error_naming_its_law():
    with pytest.raises(ValidationError) as caught:
        SimConfig(**_canonical_sim({**OLD_DEFAULTS, "Gc": 2.7e3, "ell": 1.0e-3}))
    message = str(caught.value)
    assert "material id=0 PF_model.params (model=canonical, xi=1: alpha = d," in message
    assert "a1 = 1 is below m + a2 = 2" in message and "; a3 not set on the card" in message
    assert "m = 2, a1 = 2, a2 = -0.5, a3 = 0" in message
    assert "allow_pfczm_nonconvex_onset: true" in message
    assert "PF-CZM" not in message and "smaller" not in message
    xi2 = {"model": "canonical", "Gc": 2.7e3, "ell": 1.0e-3, "xi": 2.0, **QUADRATIC, "a1": 1.9}
    with pytest.raises(ValidationError, match=r"a1 = 1\.9 is below m \+ a2 \+ 1/2 = 2"):
        SimConfig(**_canonical_sim(xi2))


def test_canonical_override_warns_once():
    raw = _canonical_sim(
        {**OLD_DEFAULTS, "Gc": 2.7e3, "ell": 1.0e-3, "a1": 1.5},
        allow_pfczm_nonconvex_onset=True,
    )
    (message,) = _pfczm_warnings(lambda: SimConfig(**raw))
    assert message.startswith("material id=0 PF_model.params (model=canonical, xi=1")
    assert message.endswith("Allowed by allow_pfczm_nonconvex_onset: true.")


@pytest.mark.parametrize("xi", [0.0, 1.0, 2.0])
def test_admissible_canonical_card_is_silent(xi):
    params = {"model": "canonical", "Gc": 2.7e3, "ell": 1.0e-3, "xi": xi, **QUADRATIC}
    assert _pfczm_warnings(lambda: SimConfig(**_canonical_sim(params))) == []


def test_xi0_canonical_card_has_no_floor_and_a_jumping_path_warns():
    # AT2 crack function: no onset floor, and the a1 = 1, a2 = 0 path does not jump
    default = {**OLD_DEFAULTS, "Gc": 2.7e3, "ell": 1.0e-3, "xi": 0.0}
    assert _pfczm_warnings(lambda: SimConfig(**_canonical_sim(default))) == []
    (message,) = _pfczm_warnings(lambda: SimConfig(**_canonical_sim({**default, "a1": 0.2})))
    assert "xi = 0 has no onset floor" in message and "stops increasing at d = 0.27" in message


def test_coupled_card_names_the_driver_below_its_floor():
    asb = {"model": "canonical", "Gc": 2.7e3, "ell": 1.0e-3, "xi": 1.0, **QUADRATIC}
    spall = {**OLD_DEFAULTS, "Gc": 2.7e3, "ell": 1.0e-3}
    card = _card(
        {"pf_type": "coupled", "params": {"asb": asb, "spall": spall}},
        type="JohnsonCook",
        Plastic=JC_PLASTIC,
        Physical={"cp": 460.0},
    )
    raw = _sim_raw(card, solver_approach="history", phi_solver="fista", pf_type="coupled")
    with pytest.raises(ValidationError) as caught:
        SimConfig(**raw)
    message = str(caught.value)
    assert "PF_model.params.spall (model=canonical" in message
    assert "PF_model.params.asb" not in message


def test_pfczm_override_is_recorded_in_run_metadata(tmp_path):
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    raw = _wu_sim(4.0e-3, allow_pfczm_nonconvex_onset=True)
    raw["output"]["directory"] = str(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PFCZMLengthScaleWarning)
        manager = object.__new__(UnifiedSimManager)
        manager.config = SimConfig(**raw)
    manager.strategy = SimpleNamespace(execute=lambda: None)
    manager.run()
    metadata = json.loads((tmp_path / "run_metadata.json").read_text())
    assert metadata["allow_pfczm_nonconvex_onset"] is True
    assert metadata["experimental_options"] == []


def _hex8_column(h: float, n: int) -> SimpleNamespace:
    """``n`` HEX8 cubes of edge ``h`` stacked along z, as the mesh reader lays them out."""
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    XYZ = np.concatenate([np.column_stack([square, np.full(4, k)]) * h for k in range(n + 1)])
    conn = np.array([[*(4 * k + np.arange(4)), *(4 * k + 4 + np.arange(4))] for k in range(n)])
    entry = {"connectivity": conn, "global_offset": 0}
    return SimpleNamespace(el_type_names=["hex8"], El_dict={"hex8": entry}, XYZnp=XYZ)


def test_pfczm_resolution_warns_when_the_finest_element_exceeds_b_over_5():
    from tifem.Sim_managers.allocation.pfczm_resolution import warn_pfczm_resolution

    cfg = SimConfig(**_wu_sim(5.0e-4))  # ell/5 = 1e-4
    mat_id = np.zeros(2, dtype=np.int32)
    (message,) = _pfczm_warnings(
        lambda: warn_pfczm_resolution(cfg, _hex8_column(2.0e-4, 2), mat_id)
    )
    assert message.startswith("material id=0 PF_model.params: h = 0.0002, the smallest element")
    assert "necessary, not sufficient" in message and "above ell/5 = 0.0001" in message
    assert (
        _pfczm_warnings(lambda: warn_pfczm_resolution(cfg, _hex8_column(1.0e-4, 2), mat_id)) == []
    )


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


def test_materials_on_different_laws_validate_and_keep_their_own_coefficients(taichi_env):
    """One model may mix laws: each material is built with the coefficients of its own card."""
    at1 = {"model": "canonical", "Gc": 2.7e3, "ell": 1.0e-3, "xi": 1.0, **QUADRATIC}
    rational = {**OLD_DEFAULTS, "Gc": 2.7e3, "ell": 1.0e-3}  # a1 = 1: needs the override
    raw = _canonical_sim(at1, allow_pfczm_nonconvex_onset=True)
    raw["materials"].append({**_card({"pf_type": "spall", "params": rational}), "id": 1})
    raw["materials"].append({**_card({"pf_type": "spall", "params": dict(WU)}), "id": 2})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PFCZMLengthScaleWarning)
        cfg = SimConfig(**raw)
    laws = MaterialFactory.create(cfg.materials)
    got = [_params_of(laws[i].PF_Spall) for i in range(3)]
    assert {k: got[0][k] for k in ("xi", "m", "a1", "a2", "a3")} == {"xi": 1.0, **QUADRATIC}
    assert (got[1]["xi"], got[1]["a1"], got[1]["a2"]) == (1.0, 1.0, 0.0)
    for key, value in _wu_expected("linear").items():
        assert got[2][key] == pytest.approx(value, rel=1e-14), key
