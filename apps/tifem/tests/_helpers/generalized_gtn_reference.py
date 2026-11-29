"""Independent spatial return and midpoint frame transport for affine fixtures.

The porous return is ticonstit's NumPy spec oracle. Each material card drives it: elastic
moduli, the hardening law in closed form (ticonstit's ``tests/_helpers/hardening_laws.py``),
its rate floor, strain nucleation, adiabatic heating ``QT/(rho cp)`` and the criterion
(the oracle's Hill48 form, or the independent Yld2004-18p / Yld2011-27p transcriptions).
"""

import importlib.util
import sys
from functools import cache
from pathlib import Path

import numpy as np

_TICONSTIT_TESTS = Path(__file__).resolve().parents[4] / "libs/ticonstit/tests"


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, _TICONSTIT_TESTS / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_reference():
    return _load("_fem_generalized_gtn_oracle", "unit/gtn/test_generalized_gtn_spec_oracle.py")


@cache
def _laws():
    return _load("_fem_hardening_laws", "_helpers/hardening_laws.py")


@cache
def _yld(model):
    relative = {
        "yld2004_18p": "_helpers/oracles/yld2004_reference.py",
        "yld2011_27p": "_helpers/oracles/yld2011_reference.py",
    }[model]
    return _load(f"_fem_{model}_reference", relative)


def _plastic_params(card):
    """The card's hardening parameters as the ticonstit carrier receives them."""
    params = card.Plastic.model_dump(exclude_none=True)
    if card.type == "PowerLawModel":
        params.pop("T_ref", None)
    if card.type == "PowerLawSimp":
        params.setdefault("p0", 1.0e-4)
    return params


def _criterion(oracle, card):
    model, params = card.Criterion.model, card.Criterion.params
    if model == "hill48":
        return {
            "P0": oracle.hill_matrix(*(params[key] for key in "FGHLMN")),
            "P1": np.zeros((6, 6)),
            "b": np.zeros(6),
            "ksd": 0.0,
        }
    ref = _yld(model)
    # The transcription evaluates its own source coefficients; the card must carry them.
    assert params["exponent"] == ref.EXPONENT
    np.testing.assert_array_equal(params["coefficients"], ref.SOURCE_COEFFICIENTS.ravel())

    def fn(sig, _alpha):
        q = ref.equivalent_stress(sig)
        return q, ref.analytical_gradient(sig), ref.analytical_hessian(sig), 0.0, np.zeros(6)

    return {"fn": fn, "ksd": 0.0}


def heat_factor(card):
    """``QT / (rho cp)`` of the card (0 without heating)."""
    physical = card.Physical
    qt = physical.taylor_quinney
    if qt is None:
        qt = card.Thermal.QT_factor if card.Thermal is not None else 0.0
    return 0.0 if qt == 0.0 else qt / (physical.rho * physical.cp)


def material(oracle, card):
    """Oracle material card of a generalized-GTN material card."""
    elastic, porous = card.Elastic, card.GTN
    shear = elastic.E / (2 * (1 + elastic.nu))
    lame = elastic.E * elastic.nu / ((1 + elastic.nu) * (1 - 2 * elastic.nu))
    elasticity = np.eye(6) * 2 * shear
    elasticity[:3, :3] += lame
    laws = _laws()
    params = _plastic_params(card)
    options = card.Behaviour.options or {}
    return oracle.base_material(
        C=elasticity,
        crit=_criterion(oracle, card),
        hardening=laws.from_card(card.type, params),
        floor=laws.default_rate_floor(card.type, params, options.get("rate_floor")),
        ws=1.0,
        q1=porous.q1,
        q2=porous.q2,
        fc=porous.fc,
        ff=porous.ff,
        fNe=porous.f_N,
        sNe=porous.gaussian_width,
        epsN=porous.nucleation_strain,
        fNs=0.0,
        kw=0.0,
        heat=heat_factor(card),
    )


def seed_reference(oracle, card, temperature):
    """Create the stress-free authored GP state; ``chi_max`` is the zero-rate strength."""
    strength = oracle.static_yield(0.0, dict(material(oracle, card), T=temperature))
    return dict(
        oracle.make_hist(
            alpha=0.0,
            f=card.GTN.initial_void_fraction,
            alphadot=0.0,
            chi_max=strength,
            isnuc=0,
        ),
        T=temperature,
    )


def advance_reference(oracle, card, state, old_f, new_f, frame, orientation, dt, *, failure=False):
    """Return end-frame history and its transported frame for the prescribed increment."""
    mat = material(oracle, card)
    delta_gradient = (new_f - old_f) @ np.linalg.inv((new_f + old_f) / 2)
    stretch = (delta_gradient + delta_gradient.T) / 2
    spin = (delta_gradient - delta_gradient.T) / 2
    eye = np.eye(3)
    half = np.linalg.solve(eye - spin / 4, eye + spin / 4)
    mid = half @ frame @ orientation
    rotate = mid.T @ half
    local = {**state, "sig": oracle.to_raw(rotate @ oracle.to_tensor(state["sig"]) @ rotate.T)}
    # The midpoint rate is already in the midpoint frame: only the material rotation applies.
    increment = oracle.to_raw(mid.T @ stretch @ mid)
    if state["material_failed"]:
        returned, info = local, {"status": "already_failed"}
    elif failure:
        returned, info = oracle.step_with_failure(mat, local, increment, dt, probe_max_iter=60)
        assert info["status"] == "physical_failure"
        assert 0 < info["beta"] < 1
    else:
        returned, info = oracle.integrate_step(mat, local, increment, dt)
        assert info["status"] in {"elastic", "plastic"}
    out_rotation = half @ mid
    returned["sig"] = oracle.to_raw(
        out_rotation @ oracle.to_tensor(returned["sig"]) @ out_rotation.T
    )
    return returned, half @ half @ frame, info["status"]


def yld_criterion_card(model):
    """``Criterion`` card of a Yld model with the transcription's source coefficients."""
    ref = _yld(model)
    return {
        "model": model,
        "params": {
            "exponent": float(ref.EXPONENT),
            "coefficients": [float(c) for c in ref.SOURCE_COEFFICIENTS.ravel()],
        },
    }
