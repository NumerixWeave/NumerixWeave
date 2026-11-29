"""``Behaviour: GeneralizedAnisotropicGTN`` builds the registered spatial-porous brick
for every shipping criterion; without it the legacy optimized GTN model is built."""

import gc
import importlib.util
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from _helpers.oracles import nixon_reference as nix
from _helpers.oracles import yld2004_reference as y04
from _helpers.oracles import yld2011_reference as y11

from ticonstit.Mat_Obj_builder import build_material

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


def material(criterion=None, mode="implicit", pf=None):
    config = {
        "id": "porous",
        "type": "VoceHardening",
        "Elastic": {"E": 200e3, "nu": 0.3, "rho": 7800.0},
        "Thermal": {"alpha": 0.0},
        "Plastic": {
            "sigma0": 300.0,
            "Q_inf": 200.0,
            "b": 6.0,
            "edot0": 1e-3,
            "m": 0.02,
            "alpha": 0.0002,
            "T_ref": 293.0,
        },
        "GTN": {"q1": 1.5, "q2": 1.0, "fc": 0.1, "ff": 0.3, "f_N": 0.0},
        "Behaviour": {
            "model": "GeneralizedAnisotropicGTN",
            "options": {"mode": mode, "rate_floor": 1e-7},
        },
        "Criterion": criterion or {"model": "j2"},
    }
    if pf is not None:
        config["PF_model"] = pf
    return config


@pytest.fixture(autouse=True)
def runtime():
    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        **_TI_CACHE,
        cfg_optimization=False,
        advanced_optimization=False,
    )
    yield
    gc.collect()
    ti.reset()


@pytest.mark.parametrize("mode", ["implicit", "explicit"])
def test_explicit_generalized_selector_builds_registered_spatial_porous_brick(mode):
    built = build_material(material(mode=mode))
    assert built.mode == mode
    assert built.contract == "SpatialPorousBehaviour_v1"
    assert built.criterion.name == "j2"
    assert built.ff == 0.3
    assert built.StressModel.elastic is built.elastic
    assert built.StressModel.plastic is built.hardening.carrier
    assert pytest.approx(200e3 / 1.2) == built.StressModel.elastic.K
    assert built.StressModel.elastic.mu == pytest.approx(200e3 / 2.6)
    assert built.StressModel.elastic.rho == 7800.0
    np.testing.assert_allclose(built.core.C_raw_host[3:, 3:], np.eye(3) * 200e3 / 1.3)


_ROOT = Path(__file__).resolve().parents[5]


def load_reference(name, relative):
    spec = importlib.util.spec_from_file_location(name, _ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Independent NumPy porous-plasticity oracle (shared with the unit/gtn suite).
orc = load_reference(
    "_registered_porous_oracle", "libs/ticonstit/tests/unit/gtn/test_generalized_gtn_spec_oracle.py"
)
_ORIGINAL_CRITERION = orc.criterion
HILL = dict(zip(("F", "G", "H", "L", "M", "N"), (0.4, 0.55, 0.5, 1.4, 1.6, 1.5), strict=True))
NIXON = dict(
    peeq_knots=tuple(nix.MATERIAL["peeq_knots"]),
    **dict(
        zip(
            ("a2_values", "a3_values", "a4_values", "c_values"),
            map(tuple, nix.MATERIAL["coefficient_values"]),
            strict=True,
        )
    ),
    **dict(zip(("a1", "a5", "a6"), nix.MATERIAL["a1_a5_a6"], strict=True)),
)
CARDS = {
    "j2": {"model": "j2"},
    "hill48": {"model": "hill48", "params": HILL},
    "yld2004_18p": {
        "model": "yld2004_18p",
        "params": {"exponent": y04.EXPONENT, "coefficients": tuple(y04.SOURCE_COEFFICIENTS.flat)},
    },
    "yld2011_27p": {
        "model": "yld2011_27p",
        "params": {"exponent": y11.EXPONENT, "coefficients": tuple(y11.SOURCE_COEFFICIENTS.flat)},
    },
    "nixon_j2j3": {"model": "nixon_j2j3", "params": NIXON},
}


@pytest.mark.parametrize("name", CARDS)
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_shipping_criteria_are_constructed_with_their_parameter_row(name, dtype):
    if name == "j2" and dtype == ti.f32:
        with pytest.raises(ValueError, match=r"only ti\.f64"):
            build_material(material(CARDS[name]), ti_type=dtype)
        return
    built = build_material(material(CARDS[name]), ti_type=dtype)
    assert built.criterion.name == name
    assert built.float_ti == dtype and built.core.float_ti == dtype
    # Hill48 and Yld carry their row; J2 and Nixon keep the scalar placeholder.
    expected_row = getattr(built.criterion, "param_row", 0.0)
    assert built.criterion_params == expected_row
    if name != "j2":
        assert built.criterion.float_ti == dtype
    assert built.hardening.float_ti == dtype
    assert built.state_fields == (
        "alpha",
        "f",
        "alphadot",
        "T",
        "W",
        "chi_max",
        "isnuc",
        "material_failed",
    )


def test_adiabatic_heat_factor_is_baked_from_thermal_and_density():
    assert build_material(material()).heat_factor == 0.0
    config = material(mode="explicit")
    config["Thermal"] = {"QT_factor": 0.9, "specific_heat": 450.0}
    built = build_material(config)
    assert built.heat_factor == pytest.approx(0.9 / (7800.0 * 450.0), rel=1e-15)
    config["Thermal"] = {"QT_factor": 0.9}
    with pytest.raises(ValueError, match="specific heat"):
        build_material(config)
    config["Thermal"] = {"QT_factor": 0.9, "specific_heat": 450.0}
    config["GTN"]["stress_nucleation"] = {"f_N": 0.01, "s_N": 80.0, "sig_N": 600.0}
    with pytest.raises(ValueError, match="stress nucleation cannot be combined"):
        build_material(config)


def test_default_material_still_builds_legacy_optimized_GTN():
    from ticonstit.GTN_Uni import constitutive_model

    config = material()
    config.pop("Behaviour")
    assert isinstance(build_material(config), constitutive_model)
    config["Behaviour"] = {"model": None, "options": None}
    assert isinstance(build_material(config), constitutive_model)


def test_registry_contract_is_load_bearing(monkeypatch):
    from ticonstit import registry

    real_get = registry.get

    def poisoned(kind, name):
        spec = real_get(kind, name)
        return (
            replace(spec, contract="EVPBehaviour_v1")
            if name == "GeneralizedAnisotropicGTN"
            else spec
        )

    monkeypatch.setattr(registry, "get", poisoned)
    with pytest.raises(ValueError, match="SpatialPorousBehaviour_v1"):
        build_material(material())


@pytest.mark.parametrize(
    "which",
    [
        "unknownbehaviour",
        "unknownoption",
        "unknownparam",
        "duplicateparam",
        "badq3",
        "badfloor",
        "palette",
        "pergp",
        "EOS",
        "shear",
        "rate_tangent",
        "criterion",
        "stresswidth",
    ],
)
def test_invalid_or_unhonored_configuration_fails_loud(which):
    config = material()
    options = config["Behaviour"]["options"]
    if which == "unknownbehaviour":
        config["Behaviour"]["model"] = "MissingPorousBrick"
    elif which == "unknownoption":
        options["silent_parameter"] = 1
    elif which == "unknownparam":
        options["gtn_parameters"] = {"unknown": 1}
    elif which == "duplicateparam":
        options["gtn_parameters"] = {"q1": 1.2}
    elif which == "badq3":
        config["GTN"]["q3"] = 1
    elif which == "badfloor":
        options["rate_floor"] = True
    elif which == "palette":
        config["GTN"]["palette"] = {"groups": [{}]}
    elif which == "pergp":
        config["GTN"]["per_gp_f_N_strain"] = True
    elif which == "EOS":
        config["EOS"] = {"type": "dummy"}
    elif which == "shear":
        config["GTN"]["shear"] = {"k_w": 1}
    elif which == "rate_tangent":
        config["GTN"]["update_flag"] = "rate_tangent"
    elif which == "criterion":
        config["Criterion"] = {"model": "tresca"}
    else:
        options["gtn_parameters"] = {"f_N_stress": 0.01, "s_N_stress": 0.0, "sig_N": 300}
    with pytest.raises((ValueError, TypeError, KeyError)):
        build_material(config)


def test_generalized_card_data_and_existing_PF_builder_are_reused(monkeypatch):
    import ticonstit.Mat_Obj_builder as builder

    real = builder._build_pf_models
    captured = []

    def observe(*args, **kwargs):
        models = real(*args, **kwargs)
        captured.append(models)
        return models

    monkeypatch.setattr(builder, "_build_pf_models", observe)
    pfparams = {
        "Gc": 2700.0,
        "ell": 0.01,
        "kappa": 1e-4,
        "xi": 1.0,
        "m": 2.0,
        "a1": 1.0,
        "a2": 0.0,
        "a3": 0.0,
        "eta_d": 0.0,
    }
    config = material(
        pf={"pf_type": "coupled", "params": {"asb": pfparams, "spall": dict(pfparams, a1=2.0)}}
    )
    config["GTN"].update(f_N=0.003, s_N=0.12, eps_N=0.2)
    config["Behaviour"]["options"].update(
        pf_combined=True,
        gtn_parameters={
            "fstar_fail": 0.55,
            "f_N_stress": 0.002,
            "s_N_stress": 80.0,
            "sig_N": 300.0,
            "k_w": 0.4,
        },
    )
    built = build_material(config)
    assert len(captured) == 1
    assert built.coupling.pf_asb is captured[0][0] and built.coupling.pf_spall is captured[0][1]
    assert built.coupling.combined
    assert built.params.fstar_fail == 0.55 and built.params.k_w == 0.4
    assert built.params.f_N_strain == 0.003 and built.params.f_N_stress == 0.002
    assert built.params.s_N_strain == 0.12 and built.params.eps_N == 0.2
    assert config["GTN"]["f_N"] == 0.003


@pytest.mark.parametrize(
    "card, override",
    [
        ({}, {"f_N_strain": 0.01}),
        ({"gaussian_width": 0.2}, {"s_N_strain": 0.1}),
        ({"nucleation_strain": 0.25}, {"eps_N": 0.3}),
        ({"stress_nucleation": {"f_N": 0.01, "s_N": 80.0, "sig_N": 600.0}}, {"sig_N": 650.0}),
    ],
)
def test_gtn_parameters_cannot_override_card_nucleation(card, override):
    config = material()
    config["GTN"].update(card)
    config["Behaviour"]["options"]["gtn_parameters"] = override
    with pytest.raises(ValueError, match="would override values set in the GTN card"):
        build_material(config)


@ti.kernel
def registered_update(
    behaviour: ti.template(),
    deps: ti.types.ndarray(dtype=ti.f64, ndim=1),
    states: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
    flags: ti.types.ndarray(dtype=ti.i32, ndim=1),
):
    state = behaviour.state_type(
        alpha=states[0],
        f=states[1],
        alphadot=states[2],
        T=states[3],
        W=states[4],
        chi_max=states[5],
        isnuc=ti.cast(states[6], ti.i32),
        material_failed=ti.cast(states[7], ti.i32),
    )
    row, payload = behaviour.gather()
    result = behaviour.update(
        ti.Vector.zero(ti.f64, 6),
        ti.Vector([deps[k] for k in range(6)]),
        state,
        1.0,
        0.0,
        0.0,
        1.0,
        payload,
        row,
        ti.Matrix.identity(ti.f64, 3),
    )
    for k in ti.static(range(6)):
        out[k] = result.sigma_pre[k]
    out[6], out[7], out[8] = result.mechanical.alpha, result.mechanical.f, result.mechanical.W
    flags[0], flags[1], flags[2] = (
        result.mechanical.converged,
        result.mechanical.status,
        result.mechanical.knot_landings,
    )


def oracle_criterion(sig, alpha, crit):
    name = crit["name"]
    if name in ("j2", "hill48"):
        return _ORIGINAL_CRITERION(sig, alpha, crit)
    if name in ("yld2004_18p", "yld2011_27p"):
        ref = y04 if name == "yld2004_18p" else y11
        return (
            ref.equivalent_stress(sig),
            ref.analytical_gradient(sig),
            ref.analytical_hessian(sig),
            0.0,
            np.zeros(6),
        )
    hs = 1e-3
    H = np.column_stack(
        [
            (
                nix.gradient(sig + hs * np.eye(6)[k], alpha)
                - nix.gradient(sig - hs * np.eye(6)[k], alpha)
            )
            / (2 * hs)
            for k in range(6)
        ]
    )
    ha = 1e-6
    na = (nix.gradient(sig, alpha + ha) - nix.gradient(sig, alpha - ha)) / (2 * ha)
    return (
        nix.equivalent_stress(sig, alpha),
        nix.gradient(sig, alpha),
        H,
        nix.derivative_peeq(sig, alpha),
        na,
    )


@pytest.mark.parametrize("name", CARDS)
def test_real_registered_shipping_criterion_plastic_root_against_independent_oracle(name):
    config = material(CARDS[name])
    config["Plastic"].update(Q_inf=0.0, m=0.0, alpha=0.0)
    config["Behaviour"]["options"].update(max_iter=60, rel_tol=1e-11, abs_tol=1e-11)
    built = build_material(config)
    # Independent isotropic fourth-order elasticity in raw tensor coordinates.
    E, nu = 200e3, 0.3
    mu = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    C = np.diag([2 * mu] * 6)
    C[:3, :3] += lam
    P = orc.hill_matrix(*((0.5, 0.5, 0.5, 1.5, 1.5, 1.5) if name == "j2" else tuple(HILL.values())))
    crit = {"name": name, "P0": P, "P1": np.zeros((6, 6)), "b": np.zeros(6), "ksd": 0.0}
    mat = orc.base_material(
        C=C, crit=crit, S0=300.0, h=0.0, m=0.0, fNe=0.0, fNs=0.0, kw=0.0, ws=1.0, fc=0.1, ff=0.3
    )
    hist = orc.make_hist(alpha=0.07, f=0.02, alphadot=0.0, isnuc=0, chi_max=300.0)
    deps = np.array([0.004, -0.001, 0.0015, 0.0012, 0.0006, -0.0008])
    states = np.array([hist[k] for k in built.state_fields])
    out, flags = np.zeros(9), np.zeros(3, np.int32)
    registered_update(built, deps, states, out, flags)
    assert flags[0] == 1 and flags[1] == 1, flags
    old = orc.criterion
    orc.criterion = oracle_criterion
    try:
        new, ref = orc.integrate_step(mat, hist, deps, 1.0, newton_tol=1e-11)
    finally:
        orc.criterion = old
    assert ref["status"] == "plastic"
    relative = float(np.max(abs(out[:6] - new["sig"])) / np.max(abs(new["sig"])))
    assert relative < 2e-7
    np.testing.assert_allclose(out[6:9], [new["alpha"], new["f"], new["W"]], rtol=2e-7, atol=1e-10)


@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_anisotropic_elasticity_is_lifted_once_and_kept_unrotated(dtype):
    C = np.diag([230e3, 190e3, 210e3, 70e3, 60e3, 80e3])
    C[:3, :3] += 30e3
    config = material(CARDS["hill48"])
    config["Elastic"] = {
        "model": "anisotropic",
        "C_voigt": C.tolist(),
        "R": np.eye(3).tolist(),
        "rho": 7800.0,
    }
    built = build_material(config, ti_type=dtype)
    # Raw operator from a fourth-order tensor: shear contractions count both
    # ordered components; the configured Pattern-1 coefficients stay unrotated.
    expected = C @ np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    np.testing.assert_array_equal(built.core.C_raw_host, expected)
    np.testing.assert_array_equal(built.elastic.C_tensor_np, C)
    assert built.StressModel.elastic is built.elastic
    angle = 0.31
    config["Elastic"]["R"] = [
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ]
    with pytest.raises(ValueError, match="orientation"):
        build_material(config, ti_type=dtype)


def test_malformed_registered_constructor_is_rejected(monkeypatch):
    from ticonstit import registry
    from ticonstit.bricks.generalized_gtn_behaviour import GeneralizedAnisotropicGTNBehaviour

    class Malformed:
        compatibility = GeneralizedAnisotropicGTNBehaviour.compatibility

        def __init__(self):
            pass

    real_get = registry.get

    def malformed(kind, name):
        spec = real_get(kind, name)
        return replace(spec, cls=Malformed) if name == "GeneralizedAnisotropicGTN" else spec

    monkeypatch.setattr(registry, "get", malformed)
    with pytest.raises(TypeError, match="constructor"):
        build_material(material())
