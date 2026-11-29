"""Thermal expansion driven by the adiabatic Gauss-point temperature (thermal PDE off).

Without ``physics.thermal`` the rate-form plastic routes heat ``El_Temp`` by plastic work in
the return map. The eigenstrain reads the COMMITTED value ``El_Temp0`` (the heating accepted up
to the end of the previous step), never the current iterate, so the expansion of step ``n`` is
``alpha (T_{n-1} - T_sf)``: a one-step lag. The references below are independent NumPy return
maps that integrate exactly that lagged scheme.

The card is perfectly plastic and insensitive to rate and temperature (Johnson-Cook with
``B = C = 0`` and ``T_ref`` above every temperature reached), so the radial return is exact in
one Newton step and the heating per step is ``chi A dp / (rho c_p)``. A small specific heat
makes the heating, and so the thermal stress, large.

- Laterally clamped bar pulled axially (uniaxial strain, every node prescribed): the deviator
  sits on the yield surface, so the expansion only shifts the pressure, by
  ``-3 K alpha (T_{n-1} - T_sf)`` of the previous step's committed temperature. Small strain
  (quasi-static and implicit dynamic), corotational TL, and a two-card grouped bar with an
  owner-swap check.
- Free bar pulled axially (uniaxial stress): the axial stress stays at the yield stress; the
  expansion appears as strain and feeds back into the plastic flow and the heating.
- Refining the step: the lagged result converges to the un-lagged one (expansion at the
  end-of-step temperature) at first order.
- With no eigenstrain listed the runs are bitwise those with the switch on and a zero
  coefficient.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb

from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

RTOL = 1e-10
T_INIT = 300.0
CARD = {
    "young": 2.0e11,
    "nu": 0.3,
    "A": 1.5e8,
    "alpha": 1.2e-5,
    "cp": 4.6,
    "chi": 0.9,
    "t_sf": 290.0,
}
E_STEP, N = 2.0e-3, 4


def _card(mid=0, c=CARD, *, alpha=None, eigen=True):
    plastic = {
        "A": c["A"],
        "B": 0.0,
        "n": 1.0,
        "C": 0.0,
        "m": 1.0,
        "edot0": 1.0,
        "T_ref": 3000.0,
        "T_melt": 4000.0,
    }
    thermal = {
        "thermal_expansion": c["alpha"] if alpha is None else alpha,
        "specific_heat": c["cp"],
        "conductivity": eb.K_TH,
        "QT_factor": c["chi"],
    }
    if eigen and thermal["thermal_expansion"] != 0.0:
        thermal["stress_free_temperature"] = c["t_sf"]
    return {
        "id": mid,
        "regions": [mid],
        "type": "JohnsonCook",
        "Elastic": {"E": c["young"], "nu": c["nu"], "rho": eb.RHO},
        "Plastic": plastic,
        "Thermal": thermal,
    }


def _raw(
    tmp_path,
    cards,
    owners,
    bcs,
    *,
    formulation="small_strain",
    analysis="quasi_static",
    steps=N,
    eigenstrains=("thermal",),
):
    mesh = eb.write_bar(tmp_path / "bar.inp", owners, node_sets=True)
    solver = {
        "time": {"total": float(steps), "dt": 1.0},
        "mechanical": {
            "type": "newton_krylov",
            "linear_solver": "cg",
            "preconditioner": "diagonal",
            "rtol": 1e-12,
            "atol": 1e-6,
            "maxiter": 50,
        },
    }
    if analysis == "implicit_dynamic":
        solver["time"]["integrator"] = {"type": "newmark_average_accel"}
    physics = {
        "mechanics": {"enabled": True, "formulation": formulation, "analysis_type": analysis},
        "thermal": {"enabled": False, "initial_temperature": T_INIT},
    }
    if eigenstrains:
        physics["mechanics"]["eigenstrains"] = list(eigenstrains)
    return {
        "name": "adiabatic_bar",
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3, "integration": "full"},
        "physics": physics,
        "materials": cards,
        "boundary_conditions": {"dirichlet": bcs},
        "solver": solver,
        "output": {"directory": str(tmp_path / "out"), "frequency": 10_000, "fields": ["stress"]},
    }


def _uniaxial_strain_bcs(nx, steps=N, e_step=E_STEP):
    Fs = [np.diag([1.0 + e_step * k, 1.0, 1.0]) for k in range(steps + 1)]
    return eb.motion_dirichlet(nx, range(steps + 1), Fs)


def _hooke(eps, c):
    lam = c["young"] * c["nu"] / ((1 + c["nu"]) * (1 - 2 * c["nu"]))
    mu = c["young"] / (2 * (1 + c["nu"]))
    return lam * np.trace(eps) * np.eye(3) + 2.0 * mu * eps


def _uniaxial_strain_reference(c, axial_increments, *, lagged=True):
    """J2 perfect plasticity, prescribed ``d eps = diag(de, 0, 0)`` per step, adiabatic heating.

    ``lagged``: the expansion of a step uses the temperature committed at the end of the
    previous step (the scheme under test); otherwise the end-of-step temperature (the deviator
    and the heating do not depend on the expansion here, so that is explicit too).
    Returns ``(sigma, peeq, T_end, T_driving)`` after the last step.
    """
    mu = c["young"] / (2 * (1 + c["nu"]))
    sigma, p, T, theta = np.zeros((3, 3)), 0.0, T_INIT, 0.0
    T_drive = T_INIT
    for de in axial_increments:
        T_drive = T
        trial = sigma + _hooke(np.diag([de, 0.0, 0.0]), c)
        s = trial - np.trace(trial) / 3.0 * np.eye(3)
        q = np.sqrt(1.5 * np.sum(s * s))
        dp = 0.0
        if q > c["A"]:
            dp = (q - c["A"]) / (3.0 * mu)
            s = s * c["A"] / q
        trial = s + np.trace(trial) / 3.0 * np.eye(3)
        vm = np.sqrt(1.5 * np.sum(s * s))
        T = T + c["chi"] * dp * vm / (eb.RHO * c["cp"])
        p += dp
        if not lagged:
            T_drive = T
        theta_new = c["alpha"] * (T_drive - c["t_sf"])
        trial = trial - _hooke((theta_new - theta) * np.eye(3), c)
        theta = theta_new
        sigma = trial
    return eb.voigt(sigma), p, T, T_drive


def _small_strain_increments(steps=N, e_step=E_STEP):
    return [e_step] * steps


def _tl_increments(steps=N, e_step=E_STEP):
    """Rate the corotational route integrates: ``2 (l1 - l0) / (l1 + l0)`` per step."""
    stretch = 1.0 + e_step * np.arange(steps + 1)
    return list(2.0 * np.diff(stretch) / (stretch[1:] + stretch[:-1]))


def _scale(c=CARD):
    return c["A"]


@pytest.mark.parametrize(
    ("formulation", "analysis"),
    [
        ("small_strain", "quasi_static"),
        ("small_strain", "implicit_dynamic"),
        ("total_lagrangian", "quasi_static"),
    ],
)
def test_laterally_clamped_bar_against_the_lagged_reference(tmp_path, formulation, analysis):
    raw = _raw(
        tmp_path,
        [_card()],
        (0,),
        _uniaxial_strain_bcs(1),
        formulation=formulation,
        analysis=analysis,
    )
    mgr = eb.run(raw)
    increments = _small_strain_increments() if formulation == "small_strain" else _tl_increments()
    ref, peeq, T_end, T_drive = _uniaxial_strain_reference(CARD, increments)
    stress = mgr.fields.to_original_numpy("Stress")
    np.testing.assert_allclose(
        stress, np.broadcast_to(ref, stress.shape), rtol=RTOL, atol=RTOL * _scale()
    )
    np.testing.assert_allclose(mgr.fields.to_original_numpy("PEEQ"), peeq, rtol=1e-9)
    np.testing.assert_allclose(mgr.fields.to_original_numpy("El_Temp0"), T_end, rtol=1e-13)
    # The expansion of the last step used the previous step's committed temperature.
    np.testing.assert_allclose(mgr.fields.to_original_numpy("EigTemp0"), T_drive, rtol=1e-13)
    assert T_end - T_drive > 1.0
    # The thermal contribution is the pressure shift -3 K alpha (T_{N-1} - T_sf).
    no_eig, *_ = _uniaxial_strain_reference(dict(CARD, alpha=0.0), increments)
    bulk = CARD["young"] / (3.0 * (1.0 - 2.0 * CARD["nu"]))
    shift = -3.0 * bulk * CARD["alpha"] * (T_drive - CARD["t_sf"])
    assert abs(shift) > 0.05 * CARD["A"]
    np.testing.assert_allclose(
        stress[0, 0] - no_eig, [shift] * 3 + [0.0] * 3, rtol=1e-8, atol=1e-8 * abs(shift)
    )


GROUPED = {
    7: CARD,
    101: {
        "young": 7.0e10,
        "nu": 0.33,
        "A": 0.9e8,
        "alpha": 2.3e-5,
        "cp": 3.0,
        "chi": 0.8,
        "t_sf": 320.0,
    },
}
OWNERS = (7, 101, 7)


def test_grouped_laterally_clamped_bar_reads_each_owner(tmp_path):
    cards = [_card(mid, c) for mid, c in GROUPED.items()]
    mgr = eb.run(_raw(tmp_path, cards, OWNERS, _uniaxial_strain_bcs(len(OWNERS))))
    assert isinstance(mgr.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    refs = {
        mid: _uniaxial_strain_reference(c, _small_strain_increments()) for mid, c in GROUPED.items()
    }
    stress = mgr.fields.to_original_numpy("Stress")
    eig_temp = mgr.fields.to_original_numpy("EigTemp0")
    swap = {7: 101, 101: 7}
    for e, owner in enumerate(OWNERS):
        ref, _p, _T, T_drive = refs[owner]
        np.testing.assert_allclose(
            stress[e], np.broadcast_to(ref, stress[e].shape), rtol=RTOL, atol=RTOL * _scale()
        )
        np.testing.assert_allclose(eig_temp[e], T_drive, rtol=1e-13)
        other = refs[swap[owner]][0]
        assert not np.allclose(stress[e], np.broadcast_to(other, stress[e].shape), rtol=1e-6)


def _uniaxial_stress_reference(c, axial_strains):
    """1-D uniaxial stress, perfect plasticity, lagged expansion: ``(sigma, eps_lateral, T)``."""
    sigma, eps_p, p, T, theta, e_prev = 0.0, 0.0, 0.0, T_INIT, 0.0, 0.0
    for e in axial_strains:
        theta = c["alpha"] * (T - c["t_sf"])  # committed temperature of the previous step
        trial = c["young"] * (e - theta - eps_p)
        if abs(trial) > c["A"]:
            dp = (abs(trial) - c["A"]) / c["young"]
            eps_p += np.sign(trial) * dp
            p += dp
            trial = np.sign(trial) * c["A"]
            T += c["chi"] * dp * c["A"] / (eb.RHO * c["cp"])
        sigma = trial
        e_prev = e
    lateral = -c["nu"] * sigma / c["young"] - 0.5 * eps_p + theta
    return sigma, lateral, T, e_prev, theta


def test_free_bar_keeps_its_stress_and_takes_the_lagged_expansion_as_strain(tmp_path):
    e_end = E_STEP * N
    ramp = {"type": "ramp", "start": 0.0, "end": e_end, "t_start": 0.0, "t_end": float(N)}
    bcs = [
        *eb.dirichlet("free", 1),
        {"field": "displacement", "region": "x1", "components": ["x"], "value": ramp},
    ]
    mgr = eb.run(_raw(tmp_path, [_card()], (0,), bcs))
    sigma, lateral, T_end, e_last, theta = _uniaxial_stress_reference(
        CARD, E_STEP * np.arange(1, N + 1)
    )
    stress = mgr.fields.to_original_numpy("Stress")
    expected = np.array([sigma, 0.0, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(
        stress, np.broadcast_to(expected, stress.shape), rtol=RTOL, atol=RTOL * _scale()
    )
    strain = mgr.fields.to_original_numpy("Strain")
    np.testing.assert_allclose(strain[..., 0], e_last, rtol=1e-12)
    np.testing.assert_allclose(strain[..., 1], lateral, rtol=1e-9)
    np.testing.assert_allclose(strain[..., 2], lateral, rtol=1e-9)
    # Plastic flow is isochoric: the volume change beyond the elastic one is 3 theta.
    vol = strain[..., :3].sum(axis=-1) - (1 - 2 * CARD["nu"]) * sigma / CARD["young"]
    np.testing.assert_allclose(vol, 3.0 * theta, rtol=1e-8)
    assert theta > 1e-5
    np.testing.assert_allclose(mgr.fields.to_original_numpy("El_Temp0"), T_end, rtol=1e-13)


def test_refining_the_step_converges_to_the_unlagged_expansion_at_first_order(tmp_path):
    errors = {}
    for steps in (N, 2 * N):
        e_step = E_STEP * N / steps
        raw = _raw(
            tmp_path / str(steps),
            [_card()],
            (0,),
            _uniaxial_strain_bcs(1, steps, e_step),
            steps=steps,
        )
        stress = eb.run(raw).fields.to_original_numpy("Stress")
        increments = _small_strain_increments(steps, e_step)
        lagged, *_ = _uniaxial_strain_reference(CARD, increments)
        unlagged, *_ = _uniaxial_strain_reference(CARD, increments, lagged=False)
        np.testing.assert_allclose(
            stress, np.broadcast_to(lagged, stress.shape), rtol=RTOL, atol=RTOL * _scale()
        )
        errors[steps] = np.abs(stress[0, 0] - unlagged).max()
    assert errors[N] > 1e-3 * CARD["A"]
    np.testing.assert_allclose(errors[N] / errors[2 * N], 2.0, rtol=1e-6)


@pytest.mark.parametrize("analysis", ["quasi_static", "implicit_dynamic"])
def test_switch_off_is_bitwise_the_zero_coefficient_run(tmp_path, analysis):
    results = {}
    for label, eigenstrains in (("off", ()), ("zero", ("thermal",))):
        raw = _raw(
            tmp_path / label,
            [_card(alpha=0.0, eigen=False)],
            (0,),
            _uniaxial_strain_bcs(1),
            analysis=analysis,
            eigenstrains=eigenstrains,
        )
        mgr = eb.run(raw)
        results[label] = {n: mgr.fields.to_original_numpy(n) for n in ("Stress", "PEEQ", "El_Temp")}
    assert results["off"]["PEEQ"].max() > 1e-3
    for name, value in results["off"].items():
        np.testing.assert_array_equal(results["zero"][name], value, err_msg=name)
