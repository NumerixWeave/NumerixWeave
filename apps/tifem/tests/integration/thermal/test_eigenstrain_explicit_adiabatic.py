"""Thermal expansion under explicit dynamics, driven by the adiabatic Gauss-point temperature.

With ``physics.thermal`` off the rate-form plastic return map heats ``El_Temp`` by plastic
work. Explicit dynamics runs that return map once per step on the live state, so at the start
of step ``n`` ``El_Temp`` holds the heating accepted up to step ``n - 1``; the integrator reads
that value before the return map overwrites it. The eigenstrain increment of step ``n`` is
``alpha (T_{n-1} - EigTemp0)``, ``EigTemp0`` the committed driver of step ``n - 1`` (initially
the stress-free temperature): the one-step lag of the implicit routes.

Every node is prescribed (``u = (F(t) - I) X``), so the strain path is known exactly and no wave
enters; the explicit step only evaluates the return map at the prescribed motion. The card is
perfectly plastic and insensitive to rate and temperature (Johnson-Cook with ``B = C = 0`` and
``T_ref`` above every temperature reached), so the radial return is exact and the heating per
step is ``chi A dp / (rho c_p)``. The references are independent NumPy return maps of the
lagged scheme, compared after every step:

- laterally clamped bar pulled axially (uniaxial strain): small strain and corotational TL;
- a two-card grouped bar, distinct coefficients, with an owner swap;
- a clamped body whose initial temperature differs from the stress-free temperature: the
  initial eigenstrain enters on the first step (a step load at t = 0), closed form;
- an orthotropic card on corotational TL, shape held under a rigid rotation, against an
  independent NumPy Hughes-Winget update (written here; the helper of
  ``test_eigenstrain_corotational_orthotropic.py`` lives in a test module, not in
  ``_helpers``). The card stays elastic and unheated, so the drive is the initial
  temperature: the reference covers the carried rotation and the initial step load;
- checkpoint restart, single and grouped;
- the switch off against a zero coefficient (bitwise);
- the routes that stay refused, each with its reason.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb

from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.factories.operator_factory import (
    GroupedMechanicalOperator,
    MechanicalRoute,
    RouteSelection,
    _eigenstrain_route_limitation,
)

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

RTOL = 1e-10
T_INIT = 300.0
DT = 2.0**-16  # s; exact in binary, far below the P-wave limit of the unit cubes
N = 4
E_STEP = 2.0e-3
CARD = {
    "young": 2.0e11,
    "nu": 0.3,
    "A": 1.5e8,
    "alpha": 1.2e-5,
    "cp": 4.6,
    "chi": 0.9,
    "t_sf": 290.0,
}
FIELDS = ("Stress", "PEEQ", "El_Temp", "EigTemp0")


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
    steps=N,
    eigenstrains=("thermal",),
    thermal=False,
):
    mesh = eb.write_bar(tmp_path / "bar.inp", owners, node_sets=True)
    physics = {
        "mechanics": {
            "enabled": True,
            "formulation": formulation,
            "analysis_type": "explicit_dynamic",
        },
        "thermal": {"enabled": thermal, "initial_temperature": T_INIT},
    }
    if eigenstrains:
        physics["mechanics"]["eigenstrains"] = list(eigenstrains)
    return {
        "name": "explicit_adiabatic_bar",
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3, "integration": "full"},
        "physics": physics,
        "materials": cards,
        "boundary_conditions": {"dirichlet": bcs},
        "solver": {
            "time": {"total": steps * DT, "dt": DT},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {"directory": str(tmp_path / "out"), "frequency": 10_000, "fields": ["stress"]},
    }


def _motion(nx, Fs):
    return eb.motion_dirichlet(nx, [k * DT for k in range(len(Fs))], Fs)


def _uniaxial_strain_bcs(nx, steps=N):
    return _motion(nx, [np.diag([1.0 + E_STEP * k, 1.0, 1.0]) for k in range(steps + 1)])


def _run_recording(raw, names=FIELDS):
    """Run, reading ``names`` (original element order) after every accepted step."""
    mgr = eb.build(raw)
    strategy = mgr.strategy
    history = []
    real_save = strategy._checkpoint_save

    def save(step):
        history.append({n: mgr.fields.to_original_numpy(n) for n in names})
        real_save(step)

    strategy._checkpoint_save = save
    mgr.run()
    return mgr, history


def _hooke(eps, c):
    lam = c["young"] * c["nu"] / ((1 + c["nu"]) * (1 - 2 * c["nu"]))
    mu = c["young"] / (2 * (1 + c["nu"]))
    return lam * np.trace(eps) * np.eye(3) + 2.0 * mu * eps


def _uniaxial_strain_reference(c, axial_increments):
    """J2 perfect plasticity, ``d eps = diag(de, 0, 0)`` per step, lagged adiabatic expansion.

    Per step: ``(sigma_voigt, peeq, T_end, T_driving)``; the expansion of a step uses the
    temperature at the end of the previous step, the eigenstrain increment is taken from the
    previous step's driver (initially the stress-free temperature).
    """
    mu = c["young"] / (2 * (1 + c["nu"]))
    sigma, p, T, theta = np.zeros((3, 3)), 0.0, T_INIT, 0.0
    out = []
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
        theta_new = c["alpha"] * (T_drive - c["t_sf"])
        trial = trial - _hooke((theta_new - theta) * np.eye(3), c)
        theta = theta_new
        sigma = trial
        out.append((eb.voigt(sigma), p, T, T_drive))
    return out


def _increments(formulation, steps=N):
    if formulation == "small_strain":
        return [E_STEP] * steps
    # The corotational route integrates 2 (l1 - l0) / (l1 + l0) per step.
    stretch = 1.0 + E_STEP * np.arange(steps + 1)
    return list(2.0 * np.diff(stretch) / (stretch[1:] + stretch[:-1]))


def _assert_step(got, ref, element=slice(None)):
    sigma, peeq, T_end, T_drive = ref
    stress = got["Stress"][element]
    np.testing.assert_allclose(
        stress, np.broadcast_to(sigma, stress.shape), rtol=RTOL, atol=RTOL * CARD["A"]
    )
    np.testing.assert_allclose(got["PEEQ"][element], peeq, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(got["El_Temp"][element], T_end, rtol=1e-13)
    np.testing.assert_allclose(got["EigTemp0"][element], T_drive, rtol=1e-13)


@pytest.mark.parametrize("formulation", ["small_strain", "total_lagrangian"])
def test_laterally_clamped_bar_against_the_lagged_reference(tmp_path, formulation):
    raw = _raw(tmp_path, [_card()], (0,), _uniaxial_strain_bcs(1), formulation=formulation)
    mgr, history = _run_recording(raw)
    ref = _uniaxial_strain_reference(CARD, _increments(formulation))
    assert len(history) == N
    for got, expected in zip(history, ref, strict=True):
        _assert_step(got, expected)
    _sigma, peeq, T_end, T_drive = ref[-1]
    assert peeq > 1e-3 and T_end - T_drive > 1.0
    # The thermal contribution is the pressure shift -3 K alpha (T_{N-1} - T_sf).
    no_eig = _uniaxial_strain_reference(dict(CARD, alpha=0.0), _increments(formulation))[-1][0]
    bulk = CARD["young"] / (3.0 * (1.0 - 2.0 * CARD["nu"]))
    shift = -3.0 * bulk * CARD["alpha"] * (T_drive - CARD["t_sf"])
    assert abs(shift) > 0.05 * CARD["A"]
    stress = history[-1]["Stress"]
    np.testing.assert_allclose(
        stress[0, 0] - no_eig, [shift] * 3 + [0.0] * 3, rtol=1e-8, atol=1e-8 * abs(shift)
    )
    sim = eb.mech_sim(mgr)
    assert not hasattr(sim, "El_Temp0")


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
SWAPPED = (101, 7, 101)


def _grouped_run(tmp_path, owners, **kw):
    cards = [_card(mid, c) for mid, c in GROUPED.items()]
    raw = _raw(tmp_path, cards, owners, _uniaxial_strain_bcs(len(owners)), **kw)
    return raw


def test_grouped_bar_reads_each_owner_and_swaps_with_the_owners(tmp_path):
    refs = {
        mid: _uniaxial_strain_reference(c, _increments("small_strain"))
        for mid, c in GROUPED.items()
    }
    runs = {}
    for owners in (OWNERS, SWAPPED):
        mgr, history = _run_recording(_grouped_run(tmp_path / "-".join(map(str, owners)), owners))
        assert isinstance(mgr.components.fe_operators["mechanical"], GroupedMechanicalOperator)
        assert len(history) == N
        for k, got in enumerate(history):
            for e, owner in enumerate(owners):
                _assert_step(got, refs[owner][k], element=e)
        runs[owners] = history[-1]
    for name in FIELDS:
        a, b = runs[OWNERS][name], runs[SWAPPED][name]
        # Shear components are round-off (about 1e-17 of the stress) and differ between runs.
        atol = 1e-13 * CARD["A"] if name == "Stress" else 0.0
        np.testing.assert_allclose(b[0], a[1], rtol=1e-13, atol=atol, err_msg=name)
        np.testing.assert_allclose(b[1], a[0], rtol=1e-13, atol=atol, err_msg=name)
        if name != "PEEQ":
            assert not np.allclose(a[0], a[1], rtol=1e-6), name
    # The two owners' references differ in every compared quantity but the plastic strain
    # (both cards yield under the same strain path at different stresses).
    assert abs(refs[7][-1][0][0] - refs[101][-1][0][0]) > 0.1 * CARD["A"]


@pytest.mark.parametrize("formulation", ["small_strain", "total_lagrangian"])
def test_initial_eigenstrain_is_a_step_load_on_the_first_step(tmp_path, formulation):
    """Clamped body at ``T_INIT != T_sf``: the first step's stress is the closed form."""
    c = dict(CARD, A=1.0e9)  # stays elastic: no heating, the drive stays T_INIT
    clamped = _motion(2, [np.eye(3)] * 3)
    raw = _raw(tmp_path, [_card(0, c)], (0, 0), clamped, formulation=formulation, steps=2)
    _mgr, history = _run_recording(raw)
    bulk = c["young"] / (3.0 * (1.0 - 2.0 * c["nu"]))
    expected = -3.0 * bulk * c["alpha"] * (T_INIT - c["t_sf"]) * np.array([1, 1, 1, 0, 0, 0.0])
    assert abs(expected[0]) > 1e7
    for got in history:
        stress = got["Stress"]
        np.testing.assert_allclose(
            stress, np.broadcast_to(expected, stress.shape), rtol=RTOL, atol=RTOL * abs(expected[0])
        )
        np.testing.assert_array_equal(got["EigTemp0"], T_INIT)
        np.testing.assert_array_equal(got["PEEQ"], 0.0)


# Orthotropic card on corotational TL (elastic, unheated).
ALPHAS = (1.0e-5, 2.5e-5, -4.0e-6)
EULER = (0.37, -1.1, 2.3)
T_SF_ORTHO = 200.0
BETA = 0.3  # rigid rotation per step [rad]
AXIS = np.array([0.2, 1.0, -0.4]) / np.linalg.norm([0.2, 1.0, -0.4])
ORTHO_SCALE = eb.E_PA * max(abs(a) for a in ALPHAS) * (T_INIT - T_SF_ORTHO)


def _skew(a):
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def _cayley(X):
    return np.linalg.solve(np.eye(3) - 0.5 * X, np.eye(3) + 0.5 * X)


def _rotation(angle):
    K = _skew(AXIS)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K


def _euler_matrix(ax, ay, az):
    """The card's ``euler_xyz`` orientation (the library's convention)."""
    from ticonstit.orientation import R_from_euler_xyz

    return np.asarray(R_from_euler_xyz(ax, ay, az), dtype=float)


def _hughes_winget_reference(Fs, temps, Q0, alphas, t_sf):
    """Per step ``(sigma_voigt, Q_n)`` of the corotational rate form with a carried frame.

    ``L`` on the midpoint configuration, ``R_half = cayley(W dt / 2)``; the law receives the
    midpoint rate unrotated and the eigenstrain increment from the previous driver (initially
    ``t_sf``) in the midpoint material frame ``R_half Q_n``; the stress is carried by ``R_half``
    to the midpoint and to the end frame, and the material frame advances as
    ``Q_{n+1} = R_half R_half Q_n``.
    """
    sigma, Q, t_c = np.zeros((3, 3)), np.array(Q0, dtype=float), t_sf
    out = []
    for k in range(len(Fs) - 1):
        F0, F1 = Fs[k], Fs[k + 1]
        Ldt = (F1 - F0) @ np.linalg.inv(0.5 * (F0 + F1))
        Ddt, Wdt = 0.5 * (Ldt + Ldt.T), 0.5 * (Ldt - Ldt.T)
        R_half = _cayley(0.5 * Wdt)
        Q_law = R_half @ Q
        d_eig = Q_law @ np.diag(np.asarray(alphas) * (temps[k] - t_c)) @ Q_law.T
        sigma_mid = R_half @ sigma @ R_half.T + _hooke(Ddt - d_eig, {"young": eb.E_PA, "nu": eb.NU})
        sigma = R_half @ sigma_mid @ R_half.T
        Q = R_half @ R_half @ Q
        t_c = temps[k]
        out.append((eb.voigt(sigma), Q.copy()))
    return out


def _ortho_card():
    card = eb.card(
        0,
        kind="PowerLawModel",
        plastic={
            "sigma0": 5.0e10,
            "eps0": 1.0e-3,
            "n": 0.3,
            "edot0": 1.0,
            "m": 0.02,
            "k": 1.0,
            "T_ref": 293.0,
            "T_melt": 1793.0,
        },
        principal=ALPHAS,
        t_sf=T_SF_ORTHO,
    )
    card["Thermal"]["QT_factor"] = 0.0
    card["orientation"] = {
        "palette": [
            {"input_form": "euler_xyz", "ax": 0.0, "ay": 0.0, "az": 0.0},
            dict(zip(("ax", "ay", "az"), EULER, strict=True), input_form="euler_xyz"),
        ],
        "assignments": [{"orient_id": 1, "regions": [0]}],
    }
    return card


def test_orthotropic_shape_held_rigid_rotation_against_the_reference(tmp_path):
    Fs = [_rotation(BETA * k) for k in range(N + 1)]
    raw = _raw(tmp_path, [_ortho_card()], (0,), _motion(1, Fs), formulation="total_lagrangian")
    mgr, history = _run_recording(raw, ("Stress", "EigRot0", "EigTemp0"))
    integ = mgr.components.fe_operators["mechanical"].integrator
    assert integ._eig_on and integ._eig_rotating and integ._eig_adiabatic_live
    Q0 = _euler_matrix(*EULER)
    ref = _hughes_winget_reference(Fs, [T_INIT] * N, Q0, ALPHAS, T_SF_ORTHO)
    assert np.abs(ref[0][0]).max() > 0.3 * ORTHO_SCALE
    for got, (sigma, Q_ref) in zip(history, ref, strict=True):
        stress = got["Stress"]
        np.testing.assert_allclose(
            stress, np.broadcast_to(sigma, stress.shape), rtol=RTOL, atol=RTOL * ORTHO_SCALE
        )
        Q = got["EigRot0"]
        np.testing.assert_allclose(Q, np.broadcast_to(Q_ref, Q.shape), rtol=0, atol=1e-12)
        np.testing.assert_array_equal(got["EigTemp0"], T_INIT)
    # The stress rotated with the body: its invariants stay those of the first step.
    first, last = eb.sym(ref[0][0]), eb.sym(ref[-1][0])
    np.testing.assert_allclose(
        np.linalg.eigvalsh(last), np.linalg.eigvalsh(first), atol=1e-9 * ORTHO_SCALE
    )
    assert np.abs(last - first).max() > 0.1 * ORTHO_SCALE


RESTART_NAMES = ("Stress", "Strain", "PEEQ", "El_Temp", "EigTemp", "EigTemp0")


def _constant_pull_bcs(v_x):
    """Laterally clamped bar, ``x0`` held, ``x1`` moving at the constant velocity ``v_x``.

    A single-material explicit run restarts only from constant prescribed values (a table or
    ramp is time-varying history its checkpoint does not carry).
    """
    return [
        {"field": "displacement", "region": "all", "components": ["y", "z"], "value": 0.0},
        {"field": "displacement", "region": "x0", "components": ["x"], "value": 0.0},
        {"field": "velocity", "region": "x1", "components": ["x"], "value": v_x},
    ]


@pytest.mark.parametrize("grouped", [False, True], ids=["single", "grouped"])
def test_checkpoint_restart_continues_the_uninterrupted_run(tmp_path, grouped):
    def raw_for(label):
        if grouped:
            return _grouped_run(tmp_path / label, OWNERS)
        return _raw(tmp_path / label, [_card()], (0,), _constant_pull_bcs(E_STEP / DT))

    directory = tmp_path / "ckpt"
    full = raw_for("full")
    full["restart"] = {"checkpoint_frequency": 2, "checkpoint_directory": str(directory)}
    full_mgr, history = _run_recording(full, RESTART_NAMES)
    reference = {n: full_mgr.fields.to_original_numpy(n) for n in RESTART_NAMES}
    assert reference["PEEQ"].max() > 1e-3
    with np.load(directory / "step_00000002" / "fields.npz") as data:
        saved = {n: data[n].copy() for n in ("EigTemp", "EigTemp0", "El_Temp")}
    # The run loop counts steps from 0: checkpoint 2 holds the state after three steps.
    for name, value in saved.items():
        np.testing.assert_array_equal(history[2][name], value, err_msg=name)
    assert np.all(saved["El_Temp"] > saved["EigTemp0"])

    resumed = raw_for("resumed")
    resumed["restart"] = {"restart_from": str(directory), "restart_step": 2}
    mgr = eb.build(resumed)
    mgr.strategy.initialize()
    assert mgr.strategy._checkpoint_load()[0] == 2
    sim = eb.mech_sim(mgr)
    for name, value in saved.items():
        np.testing.assert_array_equal(getattr(sim, name).to_numpy(), value, err_msg=name)

    resumed_run = eb.run(resumed)
    for name in RESTART_NAMES:
        np.testing.assert_allclose(
            resumed_run.fields.to_original_numpy(name),
            reference[name],
            rtol=RTOL,
            atol=RTOL * (CARD["A"] if name == "Stress" else 1e-12),
            err_msg=name,
        )


@pytest.mark.parametrize("grouped", [False, True], ids=["single", "grouped"])
def test_switch_off_is_bitwise_the_zero_coefficient_run(tmp_path, grouped):
    results = {}
    for label, eigenstrains in (("off", ()), ("zero", ("thermal",))):
        if grouped:
            cards = [_card(mid, c, alpha=0.0, eigen=False) for mid, c in GROUPED.items()]
            owners = OWNERS
        else:
            cards, owners = [_card(alpha=0.0, eigen=False)], (0,)
        raw = _raw(
            tmp_path / label,
            cards,
            owners,
            _uniaxial_strain_bcs(len(owners)),
            eigenstrains=eigenstrains,
        )
        mgr = eb.run(raw)
        names = ("Stress", "Strain", "PEEQ", "El_Temp", "Displacement")
        results[label] = {n: mgr.fields.to_original_numpy(n) for n in names}
        assert hasattr(eb.mech_sim(mgr), "EigTemp0") is bool(eigenstrains)
    assert results["off"]["PEEQ"].max() > 1e-3
    for name, value in results["off"].items():
        np.testing.assert_array_equal(results["zero"][name], value, err_msg=name)


# Routes that stay refused under explicit dynamics.


def _refused(raw, match):
    with pytest.raises((NotImplementedError, RuntimeError), match=match):
        eb.build(raw)


def test_explicit_dynamics_with_the_thermal_pde_is_refused(tmp_path):
    raw = _raw(tmp_path, [_card()], (0,), _uniaxial_strain_bcs(1), thermal=True)
    raw["physics"]["thermal"]["coupling"] = "staggered"
    raw["solver"]["thermal"] = {"type": "explicit"}
    _refused(raw, r"explicit_dynamic' with physics\.thermal enabled.*EigTemp0")


def test_hourglass_control_is_refused(tmp_path):
    """The schema refuses plastic hourglass control under dynamics before any eigenstrain."""
    from pydantic import ValidationError

    bcs = eb.dirichlet("clamped", 2)
    card = eb.card(
        0,
        kind="PowerLawModel",
        t_sf=290.0,
        plastic={
            "sigma0": 3.0e8,
            "eps0": 1.0e-3,
            "n": 0.3,
            "edot0": 1.0,
            "m": 0.02,
            "k": 1.0,
            "T_ref": 293.0,
            "T_melt": 1793.0,
        },
    )
    raw = _raw(tmp_path, [card], (0, 0), bcs)
    raw["mesh"]["hourglass_control"] = "deviatoric_fluctuation"
    raw["mesh"].pop("integration")
    with pytest.raises(ValidationError, match=r"plastic dynamics is not qualified"):
        eb.build(raw)


def _explicit_config(tmp_path):
    return SimConfig(**_raw(tmp_path, [_card()], (0,), _uniaxial_strain_bcs(1)))


@pytest.mark.parametrize(
    ("kind", "key", "match"),
    [
        (MechanicalRoute.VPF_PHASE_FIELD, "vpf", r"equation of state.*count it twice"),
        (MechanicalRoute.GROUPED_EXPLICIT_SPALL, "vpf", r"equation of state.*count it twice"),
        (MechanicalRoute.GROUPED_GTN, "disp_gtn", r"GTN and generalized GTN"),
        (MechanicalRoute.SINGLE, "disp_gtn", r"GTN and generalized GTN"),
        (MechanicalRoute.GROUPED_PHASE_FIELD, "disp_pf", r"grouped_phase_field.*rate-form"),
        (MechanicalRoute.MESH_SELECTED, None, r"mesh_selected.*rate-form plastic routes only"),
        (MechanicalRoute.GROUPED_CONSTANT_ELASTIC, "disp", r"grouped_constant_elastic"),
    ],
)
def test_other_explicit_routes_are_refused_by_name(tmp_path, kind, key, match):
    config = _explicit_config(tmp_path)
    route = RouteSelection(kind, integrator_key=key, integrator_cls=object)
    limitation = _eigenstrain_route_limitation(config, None, route)
    assert limitation is not None
    assert re.search(match, limitation), limitation


def test_finite_strain_state_route_is_refused(tmp_path):
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import MechanicalIntegrator

    config = _explicit_config(tmp_path)
    route = RouteSelection(
        MechanicalRoute.SINGLE,
        integrator_key="disp",
        integrator_cls=MechanicalIntegrator,
        fs_state=True,
    )
    assert "isothermal" in _eigenstrain_route_limitation(config, None, route)
