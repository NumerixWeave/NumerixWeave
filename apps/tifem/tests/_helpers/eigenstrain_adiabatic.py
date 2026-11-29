"""Laterally clamped bars under the adiabatic thermal-expansion drive (thermal PDE off).

A perfectly plastic Johnson-Cook card insensitive to rate and temperature (``B = C = 0``,
``T_ref`` above every temperature reached), so the radial return is exact in one step and the
heating per step is ``chi A dp / (rho c_p)``. ``raw`` pulls an ``nx x 1 x 1`` bar axially with
every node prescribed (uniaxial strain), ``reference`` integrates the lagged scheme the routes
use: the expansion of a step is driven by the temperature committed at the end of the previous
step.
"""

from __future__ import annotations

import numpy as np

from _helpers import eigenstrain_block as eb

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
OTHER = {
    "young": 7.0e10,
    "nu": 0.33,
    "A": 0.9e8,
    "alpha": 2.3e-5,
    "cp": 3.0,
    "chi": 0.8,
    "t_sf": 320.0,
}
GROUPED = {7: CARD, 101: OTHER}
OWNERS = (7, 101, 7)
E_STEP, N = 2.0e-3, 4
GRUNEISEN = {"eos_type": "Gruneisen", "rho0": eb.RHO, "C0": 4570.0, "S1": 1.49, "gamma0": 1.93}


def card(mid=0, c=CARD, *, eos=None):
    out = {
        "id": mid,
        "regions": [mid],
        "type": "JohnsonCook",
        "Elastic": {"E": c["young"], "nu": c["nu"], "rho": eb.RHO},
        "Plastic": {
            "A": c["A"],
            "B": 0.0,
            "n": 1.0,
            "C": 0.0,
            "m": 1.0,
            "edot0": 1.0,
            "T_ref": 3000.0,
            "T_melt": 4000.0,
        },
        "Thermal": {
            "thermal_expansion": c["alpha"],
            "specific_heat": c["cp"],
            "conductivity": eb.K_TH,
            "QT_factor": c["chi"],
            "stress_free_temperature": c["t_sf"],
        },
    }
    if eos is not None:
        out["EOS"] = dict(eos)
    return out


def raw(tmp_path, cards, owners, *, formulation="small_strain", analysis="quasi_static", steps=N):
    nx = len(owners)
    mesh = eb.write_bar(tmp_path / "bar.inp", owners, node_sets=True)
    Fs = [np.diag([1.0 + E_STEP * k, 1.0, 1.0]) for k in range(steps + 1)]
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
    return {
        "name": "adiabatic_bar",
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3, "integration": "full"},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": formulation,
                "analysis_type": analysis,
                "eigenstrains": ["thermal"],
            },
            "thermal": {"enabled": False, "initial_temperature": T_INIT},
        },
        "materials": cards,
        "boundary_conditions": {"dirichlet": eb.motion_dirichlet(nx, range(steps + 1), Fs)},
        "solver": solver,
        "output": {"directory": str(tmp_path / "out"), "frequency": 10_000, "fields": ["stress"]},
    }


def hooke(eps, c):
    lam = c["young"] * c["nu"] / ((1 + c["nu"]) * (1 - 2 * c["nu"]))
    mu = c["young"] / (2 * (1 + c["nu"]))
    return lam * np.trace(eps) * np.eye(3) + 2.0 * mu * eps


def reference(c, axial_increments):
    """J2 perfect plasticity under ``d eps = diag(de, 0, 0)``, adiabatic heating, lagged expansion.

    Each step: radial return of the strain increment, heating by ``chi A dp / (rho c_p)``, then
    the eigenstrain increment from the previous committed temperature to this step's start
    temperature. Returns ``(sigma, peeq, T_committed, T_that_drove_the_last_step)``.
    """
    mu = c["young"] / (2 * (1 + c["nu"]))
    sigma, p, T, theta, T_drive = np.zeros((3, 3)), 0.0, T_INIT, 0.0, T_INIT
    for de in axial_increments:
        T_drive = T
        trial = sigma + hooke(np.diag([de, 0.0, 0.0]), c)
        s = trial - np.trace(trial) / 3.0 * np.eye(3)
        q = np.sqrt(1.5 * np.sum(s * s))
        dp = 0.0
        if q > c["A"]:
            dp = (q - c["A"]) / (3.0 * mu)
            s = s * c["A"] / q
        T = T + c["chi"] * dp * c["A"] / (eb.RHO * c["cp"])
        p += dp
        theta_new = c["alpha"] * (T_drive - c["t_sf"])
        sigma = s + np.trace(trial) / 3.0 * np.eye(3) - hooke((theta_new - theta) * np.eye(3), c)
        theta = theta_new
    return eb.voigt(sigma), p, T, T_drive


def tl_increments(stretches):
    """Rates the corotational route integrates between successive axial stretches."""
    stretches = np.asarray(stretches, dtype=float)
    return list(2.0 * np.diff(stretches) / (stretches[1:] + stretches[:-1]))
