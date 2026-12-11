"""The PF history keeps the drive of the converged iterate, not the largest stagger iterate.

One HEX8 St. Venant-Kirchhoff bar (Total Lagrangian, degraded-elastic phase field, spall
history route) is stretched by ``e`` along x with free lateral faces, in the staggered
thermo-mechanical strategy. That strategy takes one linear mechanical solve per stagger pass,
so the first pass is the linearised state. Its lateral contraction is the small-strain one,
``-nu e``, while the converged SVK state has ``E_yy = -nu E_xx``. To second order in ``e``

    J_lin  = (1 + e) (1 - 2 nu e + nu^2 e^2)
    J_conv = (1 + e) (1 - 2 nu e - nu e^2)

so the first iterate overshoots the volume by ``(nu + nu^2) e^2`` and its spall drive
``K/2 <ln J>+^2`` exceeds the converged one (by about 0.2 % here). The history must equal the
drive of the converged state, read from the solved displacement, and the committed copy
``History0`` must equal it after the accepted step. A history kept as a running maximum over the
stagger passes stores the first-iterate drive instead.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

STRETCH = 2.0e-3  # u_x of the x = 1 face [m] on the unit cube: e = 2e-3
PF_MODEL = {
    "pf_type": "spall",
    # Gc large enough that damage stays negligible; it would not change the homogeneous
    # kinematics anyway (g(phi) scales a uniaxial stress state uniformly).
    "params": {
        "Gc": 1.0e9,
        "ell": 0.5,
        "a1": 1.0,
        "a2": 0.0,
        "kappa": 1.0e-8,
        "xi": 0.0,
        "m": 2.0,
        "eta_d": 0.0,
    },
}
DAMAGE = {
    "enabled": True,
    "model": "phase_field",
    "coupling": "staggered",
    "pf_type": "spall",
    "solver_approach": "history",
    "pf_viscosity": 0.0,
}


def _homogeneous_log_j(sim) -> float:
    """``ln J`` of the homogeneous deformation from the corner displacements of the unit cube."""
    xyz = sim.position.to_numpy() if hasattr(sim, "position") else None
    u = sim.Displacement.to_numpy()
    if xyz is None:
        raise AssertionError("the simulation exposes no reference coordinates")
    far = np.argmax(xyz.sum(axis=1))  # node (1, 1, 1)
    stretches = 1.0 + u[far] / xyz[far]
    return float(np.log(np.prod(stretches)))


def test_history_is_the_converged_iterate_drive(tmp_path):
    mesh = eb.write_bar(tmp_path / "bar.inp", (0,))
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        [eb.card(0, alpha=0.0, t_sf=None, pf=PF_MODEL)],
        eb.dirichlet("pulled", 1, end=STRETCH),
        eigenstrains=(),
        t0=300.0,
        formulation="total_lagrangian",
        damage=dict(DAMAGE),
    )
    mgr = eb.run(raw)
    sim = eb.mech_sim(mgr)

    log_j = _homogeneous_log_j(sim)
    assert log_j > 0.0
    converged_drive = 0.5 * eb.BULK * log_j**2

    e = STRETCH
    nu = eb.NU
    j_lin = (1.0 + e) * (1.0 - nu * e) ** 2
    first_iterate_drive = 0.5 * eb.BULK * np.log(j_lin) ** 2
    # The case separates the two schemes: the first iterate's drive is larger by ~0.2 %.
    assert first_iterate_drive > converged_drive * (1.0 + 1.0e-3)

    history = sim.History.to_numpy()
    np.testing.assert_allclose(history, converged_drive, rtol=1.0e-9, atol=0.0)
    np.testing.assert_array_equal(sim.History0.to_numpy(), history)
