"""Flat quad4 cohesive faces opened in pure mode I, one point state per face.

Shared by the driven damage and energy defect tests of ``CohesiveInterface``.
"""

import numpy as np
import taichi as ti

PARAMS = {
    "sigma_n": 30.0e6,
    "sigma_s": 60.0e6,
    "G_Ic": 280.0,
    "G_IIc": 800.0,
    "K_n": 1.0e14,
    "K_s": 4.0e13,
    "bk_eta": 1.45,
}
ONSET = PARAMS["sigma_n"] / PARAMS["K_n"]
FINAL = 2.0 * PARAMS["G_Ic"] / PARAMS["sigma_n"]
N_FACES = 4


def _target(opening):
    """Rate-independent mode I damage of the bilinear softening line."""
    rho = FINAL / (FINAL - ONSET)
    return np.clip(rho * (1.0 - ONSET / opening), 0.0, 1.0)


def _build(eta_visc, start, trial, damage, *, bk_eta=PARAMS["bk_eta"], rows=None):
    """``bk_eta`` is the law's own; ``rows`` maps an element to its own ``bk_eta``."""
    from ticonstit.Cohesive import CohesiveLaw
    from tifem.Elements.CohesiveInterface import CohesiveInterface
    from tifem.Ref_elements.face_elements import FaceQuad4

    square = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    X_np = np.concatenate(
        [square + np.array([2.0 * e, 0.0, 0.0]) for e in range(N_FACES) for _ in (0, 1)]
    )
    conn = np.arange(8 * N_FACES, dtype=np.int32).reshape(N_FACES, 8)
    law = CohesiveLaw(params={**PARAMS, "bk_eta": bk_eta, "eta_visc": eta_visc}, law_kind="bk")
    table = None
    if rows is not None:
        table = np.tile(law.point_params(), (N_FACES, 1))
        for element, value in rows.items():
            table[element] = law.point_params(bk_eta=value)
    coh = CohesiveInterface(N_FACES, face=FaceQuad4(rule="gauss"), law=law, point_params=table)
    coh.set_connectivity(conn)
    n_gp = coh.damage.shape[1]
    coh.damage.from_numpy(np.repeat(np.asarray(damage, np.float64)[:, None], n_gp, 1))
    coh.opening_n.from_numpy(np.repeat(np.asarray(start, np.float64)[:, None], n_gp, 1))
    coh.sync_trial_history()
    U_np = np.zeros_like(X_np)
    for e in range(N_FACES):
        U_np[8 * e + 4 : 8 * e + 8, 2] = trial[e]
    X = ti.Vector.field(3, ti.f64, shape=X_np.shape[0])
    U = ti.Vector.field(3, ti.f64, shape=X_np.shape[0])
    X.from_numpy(X_np)
    U.from_numpy(U_np)
    return coh, X, U
