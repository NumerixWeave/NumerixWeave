"""The TL spall drive reads the J the mechanics uses (the ``_volumetric_J`` seam).

On the one-point HEX8 with hourglass control the mechanics' J is ``det`` of the element mean
deformation gradient ``I + sum_a u_a (x) gbar_a``. On a distorted (non-parallelepiped) element
under a non-affine displacement that differs from ``det F`` at the centroid, which the spall
drive read before it was routed through ``MechanicalVPFIntegrator.tl_volume_ratio``.
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti
from _helpers.hourglass_vpf import build_vpf_manager, jc_pf_config, mean_lnJ
from _helpers.tiny_hex8_mesh import hex8_box

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_H = 0.25e-3


def _distorted_mesh():
    mesh = hex8_box((2, 2, 2), (2 * _H, 2 * _H, 2 * _H), {})
    rng = np.random.default_rng(11)
    P = mesh.XYZnp
    # Every node moved by up to 15 % of h: trapezoidal, warped elements.
    P += 0.3 * _H * (rng.random(P.shape) - 0.5)
    return mesh


def _centroid_lnJ(cells, U):
    """ln det F at the HEX8 centroid (xi = 0), the GP value the drive read before the seam."""
    signs = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        dtype=np.float64,
    )
    dN_dxi = signs / 8.0  # (8, 3) at xi = eta = zeta = 0
    J_ref = np.einsum("eai,aj->eij", cells, dN_dxi)
    dN_dX = np.einsum("aj,ejk->eak", dN_dxi, np.linalg.inv(J_ref))
    F = np.eye(3) + np.einsum("eai,eaj->eij", U, dN_dX)
    return np.log(np.linalg.det(F))


@pytest.mark.parametrize("hourglass", [True, False], ids=["one_point_hg", "full"])
def test_spall_drive_lnJ_is_the_mechanics_J_on_a_distorted_element(
    tmp_path, monkeypatch, hourglass
):
    gc.collect()  # see lesson L507
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    raw = jc_pf_config(
        tmp_path, hourglass=hourglass, integration="reduced" if hourglass else "full"
    )
    manager = build_vpf_manager(monkeypatch, _distorted_mesh(), raw)
    ops = manager.strategy.components.fe_operators
    mech = ops["mechanical"].integrator
    pf = ops["phase_field"].integrator
    sim = mech.Sim
    assert pf._volume_seam is mech
    nGP = int(sim.element.nGP)

    rng = np.random.default_rng(5)
    X = np.asarray(sim.position.to_numpy())
    # Non-affine displacement: smooth stretch plus a quadratic term and nodal noise.
    U = 0.02 * X * (1.0 + X / _H) + 2.0e-2 * _H * rng.standard_normal(X.shape)
    sim.Displacement.from_numpy(U)

    out_drive = np.zeros((mech.NELM, nGP))
    out_mech = np.zeros((mech.NELM, nGP))

    @ti.kernel
    def probe(drive: ti.types.ndarray(), mech_J: ti.types.ndarray()):
        for e in range(mech.NELM):
            Nodes_xyz = sim.get_el_pos(e)
            for g in range(nGP):
                s = pf._spall_drive_strain(e, g, Nodes_xyz)
                drive[e, g] = s[0] + s[1] + s[2]
                mech_J[e, g] = ti.log(mech.tl_volume_ratio(e, g, Nodes_xyz, sim.getU(e)))

    probe(out_drive, out_mech)
    np.testing.assert_allclose(out_drive, out_mech, rtol=1e-13, atol=1e-15)

    if hourglass:
        cells = X[sim.ICON.to_numpy()]
        Ue = U[sim.ICON.to_numpy()]
        lnJ_mean = mean_lnJ(sim)
        lnJ_centroid = _centroid_lnJ(cells, Ue)
        # The mechanics' J is the mean-gradient J ...
        np.testing.assert_allclose(out_mech[:, 0], lnJ_mean, rtol=1e-12, atol=1e-15)
        # ... which on these elements is not the centroid J the drive used to read.
        assert np.abs(lnJ_centroid - lnJ_mean).max() > 1e-3
    manager = None
    gc.collect()
