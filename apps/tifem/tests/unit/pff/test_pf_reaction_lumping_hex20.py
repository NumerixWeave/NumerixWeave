"""HEX20 phase-field reaction term: HRZ-lumped residual and tangent in ``PFIntegratorBase``.

Serendipity HEX20 has int N_i dV < 0 at its corners, so the consistent reaction load
int a0 N_i dV (a0 > 0 for AT1 and PF-CZM) pulled corner nodes into damage at zero drive under
the d >= 0 box. HEX20 lumps the reaction term instead, with per-point HRZ weights
N_i^2 / sum_j N_j^2 at each Gauss point; the gradient term stays consistent.
"""

from __future__ import annotations

import gc
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from ticonstit.PFF.decomposition_adapter import ASB
from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
from ticonstit.PFF.UniPF_Frac import UniPF_Frac
from tifem.Elements.Element_class_TL import Element
from tifem.FE_integrators.FE_integrator_Vpf import ViscoplasticPFIntegrator
from tifem.Ref_elements.HEX20 import Hex20

# Brick edges (a, b, c): det J = a b c / 8 at every Gauss point.
_EDGES = np.array([2.0, 1.0, 0.5])
_VOLUME = float(np.prod(_EDGES))
_HEX20_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)
_CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=np.float64,
)
_MODELS = {
    "at1": {"Gc": 2.7, "ell": 0.5, "kappa": 1e-6, "xi": 1.0, "m": 2.0, "a1": 1.0},
    "wu_pfczm": {"Gc": 2.7, "ell": 0.5, "kappa": 1e-6, "xi": 2.0, "m": 2.0, "a1": 4.0},
}


def _hex20_nodes():
    corners = _CORNERS * _EDGES
    mids = [0.5 * (corners[i] + corners[j]) for i, j in _HEX20_EDGES]
    return np.vstack([corners, np.asarray(mids)])


@ti.data_oriented
class _Hex20PFSim:
    """One HEX20 with zero stress and strain (zero drive) and no history."""

    def __init__(self, pf_params):
        self.dim = 3
        self.NELM = 1
        self.Nnodes = 20
        self.nverts = 20
        self.default_fp = ti.f64
        self.element = Element(Hex20(ti_type=ti.f64))
        nGP = self.element.nGP

        self.Nodes_xyz_global = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
        self.Nodes_xyz_global.from_numpy(_hex20_nodes())
        self.ICON = ti.field(ti.i32, shape=(self.NELM, self.nverts))
        self.ICON.from_numpy(np.arange(self.Nnodes, dtype=np.int32)[None, :])

        self.Phi = ti.field(ti.f64, shape=(self.Nnodes,))
        self.dPhi = ti.field(ti.f64, shape=(self.Nnodes,))
        self.Force_phi = ti.field(ti.f64, shape=(self.Nnodes,))
        self.Stress = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
        self.Strain = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
        self.Vol0 = ti.field(ti.f64, shape=(self.NELM, nGP))
        self.Vol0.fill(_VOLUME / 8.0)  # det J of the brick map

        self.K_by_mat = ti.field(ti.f64, shape=(1,))
        self.mu_by_mat = ti.field(ti.f64, shape=(1,))
        self.K_by_mat[0] = 80e9
        self.mu_by_mat[0] = 30e9
        self.mat_id_ti = ti.field(ti.i32, shape=(self.NELM,))

        self.KPF = ti.field(ti.f64, shape=(self.NELM, self.nverts, self.nverts))
        self.PF_PreC = ti.field(ti.f64, shape=(self.NELM, self.nverts))
        self.PF_GlobalDiag = ti.field(ti.f64, shape=(self.Nnodes,))

        pf = UniPF_Frac(pf_params, ASB(StrainEnergyDecomposition()), drive_mode="dev")
        self.Constit = SimpleNamespace(
            PFtype="AT1", has_asb=True, has_spall=False, PF_ASB=pf, PF_Spall=None
        )

    @ti.func
    def get_el_pos(self, element):
        res = ti.Matrix.zero(ti.f64, 20, 3)
        for i in ti.static(range(20)):
            for k in ti.static(range(3)):
                res[i, k] = self.Nodes_xyz_global[self.ICON[element, i]][k]
        return res

    @ti.func
    def map_scalar_node_to_elem(self, element, field):
        res = ti.Vector.zero(ti.f64, 20)
        for i in ti.static(range(20)):
            res[i] = field[self.ICON[element, i]]
        return res


_CACHE: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _integrator_cache():
    """One (sim, integrator) per (model, lump) for this module: each HEX20 JIT takes ~10 s.

    Dropped and collected at module end, while their Taichi program is still alive, so a later
    ``ti.reset()`` never frees them under a new program (lesson L507).
    """
    _CACHE.clear()
    yield
    _CACHE.clear()
    gc.collect()


def _integrator(model, *, lump):
    """PF integrator on a one-HEX20 sim; ``lump=False`` forces the consistent reaction."""
    key = (model, lump)
    if key not in _CACHE:
        sim = _Hex20PFSim(_MODELS[model])
        integrator = ViscoplasticPFIntegrator(sim)
        assert integrator._lump_reaction is True  # HEX20 lumps by default
        integrator._lump_reaction = lump  # JIT constant: set before the first kernel call
        _CACHE[key] = (sim, integrator)
    return _CACHE[key]


def _set_drive(sim, scale):
    """Gauss-point deviatoric stress ``scale * (1 + 3 g)`` in xy (zero for ``scale = 0``)."""
    stress = np.zeros((1, int(sim.element.nGP), 6))
    stress[0, :, 3] = scale * (1.0 + 3.0 * np.arange(stress.shape[1]))
    sim.Stress.from_numpy(stress)


def _residual(sim, integrator, phi):
    sim.Phi.from_numpy(np.asarray(phi, dtype=np.float64))
    sim.dPhi.fill(0.0)
    sim.Force_phi.fill(0.0)
    integrator.PF_R()
    return sim.Force_phi.to_numpy()


def _tangent(sim, integrator, phi):
    sim.Phi.from_numpy(np.asarray(phi, dtype=np.float64))
    sim.dPhi.fill(0.0)
    integrator.PF_K()
    return sim.KPF.to_numpy()[0]


def _box_qp(K, r, sweeps=4000):
    """Projected Gauss-Seidel for min 1/2 d^T K d + r^T d subject to d >= 0, from d = 0."""
    d = np.zeros_like(r)
    for _ in range(sweeps):
        for i in range(d.size):
            d[i] = max(0.0, d[i] - (r[i] + K[i] @ d) / K[i, i])
    return d


@pytest.mark.parametrize("model", sorted(_MODELS))
def test_hex20_zero_drive_reaction_is_positive_and_keeps_the_total(model):
    """At phi = 0 and zero drive every lumped nodal reaction is > 0 and they sum to the consistent total."""
    phi0 = np.zeros(20)
    r_lumped = _residual(*_integrator(model, lump=True), phi0)
    r_consistent = _residual(*_integrator(model, lump=False), phi0)

    assert np.all(r_lumped > 0.0), r_lumped
    # The consistent serendipity load is negative at the 8 corners: the bug this guards.
    assert np.all(r_consistent[:8] < 0.0)
    # a0 is uniform here, so the lump conserves int a0 dV = sum_i int a0 N_i dV exactly.
    np.testing.assert_allclose(r_lumped.sum(), r_consistent.sum(), rtol=1e-12)


def test_hex20_at1_box_solve_at_zero_drive_gives_phi_zero_at_all_nodes():
    """AT1, zero drive: the d >= 0 constrained PF problem has phi = 0 at all 20 nodes.

    With H = 0 the AT1 residual is affine in phi (R = r + K phi, K the gradient term), so the
    box problem is a convex QP. The consistent reaction drove the corners to phi > 0.
    """
    phi0 = np.zeros(20)
    sim, integrator = _integrator("at1", lump=True)
    r = _residual(sim, integrator, phi0)
    K = _tangent(sim, integrator, phi0)
    phi = _box_qp(K, r)
    np.testing.assert_array_equal(phi, np.zeros(20))

    sim_c, integrator_c = _integrator("at1", lump=False)
    phi_c = _box_qp(_tangent(sim_c, integrator_c, phi0), _residual(sim_c, integrator_c, phi0))
    assert phi_c[:8].min() > 1e-3, phi_c


@pytest.mark.parametrize("model", sorted(_MODELS))
def test_hex20_lumped_reaction_tangent_is_the_row_sum_of_the_residual_jacobian(model):
    """The diagonal reaction tangent equals the row sums of dR/dphi, and the gradient part is kept.

    A uniform shift phi + eps leaves the gradient term unchanged, so (R(phi + eps) - R(phi)) / eps
    = K 1. a0 is affine in phi for AT1 and PF-CZM at zero drive, so the difference is exact.
    """
    rng = np.random.default_rng(3)
    phi = 0.2 + 0.05 * rng.random(20)
    eps = 1e-3
    sim, integrator = _integrator(model, lump=True)
    K = _tangent(sim, integrator, phi)
    r = _residual(sim, integrator, phi)
    fd = (_residual(sim, integrator, phi + eps) - r) / eps
    # atol: the round-off of the difference quotient (AT1 has no reaction tangent at all).
    np.testing.assert_allclose(K @ np.ones(20), fd, rtol=1e-7, atol=1e-10 * np.abs(r).max() / eps)

    np.testing.assert_allclose(K, K.T, rtol=0.0, atol=1e-12 * np.abs(K).max())


def test_hex20_lumping_leaves_the_gradient_stiffness_consistent():
    """Off the diagonal the lumped tangent is exactly the consistent k0 B^T B term.

    AT1 at zero drive has no reaction tangent (a0 is constant), so its K is k0 B^T B alone;
    PF-CZM's k0 differs from it only by c_alpha.
    """
    phi = np.full(20, 0.1)
    sim_at1, integrator_at1 = _integrator("at1", lump=False)
    k_grad_at1 = _tangent(sim_at1, integrator_at1, phi)
    sim, integrator = _integrator("wu_pfczm", lump=True)
    K = _tangent(sim, integrator, phi)
    scale = (
        sim_at1.Constit.PF_ASB.Params.c_alpha / sim.Constit.PF_ASB.Params.c_alpha
    )  # k0 = 2 Gc ell / c_alpha
    off = ~np.eye(20, dtype=bool)
    np.testing.assert_allclose(K[off], scale * k_grad_at1[off], rtol=1e-12, atol=1e-14)
    # The PF-CZM reaction tangent (alpha'' < 0) sits on the diagonal only.
    assert np.all(np.diag(K) < scale * np.diag(k_grad_at1))


@pytest.mark.parametrize("model", sorted(_MODELS))
def test_hex20_lumped_reaction_keeps_the_total_of_a_non_uniform_drive(model):
    """A drive H that varies from Gauss point to Gauss point: the lump still sums to the consistent total.

    Per point, the reaction R1_g w_g dV_g is shared out by N_i^2 / sum_j N_j^2, so the nodal sum
    is the element quadrature of R1 for any GP field, which is the consistent
    sum_i int R1 N_i dV by the partition of unity. The gradient term is the same in both and
    cancels in the difference of two phase fields.
    """
    phi = 0.05 + 0.02 * np.random.default_rng(1).random(20)
    try:
        totals = {}
        for lump in (True, False):
            sim, integrator = _integrator(model, lump=lump)
            _set_drive(sim, 2.0e8)
            r = _residual(sim, integrator, phi)
            _set_drive(sim, 0.0)
            r0 = _residual(sim, integrator, phi)
            totals[lump] = (r.sum(), r0.sum())
        # The drive is not uniform: its reaction differs between Gauss points.
        assert abs(totals[True][0] - totals[True][1]) > 1e-3 * abs(totals[True][1])
        np.testing.assert_allclose(totals[True][0], totals[False][0], rtol=1e-12)
        np.testing.assert_allclose(totals[True][1], totals[False][1], rtol=1e-12)
    finally:
        for lump in (True, False):
            _set_drive(_integrator(model, lump=lump)[0], 0.0)
