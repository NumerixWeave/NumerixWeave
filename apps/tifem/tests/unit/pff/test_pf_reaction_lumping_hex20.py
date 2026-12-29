"""HEX20 phase-field reaction term: nodal reaction with HRZ weights in ``PFIntegratorBase``.

Serendipity HEX20 has int N_i dV < 0 at its corners, so the consistent reaction load
int a0 N_i dV (a0 > 0 for AT1 and PF-CZM) pulled corner nodes into damage at zero drive under
the d >= 0 box. HEX20 evaluates the reaction at the nodes instead, weighted by
m_i = sum_g w_g dV_g N_i^2 / sum_j N_j^2 > 0; its tangent is diagonal and the gradient term
stays consistent.

The second half of the file checks every element type: ``PF_R`` is the gradient of one
discrete phase-field energy and ``PF_K`` its Hessian.
"""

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
from tifem.Ref_elements.HEX8 import Hexahedron8R
from tifem.Ref_elements.HEX20 import Hex20
from tifem.Ref_elements.Tet4 import Tet4
from tifem.Ref_elements.Tet10 import Tet10

# Brick edges (a, b, c): det J = a b c / 8 at every Gauss point.
_EDGES = np.array([2.0, 1.0, 0.5])
_VOLUME = float(np.prod(_EDGES))
_EPS = 2.0**-52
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
    "at1": {"Gc": 2.7, "ell": 0.5, "a2": 0.0, "kappa": 1e-6, "xi": 1.0, "m": 2.0, "a1": 1.0},
    "wu_pfczm": {"Gc": 2.7, "ell": 0.5, "a2": 0.0, "kappa": 1e-6, "xi": 2.0, "m": 2.0, "a1": 4.0},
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
def test_hex20_lumped_tangent_is_the_jacobian_of_the_residual(model):
    """At zero drive the residual is affine in phi (AT1, PF-CZM), so central differences are exact.

    The whole tangent, reaction diagonal and gradient term, equals dR/dphi column by column.
    """
    rng = np.random.default_rng(3)
    phi = 0.2 + 0.05 * rng.random(20)
    eps = 1e-3
    sim, integrator = _integrator(model, lump=True)
    K = _tangent(sim, integrator, phi)
    r = _residual(sim, integrator, phi)
    fd = np.column_stack(
        [
            (_residual(sim, integrator, phi + eps * e) - _residual(sim, integrator, phi - eps * e))
            / (2.0 * eps)
            for e in np.eye(20)
        ]
    )
    # atol: the round-off of the difference quotient.
    np.testing.assert_allclose(K, fd, rtol=1e-9, atol=1e-12 * np.abs(r).max() / eps)
    # Symmetric up to the round-off of the element quadrature.
    np.testing.assert_allclose(K, K.T, rtol=0.0, atol=16 * _EPS * np.abs(K).max())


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
    """A drive H that varies from Gauss point to Gauss point, at a uniform phase field.

    The nodal weights W_gi = N_i^2 / sum_j N_j^2 sum to 1 at every point and the reaction is
    evaluated at the common nodal value, so the nodal sum is the element quadrature of the
    reaction, the consistent sum_i int R1 N_i dV (partition of unity). The gradient term
    vanishes at a uniform field.
    """
    phi = np.full(20, 0.05)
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


# ---- PF_R is the gradient of one energy, PF_K its Hessian (all element types) ----
#
# ``PF_R`` is the gradient of one discrete phase-field energy and ``PF_K`` its Hessian.
#
# At frozen drive ``H_g`` (Gauss-point values, read at the mechanical damage ``Phi``) the
# energy of one element at the nodal damage ``phi = Phi + dPhi`` is
#
#     E = sum_g w_g Vol0_g [reac_g + k0/2 |grad phi(X_g)|^2],
#
# with the local density ``f(d; H) = Gc/(c_alpha ell) alpha(d) + (1 - kappa) omega(d) H``
# (``UniPF_Frac.local_energy_density``) and
#
# * consistent elements (HEX8, Tet4, Tet10): ``reac_g = f(d_g; H_g)``, ``d_g = sum_i N_i phi_i``;
# * HEX20: ``reac_g = sum_i (N_i^2 / sum_j N_j^2) f(phi_i; H_g)``, the reaction evaluated at the
#   nodes with positive HRZ weights (serendipity ``int N_i dV`` is negative at the corners).
#
# The tests compare ``PF_R`` with Richardson-extrapolated central differences of a test-side
# evaluation of ``E``, and ``PF_K`` with those of ``PF_R``, on one distorted (curved for the
# quadratic elements) element per type, for AT1, AT2 and Wu's PF-CZM. The tolerances are
# ``rtol = 1e-10`` of the summed magnitudes plus the round-off of the difference quotient.

_RTOL = 1e-10

# (m, a1, a2) = (2, 2, -0.5) gives omega = (1 - d)^2 exactly; the PF-CZM row is Wu's linear
# softening with a1 = 4.
_LAWS = {
    "at1": {"Gc": 2.7, "ell": 0.5, "kappa": 1e-6, "xi": 1.0, "m": 2.0, "a1": 2.0, "a2": -0.5},
    "at2": {"Gc": 2.7, "ell": 0.5, "kappa": 1e-6, "xi": 0.0, "m": 2.0, "a1": 2.0, "a2": -0.5},
    "wu": {"Gc": 2.7, "ell": 0.5, "kappa": 1e-6, "xi": 2.0, "m": 2.0, "a1": 4.0, "a2": -0.5},
}

_ELEMENTS = {
    "hex8": lambda: Hexahedron8R(reducedI=False, ti_type=ti.f64),
    "hex20": lambda: Hex20(ti_type=ti.f64),
    "tet4": lambda: Tet4(ti_type=ti.f64),
    "tet10": lambda: Tet10(ti_type=ti.f64),
}


def _distorted_nodes(ref) -> np.ndarray:
    """Reference nodes mapped by a smooth non-affine map: skewed, tapered and curved."""
    xi = ref.verts.to_numpy().astype(np.float64)
    if xi.min() < -0.5:  # hexahedra live on [-1, 1]^3
        xi = 0.5 * (xi + 1.0)
    x, y, z = xi.T
    A = np.array([[2.0, 0.3, 0.1], [0.2, 1.0, 0.25], [-0.1, 0.15, 0.5]])
    out = xi @ A.T
    out[:, 0] += 0.12 * y * z + 0.08 * x * x
    out[:, 1] += 0.10 * x * z - 0.06 * z * z
    out[:, 2] += 0.07 * x * y + 0.05 * y * y
    return out


@ti.data_oriented
class _OneElementPFSim:
    """One distorted element with a Gauss-point deviatoric stress (the ASB drive), no history."""

    def __init__(self, ref, law):
        self.dim = 3
        self.NELM = 1
        self.nverts = int(ref.nverts)
        self.Nnodes = self.nverts
        self.default_fp = ti.f64
        self.element = Element(ref)
        nGP = int(self.element.nGP)
        n = self.nverts

        self.Nodes_xyz_global = ti.Vector.field(3, ti.f64, shape=(n,))
        self.Nodes_xyz_global.from_numpy(_distorted_nodes(ref))
        self.ICON = ti.field(ti.i32, shape=(1, n))
        self.ICON.from_numpy(np.arange(n, dtype=np.int32)[None, :])

        self.Phi = ti.field(ti.f64, shape=(n,))
        self.dPhi = ti.field(ti.f64, shape=(n,))
        self.Force_phi = ti.field(ti.f64, shape=(n,))
        self.Stress = ti.Vector.field(6, ti.f64, shape=(1, nGP))
        self.Strain = ti.Vector.field(6, ti.f64, shape=(1, nGP))
        self.Vol0 = ti.field(ti.f64, shape=(1, nGP))

        self.K_by_mat = ti.field(ti.f64, shape=(1,))
        self.mu_by_mat = ti.field(ti.f64, shape=(1,))
        self.K_by_mat[0] = 80.0
        self.mu_by_mat[0] = 30.0
        self.mat_id_ti = ti.field(ti.i32, shape=(1,))

        self.KPF = ti.field(ti.f64, shape=(1, n, n))
        self.PF_PreC = ti.field(ti.f64, shape=(1, n))
        self.PF_GlobalDiag = ti.field(ti.f64, shape=(n,))

        pf = UniPF_Frac(_LAWS[law], ASB(StrainEnergyDecomposition()), drive_mode="dev")
        self.Constit = SimpleNamespace(
            PFtype="AT1", has_asb=True, has_spall=False, PF_ASB=pf, PF_Spall=None
        )
        self._fill_vol0()
        stress = np.zeros((1, nGP, 6))
        stress[0, :, 3] = 1.5 * (1.0 + 0.4 * np.arange(nGP))  # H varies over the points
        stress[0, :, 0] = 0.7
        self.Stress.from_numpy(stress)

    @ti.kernel
    def _fill_vol0(self):
        X = self.get_el_pos(0)
        for g in ti.static(range(self.element.nGP)):
            J, _dN = self.element.Jacobian_mat(g, X)
            self.Vol0[0, g] = J.determinant()

    @ti.func
    def get_el_pos(self, element):
        res = ti.Matrix.zero(ti.f64, self.nverts, 3)
        for i in ti.static(range(self.nverts)):
            for k in ti.static(range(3)):
                res[i, k] = self.Nodes_xyz_global[self.ICON[element, i]][k]
        return res

    @ti.func
    def map_scalar_node_to_elem(self, element, field):
        res = ti.Vector.zero(ti.f64, self.nverts)
        for i in ti.static(range(self.nverts)):
            res[i] = field[self.ICON[element, i]]
        return res


@ti.kernel
def _energy(integ: ti.template()) -> ti.f64:
    """The element energy above at ``Phi + dPhi``, drive frozen at ``Phi``."""
    sim = integ.Sim
    pf = integ._constitutive.PF_ASB
    total = 0.0
    X = sim.get_el_pos(0)
    phi_mech = sim.map_scalar_node_to_elem(0, sim.Phi)
    phi = phi_mech + sim.map_scalar_node_to_elem(0, sim.dPhi)
    for _ in range(1):  # one serial pass; runtime loops keep the kernel small to compile
        for g in range(sim.element.nGP):
            H = integ._gp_drive(0, 0, g, X, phi_mech, 0.0)
            w = sim.element.GPs[g][3]
            wV = sim.Vol0[0, g] * w
            if ti.static(integ._lump_reaction):
                SF = sim.element.SF_at_GP(g)
                s2 = 0.0
                for i in range(integ.nverts):
                    s2 += SF[i] * SF[i]
                for i in range(integ.nverts):
                    total += wV * SF[i] * SF[i] / s2 * pf.local_energy_density(phi[i], H)
            else:
                total += wV * pf.local_energy_density(sim.element.val_at_GP(g, phi), H)
            _a0, k0, _s0 = pf.phase_coeffs(0.0, H)
            grad = sim.element.valGrad_at_GP(g, X, phi)
            total += 0.5 * k0 * grad.dot(grad) * wV
    return total


_CACHE: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _rig_cache():
    """One (sim, integrator) per (element, law): each JIT takes seconds (HEX20 about 10 s).

    Dropped and collected at module end while their Taichi program is alive (lesson L507).
    """
    _CACHE.clear()
    yield
    _CACHE.clear()
    gc.collect()


def _rig(element, law):
    key = (element, law)
    if key not in _CACHE:
        sim = _OneElementPFSim(_ELEMENTS[element](), law)
        _CACHE[key] = (sim, ViscoplasticPFIntegrator(sim))
    return _CACHE[key]


def _energy_set(sim, phi_mech, dphi):
    sim.Phi.from_numpy(np.asarray(phi_mech, dtype=np.float64))
    sim.dPhi.from_numpy(np.asarray(dphi, dtype=np.float64))


def _energy_residual(sim, integ, phi_mech, dphi):
    _energy_set(sim, phi_mech, dphi)
    sim.Force_phi.fill(0.0)
    integ.PF_R()
    return sim.Force_phi.to_numpy()


def _energy_tangent(sim, integ, phi_mech, dphi):
    _energy_set(sim, phi_mech, dphi)
    integ.PF_K()
    return sim.KPF.to_numpy()[0]


def _energy_at(sim, integ, phi_mech, dphi):
    _energy_set(sim, phi_mech, dphi)
    return float(_energy(integ))


def _richardson(f, h):
    """Fourth-order central difference of ``f(t)`` at 0 from steps ``h`` and ``h / 2``."""
    d1 = (f(h) - f(-h)) / (2.0 * h)
    d2 = (f(0.5 * h) - f(-0.5 * h)) / h
    return (4.0 * d2 - d1) / 3.0


def _energy_state(n, seed):
    rng = np.random.default_rng(seed)
    phi_mech = 0.15 + 0.3 * rng.random(n)
    dphi = 0.05 * (rng.random(n) - 0.5)
    return phi_mech, dphi, rng


@pytest.mark.parametrize("law", sorted(_LAWS))
@pytest.mark.parametrize("element", sorted(_ELEMENTS))
def test_residual_is_the_gradient_of_the_energy(element, law):
    sim, integ = _rig(element, law)
    assert integ._lump_reaction is (element == "hex20")
    n = sim.Nnodes
    phi_mech, dphi, rng = _energy_state(n, 11)
    R = _energy_residual(sim, integ, phi_mech, dphi)
    E0 = _energy_at(sim, integ, phi_mech, dphi)
    h = 1e-3
    worst = 0.0
    for v in [*np.eye(n)[:4], *(rng.standard_normal((4, n)))]:
        dE = _richardson(lambda t, v=v: _energy_at(sim, integ, phi_mech, dphi + t * v), h)
        tol = _RTOL * np.abs(R * v).sum() + 64.0 * _EPS * abs(E0) / h
        assert abs(R @ v - dE) <= tol, (R @ v, dE, tol)
        worst = max(worst, abs(R @ v - dE) / tol)
    print(f"{element} {law}: max |R.v - dE/dt| / tol = {worst:.2e}")


@pytest.mark.parametrize("law", sorted(_LAWS))
@pytest.mark.parametrize("element", sorted(_ELEMENTS))
def test_tangent_is_the_hessian_of_the_energy(element, law):
    sim, integ = _rig(element, law)
    n = sim.Nnodes
    phi_mech, dphi, rng = _energy_state(n, 5)
    K = _energy_tangent(sim, integ, phi_mech, dphi)
    R0 = _energy_residual(sim, integ, phi_mech, dphi)
    # Symmetric up to the round-off of the element quadrature.
    np.testing.assert_allclose(K, K.T, rtol=0.0, atol=16 * _EPS * np.abs(K).max())
    h = 1e-3
    worst = 0.0
    for v in [*np.eye(n)[:4], *(rng.standard_normal((4, n)))]:
        dR = _richardson(lambda t, v=v: _energy_residual(sim, integ, phi_mech, dphi + t * v), h)
        tol = _RTOL * (np.abs(K) @ np.abs(v)) + 64.0 * _EPS * np.abs(R0).max() / h
        err = np.abs(K @ v - dR)
        assert np.all(err <= tol), (err / tol).max()
        worst = max(worst, float((err / tol).max()))
    print(f"{element} {law}: max |K v - dR/dt| / tol = {worst:.2e}")


@pytest.mark.parametrize("law", sorted(_LAWS))
def test_hex20_reaction_tangent_is_diagonal_and_the_gradient_term_consistent(law):
    """Off the diagonal the HEX20 tangent is the consistent ``k0 B^T B`` term alone."""
    sim, integ = _rig("hex20", law)
    n = sim.Nnodes
    phi_mech, dphi, _rng = _energy_state(n, 2)
    K = _energy_tangent(sim, integ, phi_mech, dphi)
    _energy_set(sim, phi_mech, dphi)
    k0 = sim.Constit.PF_ASB.Params.Gc * 2.0 * sim.Constit.PF_ASB.Params.ell
    k0 /= sim.Constit.PF_ASB.Params.c_alpha
    lap = _gradient_matrix(sim)
    off = ~np.eye(n, dtype=bool)
    np.testing.assert_allclose(K[off], k0 * lap[off], rtol=0.0, atol=1e-13 * np.abs(K).max())


def _gradient_matrix(sim):
    """``sum_g dN/dx dN/dx^T Vol0 w`` of the rig's element."""
    out = ti.field(ti.f64, shape=(sim.nverts, sim.nverts))

    @ti.kernel
    def fill():
        X = sim.get_el_pos(0)
        for g in ti.static(range(sim.element.nGP)):
            _J, dN = sim.element.Jacobian_mat(g, X)
            wV = sim.Vol0[0, g] * sim.element.GPs[g][3]
            for i, j in ti.ndrange(sim.nverts, sim.nverts):
                acc = 0.0
                for k in ti.static(range(3)):
                    acc += dN[i, k] * dN[j, k]
                out[i, j] += acc * wV

    fill()
    return out.to_numpy()


# ---- PF_dE: the energy change of a box solve, formed per Gauss point in f64 ----


def _energy_change(sim, integ, phi_new, phi_old):
    n = sim.Nnodes
    new = ti.field(ti.f64, shape=(n,))
    old = ti.field(ti.f64, shape=(n,))
    new.from_numpy(np.asarray(phi_new, dtype=np.float64))
    old.from_numpy(np.asarray(phi_old, dtype=np.float64))
    out = ti.field(ti.f64, shape=3)
    integ.PF_dE(new, old, out)
    return out.to_numpy()


@pytest.mark.parametrize("law", sorted(_LAWS))
@pytest.mark.parametrize("element", sorted(_ELEMENTS))
def test_energy_change_is_the_difference_of_the_energy_whose_gradient_is_pf_r(element, law):
    """``PF_dE(new, old)`` is ``E(new) - E(old)`` of the energy above, drive frozen at ``old``."""
    sim, integ = _rig(element, law)
    n = sim.Nnodes
    phi_old, step, _rng = _energy_state(n, 7)
    phi_new = np.clip(phi_old + step, 0.0, 1.0)
    e_new = _energy_at(sim, integ, phi_old, phi_new - phi_old)
    e_old = _energy_at(sim, integ, phi_old, np.zeros(n))
    change, scale, nonfinite = _energy_change(sim, integ, phi_new, phi_old)
    assert nonfinite == 0
    np.testing.assert_allclose(scale, abs(e_new) + abs(e_old), rtol=1e-13)
    assert abs(change - (e_new - e_old)) <= 1e-12 * scale, (change, e_new - e_old)


def test_energy_change_of_unchanged_or_nonfinite_fields():
    """Unchanged elements add exactly zero; a non-finite nodal value is counted, not summed."""
    sim, integ = _rig("hex8", "wu")
    n = sim.Nnodes
    phi, _step, _rng = _energy_state(n, 3)
    np.testing.assert_array_equal(_energy_change(sim, integ, phi, phi), [0.0, 0.0, 0.0])
    poisoned = phi.copy()
    poisoned[2] = np.nan
    np.testing.assert_array_equal(_energy_change(sim, integ, poisoned, phi), [0.0, 0.0, 1.0])
