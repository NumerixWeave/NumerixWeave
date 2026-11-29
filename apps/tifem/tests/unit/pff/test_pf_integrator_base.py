"""PFIntegratorBase: driver/history gating of PF_R, the nodal-diagonal preconditioner,
and the row-sum lumped damage mass."""

from __future__ import annotations

import gc
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from ticonstit.PFF.decomposition_adapter import ASB, SPALL
from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
from ticonstit.PFF.UniPF_Frac import UniPF_Frac
from tifem.Elements.Element_class_TL import Element
from tifem.FE_integrators._block_jacobi_assembly import assemble_nodal_diagonal_blocks_1d
from tifem.FE_integrators._pf_base import PFIntegratorBase
from tifem.FE_integrators.FE_integrator_Vpf import ViscoplasticPFIntegrator
from tifem.Ref_elements.HEX8 import Hexahedron8R
from tisolvers.linear import DiagonalPreconditioner, LayoutSpec


@pytest.fixture(autouse=True)
def _fresh_taichi():
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


_K_BULK = 80e9
_MU_SHEAR = 30e9
_STRESS_VOIGT = np.array([100e6, -50e6, 20e6, 10e6, -5e6, 15e6], dtype=np.float64)
_STRAIN_VOIGT = np.array([1e-3, 2e-3, 1.5e-3, 0.5e-3, -0.3e-3, 0.2e-3], dtype=np.float64)
_HISTORY = 1e-10
_PF_PARAMS = {
    "Gc": 2700.0,
    "ell": 0.01,
    "kappa": 1e-6,
    "xi": 1.0,
    "m": 2.0,
    "a1": 1.0,
    "a2": 0.0,
    "a3": 0.0,
    "eta_d": 0.0,
}


def _build_mock_sim(allocate_history: bool = True, has_spall: bool = True):
    """Single-HEX8 sim with real ASB/SPALL adapters; no ``History`` attribute if not allocated."""

    @ti.data_oriented
    class MockSim:
        def __init__(self):
            self.dim = 3
            self.NELM = 1
            self.Nnodes = 8
            self.nverts = 8
            self.default_fp = ti.f64

            self.ref_element = Hexahedron8R(reducedI=False)
            self.element = Element(self.ref_element)
            nGP = self.element.nGP

            coords = np.array(
                [
                    [0, 0, 0],
                    [1, 0, 0],
                    [1, 1, 0],
                    [0, 1, 0],
                    [0, 0, 1],
                    [1, 0, 1],
                    [1, 1, 1],
                    [0, 1, 1],
                ],
                dtype=np.float64,
            )
            self.Nodes_xyz_global = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.Nodes_xyz_global.from_numpy(coords)

            self.ICON = ti.field(ti.i32, shape=(self.NELM, self.nverts))
            self.ICON.from_numpy(
                np.arange(self.Nnodes, dtype=np.int32).reshape(self.NELM, self.nverts)
            )

            self.Phi = ti.field(ti.f64, shape=(self.Nnodes,))
            self.dPhi = ti.field(ti.f64, shape=(self.Nnodes,))
            self.Force_phi = ti.field(ti.f64, shape=(self.Nnodes,))
            self.Phi.fill(0.0)
            self.dPhi.fill(0.0)
            self.Force_phi.fill(0.0)

            self.Stress = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Strain = ti.Vector.field(6, ti.f64, shape=(self.NELM, nGP))
            self.Stress.fill(0.0)
            self.Strain.fill(0.0)
            for e in range(self.NELM):
                for g in range(nGP):
                    self.Stress[e, g] = ti.Vector(_STRESS_VOIGT.tolist())
                    self.Strain[e, g] = ti.Vector(_STRAIN_VOIGT.tolist())

            if allocate_history:
                self.History = ti.field(ti.f64, shape=(self.NELM, nGP))
                for e in range(self.NELM):
                    for g in range(nGP):
                        self.History[e, g] = _HISTORY

            self.Vol0 = ti.field(ti.f64, shape=(self.NELM, nGP))
            self.Vol0.fill(1.0)

            self.K_by_mat = ti.field(ti.f64, shape=(1,))
            self.mu_by_mat = ti.field(ti.f64, shape=(1,))
            self.K_by_mat[0] = _K_BULK
            self.mu_by_mat[0] = _MU_SHEAR
            self.mat_id_ti = ti.field(ti.i32, shape=(self.NELM,))
            self.mat_id_ti.fill(0)

            self.KPF = ti.field(ti.f64, shape=(self.NELM, self.nverts, self.nverts))
            self.PF_PreC = ti.field(ti.f64, shape=(self.NELM, self.nverts))
            self.PF_GlobalDiag = ti.field(ti.f64, shape=(self.Nnodes,))

            decomp = StrainEnergyDecomposition()
            asb_adapter = ASB(decomp)
            pf_asb = UniPF_Frac(_PF_PARAMS, asb_adapter, drive_mode="dev")
            pf_spall = None
            if has_spall:
                spall_adapter = SPALL(decomp)
                pf_spall = UniPF_Frac(_PF_PARAMS, spall_adapter, drive_mode="plus")

            self.Constit = SimpleNamespace(
                PFtype="AT2",
                has_asb=True,
                has_spall=has_spall,
                PF_ASB=pf_asb,
                PF_Spall=pf_spall,
            )

        @ti.func
        def get_el_pos(self, element):
            res = ti.Matrix.zero(ti.f64, 8, 3)
            for i in range(8):
                res[i, 0] = self.Nodes_xyz_global[i][0]
                res[i, 1] = self.Nodes_xyz_global[i][1]
                res[i, 2] = self.Nodes_xyz_global[i][2]
            return res

        @ti.func
        def map_scalar_node_to_elem(self, element, field):
            res = ti.Vector.zero(ti.f64, 8)
            for i in range(8):
                res[i] = field[self.ICON[element, i]]
            return res

    return MockSim()


def test_instant_drive_without_history_matches_reference():
    sim = _build_mock_sim(allocate_history=False, has_spall=False)
    assert not hasattr(sim, "History")

    integrator = ViscoplasticPFIntegrator(sim)
    assert integrator._f_hist is None
    assert integrator._uses_history is False

    sim.Force_phi.fill(0.0)
    integrator.PF_R()
    force_phi = sim.Force_phi.to_numpy()
    assert np.isfinite(force_phi).all(), "Force_phi contains NaN/Inf"
    assert np.abs(force_phi).max() > 0.0, (
        f"Force_phi is trivially zero under instant-drive: {force_phi}"
    )

    # Reference: Hold = 0, Phi = 0, residual driven by ASB.psi_drive_instant.
    pf = sim.Constit.PF_ASB
    out_ref = ti.field(ti.f64, shape=(sim.Nnodes,))
    out_ref.fill(0.0)

    @ti.kernel
    def _ref_assemble():
        ti.loop_config(block_dim=256)
        for element in ti.ndrange(sim.NELM):
            Rpf_op = sim.element.Nvec(0.0)
            Nodes_xyz = sim.get_el_pos(element)
            PhiVec = sim.map_scalar_node_to_elem(element, sim.Phi) + sim.map_scalar_node_to_elem(
                element, sim.dPhi
            )
            for GPi in ti.ndrange(sim.element.nGP):
                K_el = sim.K_by_mat[sim.mat_id_ti[element]]
                mu_el = sim.mu_by_mat[sim.mat_id_ti[element]]
                stress = sim.Stress[element, GPi]
                PhiGP = sim.element.val_at_GP(GPi, PhiVec)
                H = pf.psi_drive_instant(K_el, mu_el, stress, 1.0)
                a0, k0, s0 = pf.phase_coeffs(PhiGP, H)
                R1 = a0 + s0
                gradPhi = sim.element.valGrad_at_GP(GPi, Nodes_xyz, PhiVec)
                Rpf_op += sim.element.Domain_SF_GScalar(
                    GPi, R1, sim.Vol0[element, GPi]
                ) + sim.element.Domain_Grad_GVec(GPi, k0 * gradPhi, Nodes_xyz)
            for i in range(sim.nverts):
                node = sim.ICON[element, i]
                ti.atomic_add(out_ref[node], Rpf_op[i])

    _ref_assemble()
    ref = out_ref.to_numpy()
    np.testing.assert_allclose(
        force_phi,
        ref,
        rtol=1e-12,
        atol=1e-14,
        err_msg=(
            "Instant-drive residual does not match independent "
            "psi_drive_instant + phase_coeffs reference"
        ),
    )


def test_spall_and_shear_drivers_are_isolated_and_additive():
    sim = _build_mock_sim(allocate_history=True, has_spall=True)

    # Spall-only.
    spall_inst = ViscoplasticPFIntegrator(sim)
    spall_inst._drive_spall = True
    spall_inst._drive_shear = False
    sim.Force_phi.fill(0.0)
    spall_inst.PF_R()
    force_spall_only = sim.Force_phi.to_numpy().copy()

    # Shear-only (each instance specialises its own kernel on the _drive_* bools).
    shear_inst = ViscoplasticPFIntegrator(sim)
    shear_inst._drive_spall = False
    shear_inst._drive_shear = True
    sim.Force_phi.fill(0.0)
    shear_inst.PF_R()
    force_shear_only = sim.Force_phi.to_numpy().copy()

    # Both on (default).
    both_inst = ViscoplasticPFIntegrator(sim)
    sim.Force_phi.fill(0.0)
    both_inst.PF_R()
    force_both = sim.Force_phi.to_numpy().copy()

    for name, arr in (
        ("spall_only", force_spall_only),
        ("shear_only", force_shear_only),
        ("both", force_both),
    ):
        assert np.isfinite(arr).all(), f"{name} Force_phi has NaN/Inf"
        assert np.abs(arr).max() > 0.0, f"{name} Force_phi trivially zero"

    np.testing.assert_allclose(
        force_spall_only + force_shear_only,
        force_both,
        rtol=1e-12,
        atol=1e-14,
        err_msg=(
            "Spall-only + shear-only residual != both-on residual; "
            "per-driver ti.static gating leaks across instances"
        ),
    )

    assert not np.allclose(force_spall_only, force_shear_only, rtol=1e-3), (
        "Spall-only and shear-only residuals are numerically identical — "
        "_drive_* flags are not gating the branches at JIT"
    )


def test_assemble_global_diag_scatters_kpf_diagonal_to_nodes():
    sim = _build_mock_sim(allocate_history=True, has_spall=True)
    integrator = ViscoplasticPFIntegrator(sim)
    integrator.PF_K()
    integrator.assemble_global_diag()

    kpf = sim.KPF.to_numpy()
    icon = sim.ICON.to_numpy()
    expected = np.zeros(sim.Nnodes)
    for e in range(sim.NELM):
        for v in range(sim.nverts):
            expected[icon[e, v]] += kpf[e, v, v]
    np.testing.assert_allclose(sim.PF_GlobalDiag.to_numpy(), expected, rtol=1e-12, atol=0.0)


def test_preconditioner_inverts_summed_nodal_diagonal_not_sum_of_inverses():
    # Two 2-node "elements" sharing node 1:
    #   element 0 -> global nodes [0, 1]
    #   element 1 -> global nodes [1, 2]
    NELM, nverts, nnodes = 2, 2, 3
    icon = ti.field(ti.i32, shape=(NELM, nverts))
    icon.from_numpy(np.array([[0, 1], [1, 2]], dtype=np.int32))

    # Element stiffness; only the (v, v) diagonal is read by the assembler.
    # Pick differing diagonals at the shared node so Σ(1/d) != 1/Σ(d).
    d00, d01 = 2.0, 5.0  # element 0 local-node diagonals (nodes 0, 1)
    d10, d11 = 8.0, 3.0  # element 1 local-node diagonals (nodes 1, 2)
    kpf = ti.field(ti.f64, shape=(NELM, nverts, nverts))
    kpf_np = np.zeros((NELM, nverts, nverts), dtype=np.float64)
    kpf_np[0, 0, 0], kpf_np[0, 1, 1] = d00, d01
    kpf_np[1, 0, 0], kpf_np[1, 1, 1] = d10, d11
    kpf.from_numpy(kpf_np)

    gdiag = ti.field(ti.f64, shape=(nnodes,))
    gdiag.fill(0.0)
    assemble_nodal_diagonal_blocks_1d(kpf, icon, NELM, nverts, gdiag)

    # Node 1 is shared: D[1] = d01 + d10 (assembled global diagonal).
    D = gdiag.to_numpy()
    np.testing.assert_allclose(D, [d00, d01 + d10, d11], rtol=1e-12)

    # Apply the tisolvers DiagonalPreconditioner with r = ones.
    layout = LayoutSpec(ndim=1, dims=(nnodes,), kind="scalar")
    precond = DiagonalPreconditioner(layout, gdiag, eps=1e-10)
    r = ti.field(ti.f64, shape=(nnodes,))
    z = ti.field(ti.f64, shape=(nnodes,))
    r.fill(1.0)
    precond.apply(z, r)
    z_np = z.to_numpy()

    # Correct diagonal-Jacobi: z[1] = 1 / (d01 + d10).
    np.testing.assert_allclose(z_np[1], 1.0 / (d01 + d10), rtol=1e-12)
    np.testing.assert_allclose(z_np[0], 1.0 / d00, rtol=1e-12)
    np.testing.assert_allclose(z_np[2], 1.0 / d11, rtol=1e-12)

    # And it must NOT be the legacy bug Σ(1/d) = 1/d01 + 1/d10 at the shared
    # node (which would be ~0.325 vs the correct 0.125).
    buggy_shared = 1.0 / d01 + 1.0 / d10
    assert not np.isclose(z_np[1], buggy_shared), (
        f"shared-node preconditioner regressed to the Σ(1/d) bug: "
        f"got {z_np[1]}, buggy value {buggy_shared}"
    )


# Lumped damage mass on a bare HEX8 sim.
class _FakeConstit:
    PFtype = "AT2"  # any non-CZM value; only affects get_state dispatch (unused here)


@ti.data_oriented
class _FakeSim:
    """A bare-bones single-/multi-element hex Sim with Mass_phi and Mass_phi_shear."""

    def __init__(self, coords: np.ndarray, icon: np.ndarray, *, reducedI: bool):
        self.default_fp = ti.f64
        self.dim = 3
        self.element = Element(Hexahedron8R(reducedI=reducedI, ti_type=ti.f64))
        self.nverts = self.element.nverts
        self.NELM = int(icon.shape[0])
        self.Nnodes = int(coords.shape[0])
        self.Constit = _FakeConstit()

        self.position = ti.Vector.field(3, ti.f64, shape=self.Nnodes)
        self.position.from_numpy(coords.astype(np.float64))
        self.ICON = ti.field(ti.i32, shape=(self.NELM, self.nverts))
        self.ICON.from_numpy(icon.astype(np.int32))
        self.Mass_phi = ti.field(ti.f64, shape=self.Nnodes)
        self.Mass_phi.fill(0.0)
        self.Mass_phi_shear = ti.field(ti.f64, shape=self.Nnodes)
        self.Mass_phi_shear.fill(0.0)

        # Read by PFIntegratorBase.__init__; unused by lumped_damage_mass.
        self.Phi = ti.field(ti.f64, shape=self.Nnodes)
        self.dPhi = ti.field(ti.f64, shape=self.Nnodes)
        self.Force_phi = ti.field(ti.f64, shape=self.Nnodes)
        self.KPF = ti.field(ti.f64, shape=(self.NELM, self.nverts, self.nverts))
        self.PF_PreC = ti.field(ti.f64, shape=(self.NELM, self.nverts))

    @ti.func
    def get_el_pos(self, element):
        return ti.Matrix.rows([self.position[self.ICON[element, i]] for i in range(self.nverts)])


# HEX8 corner ordering matches Ref_elements/HEX8.fill_verts.
_UNIT_HEX = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)
_UNIT_ICON = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)


def _build(coords, icon, *, reducedI=False):
    sim = _FakeSim(coords, icon, reducedI=reducedI)
    integ = PFIntegratorBase(sim)
    return sim, integ


def _two_hex_stack():
    """Two stacked unit hexes sharing the mid face -> uniform mesh, vol=2."""
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 2.0],
            [1.0, 0.0, 2.0],
            [1.0, 1.0, 2.0],
            [0.0, 1.0, 2.0],
        ],
        dtype=np.float64,
    )
    icon = np.array(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [4, 5, 6, 7, 8, 9, 10, 11],
        ],
        dtype=np.int32,
    )
    return coords, icon


def _target(sim, name):
    return None if name == "Mass_phi" else getattr(sim, name)


@pytest.mark.parametrize("field", ["Mass_phi", "Mass_phi_shear"])
def test_lumped_damage_mass_unit_hex8_is_eta_v_over_8(field):
    sim, integ = _build(_UNIT_HEX, _UNIT_ICON)
    integ.lumped_damage_mass(1.0, _target(sim, field))
    np.testing.assert_allclose(getattr(sim, field).to_numpy(), np.full(8, 1.0 / 8.0), rtol=1e-10)


@pytest.mark.parametrize("field", ["Mass_phi", "Mass_phi_shear"])
def test_lumped_damage_mass_conserves_eta_volume_and_is_positive(field):
    sim, integ = _build(*_two_hex_stack())
    integ.lumped_damage_mass(0.7, _target(sim, field))
    mass = getattr(sim, field).to_numpy()
    assert mass.sum() == pytest.approx(0.7 * 2.0, rel=1e-10)
    assert np.all(mass > 0.0)


@pytest.mark.parametrize("eta", [0.0, -1.0, float("nan"), float("inf")])
def test_lumped_damage_mass_rejects_invalid_viscosity(eta):
    _sim, integ = _build(_UNIT_HEX, _UNIT_ICON)
    with pytest.raises(ValueError):
        integ.lumped_damage_mass(eta)


def test_lumped_damage_mass_rejects_non_finite_assembly():
    bad_coords = _UNIT_HEX.copy()
    bad_coords[0, 0] = np.nan
    _sim, integ = _build(bad_coords, _UNIT_ICON)
    with pytest.raises(ValueError, match="non-finite damage-mass"):
        integ.lumped_damage_mass(1.0)


def test_lumped_damage_mass_is_linear_in_eta_and_not_additive_on_reentry():
    sim, integ = _build(*_two_hex_stack())
    integ.lumped_damage_mass(0.3)
    mass1 = sim.Mass_phi.to_numpy().copy()
    integ.lumped_damage_mass(1.7)
    np.testing.assert_allclose(sim.Mass_phi.to_numpy(), mass1 * (1.7 / 0.3), rtol=1e-10)


def test_shear_lump_leaves_spall_lump_untouched():
    sim, integ = _build(*_two_hex_stack())
    integ.lumped_damage_mass(0.5)
    spall_before = sim.Mass_phi.to_numpy().copy()
    integ.lumped_damage_mass(1.2, sim.Mass_phi_shear)

    np.testing.assert_array_equal(sim.Mass_phi.to_numpy(), spall_before)
    np.testing.assert_allclose(
        sim.Mass_phi_shear.to_numpy(), spall_before * (1.2 / 0.5), rtol=1e-10
    )


# ---------------------------------------------------------------------------
# Forward-Euler damage CFL: the per-GP reaction tangent PF_R reduces
# ---------------------------------------------------------------------------
_FAMILIES = {
    "at1": {"Gc": 2.7e3, "ell": 1e-3, "kappa": 1e-6, "xi": 1.0, "m": 2.0, "a1": 2.0, "a2": -0.5},
    "at2": {"Gc": 2.7e3, "ell": 1e-3, "kappa": 1e-6, "xi": 0.0, "m": 2.0, "a1": 2.0, "a2": -0.5},
    "wu_pfczm": {
        "Gc": 2.7e3,
        "ell": 1e-3,
        "kappa": 1e-8,
        "xi": 2.0,
        "m": 2.0,
        "a1": 60.0,
        "a2": -0.5,
    },
    "zhang_spall_pfczm": {
        "Gc": 2.7e3,
        "ell": 1e-3,
        "kappa": 1e-8,
        "xi": 2.0,
        "m": 2.5,
        "a1": 60.0,
        "a2": 0.1748,
        "c_alpha": np.pi,
    },
}


@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_reaction_tangent_is_the_derivative_of_the_pf_r_local_residual(family):
    """K2 = d(a0 + s0)/dd at frozen H, s0 in PF_R's coupled form (1 - d_o) s0(d_c, H)."""
    sim = _build_mock_sim(allocate_history=False, has_spall=False)
    integrator = ViscoplasticPFIntegrator(sim)
    pf = UniPF_Frac(_FAMILIES[family], ASB(StrainEnergyDecomposition()), drive_mode="dev")

    # Kernel inputs (d, d_o, H) and outputs (K2, residual) in fields: this module's
    # ``from __future__ import annotations`` rules out scalar kernel arguments.
    inp = ti.field(ti.f64, shape=3)
    out = ti.field(ti.f64, shape=2)

    @ti.kernel
    def _eval():
        d, d_o, H = inp[0], inp[1], inp[2]
        d_c = 1.0 - (1.0 - d) * (1.0 - d_o)
        out[0] = integrator._reaction_tangent(pf, d, d_c, d_o, H)
        a0, _k0, _s0 = pf.phase_coeffs(d, H)
        _a0, _k0c, s0_c = pf.phase_coeffs(d_c, H)
        out[1] = a0 + (1.0 - d_o) * s0_c

    def evaluate(d, d_o, H):
        inp.from_numpy(np.array([d, d_o, H], dtype=np.float64))
        _eval()
        return float(out[0]), float(out[1])

    def tangent(d, d_o, H):
        return evaluate(d, d_o, H)[0]

    def residual(d, d_o, H):
        return evaluate(d, d_o, H)[1]

    h = 1e-6
    for d in (0.05, 0.3, 0.7):
        for d_o in (0.0, 0.4):
            for H in (0.0, 1.0e3, 3.0e6):
                fd = (residual(d + h, d_o, H) - residual(d - h, d_o, H)) / (2.0 * h)
                k2 = tangent(d, d_o, H)
                scale = abs(fd) + pf.Params.Gc / (pf.Params.c_alpha * pf.Params.ell)
                assert abs(k2 - fd) <= 1e-6 * scale, (family, d, d_o, H, k2, fd)


def _set_phi(sim, values):
    sim.Phi.from_numpy(np.asarray(values, dtype=np.float64))


def test_pf_r_reduces_the_largest_local_reaction_tangent():
    sim = _build_mock_sim(allocate_history=False, has_spall=False)
    integrator = ViscoplasticPFIntegrator(sim)
    integrator.enable_reaction_max()
    phi = np.linspace(0.0, 0.7, sim.Nnodes)
    _set_phi(sim, phi)
    integrator._f_reaction_max.fill(0.0)
    integrator.PF_R()
    reduced = float(integrator._f_reaction_max[0])

    pf = sim.Constit.PF_ASB
    gp_k2 = ti.field(ti.f64, shape=(sim.element.nGP,))

    @ti.kernel
    def _ref():
        for GPi in range(sim.element.nGP):
            PhiVec = sim.map_scalar_node_to_elem(0, sim.Phi)
            d = sim.element.val_at_GP(GPi, PhiVec)
            # PF_R's undegraded ASB drive: Sim.Stress / g(d) at the mechanical damage.
            H = pf.psi_drive_instant_effective(
                sim.K_by_mat[0], sim.mu_by_mat[0], sim.Stress[0, GPi], 1.0, pf.degradation(d)
            )
            K_raw, _a0, _k0, _s0 = pf.phase_tangent_coeffs_raw(d, H)
            gp_k2[GPi] = K_raw

    _ref()
    expected = max(0.0, float(gp_k2.to_numpy().max()))
    assert expected > 0.0
    assert reduced == pytest.approx(expected, rel=1e-12)
    # The residual is unchanged by the reduction (to rounding: LLVM may contract the
    # specialised kernel differently, a few ulp).
    force_tracked = sim.Force_phi.to_numpy().copy()
    plain = ViscoplasticPFIntegrator(sim)
    sim.Force_phi.fill(0.0)
    plain.PF_R()
    np.testing.assert_allclose(sim.Force_phi.to_numpy(), force_tracked, rtol=1e-14, atol=0.0)


def test_pf_r_skips_fully_broken_elements():
    sim = _build_mock_sim(allocate_history=False, has_spall=False)
    integrator = ViscoplasticPFIntegrator(sim)
    integrator.enable_reaction_max()
    _set_phi(sim, np.full(sim.Nnodes, 0.5))
    integrator.PF_R()
    assert float(integrator._f_reaction_max[0]) > 0.0
    _set_phi(sim, np.ones(sim.Nnodes))
    integrator._f_reaction_max.fill(0.0)
    integrator.PF_R()
    assert float(integrator._f_reaction_max[0]) == 0.0


# ---------------------------------------------------------------------------
# Saturated elements leave the reaction limit
# ---------------------------------------------------------------------------
def _reference_reaction_max(sim):
    """max(0, max_gp K2) of the single element, recomputed outside PF_R (no saturation gate)."""
    pf = sim.Constit.PF_ASB
    gp_k2 = ti.field(ti.f64, shape=(sim.element.nGP,))

    @ti.kernel
    def _ref():
        for GPi in range(sim.element.nGP):
            PhiVec = sim.map_scalar_node_to_elem(0, sim.Phi)
            d = sim.element.val_at_GP(GPi, PhiVec)
            H = pf.psi_drive_instant_effective(
                sim.K_by_mat[0], sim.mu_by_mat[0], sim.Stress[0, GPi], 1.0, pf.degradation(d)
            )
            K_raw, _a0, _k0, _s0 = pf.phase_tangent_coeffs_raw(d, H)
            gp_k2[GPi] = K_raw

    _ref()
    return max(0.0, float(gp_k2.to_numpy().max()))


def _scale_stress(sim, factor):
    stress = sim.Stress.to_numpy()
    sim.Stress.from_numpy(stress * factor)


def _bound(reaction_max, *, scale, dt_diff, cfl=0.8):
    """The strategy's forward-Euler driver bound at the device maximum ``reaction_max``."""
    from tifem.Sim_managers.strategies.explicit_forward_euler_pff import (
        ExplicitForwardEulerPFFStrategy,
        _ReactionDriver,
    )

    driver = _ReactionDriver(reaction_max, scale, 0.0, dt_diff)
    host = SimpleNamespace(_cfl_factor=cfl)
    return ExplicitForwardEulerPFFStrategy._driver_bound(host, driver)


def test_saturated_element_with_any_drive_does_not_limit_the_step():
    """Nodes within the saturation room of 1: no K2, so the bound is the diffusion limit."""
    from tifem.FE_integrators._pf_base import _REACTION_SATURATION_ROOM as room

    sim = _build_mock_sim(allocate_history=False, has_spall=False)
    integrator = ViscoplasticPFIntegrator(sim)
    integrator.enable_reaction_max()
    dt_diff = 1.0e-9
    for factor in (1.0, 1.0e3, 1.0e6):
        _scale_stress(sim, factor)
        _set_phi(sim, np.full(sim.Nnodes, 1.0 - 0.5 * room))
        integrator._f_reaction_max.fill(0.0)
        integrator.PF_R()
        assert float(integrator._f_reaction_max[0]) == 0.0
        bound, _lam, _k2 = _bound(integrator._f_reaction_max, scale=1.0, dt_diff=dt_diff)
        assert bound == dt_diff
        _scale_stress(sim, 1.0 / factor)


def test_saturated_element_limited_the_step_without_the_gate(monkeypatch):
    """The same state with the gate at exact 1 (room 0): K2 grows with the drive, dt collapses."""
    from tifem.FE_integrators import _pf_base

    monkeypatch.setattr(_pf_base, "_REACTION_SATURATION_ROOM", 0.0)
    sim = _build_mock_sim(allocate_history=False, has_spall=False)
    integrator = ViscoplasticPFIntegrator(sim)
    integrator.enable_reaction_max()
    _set_phi(sim, np.full(sim.Nnodes, 1.0 - 0.5e-3))
    bounds = []
    for factor in (1.0, 1.0e3):
        _scale_stress(sim, factor)
        integrator._f_reaction_max.fill(0.0)
        integrator.PF_R()
        bounds.append(_bound(integrator._f_reaction_max, scale=1.0, dt_diff=1.0e-9)[0])
        _scale_stress(sim, 1.0 / factor)
    assert bounds[0] < 1.0e-9
    assert bounds[1] < 1.0e-5 * bounds[0]


@pytest.mark.parametrize(
    "phi",
    [
        np.linspace(0.0, 0.7, 8),
        np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 - 2.0e-3]),
        np.array([0.999, 1.0, 0.9995, 1.0, 0.95, 1.0, 1.0, 0.9999]),
    ],
)
def test_reaction_max_below_saturation_is_the_plain_maximum(phi):
    """With any node of the element further than the room from 1, every Gauss point counts."""
    sim = _build_mock_sim(allocate_history=False, has_spall=False)
    integrator = ViscoplasticPFIntegrator(sim)
    integrator.enable_reaction_max()
    _set_phi(sim, phi)
    integrator._f_reaction_max.fill(0.0)
    integrator.PF_R()
    expected = _reference_reaction_max(sim)
    assert expected > 0.0
    assert float(integrator._f_reaction_max[0]) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("drive_factor", [30.0, 100.0])
def test_damage_approaching_one_under_the_gated_bound_is_monotone_and_bounded(drive_factor):
    """Forward Euler on one element driven towards saturation, each step at the gated bound.

    The stress is degraded with the damage as the mechanics does, so the undegraded drive H is
    constant and the residual has a stationary value d* within the saturation room of 1. Until
    the gate drops the element each step sits at the stability number cfl; the first step
    from inside the room is the diffusion limit, and the clamp and irreversibility end the
    evolution at most the room above d*. The damage never decreases, never leaves [0, 1] and
    stays uniform.
    """
    from tifem.FE_integrators._pf_base import _REACTION_SATURATION_ROOM as room
    from tifem.Sim_managers.strategies._forward_euler_pff_kernel import (
        forward_euler_damage_kernel,
    )
    from tifem.Sim_managers.strategies.explicit_dynamic import _damage_reaction_rho

    sim = _build_mock_sim(allocate_history=False, has_spall=False)
    integrator = ViscoplasticPFIntegrator(sim)
    integrator.enable_reaction_max()
    pf = sim.Constit.PF_ASB
    s = float(pf.Params.Gc) / (float(pf.Params.c_alpha) * float(pf.Params.ell))
    eta = 1.0e-6
    # HRZ lump of the uniform residual: each node carries 1/8 of the element quadrature weight.
    weight = float(sum(sim.element.GPs[g][3] for g in range(sim.element.nGP)))
    mass = ti.field(ti.f64, shape=(sim.Nnodes,))
    mass.fill(eta * s * weight / sim.Nnodes)
    scale = _damage_reaction_rho(8) / (eta * s)
    dt_diff = 1.0e-9
    cfl = 0.1
    stress0 = sim.Stress.to_numpy() * drive_factor
    g = ti.field(ti.f64, shape=1)

    @ti.kernel
    def _degradation():
        g[0] = pf.degradation(sim.Phi[0])

    def residual_at(phi_value):
        """The nodal residual of a uniform damage, with the stress degraded at it."""
        if phi_value is not None:
            _set_phi(sim, np.full(sim.Nnodes, phi_value))
        _degradation()
        sim.Stress.from_numpy(stress0 * g[0])
        sim.Force_phi.fill(0.0)
        integrator._f_reaction_max.fill(0.0)
        integrator.PF_R()
        return float(sim.Force_phi[0])

    # Stationary damage d* (R < 0 below it) by bisection.
    lo, hi = 0.5, 1.0 - 1.0e-12
    assert residual_at(lo) < 0.0 < residual_at(hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if residual_at(mid) < 0.0 else (lo, mid)
    d_star = lo
    assert 1.0 - room < d_star < 1.0

    _set_phi(sim, np.full(sim.Nnodes, 0.5))
    history = [0.5]
    dts = []
    for _ in range(5000):
        residual_at(None)
        bound, lam, _k2 = _bound(integrator._f_reaction_max, scale=scale, dt_diff=dt_diff, cfl=cfl)
        if lam > 0.0:
            # The tangent is read at the state the sweep starts from: stability number cfl.
            assert 0.5 * bound * (lam + 2.0 * cfl / dt_diff) == pytest.approx(cfl, rel=1e-12)
        dts.append(bound)
        forward_euler_damage_kernel(sim.Phi, sim.Phi, sim.Force_phi, mass, bound)
        phi = sim.Phi.to_numpy()
        assert np.ptp(phi) <= 1.0e-12
        history.append(float(phi[0]))
        if history[-1] == history[-2]:
            break

    history = np.asarray(history)
    assert history[-1] == history[-2]
    assert np.all(np.diff(history) >= 0.0)
    assert np.all((history >= 0.0) & (history <= 1.0))
    # Steps were taken at the reaction bound up to the room, then at the diffusion limit.
    entered = int(np.argmax(history >= 1.0 - room))
    assert entered > 1
    assert all(dt < dt_diff for dt in dts[: entered - 1])
    assert dts[entered] == dt_diff
    # The final damage is stationary or clamped, within the room above d*.
    assert 0.0 <= history[-1] - d_star <= room
