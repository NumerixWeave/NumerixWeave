"""``ConstituentDriveLaw`` and ``DeviceConstituentDrive``: the per-constituent bulk drive.

Drive energies against the ticonstit host twins, the strain and trace gradients
against central differences, and the pair-voxel derivative scatter.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels under test.

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from ticonstit.PFF.ModalAmorDamage import modal_amor_split_host_batch
from ticonstit.PFF.SEdecomposition import (
    amor_crack_driving_energy_host,
    volumetric_energy_tensile_host,
)
from ticonstit.utils.elastic_tensor import (
    bulk_modulus_from_tensor4,
    isotropic_C4,
    isotropic_C4_from_KG,
    modal_amor_basis_from_c4,
    orthotropic_C4_from_engineering_constants,
    shear_modulus_from_tensor4,
)
from tifft.domains.composite_bulk_pf_drive import ConstituentDriveLaw, DeviceConstituentDrive

RTOL = 1.0e-10
LAW_DIMS = (4, 3, 5)
SCATTER_DIMS = (2, 2, 2)


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1.0e-300))


def _carriers():
    return {
        0: isotropic_C4_from_KG(120.0e3, 45.0e3),
        1: orthotropic_C4_from_engineering_constants(
            350.0e3, 210.0e3, 190.0e3, 0.21, 0.19, 0.24, 95.0e3, 88.0e3, 76.0e3
        ),
        2: isotropic_C4_from_KG(80.0e3, 30.0e3),
    }


def _voigt6(eps):
    return np.stack(
        [
            eps[..., 0, 0],
            eps[..., 1, 1],
            eps[..., 2, 2],
            eps[..., 0, 1],
            eps[..., 0, 2],
            eps[..., 1, 2],
        ],
        axis=-1,
    )


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1.0e-300))


def test_drive_laws_are_the_ticonstit_energies_on_a_raw_gradient_field():
    """Each family equals its host twin; the kernel symmetrises the strain it reads."""
    rng = np.random.default_rng(20260960)
    c4s = _carriers()
    laws = (
        ConstituentDriveLaw("vol_plus", bulk_modulus=bulk_modulus_from_tensor4(c4s[0])),
        ConstituentDriveLaw(
            "amor",
            bulk_modulus=bulk_modulus_from_tensor4(c4s[0]),
            shear_modulus=shear_modulus_from_tensor4(c4s[0]),
        ),
        ConstituentDriveLaw("modal_amor", C4=c4s[1]),
    )
    raw = rng.normal(scale=1.0e-3, size=(*LAW_DIMS, 3, 3))  # NOT symmetric, like sim_data.strain
    sym = 0.5 * (raw + np.swapaxes(raw, -1, -2))
    strain = ti.Matrix.field(3, 3, ti.f64, shape=LAW_DIMS)
    strain.from_numpy(raw)
    out = ti.field(ti.f64, shape=(*LAW_DIMS, 3))

    @ti.kernel
    def evaluate():
        for i, j, k in strain:
            e = strain[i, j, k]
            e = 0.5 * (e + e.transpose())
            for a in ti.static(range(3)):
                out[i, j, k, a] = laws[a].psi_plus(e)

    evaluate()
    got = out.to_numpy()
    eps6 = _voigt6(sym)
    K0 = bulk_modulus_from_tensor4(c4s[0])
    mu0 = shear_modulus_from_tensor4(c4s[0])
    assert _rel(got[..., 0], volumetric_energy_tensile_host(K0, eps6)) < RTOL
    assert _rel(got[..., 1], amor_crack_driving_energy_host(K0, mu0, eps6)) < RTOL
    ref_modal = modal_amor_split_host_batch(
        modal_amor_basis_from_c4(c4s[1]), sym.reshape(-1, 3, 3), np.ones(int(np.prod(LAW_DIMS)))
    )[2].reshape(LAW_DIMS)
    assert _rel(got[..., 2], ref_modal) < RTOL
    # A traceless state scores zero under the volumetric drive and not under the others.
    assert np.any(got[..., 1] > 0.0) and np.any(got[..., 2] > 0.0)


def test_drive_law_refuses_a_malformed_family():
    with pytest.raises(ValueError, match="unknown drive kind"):
        ConstituentDriveLaw("miehe", bulk_modulus=1.0)
    with pytest.raises(ValueError, match="bulk_modulus"):
        ConstituentDriveLaw("vol_plus", bulk_modulus=-1.0)
    with pytest.raises(ValueError, match="shear_modulus"):
        ConstituentDriveLaw("amor", bulk_modulus=1.0)
    with pytest.raises(ValueError, match="basis"):
        ConstituentDriveLaw("modal_amor")


K_BULK = 2.07e5
MU = 8.0e4


def _basis():
    """A genuinely anisotropic carrier, so the modal split is not a relabelled Amor."""
    c4 = np.asarray(isotropic_C4(K_BULK - 2.0 * MU / 3.0, MU), dtype=np.float64).copy()
    # Stiffen one axis: enough to move the eigenmodes, small enough to stay SPD.
    c4[0, 0, 0, 0] *= 1.6
    c4[1, 1, 1, 1] *= 0.8
    return modal_amor_basis_from_c4(0.5 * (c4 + np.swapaxes(c4, 0, 2)))


def _law(kind):
    if kind == "vol_plus":
        return ConstituentDriveLaw("vol_plus", bulk_modulus=K_BULK)
    if kind == "amor":
        return ConstituentDriveLaw("amor", bulk_modulus=K_BULK, shear_modulus=MU)
    return ConstituentDriveLaw("modal_amor", basis=_basis())


def _sym(a):
    return 0.5 * (a + a.T)


def _probe(law):
    """``(psi_plus(eps), dpsi_plus(eps, deps))`` for host-supplied tensors."""
    out = ti.field(ti.f64, shape=2)
    eps_f = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    dep_f = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())

    @ti.kernel
    def _run():
        out[0] = law.psi_plus(eps_f[None])
        out[1] = law.dpsi_plus(eps_f[None], dep_f[None])

    def call(eps, deps):
        eps_f[None] = ti.Matrix(np.ascontiguousarray(eps, dtype=np.float64).tolist())
        dep_f[None] = ti.Matrix(np.ascontiguousarray(deps, dtype=np.float64).tolist())
        _run()
        return float(out[0]), float(out[1])

    return call


#: A tensile base state, comfortably inside every branch: ``tr eps > 0`` by a
#: wide margin and no modal coefficient near zero.
BASE = np.array([[3.0e-3, 4.0e-4, -2.0e-4], [4.0e-4, 1.6e-3, 3.0e-4], [-2.0e-4, 3.0e-4, 9.0e-4]])


@pytest.mark.parametrize("kind", ["vol_plus", "amor", "modal_amor"])
def test_the_drive_gradient_is_the_gradient_of_the_drive(kind):
    seed = 11
    law = _law(kind)
    call = _probe(law)
    rng = np.random.default_rng(seed)
    direction = _sym(rng.normal(scale=1.0, size=(3, 3)))
    analytic = call(BASE, direction)[1]
    errors = []
    for h in (1.0e-7, 1.0e-8, 1.0e-9):
        plus = call(BASE + h * direction, direction)[0]
        minus = call(BASE - h * direction, direction)[0]
        fd = (plus - minus) / (2.0 * h)
        errors.append(abs(analytic - fd) / max(abs(fd), 1.0e-30))
    assert min(errors) < 1.0e-6, (kind, seed, analytic, errors)
    # A wrong gradient does not merely miss: it PLATEAUS. Requiring the finest
    # h to beat the coarsest by an order of magnitude, or to sit at the
    # subtraction floor already, is what separates the two.
    assert errors[-1] < 1.0e-8 or errors[-1] < 0.1 * errors[0], (kind, seed, errors)


@pytest.mark.parametrize("kind", ["vol_plus", "amor", "modal_amor"])
def test_the_drive_gradient_is_linear_in_the_direction(kind):
    """It is a directional derivative, so it must be linear -- and not identically zero."""
    law = _law(kind)
    call = _probe(law)
    rng = np.random.default_rng(404)
    a = _sym(rng.normal(size=(3, 3)))
    b = _sym(rng.normal(size=(3, 3)))
    da = call(BASE, a)[1]
    db = call(BASE, b)[1]
    dab = call(BASE, 2.5 * a - 0.75 * b)[1]
    assert abs(dab - (2.5 * da - 0.75 * db)) <= 1.0e-12 * max(abs(dab), 1.0)
    assert abs(da) > 1.0e-12, "a drive gradient that is identically zero tests nothing"


def test_the_shear_slots_carry_the_tensorial_factor_two_amor_only():
    """Tensorial Voigt shear slots: the deviatoric product counts 01 and 10 both."""
    law = _law("amor")
    call = _probe(law)
    shear = np.zeros((3, 3))
    shear[0, 1] = shear[1, 0] = 1.0
    analytic = call(BASE, shear)[1]
    # psi_dev = mu (eps_dev : eps_dev); along a pure xy shear the volumetric
    # term contributes nothing and d psi = 2 mu * (eps_dev : shear)
    #          = 2 mu * 2 * eps_01 (the 01 and 10 slots both count).
    expected = 2.0 * MU * 2.0 * BASE[0, 1]
    assert abs(analytic - expected) <= 1.0e-9 * abs(expected), (analytic, expected)


def _field(values):
    values = np.asarray(values, dtype=np.float64)
    f = ti.field(ti.f64, shape=values.shape)
    f.from_numpy(np.ascontiguousarray(values))
    return f


def _pair_domain(
    *,
    mat_id,
    voxel_flat_indices,
    yarn_phase_id,
    matrix_phase_id,
    split_yarn,
    split_matrix,
    dpsi_plus_yarn,
    trace_yarn,
    dtrace_yarn,
    dpsi_plus_matrix,
    trace_matrix,
    dtrace_matrix,
):
    """A minimal stand-in for one ``local_czm`` pair record."""
    idx_field = ti.field(ti.i32, shape=(len(voxel_flat_indices),))
    idx_field.from_numpy(np.asarray(voxel_flat_indices, dtype=np.int32))
    local = SimpleNamespace(
        yarn_phase_id=yarn_phase_id,
        matrix_phase_id=matrix_phase_id,
        split_yarn=split_yarn,
        split_matrix=split_matrix,
        dpsi_plus_yarn=_field(dpsi_plus_yarn),
        trace_yarn=_field(trace_yarn),
        dtrace_yarn=_field(dtrace_yarn),
        dpsi_plus_matrix=_field(dpsi_plus_matrix),
        trace_matrix=_field(trace_matrix),
        dtrace_matrix=_field(dtrace_matrix),
    )
    return SimpleNamespace(mat_id=mat_id, voxel_indices=idx_field, local_czm=local)


class TestDpsiPlusFromTraceAgainstFiniteDifference:
    def test_matches_a_central_finite_difference_away_from_the_kink(self):
        law = ConstituentDriveLaw("vol_plus", bulk_modulus=137.0)
        trace = np.array([-0.5, -0.02, 0.02, 0.2, 1.5], dtype=np.float64)
        h = 1.0e-6
        tr = _field(trace)
        tr_plus = _field(trace + h)
        tr_minus = _field(trace - h)
        rate = _field(np.ones_like(trace))
        psi_plus = ti.field(ti.f64, shape=trace.shape)
        psi_minus = ti.field(ti.f64, shape=trace.shape)
        analytic = ti.field(ti.f64, shape=trace.shape)

        @ti.kernel
        def evaluate():
            for i in tr:
                psi_plus[i] = law.psi_plus_from_trace(tr_plus[i])
                psi_minus[i] = law.psi_plus_from_trace(tr_minus[i])
                # dtrace=1: dpsi_plus_from_trace is then exactly d(psi)/d(trace).
                analytic[i] = law.dpsi_plus_from_trace(tr[i], rate[i])

        evaluate()
        fd = (psi_plus.to_numpy() - psi_minus.to_numpy()) / (2.0 * h)
        np.testing.assert_allclose(analytic.to_numpy(), fd, rtol=1e-6, atol=1e-9)

    def test_is_linear_in_the_supplied_rate(self):
        """``K * max(tr, 0) * dtr`` -- scaling the rate must scale the output."""
        law = ConstituentDriveLaw("vol_plus", bulk_modulus=5.0)
        tr = _field([0.3])
        dtr1 = _field([1.0])
        dtr2 = _field([4.0])
        out1 = ti.field(ti.f64, shape=(1,))
        out2 = ti.field(ti.f64, shape=(1,))

        @ti.kernel
        def evaluate():
            for i in tr:
                out1[i] = law.dpsi_plus_from_trace(tr[i], dtr1[i])
                out2[i] = law.dpsi_plus_from_trace(tr[i], dtr2[i])

        evaluate()
        assert out2.to_numpy()[0] == pytest.approx(4.0 * out1.to_numpy()[0], rel=1e-12)


class TestZeroKernel:
    def test_clears_a_garbage_filled_field_over_the_full_dims_and_slot_extent(self):
        closure = SimpleNamespace(
            profiles=(SimpleNamespace(phase_id=0), SimpleNamespace(phase_id=1))
        )
        laws = (
            ConstituentDriveLaw("vol_plus", bulk_modulus=1.0),
            ConstituentDriveLaw("vol_plus", bulk_modulus=1.0),
        )
        dev = DeviceConstituentDrive(
            SimpleNamespace(default_fp=ti.f64), closure, laws, [], dims=SCATTER_DIMS
        )
        slot = dev.new_slot("garbage")
        rng = np.random.default_rng(0)
        garbage = rng.normal(size=(*SCATTER_DIMS, 2))
        assert np.any(garbage != 0.0)
        slot.field.from_numpy(np.ascontiguousarray(garbage))
        dev._zero_kernel(slot.field)
        np.testing.assert_array_equal(slot.to_numpy(), np.zeros((*SCATTER_DIMS, 2)))


class TestRecoverDerivative:
    """``recover_derivative``: zero everywhere, then the declared pair voxels."""

    def _build(self):
        closure = SimpleNamespace(
            profiles=(SimpleNamespace(phase_id=0), SimpleNamespace(phase_id=1))
        )
        # slot 0 = matrix, vol_plus -> the TRACE route through dpsi_plus_from_trace.
        # slot 1 = yarn, modal_amor -> the SPLIT route (exported dpsi copied in).
        law_matrix = ConstituentDriveLaw("vol_plus", bulk_modulus=137.0)
        law_yarn = ConstituentDriveLaw("modal_amor", C4=isotropic_C4_from_KG(200.0e3, 80.0e3))
        domain = _pair_domain(
            mat_id="pair0",
            voxel_flat_indices=[3, 5],  # SCATTER_DIMS=(2,2,2) -> (0,1,1) and (1,0,1)
            yarn_phase_id=1,
            matrix_phase_id=0,
            split_yarn="modal_amor",  # required: slot 1's law is a split family
            split_matrix="anything",  # unchecked: slot 0's law is vol_plus (trace route)
            dpsi_plus_yarn=[1.5, -2.0],
            trace_yarn=[0.0, 0.0],
            dtrace_yarn=[0.0, 0.0],
            dpsi_plus_matrix=[0.0, 0.0],
            trace_matrix=[0.02, -0.01],  # one on each side of the tr=0 kink
            dtrace_matrix=[3.0, 4.0],
        )
        dev = DeviceConstituentDrive(
            SimpleNamespace(default_fp=ti.f64),
            closure,
            (law_matrix, law_yarn),
            [domain],
            dims=SCATTER_DIMS,
        )
        return dev, law_matrix

    def test_pure_voxels_stay_exactly_zero_and_pair_voxels_take_both_routes(self):
        dev, law_matrix = self._build()
        slot = dev.new_slot("dH")
        # Pre-fill with garbage so a voxel reading zero is proof of the zero
        # pass, not an accident of a freshly-allocated field.
        slot.field.from_numpy(np.full((*SCATTER_DIMS, 2), 999.0))
        dev.recover_derivative(slot)
        got = slot.to_numpy()

        expected = np.zeros((*SCATTER_DIMS, 2))
        K = law_matrix.K
        # yarn slot (1): split route, the exported derivative is copied as-is.
        expected[0, 1, 1, 1] = 1.5
        expected[1, 0, 1, 1] = -2.0
        # matrix slot (0): trace route, K * max(tr, 0) * dtrace.
        expected[0, 1, 1, 0] = K * max(0.02, 0.0) * 3.0
        expected[1, 0, 1, 0] = K * max(-0.01, 0.0) * 4.0  # tr<0 -> exactly 0

        np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-12)

        pair_mask = np.zeros(SCATTER_DIMS, dtype=bool)
        pair_mask[0, 1, 1] = True
        pair_mask[1, 0, 1] = True
        assert np.all(got[~pair_mask] == 0.0), "a pure voxel must not carry any drive derivative"
        # The trace-route pair voxel with tr<0 is legitimately zero on its own
        # constituent slot, so the "pair voxels are written" claim is checked
        # on the split-route slot, which is never zero here by construction.
        assert got[0, 1, 1, 1] == pytest.approx(1.5)
        assert got[1, 0, 1, 1] == pytest.approx(-2.0)

    def test_recover_derivative_zeroes_before_scattering_not_just_the_untouched_voxels(self):
        """A second call with different pair values must not accumulate onto the first."""
        dev, _law_matrix = self._build()
        slot = dev.new_slot("dH")
        dev.recover_derivative(slot)
        first = slot.to_numpy().copy()
        dev.recover_derivative(slot)
        second = slot.to_numpy()
        np.testing.assert_array_equal(first, second)
