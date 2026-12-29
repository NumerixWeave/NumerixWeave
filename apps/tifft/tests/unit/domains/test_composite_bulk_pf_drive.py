"""``DeviceBulkPFClosure``: device frozen/reduced assembly, coupled ``D`` action and viscosity.

Every device exit is pinned against the host ``CompositeBulkPFClosure`` or a
closed-form delta at the f64 reference tolerance.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels under test.

import numpy as np
import pytest
import taichi as ti
from bulk_pf_closure_fixtures import H_of_d, damage_state, dH_of_d, random_two_phase_closure

from ticonstit.PFF.normalize_pf_params import QUADRATIC_AT1_PROFILE
from ticonstit.PFF.UniPF_Frac import K_MASS_FLOOR
from ticonstit.utils.elastic_tensor import (
    isotropic_C4_from_KG,
    orthotropic_C4_from_engineering_constants,
)
from tifft.domains.composite_bulk_pf import (
    CompositeBulkPFClosure,
    resolve_constituent_bulk_pf_profile,
)
from tifft.domains.composite_bulk_pf_drive import (
    DeviceBulkPFClosure,
    DeviceBulkResidual,
    DriveSlot,
)
from tifft.Sim_managers.wiring.pf_czm_coupling import bulk_natural_map

RTOL = 1.0e-10
DIMS = (4, 3, 5)
#: Two-phase harness of the reduced / coupled / viscous sections.
DIMS2 = (4, 4, 2)


def _carriers():
    return {
        0: isotropic_C4_from_KG(120.0e3, 45.0e3),
        1: orthotropic_C4_from_engineering_constants(
            350.0e3, 210.0e3, 190.0e3, 0.21, 0.19, 0.24, 95.0e3, 88.0e3, 76.0e3
        ),
        2: isotropic_C4_from_KG(80.0e3, 30.0e3),
    }


def _closure(rng):
    common = {"ell": 0.065, "kappa": 1.0e-4, **QUADRATIC_AT1_PROFILE}
    profiles = tuple(
        resolve_constituent_bulk_pf_profile(name, pid, {"Gc": gc, **common}, C4=C4)
        for (name, pid, gc), C4 in zip(
            (("matrix", 0, 0.02), ("warp", 1, 0.05), ("weft", 2, 0.04)),
            _carriers().values(),
            strict=True,
        )
    )
    fr = rng.uniform(size=(*DIMS, 3))
    fr /= fr.sum(axis=-1, keepdims=True)
    return CompositeBulkPFClosure(profiles, fr)


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1.0e-300))


def test_frozen_system_and_residual_match_the_host_closure():
    rng = np.random.default_rng(20260961)
    closure = _closure(rng)
    dev = DeviceBulkPFClosure(closure)
    d = rng.uniform(0.0, 0.95, size=DIMS)
    H = rng.uniform(0.0, 5.0, size=(*DIMS, 3))
    d_field = ti.field(ti.f64, shape=DIMS)
    d_field.from_numpy(d)
    slot = DriveSlot(DIMS, 3, name="pin")
    slot.field.from_numpy(H)
    mass = ti.field(ti.f64, shape=DIMS)
    rhs = ti.field(ti.f64, shape=DIMS)
    dev.assemble_frozen_system(d_field, slot.field, mass, rhs)
    k_mass = np.maximum(closure.local_jacobian(d) + closure.drive_jacobian(d, H), K_MASS_FLOOR)
    b = k_mass * d - (closure.local_residual(d) + closure.drive_residual(d, H))
    assert _rel(mass.to_numpy(), k_mass) < RTOL
    assert _rel(rhs.to_numpy(), b) < RTOL
    res = DeviceBulkResidual(DIMS, name="pin")
    dev.local_plus_drive_residual(d_field, slot.field, res.field)
    assert _rel(res.to_numpy(), closure.local_residual(d) + closure.drive_residual(d, H)) < RTOL


def test_frozen_system_floors_the_mass_exactly_where_the_host_does():
    """AT1 lightly damaged under a drive: ``omega'' H`` cannot make ``K_mass`` negative."""
    rng = np.random.default_rng(20260962)
    closure = _closure(rng)
    dev = DeviceBulkPFClosure(closure)
    d = np.zeros(DIMS)
    H = np.zeros((*DIMS, 3))
    d_field = ti.field(ti.f64, shape=DIMS)
    d_field.from_numpy(d)
    slot = DriveSlot(DIMS, 3, name="floor")
    slot.field.from_numpy(H)
    mass = ti.field(ti.f64, shape=DIMS)
    rhs = ti.field(ti.f64, shape=DIMS)
    dev.assemble_frozen_system(d_field, slot.field, mass, rhs)
    k_ref = np.maximum(closure.local_jacobian(d) + closure.drive_jacobian(d, H), K_MASS_FLOOR)
    np.testing.assert_array_equal(mass.to_numpy(), k_ref)
    assert np.all(mass.to_numpy() >= K_MASS_FLOOR)


def test_natural_map_reductions_match_the_host():
    rng = np.random.default_rng(20260963)
    closure = _closure(rng)
    d = rng.uniform(0.0, 0.95, size=DIMS)
    r = rng.normal(scale=3.0, size=DIMS)
    lower = np.minimum(d, 0.5)
    upper = np.where(rng.uniform(size=DIMS) < 0.3, 0.6, 1.0)
    d_field = ti.field(ti.f64, shape=DIMS)
    lo = ti.field(ti.f64, shape=DIMS)
    up = ti.field(ti.f64, shape=DIMS)
    d_field.from_numpy(d)
    lo.from_numpy(lower)
    up.from_numpy(upper)
    res = DeviceBulkResidual(DIMS, name="nm")
    res.field.from_numpy(r)
    scale = closure.residual_scale()
    got = res.natural_map(d_field, lo, up, scale)
    ref = bulk_natural_map(d, r, scale, lower, upper)
    for key in ("max", "rms", "l2"):
        assert got[key] == pytest.approx(ref[key], rel=RTOL, abs=0.0), key
    assert got["finite"] is True and got["scale_S_b"] == ref["scale_S_b"]
    with pytest.raises(ValueError, match="positive"):
        res.natural_map(d_field, lo, up, 0.0)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
def test_natural_map_of_a_nonfinite_residual_at_the_lower_bound_is_not_a_number(value):
    """Every reader that compares only ``max`` and ``rms`` with a tolerance then fails."""
    d, lo, up = (ti.field(ti.f64, shape=DIMS) for _ in range(3))
    up.fill(1.0)
    res = DeviceBulkResidual(DIMS, name="nonfinite")
    assert res.natural_map(d, lo, up, 1.0)["max"] == 0.0
    res.field[1, 2, 3] = value
    got = res.natural_map(d, lo, up, 1.0)
    assert got["finite"] is False
    assert all(np.isnan(got[key]) for key in ("max", "rms", "l2"))


def test_slots_copy_diff_and_finiteness_on_device():
    rng = np.random.default_rng(20260964)
    a = DriveSlot(DIMS, 3, name="a")
    b = DriveSlot(DIMS, 3, name="b")
    ha = rng.uniform(size=(*DIMS, 3))
    hb = ha.copy()
    hb[1, 2, 3, 1] += 0.75
    a.field.from_numpy(ha)
    b.field.from_numpy(hb)
    assert a.max_abs_diff(b) == pytest.approx(0.75, rel=1e-14)
    assert a.all_finite() and b.all_finite()
    b.copy_from(a)
    assert a.max_abs_diff(b) == 0.0
    np.testing.assert_array_equal(b.to_numpy(), ha)
    for value, finite in ((np.inf, False), (np.nan, False), (1.7e308, True)):
        hb[0, 0, 0, 2] = value
        b.field.from_numpy(hb)
        assert b.all_finite() is finite
    with pytest.raises(ValueError, match="share one lattice"):
        a.copy_from(DriveSlot((2, 2, 2), 3, name="c"))


# ---------------------------------------------------------------------------
# Reduced assembly and the unfloored coupled diagonal (two-phase harness)
# ---------------------------------------------------------------------------


@pytest.fixture
def dev():
    # FUNCTION scope: the suite's autouse fixture resets Taichi per test, so a
    # module-scope field would be a dangling SNode by the second test.
    closure = random_two_phase_closure(DIMS2)
    fields = {name: ti.field(ti.f64) for name in ("d", "v", "out", "mass", "rhs", "mass2", "rhs2")}
    H = ti.field(ti.f64)
    dH = ti.field(ti.f64)
    b = ti.FieldsBuilder()
    b.dense(ti.ijk, DIMS2).place(*fields.values())
    b.dense(ti.ijkl, (*DIMS2, 2)).place(H, dH)
    b.finalize()
    return dict(closure=closure, device=DeviceBulkPFClosure(closure), H=H, dH=dH, **fields)


def _fill(dev, d_val, h_val, dh_val):
    rng = np.random.default_rng(9)
    d = np.full(DIMS2, d_val) + rng.uniform(-0.02, 0.02, size=DIMS2)
    H = np.full((*DIMS2, 2), h_val) * rng.uniform(0.8, 1.2, size=(*DIMS2, 2))
    dH = np.full((*DIMS2, 2), dh_val) * rng.uniform(0.8, 1.2, size=(*DIMS2, 2))
    dev["d"].from_numpy(np.ascontiguousarray(d))
    dev["H"].from_numpy(np.ascontiguousarray(H))
    dev["dH"].from_numpy(np.ascontiguousarray(dH))
    return d, H, dH


def _both(dev):
    dev["device"].assemble_frozen_system(dev["d"], dev["H"], dev["mass"], dev["rhs"])
    dev["device"].assemble_reduced_system(dev["d"], dev["H"], dev["dH"], dev["mass2"], dev["rhs2"])
    return (
        dev["mass"].to_numpy(),
        dev["rhs"].to_numpy(),
        dev["mass2"].to_numpy(),
        dev["rhs2"].to_numpy(),
    )


@pytest.mark.bit_identity
def test_zero_derivative_reproduces_the_frozen_assembly_exactly(dev):
    _fill(dev, 0.4, 7.5, 0.0)
    m, r, m2, r2 = _both(dev)
    np.testing.assert_array_equal(m2, m)
    np.testing.assert_array_equal(r2, r)


def test_the_mass_gains_exactly_the_closures_feedback_term(dev):
    d, _H, dH = _fill(dev, 0.35, 6.0, 3.0)
    m, _r, m2, _r2 = _both(dev)
    want = m + dev["closure"].drive_feedback(d, dH)
    # Only voxels where the floor is inactive can carry the full shift.
    live = m2 > dev["device"].k_mass_floor * (1.0 + 1e-12)
    np.testing.assert_allclose(m2[live], want[live], rtol=1e-12, atol=0.0)


def test_the_rhs_moves_by_exactly_the_mass_change_times_d(dev):
    """``b = K d - res`` with ``res`` unchanged: ``b`` shifts by exactly ``(K_red - K_frz) d``."""
    d, _H, _dH = _fill(dev, 0.35, 6.0, 3.0)
    m, r, m2, r2 = _both(dev)
    np.testing.assert_allclose(r2 - r, (m2 - m) * d, rtol=1e-12, atol=1e-14)
    assert np.any(np.abs(r2 - r) > 1e-9), "the rhs did not move with the mass"


def test_the_mass_floor_still_applies(dev):
    """The feedback is negative and unbounded; the floor is what keeps L sane."""
    _fill(dev, 0.5, 1.0, 1.0e6)
    _m, _r, m2, _r2 = _both(dev)
    assert np.all(m2 >= dev["device"].k_mass_floor - 1e-18)


def test_device_unfloored_diagonal_action_matches_the_host_closure(dev):
    """Device twin of ``coupled_damage_jacobian * v``, no gradient leg."""
    closure = dev["closure"]
    d, base, _ = damage_state(DIMS2)
    H = H_of_d(d, base)
    dH = dH_of_d(d, base)
    rng = np.random.default_rng(3)
    v = rng.normal(size=DIMS2)
    dev["d"].from_numpy(np.ascontiguousarray(d))
    dev["H"].from_numpy(np.ascontiguousarray(H))
    dev["dH"].from_numpy(np.ascontiguousarray(dH))
    dev["v"].from_numpy(np.ascontiguousarray(v))
    dev["device"]._unfloored_diagonal_action(dev["d"], dev["H"], dev["dH"], dev["v"], dev["out"])
    want = closure.coupled_damage_jacobian(d, H, dH) * v
    assert np.allclose(dev["out"].to_numpy(), want, rtol=1.0e-13, atol=0.0)


def test_device_unfloored_action_keeps_the_negative_branch_the_fista_mass_clips(dev):
    """The floored assembly and the physical action must disagree, by design."""
    closure = dev["closure"]
    d, base, _ = damage_state(DIMS2)
    H = H_of_d(d, base)
    dH = 4.0e3 * np.ones_like(H)
    dev["d"].from_numpy(np.ascontiguousarray(d))
    dev["H"].from_numpy(np.ascontiguousarray(H))
    dev["dH"].from_numpy(np.ascontiguousarray(dH))
    dev["v"].from_numpy(np.ones(DIMS2))
    dev["device"]._unfloored_diagonal_action(dev["d"], dev["H"], dev["dH"], dev["v"], dev["out"])
    physical = dev["out"].to_numpy()
    dev["device"].assemble_reduced_system(dev["d"], dev["H"], dev["dH"], dev["mass"], dev["rhs"])
    floored = dev["mass"].to_numpy()
    assert np.all(physical < 0.0), "the physical action lost the negative branch"
    assert np.all(floored > 0.0), "the FISTA mass is no longer floored"
    assert np.allclose(physical, closure.coupled_damage_jacobian(d, H, dH), rtol=1e-13)


def test_device_apply_refuses_a_missing_dH_slot(dev):
    with pytest.raises(ValueError, match="requires an explicit dH"):
        dev["device"].apply_coupled_damage_jacobian(
            dev["d"], dev["H"], None, dev["v"], dev["out"], None
        )


# ---------------------------------------------------------------------------
# Duvaut-Lions viscosity: R = R_qs + mu (d - d_n), D = D_qs + mu I, mu = eta/dt.
# eta = 0 is gated with ti.static, so it must be BIT-identical to no viscosity.
# ---------------------------------------------------------------------------

ETA = 7.5
DT = 2.5
MU = ETA / DT

_SCRATCH = ("d", "v", "out", "ones", "lower", "upper", "mass_a", "mass_b", "rhs_a", "rhs_b")


@ti.data_oriented
class _GradientLeg:
    """A periodic 7-point Laplacian standing in for ``D_h* K_b D_h`` (PSD).

    ``bulk_residual`` and ``apply_coupled_damage_jacobian`` add the SAME
    installed spectral leg to both the residual and the diagonal action, and
    the leg does not depend on the viscosity, so a stand-in cancels out of
    every delta measured here. What is measured is the viscous term, not the
    operator.
    """

    def __init__(self, scratch):
        self._scratch = scratch

    @ti.kernel
    def apply_gradient(self, out: ti.template(), v: ti.template()):
        nx, ny, nz = ti.static(DIMS2)
        for i, j, k in v:
            out[i, j, k] = 6.0 * v[i, j, k] - (
                v[(i + 1) % nx, j, k]
                + v[(i - 1 + nx) % nx, j, k]
                + v[i, (j + 1) % ny, k]
                + v[i, (j - 1 + ny) % ny, k]
                + v[i, j, (k + 1) % nz]
                + v[i, j, (k - 1 + nz) % nz]
            )


class _Slot:
    """The ``.field`` attribute ``bulk_residual`` reads off a ``DriveSlot``."""

    def __init__(self, field):
        self.field = field


@pytest.fixture
def visc_env():
    """One CPU harness carrying a quasi-static AND a viscous device closure.

    FUNCTION scope: the suite's autouse fixture resets Taichi per test, so a
    module-scope field would be a dangling SNode by the second test.
    """
    closure = random_two_phase_closure(DIMS2)
    d, base, d_prev = damage_state(DIMS2)
    f = {name: ti.field(ti.f64) for name in _SCRATCH}
    grad = ti.field(ti.f64)
    H = ti.field(ti.f64)
    dH = ti.field(ti.f64)
    b = ti.FieldsBuilder()
    b.dense(ti.ijk, DIMS2).place(*f.values(), grad)
    b.dense(ti.ijkl, (*DIMS2, 2)).place(H, dH)
    b.finalize()

    f["d"].from_numpy(np.ascontiguousarray(d))
    f["ones"].from_numpy(np.ones(DIMS2))
    f["lower"].from_numpy(np.zeros(DIMS2))
    f["upper"].from_numpy(np.ones(DIMS2))
    H.from_numpy(np.ascontiguousarray(H_of_d(d, base)))
    dH.from_numpy(np.ascontiguousarray(dH_of_d(d, base)))
    rng = np.random.default_rng(3)
    # Away from zero: the D-action delta is mu*v, and a v near zero would put
    # the quantity under test below the rounding of the gradient leg beside it.
    v = np.sign(rng.normal(size=DIMS2)) * rng.uniform(0.5, 1.5, size=DIMS2)
    f["v"].from_numpy(np.ascontiguousarray(v))

    quasi = DeviceBulkPFClosure(closure)
    visc = DeviceBulkPFClosure(closure, viscosity=ETA, viscous_dt=DT)
    visc.stage_viscous_anchor(d_prev)
    return {
        "closure": closure,
        "quasi": quasi,
        "visc": visc,
        "H": H,
        "dH": dH,
        "slot": _Slot(H),
        "residual": DeviceBulkResidual(DIMS2, name="viscous_probe"),
        "leg": _GradientLeg(grad),
        **f,
        # Host mirrors, under names that cannot collide with the FIELDS above:
        # ``visc_env["d"]`` is the Taichi field every kernel call takes, ``d_np``
        # is the array the closed-form deltas are built from.
        "d_np": d,
        "d_prev": d_prev,
        "v_np": v,
    }


def _residual(device, visc_env):
    """``R_b`` as a host array; one reused ``DeviceBulkResidual`` throughout."""
    device.bulk_residual(visc_env["d"], visc_env["slot"], visc_env["leg"], visc_env["residual"])
    return visc_env["residual"].to_numpy().copy()


def _d_action(device, visc_env):
    device.apply_coupled_damage_jacobian(
        visc_env["d"],
        visc_env["H"],
        visc_env["dH"],
        visc_env["v"],
        visc_env["out"],
        visc_env["leg"],
    )
    return visc_env["out"].to_numpy().copy()


def _diagonal(device, visc_env):
    """The unfloored physical diagonal -- what ``BulkSchurPhasePreconditioner.
    refresh`` probes with a field of ones to build ``m~``."""
    device._unfloored_diagonal_action(
        visc_env["d"], visc_env["H"], visc_env["dH"], visc_env["ones"], visc_env["out"]
    )
    return visc_env["out"].to_numpy().copy()


def _host_natural_map(residual, d, lower, upper, scale):
    """``N_b = d - Pi_[l,u](d - R_b/S_b)`` on the host, for an exact oracle."""
    n = d - np.clip(d - residual / scale, lower, upper)
    return {"max": float(np.max(np.abs(n))), "rms": float(np.sqrt(np.mean(n * n)))}


# ---------------------------------------------------------------------------
# eta = 0 is the old code, not a numerically equal one
# ---------------------------------------------------------------------------


@pytest.mark.bit_identity
def test_zero_viscosity_is_bit_identical_to_the_absent_construction(visc_env):
    """``DeviceBulkPFClosure(c)`` vs ``DeviceBulkPFClosure(c, viscosity=0.0)``
    on every exit -- ``array_equal``, not ``allclose``."""
    absent = visc_env["quasi"]
    explicit = DeviceBulkPFClosure(visc_env["closure"], viscosity=0.0)

    assert np.array_equal(_residual(absent, visc_env), _residual(explicit, visc_env))
    assert np.array_equal(_d_action(absent, visc_env), _d_action(explicit, visc_env))
    assert np.array_equal(_diagonal(absent, visc_env), _diagonal(explicit, visc_env))

    absent.assemble_frozen_system(
        visc_env["d"], visc_env["H"], visc_env["mass_a"], visc_env["rhs_a"]
    )
    explicit.assemble_frozen_system(
        visc_env["d"], visc_env["H"], visc_env["mass_b"], visc_env["rhs_b"]
    )
    assert np.array_equal(visc_env["mass_a"].to_numpy(), visc_env["mass_b"].to_numpy())
    assert np.array_equal(visc_env["rhs_a"].to_numpy(), visc_env["rhs_b"].to_numpy())


# ---------------------------------------------------------------------------
# eta > 0: one closed-form delta, checked at every exit
# ---------------------------------------------------------------------------


def test_the_residual_differs_by_exactly_mu_times_the_damage_increment(visc_env):
    """``R_visc - R_qs = (eta/dt) (d - d_n)`` on EVERY voxel, spectral leg
    included -- it is state-independent and must cancel."""
    r_qs = _residual(visc_env["quasi"], visc_env)
    r_visc = _residual(visc_env["visc"], visc_env)
    want = MU * (visc_env["d_np"] - visc_env["d_prev"])
    assert np.min(np.abs(want)) > 1.0e-2, "fixture is degenerate: d == d_n somewhere"
    assert np.allclose(r_visc - r_qs, want, rtol=1.0e-10, atol=1.0e-12)


def test_the_D_action_differs_by_exactly_mu_times_the_direction(visc_env):
    """``(D_visc - D_qs) v = (eta/dt) v``: a positive shift of the diagonal,
    which is what makes the fold traversable."""
    a_qs = _d_action(visc_env["quasi"], visc_env)
    a_visc = _d_action(visc_env["visc"], visc_env)
    assert np.allclose(a_visc - a_qs, MU * visc_env["v_np"], rtol=1.0e-10, atol=1.0e-12)


def test_the_D_action_shift_does_not_depend_on_the_anchor(visc_env):
    """``d/dd`` of ``mu (d - d_n)`` is ``mu``: re-anchoring must not move it.

    The residual delta does depend on ``d_n``; if the Jacobian did too, the
    term would have been differentiated with respect to the wrong variable.
    """
    first = _d_action(visc_env["visc"], visc_env)
    visc_env["visc"].stage_viscous_anchor(np.zeros(DIMS2))
    second = _d_action(visc_env["visc"], visc_env)
    assert np.array_equal(first, second)


def test_the_preconditioner_diagonal_probe_carries_the_same_mu(visc_env):
    """``m~ = |D_loc|`` is read off ``_unfloored_diagonal_action`` with a field
    of ones -- the seam ``BulkSchurPhasePreconditioner.refresh`` uses -- so
    ``P_D`` is built for the operator the outer GMRES actually applies."""
    diag_qs = _diagonal(visc_env["quasi"], visc_env)
    diag_visc = _diagonal(visc_env["visc"], visc_env)
    assert np.allclose(diag_visc - diag_qs, MU, rtol=1.0e-12)


def test_the_fista_mass_and_rhs_carry_the_same_mu(visc_env):
    """The Picard/FISTA route's frozen quadratic, whose fixed point IS the
    residual above: ``K += mu`` BEFORE the floor, and ``b = K d - res``
    rebuilt from that same ``K``."""
    visc_env["quasi"].assemble_frozen_system(
        visc_env["d"], visc_env["H"], visc_env["mass_a"], visc_env["rhs_a"]
    )
    visc_env["visc"].assemble_frozen_system(
        visc_env["d"], visc_env["H"], visc_env["mass_b"], visc_env["rhs_b"]
    )
    k_qs = visc_env["mass_a"].to_numpy()
    k_v = visc_env["mass_b"].to_numpy()
    floor = visc_env["quasi"].k_mass_floor
    unfloored = k_qs > floor * (1.0 + 1.0e-12)
    assert unfloored.any(), "fixture never leaves the mass floor"
    assert np.allclose(k_v[unfloored] - k_qs[unfloored], MU, rtol=1.0e-12)
    # b = K d - res, and res picked up mu (d - d_n) as well. The mass delta is
    # read off the fields rather than assumed to be mu, because on a FLOORED
    # voxel max(K_raw + mu, floor) - floor is not mu.
    want = (k_v - k_qs) * visc_env["d_np"] - MU * (visc_env["d_np"] - visc_env["d_prev"])
    got = visc_env["rhs_b"].to_numpy() - visc_env["rhs_a"].to_numpy()
    assert np.allclose(got, want, rtol=1.0e-10, atol=1.0e-12)


def test_the_natural_map_gate_reads_the_viscous_residual(visc_env):
    """The gate must certify the equation the solver solves.

    Pinned against a host reimplementation of ``bulk_natural_map`` fed the
    VISCOUS residual field, so the claim survives the box projection instead
    of relying on ``N = R/S`` holding on this fixture.
    """
    scale = visc_env["closure"].residual_scale()
    lower_a, upper_a = np.zeros(DIMS2), np.ones(DIMS2)

    _residual(visc_env["quasi"], visc_env)
    nm_qs = visc_env["residual"].natural_map(
        visc_env["d"], visc_env["lower"], visc_env["upper"], scale
    )
    r_visc = _residual(visc_env["visc"], visc_env)
    nm_visc = visc_env["residual"].natural_map(
        visc_env["d"], visc_env["lower"], visc_env["upper"], scale
    )

    want = _host_natural_map(r_visc, visc_env["d_np"], lower_a, upper_a, scale)
    assert nm_visc["max"] == pytest.approx(want["max"], rel=1.0e-12)
    assert nm_visc["rms"] == pytest.approx(want["rms"], rel=1.0e-12)
    # Guard the guard: the two residuals must actually produce different gates
    # on this fixture, or the assertion above is vacuous.
    assert nm_visc["max"] != pytest.approx(nm_qs["max"], rel=1.0e-6)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [-1.0e-16, float("nan")])
def test_a_non_physical_viscosity_is_refused(visc_env, bad):
    with pytest.raises(ValueError, match="viscosity must be"):
        DeviceBulkPFClosure(visc_env["closure"], viscosity=bad)


@pytest.mark.parametrize("bad", [0.0, float("nan")])
def test_a_non_physical_pseudo_time_step_is_refused(visc_env, bad):
    with pytest.raises(ValueError, match="viscous_dt must be"):
        DeviceBulkPFClosure(visc_env["closure"], viscosity=1.0, viscous_dt=bad)


def test_an_unstaged_anchor_raises_rather_than_defaulting_to_zero(visc_env):
    """A zero anchor would silently solve ``R_d + mu d``, and the gate --
    reading the same residual -- would certify it."""
    unstaged = DeviceBulkPFClosure(visc_env["closure"], viscosity=ETA, viscous_dt=DT)
    with pytest.raises(ValueError, match="stage_viscous_anchor"):
        unstaged.bulk_residual(
            visc_env["d"], visc_env["slot"], visc_env["leg"], visc_env["residual"]
        )
    with pytest.raises(ValueError, match="stage_viscous_anchor"):
        unstaged.apply_coupled_damage_jacobian(
            visc_env["d"],
            visc_env["H"],
            visc_env["dH"],
            visc_env["v"],
            visc_env["out"],
            visc_env["leg"],
        )


def test_anchoring_a_quasi_static_closure_is_refused(visc_env):
    """Staging an anchor on a closure with no viscous term is a caller error,
    not a silent no-op: it means the caller believes eta > 0 and it is not."""
    with pytest.raises(ValueError, match="viscosity = 0"):
        visc_env["quasi"].stage_viscous_anchor(np.zeros(DIMS2))


@pytest.mark.parametrize("bad", [np.zeros((3, 3, 3)), np.full(DIMS2, np.nan)])
def test_a_malformed_anchor_is_refused(visc_env, bad):
    with pytest.raises(ValueError, match="anchor must"):
        visc_env["visc"].stage_viscous_anchor(bad)
