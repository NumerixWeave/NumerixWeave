"""Bilinear / Benzeggagh-Kenane cohesive law (``ticonstit.Cohesive.CohesiveLaw``) at a material point."""

import gc
import math

import numpy as np
import pytest
import taichi as ti

# NumPy 2.x renamed ``np.trapz`` to ``np.trapezoid``; support both.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz

# ==============================================================================
# Material parameters and host-side reference physics
# ==============================================================================


def _example_params():
    """A self-consistent cohesive parameter set.

    Penalty stiffnesses are large enough that the single-mode onset
    displacements ``delta_n0 = sigma_n/K_n`` and ``delta_s0 = sigma_s/K_s`` sit
    well below the final separations ``delta_mf = 2*G_c/(K*delta_m0)``, so the
    bilinear traction-separation triangle is valid (delta_mf > delta_m0).
    """
    return {
        "sigma_n": 30.0e6,  # Pa
        "sigma_s": 60.0e6,  # Pa
        "G_Ic": 280.0,  # J/m^2
        "G_IIc": 800.0,  # J/m^2
        "K_n": 1.0e14,  # Pa/m
        "K_s": 1.0e14,  # Pa/m
        "bk_eta": 1.45,
        "eta_visc": 0.0,
    }


def _ref_mode_mixity_B(dn_pos, ds):
    """Energy mode-mixity B = ds^2 / (dn_pos^2 + ds^2) (Turon)."""
    dm2 = dn_pos * dn_pos + ds * ds
    if dm2 == 0.0:
        return 0.0
    return (ds * ds) / dm2


def _ref_delta_m0(p, B):
    """Mixed-mode onset from the quadratic-stress criterion."""
    delta_n0 = p["sigma_n"] / p["K_n"]
    delta_s0 = p["sigma_s"] / p["K_s"]
    inv = (1.0 - B) / (delta_n0 * delta_n0) + B / (delta_s0 * delta_s0)
    return math.sqrt(1.0 / inv)


def _ref_Gc(p, B, law_kind):
    """Mixed-mode fracture energy for a given mode-mixity B."""
    if law_kind == "bk":
        return p["G_Ic"] + (p["G_IIc"] - p["G_Ic"]) * (B ** p["bk_eta"])
    return (1.0 - B) * p["G_Ic"] + B * p["G_IIc"]


def _ref_delta_mf(p, B, law_kind):
    """Mixed-mode final separation delta_mf = 2*G_c/(K_eff*delta_m0)."""
    delta_m0 = _ref_delta_m0(p, B)
    K_eff = (1.0 - B) * p["K_n"] + B * p["K_s"]
    G_c = _ref_Gc(p, B, law_kind)
    return 2.0 * G_c / (K_eff * delta_m0)


# ==============================================================================
# Kernel driver: exercises @ti.func update through a kernel, reads host-side
# ==============================================================================


def _make_driver(law):
    """Build a kernel that runs ``law.update`` and dumps the 8 output fields.

    Returns ``(run, out)`` where ``run(delta_n, delta_s, delta_max_in,
    damage_in)`` populates the length-8 ``out`` field with
    ``[T_n, T_s, damage, delta_max, dTn_dn, dTn_ds, dTs_dn, dTs_ds]``.
    """
    from ticonstit.Cohesive import CohesiveInput

    out = ti.field(ti.f64, shape=(8,))

    @ti.kernel
    def run(
        delta_n: ti.f64,
        delta_s: ti.f64,
        delta_max_in: ti.f64,
        damage_in: ti.f64,
    ):
        inp = CohesiveInput(
            delta_n=delta_n,
            delta_s=delta_s,
            delta_max_in=delta_max_in,
            damage_in=damage_in,
            dt=1.0,
            eta=0.0,
        )
        res = law.update(inp)
        out[0] = res.T_n
        out[1] = res.T_s
        out[2] = res.damage_out
        out[3] = res.delta_max_out
        out[4] = res.dTn_dn
        out[5] = res.dTn_ds
        out[6] = res.dTs_dn
        out[7] = res.dTs_ds

    return run, out


def _batch_tractions(law, dn_np, ds_np):
    """Evaluate ``(T_n, T_s)`` at every ``(dn, ds)`` sample in ONE kernel launch.

    For a monotonically advancing separation path the irreversible history
    ``delta_max`` always equals the current opening (``max`` over a
    non-decreasing sequence), so each point can be evaluated independently with
    ``delta_max_in = 0`` instead of threading history through ``n`` sequential
    kernel launches. The result is identical to the sequential sweep but uses a
    single kernel launch (O(1)) rather than O(n) — keeping these ``unit`` tests
    fast in CI.
    """
    from ticonstit.Cohesive import CohesiveInput

    n = dn_np.shape[0]
    dn_f = ti.field(ti.f64, shape=n)
    ds_f = ti.field(ti.f64, shape=n)
    Tn_f = ti.field(ti.f64, shape=n)
    Ts_f = ti.field(ti.f64, shape=n)
    dn_f.from_numpy(dn_np)
    ds_f.from_numpy(ds_np)

    @ti.kernel
    def run_batch():
        for i in range(n):
            inp = CohesiveInput(
                delta_n=dn_f[i],
                delta_s=ds_f[i],
                delta_max_in=0.0,
                damage_in=0.0,
                dt=1.0,
                eta=0.0,
            )
            res = law.update(inp)
            Tn_f[i] = res.T_n
            Ts_f[i] = res.T_s

    run_batch()
    return Tn_f.to_numpy(), Ts_f.to_numpy()


# ==============================================================================
# Dissipated energy: mixed-mode envelope, pure modes at B = 0 and 1
# ==============================================================================


def _dissipated_mixed(law, p, B, law_kind):
    """Total dissipated energy for a fixed mode-mixity direction.

    For a fixed unit direction, dissipated work = int (T_n d delta_n + T_s d
    delta_s). With ``delta = s*(un, us)`` this is int (T_n*un + T_s*us) ds,
    which equals the mixed-mode triangle area ``G_c(B)``. The sweep is monotonic
    so it is evaluated in a single kernel launch (see :func:`_batch_tractions`).
    """
    # Choose a direction realizing the target energy mixity B. Since
    # B = ds^2/(dn_pos^2 + ds^2), the unit direction is (sqrt(1-B), sqrt(B)).
    un = math.sqrt(1.0 - B)
    us = math.sqrt(B)
    delta_mf = _ref_delta_mf(p, B, law_kind)
    s_vals = np.linspace(0.0, 1.5 * delta_mf, 200_000 + 1)
    Tn, Ts = _batch_tractions(law, s_vals * un, s_vals * us)
    work = Tn * un + Ts * us
    return _trapezoid(work, s_vals)


@pytest.mark.parametrize("law_kind", ["bk", "bilinear"])
@pytest.mark.parametrize("B", [0.0, 0.5, 1.0])
def test_dissipated_energy_matches_the_gc_envelope(law_kind, B):
    """Full monotonic separation dissipates ``G_c(B)``; ``B = 0, 1`` give ``G_Ic, G_IIc``."""
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    from ticonstit.Cohesive import CohesiveLaw

    p = _example_params()
    law = CohesiveLaw(params=p, law_kind=law_kind)

    dissipated = _dissipated_mixed(law, p, B, law_kind)
    expected = _ref_Gc(p, B, law_kind)
    assert dissipated == pytest.approx(expected, rel=1e-5)


# ==============================================================================
# Quadratic-stress onset at peak traction
# ==============================================================================


@pytest.mark.parametrize("B", [0.0, 0.5, 1.0])
def test_quadratic_stress_onset_at_peak(B):
    """Peak mixed-mode traction occurs at the quadratic-criterion ``delta_m0``.

    Sweep separation magnitude ``delta_m`` along a fixed direction and locate
    the peak of the effective traction magnitude ``|T| = sqrt(T_n^2 + T_s^2)``.
    The peak must coincide with the analytic ``delta_m0`` (onset): below onset
    the response is linear-elastic (T grows with delta), above onset damage
    softens it.
    """
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    from ticonstit.Cohesive import CohesiveLaw

    p = _example_params()
    law = CohesiveLaw(params=p, law_kind="bilinear")
    run, out = _make_driver(law)

    un = math.sqrt(1.0 - B)
    us = math.sqrt(B)
    delta_m0 = _ref_delta_m0(p, B)

    n_steps = 20_000
    s_vals = np.linspace(0.0, 3.0 * delta_m0, n_steps + 1)
    Tmag = np.empty_like(s_vals)
    delta_max = 0.0
    damage = 0.0
    for i, s in enumerate(s_vals):
        run(s * un, s * us, delta_max, damage)
        # For B=1 pure shear, dn_pos = 0; |T| is just |T_s|. For B=0 pure
        # normal it is |T_n|. The effective magnitude covers all mixities.
        Tmag[i] = math.hypot(out[0], out[1])
        damage = out[2]
        delta_max = out[3]

    peak_idx = int(np.argmax(Tmag))
    peak_delta_m = s_vals[peak_idx]  # delta_m = s for a unit direction

    # The grid spacing bounds how close we can resolve the peak.
    grid_step = s_vals[1] - s_vals[0]
    assert peak_delta_m == pytest.approx(delta_m0, abs=2.0 * grid_step)


# ==============================================================================
# Secant unloading to the origin, zero off-diagonal tangents
# ==============================================================================


def test_secant_unloading_to_origin():
    """Unloading after onset follows a secant to the origin with zero
    off-diagonal tangents.

    Load a mixed state past onset (so 0 < d < 1), freeze the resulting
    ``delta_max`` / ``damage`` history, then probe several *smaller*
    separations along the same direction. Each probe must give
    ``T = (1-d)*K*delta`` with the *frozen* damage and zero off-diagonal
    tangent terms; T must scale linearly with delta (a straight secant line
    through the origin).
    """
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    from ticonstit.Cohesive import CohesiveLaw

    p = _example_params()
    law = CohesiveLaw(params=p, law_kind="bk")
    run, out = _make_driver(law)

    # Mixed direction with nonzero normal and shear (interior, both opening).
    un, us = 0.6, 0.8  # unit-ish; magnitude carried by s
    nrm = math.hypot(un, us)
    un, us = un / nrm, us / nrm

    B = _ref_mode_mixity_B(un, us)  # B at this direction (dn_pos>0)
    delta_m0 = _ref_delta_m0(p, B)

    # Load past onset to s_load (so partial damage), capture frozen history.
    s_load = 3.0 * delta_m0
    run(s_load * un, s_load * us, 0.0, 0.0)
    assert 0.0 < out[2] < 1.0, "expected partial damage at the loaded state"
    d_frozen = out[2]
    delta_max_frozen = out[3]

    K_n = p["K_n"]
    K_s = p["K_s"]

    # Probe several unloading points strictly below the loaded separation. With
    # delta_m < frozen delta_max the model is on the secant branch: damage does
    # not advance and the tangent off-diagonals are zero. We stop just shy of
    # s_load (0.999) to stay unambiguously inside the unloading regime rather
    # than sitting exactly on the advancing-front boundary, and start at a small
    # positive fraction (not exactly 0) because at delta = 0 the mode-mixity B
    # is direction-degenerate; the secant traction there is trivially zero
    # regardless of damage and is checked separately below.
    Tn_path = []
    Ts_path = []
    s_probe = np.linspace(0.01 * s_load, 0.999 * s_load, 11)
    for s in s_probe:
        run(s * un, s * us, delta_max_frozen, d_frozen)
        # Damage frozen on unload (does not advance below the recorded max).
        assert out[2] == pytest.approx(d_frozen, rel=1e-12, abs=1e-14)
        # Secant tractions with the frozen damage.
        assert out[0] == pytest.approx((1.0 - d_frozen) * K_n * (s * un))
        assert out[1] == pytest.approx((1.0 - d_frozen) * K_s * (s * us))
        # Off-diagonals are exactly zero on the secant branch.
        assert out[5] == 0.0  # dTn_ds
        assert out[6] == 0.0  # dTs_dn
        # Diagonal tangents are the degraded secant stiffnesses.
        assert out[4] == pytest.approx((1.0 - d_frozen) * K_n)
        assert out[7] == pytest.approx((1.0 - d_frozen) * K_s)
        Tn_path.append(out[0])
        Ts_path.append(out[1])

    # The unloading path is a straight line through the origin: T/s is constant.
    Tn_path = np.array(Tn_path)
    Ts_path = np.array(Ts_path)
    slope_n = (1.0 - d_frozen) * K_n * un
    slope_s = (1.0 - d_frozen) * K_s * us
    np.testing.assert_allclose(Tn_path, slope_n * s_probe, rtol=1e-10, atol=1e-6)
    np.testing.assert_allclose(Ts_path, slope_s * s_probe, rtol=1e-10, atol=1e-6)

    # The secant passes through the origin: zero separation gives zero traction.
    run(0.0, 0.0, delta_max_frozen, d_frozen)
    assert out[0] == pytest.approx(0.0, abs=1e-6)
    assert out[1] == pytest.approx(0.0, abs=1e-6)
    # Off-diagonals remain zero at the origin on the secant branch.
    assert out[5] == 0.0
    assert out[6] == 0.0


# ==============================================================================
# Analytic 2x2 tangent vs central finite difference
# ==============================================================================


def _tractions_at(run, out, dn, ds, delta_max_in, damage_in):
    """Return (T_n, T_s) at a given state, threading frozen history in."""
    run(dn, ds, delta_max_in, damage_in)
    return out[0], out[1]


@pytest.mark.parametrize("law_kind", ["bilinear", "bk"])
def test_tangent_vs_central_finite_difference(law_kind):
    """Analytic 2x2 tangent matches central finite-difference (both kinds).

    At several *interior* loading states (delta_n>0 and delta_s>0, strictly
    between onset and full failure, on the advancing damage front) compare the
    returned ``[[dTn_dn, dTn_ds],[dTs_dn, dTs_ds]]`` to central differences of
    ``(T_n, T_s)``.

    Caveats:
    - Sample only states with ``delta_n != 0`` and ``delta_s != 0`` so we never
      FD across the Macaulay kink at ``delta_n = 0`` or a contact boundary.
    - To stay on the *loading* (advancing-front) branch, every probe passes
      ``delta_max_in = 0`` and lets the model set ``delta_max`` to its own
      internally recomputed ``delta_m``. This keeps the softening rank-1 term
      active and avoids a 1-ULP mismatch between a host-computed ``delta_m``
      and the kernel's ``ti.sqrt`` that would otherwise drop us onto the
      (off-diagonal-free) secant branch.
    """
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    from ticonstit.Cohesive import CohesiveLaw

    p = _example_params()
    law = CohesiveLaw(params=p, law_kind=law_kind)
    run, out = _make_driver(law)

    # Central-difference step. Separations are O(1e-7..1e-6) and the softening
    # response has strong curvature, so a relatively small h is needed to make
    # truncation error fall below rtol=1e-5 while staying well above f64
    # roundoff. A sweep shows h=1e-10 yields ~2e-8 relative error here.
    h = 1.0e-10

    # Interior states: each entry is a (delta_n, delta_s) on the advancing
    # damage front, both components strictly positive, partial damage.
    delta_n0 = p["sigma_n"] / p["K_n"]
    delta_s0 = p["sigma_s"] / p["K_s"]
    states = [
        (2.0 * delta_n0, 1.5 * delta_s0),
        (3.0 * delta_n0, 2.5 * delta_s0),
        (1.8 * delta_n0, 3.2 * delta_s0),
        (4.0 * delta_n0, 1.2 * delta_s0),
    ]

    def analytic_tangent(dn, ds):
        # delta_max_in=0 -> the model sets delta_max to its own delta_m, so we
        # are on the advancing-front (loading) branch with the softening term.
        run(dn, ds, 0.0, 0.0)
        # Sanity: ensure we are on the loading branch with partial damage,
        # else the comparison would be against a secant tangent.
        d = out[2]
        assert 0.0 < d < 1.0, f"state not in softening regime (d={d})"
        return (
            np.array([[out[4], out[5]], [out[6], out[7]]]),
            d,
        )

    def T_at(dn, ds):
        # delta_max_in=0 keeps each perturbed probe on its own advancing front
        # (delta_max == delta_m), so the FD samples the loading branch too.
        return np.array(_tractions_at(run, out, dn, ds, 0.0, 0.0))

    for dn, ds in states:
        J_analytic, _d = analytic_tangent(dn, ds)

        # Central FD column for d/d(delta_n).
        T_np = T_at(dn + h, ds)
        T_nm = T_at(dn - h, ds)
        col_n = (T_np - T_nm) / (2.0 * h)

        # Central FD column for d/d(delta_s).
        T_sp = T_at(dn, ds + h)
        T_sm = T_at(dn, ds - h)
        col_s = (T_sp - T_sm) / (2.0 * h)

        J_fd = np.column_stack([col_n, col_s])

        # Scale tolerance to the tangent magnitude (entries ~K ~1e14).
        scale = max(np.abs(J_analytic).max(), 1.0)
        np.testing.assert_allclose(
            J_analytic,
            J_fd,
            rtol=1e-5,
            atol=1e-5 * scale,
            err_msg=f"tangent mismatch at (dn={dn}, ds={ds}), kind={law_kind}",
        )


# ==============================================================================
# Compression: penalty stiffness, no damage growth
# ==============================================================================


def test_compression_no_damage():
    """Negative ``delta_n`` gives a pure penalty response with no damage.

    Under compression (delta_n < 0, no shear) the normal traction is the
    undamaged penalty ``K_n*delta_n``, damage stays zero, and the normal
    tangent is the full penalty stiffness with zero off-diagonals.
    """
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    from ticonstit.Cohesive import CohesiveLaw

    p = _example_params()
    law = CohesiveLaw(params=p, law_kind="bilinear")
    run, out = _make_driver(law)

    K_n = p["K_n"]
    delta_n0 = p["sigma_n"] / K_n
    for compression in (-0.1 * delta_n0, -1.0 * delta_n0, -10.0 * delta_n0):
        run(compression, 0.0, 0.0, 0.0)
        # Undamaged penalty traction.
        assert out[0] == pytest.approx(K_n * compression)
        # No shear, no shear traction.
        assert out[1] == pytest.approx(0.0)
        # No damage growth in compression.
        assert out[2] == pytest.approx(0.0)
        # Full penalty stiffness on the normal diagonal, zero off-diagonals.
        assert out[4] == pytest.approx(K_n)
        assert out[5] == pytest.approx(0.0)
        assert out[6] == pytest.approx(0.0)

    # Even with prior damage history, compression must not *grow* damage:
    # re-loading in compression after a damaging tensile excursion keeps the
    # recorded damage but adds no new growth (damage_out == carried value).
    delta_mf = _ref_delta_mf(p, B=0.0, law_kind="bilinear")
    # Damage the interface in tension first.
    run(0.5 * delta_mf, 0.0, 0.0, 0.0)
    d_after_tension = out[2]
    delta_max_after = out[3]
    assert 0.0 < d_after_tension < 1.0
    # Now compress with that frozen history: damage does not advance.
    run(-2.0 * delta_n0, 0.0, delta_max_after, d_after_tension)
    assert out[2] == pytest.approx(d_after_tension)
    # Normal traction in contact is the *undamaged* penalty (contact closes
    # the crack), independent of accumulated damage.
    assert out[0] == pytest.approx(K_n * (-2.0 * delta_n0))
    assert out[4] == pytest.approx(K_n)
