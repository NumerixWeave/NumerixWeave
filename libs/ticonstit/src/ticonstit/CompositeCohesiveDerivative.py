"""Derivatives of eliminated opening and the one-refresh cohesive coefficient."""

import taichi as ti

from ticonstit.CompositeCohesive import (
    A1_LATCH_LIVE,
    cohesive_a1,
    effective_penalty_stiffness,
    identity_like_normal_ti,
    interface_traction_split_ti,
    mixed_mode_strength,
    mode_mix_from_split,
)
from ticonstit.CompositeCohesiveTwoPlane import two_plane_jump_ti


@ti.func
def cohesive_opening_derivative_ti(n, acoustic, eta, kn, ks, w, dw, contact, traction):
    """Return ``(delta, delta')`` for the single cohesive plane.

    ``J delta = traction`` (``J`` from ``cohesive_boxel_jump_ti``) and
    ``delta' = -J^-1 K' delta`` at fixed strain, contact branch and coefficients.
    """
    nn = n.outer_product(n)
    tangent = identity_like_normal_ti(n) - nn
    kd = ks * tangent
    normal = kn
    if contact == 0:
        kd += kn * nn
        normal *= w
    j = normal * nn + ks * w * tangent + eta * acoustic
    inverse = j.inverse()
    delta = inverse @ traction
    return delta, -(inverse @ (dw * kd @ delta))


@ti.func
def cohesive_drive_derivative_ti(n, acoustic, eta, kn, ks, w, dw, contact, traction):
    """Return dH/dd at fixed strain, acoustic tensor and accepted coefficients.

    Contact and Macaulay branches are held fixed; callers must reject branch changes.
    """
    # Not routed through cohesive_drive_opening_derivative_ti: equal but not bit-identical.
    delta, delta_prime = cohesive_opening_derivative_ti(
        n, acoustic, eta, kn, ks, w, dw, contact, traction
    )
    nn = n.outer_product(n)
    drive = ks * (identity_like_normal_ti(n) - nn)
    if delta.dot(n) > 0:
        drive += kn * nn
    return eta * delta.dot(drive @ delta_prime)


@ti.func
def two_plane_opening_derivative_ti(
    n,
    nf,
    att,
    aff,
    atf,
    eta,
    etaf,
    kn,
    ks,
    w,
    dw,
    contact,
    knf,
    ksf,
    wf,
    contactf,
    traction,
    tractionf,
):
    """Return transverse opening and its derivative, with fiber damage fixed.

    Transverse RHS ``-dw K_active delta``, zero fiber RHS; contact branches fixed by the caller.
    """
    delta, _ = two_plane_jump_ti(
        n,
        nf,
        att,
        aff,
        atf,
        eta,
        etaf,
        kn,
        ks,
        w,
        contact,
        knf,
        ksf,
        wf,
        contactf,
        traction,
        tractionf,
    )
    nn = n.outer_product(n)
    kd = ks * (identity_like_normal_ti(n) - nn)
    if contact == 0:
        kd += kn * nn
    derivative, _ = two_plane_jump_ti(
        n,
        nf,
        att,
        aff,
        atf,
        eta,
        etaf,
        kn,
        ks,
        w,
        contact,
        knf,
        ksf,
        wf,
        contactf,
        -(dw * (kd @ delta)),
        0.0 * tractionf,
    )
    return delta, derivative


@ti.func
def two_plane_drive_derivative_ti(
    n,
    nf,
    att,
    aff,
    atf,
    eta,
    etaf,
    kn,
    ks,
    w,
    dw,
    contact,
    knf,
    ksf,
    wf,
    contactf,
    traction,
    tractionf,
):
    """Transverse drive derivative with the other plane's damage held fixed."""
    delta, derivative = two_plane_opening_derivative_ti(
        n,
        nf,
        att,
        aff,
        atf,
        eta,
        etaf,
        kn,
        ks,
        w,
        dw,
        contact,
        knf,
        ksf,
        wf,
        contactf,
        traction,
        tractionf,
    )
    nn = n.outer_product(n)
    drive = ks * (identity_like_normal_ti(n) - nn)
    if delta.dot(n) > 0:
        drive += kn * nn
    return eta * delta.dot(drive @ derivative)


@ti.func
def two_plane_fiber_drive_derivative_ti(
    n,
    nf,
    att,
    aff,
    atf,
    eta,
    etaf,
    kn,
    ks,
    w,
    contact,
    knf,
    ksf,
    wf,
    dwf,
    contactf,
    traction,
    tractionf,
):
    """Fiber-plane ``dH_F/dd_F`` with the transverse damage held fixed."""
    _delta, deltaf = two_plane_jump_ti(
        n,
        nf,
        att,
        aff,
        atf,
        eta,
        etaf,
        kn,
        ks,
        w,
        contact,
        knf,
        ksf,
        wf,
        contactf,
        traction,
        tractionf,
    )
    nnf = nf.outer_product(nf)
    active = ksf * (identity_like_normal_ti(nf) - nnf)
    if contactf == 0:
        active += knf * nnf
    _derivative, derivativef = two_plane_jump_ti(
        n,
        nf,
        att,
        aff,
        atf,
        eta,
        etaf,
        kn,
        ks,
        w,
        contact,
        knf,
        ksf,
        wf,
        contactf,
        0.0 * traction,
        -(dwf * (active @ deltaf)),
    )
    drive = ksf * (identity_like_normal_ti(nf) - nnf)
    if deltaf.dot(nf) > 0:
        drive += knf * nnf
    return etaf * deltaf.dot(drive @ derivativef)


@ti.func
def refreshed_a1_derivative_ti(
    delta,
    derivative,
    n,
    kn,
    ks,
    w,
    dw,
    contact,
    eta,
    sigma_n,
    sigma_s,
    gc,
    b_hist,
    h_env,
    a1_accepted,
    locked,
    mode: int = A1_LATCH_LIVE,
):
    """Derivative of the mode-mix/latch a1 update at constant toughness.

    ``mode`` must equal the one the History kernel applied: under ``A1_LATCH_MONOTONE``
    the pinned (zero-derivative) branch is ``candidate <= a1_accepted`` with no
    ``locked`` gate. Envelope/max ties select the pinned branch.
    """
    dn, dp = delta.dot(n), derivative.dot(n)
    dt, dtp = delta - dn * n, derivative - dp * n
    normal, normalp = kn * w, kn * dw
    if contact != 0:
        normal, normalp = kn, 0.0
    tn = ti.max(normal * dn, 0.0)
    tnp = 0.0
    if normal * dn > 0.0:
        tnp = normalp * dn + normal * dp
    shear2 = (ks * w) ** 2 * dt.dot(dt)
    shear2p = 2 * ks * ks * (w * dw * dt.dot(dt) + w * w * dt.dot(dtp))
    denom = tn * tn + shear2 + 1e-30
    bp = (shear2p * denom - shear2 * (2 * tn * tnp + shear2p)) / (denom * denom)
    tn_live, ts_live, psi = interface_traction_split_ti(delta, n, kn, ks, w, contact)
    b_live = mode_mix_from_split(tn_live, ts_live)
    b_new = b_live
    if h_env > 0.0:
        b_new = b_hist
        if eta * psi > h_env and b_live > b_hist:
            b_new = b_live
        else:
            bp = 0.0
    stiffness = effective_penalty_stiffness(b_new, kn, ks)
    strength = mixed_mode_strength(b_new, sigma_n, sigma_s)
    candidate = cohesive_a1(stiffness, gc, strength)
    stiffnessp = -stiffness * stiffness * (1.0 / ks - 1.0 / kn)
    inverse_strength = 1.0 / (strength * strength)
    inverse_strengthp = 1.0 / (sigma_s * sigma_s) - 1.0 / (sigma_n * sigma_n)
    ap = 4 * gc * (stiffnessp * inverse_strength + stiffness * inverse_strengthp) * bp
    pinned = locked != 0
    if mode != A1_LATCH_LIVE:
        pinned = True
    if pinned and candidate <= a1_accepted:
        ap = 0.0
    return ap


@ti.func
def domega_coefficient_derivative_ti(d, a1, m, a2, a3):
    """Partial derivative of UniPF_Frac.domega_a1 with its denominator guards."""
    omd = ti.max(0.0, 1.0 - d)
    num = omd**m
    safe = ti.max(omd, 1e-30)
    nump = -m * safe**m / safe
    poly = 1.0 + a2 * d + a3 * d * d
    z = d * poly
    zp = poly + d * (a2 + 2.0 * a3 * d)
    rawden = num + a1 * z
    den = ti.max(rawden, 1e-16)
    den_a = 0.0
    if rawden > 1e-16:
        den_a = z
    denp = nump + a1 * zp
    numerator = nump * den - num * denp
    numerator_a = nump * den_a - num * zp
    den2 = ti.max(den * den, 1e-24)
    den2_a = 0.0
    if den * den > 1e-24:
        den2_a = 2 * den * den_a
    return numerator_a / den2 - (numerator / den2) * (den2_a / den2)


@ti.func
def cohesive_drive_opening_derivative_ti(delta, derivative, n, eta, kn, ks):
    """Differentiate the undegraded Macaulay drive using an opening derivative."""
    dn = delta.dot(n)
    dt = delta - dn * n
    return eta * (ks * dt.dot(derivative) + kn * ti.max(dn, 0.0) * derivative.dot(n))
