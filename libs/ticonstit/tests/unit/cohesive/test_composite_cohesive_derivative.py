"""Damage derivatives of the eliminated cohesive opening, drive and mode-mix coefficient.

Each Taichi derivative is checked against an independent host finite difference at a
fixed contact branch.
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit.CompositeCohesive import (
    A1_LATCH_LIVE,
    A1_LATCH_MONOTONE,
    update_mode_mix_history_host,
)
from ticonstit.CompositeCohesiveDerivative import (
    cohesive_drive_derivative_ti,
    cohesive_opening_derivative_ti,
    domega_coefficient_derivative_ti,
    refreshed_a1_derivative_ti,
    two_plane_drive_derivative_ti,
    two_plane_fiber_drive_derivative_ti,
)
from ticonstit.PFF.UniPF_Frac import domega_host

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Single plane
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("contact", [0, 1])
def test_drive_derivative_in_f32(contact):
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f32, **_TI_CACHE)
    try:
        n = np.array([0.0, 1.0, 0.0])
        acoustic = np.array([[3.0, 0.2, 0.1], [0.2, 5.0, 0.3], [0.1, 0.3, 4.0]])
        traction = np.array([0.3, -1.0 if contact else 1.0, 0.2])
        eta, kn, ks, w, dw = 2.0, 100.0, 40.0, 0.8, -0.7
        result = ti.field(ti.f32, shape=())

        @ti.kernel
        def evaluate():
            result[None] = cohesive_drive_derivative_ti(
                ti.Vector([0.0, 1.0, 0.0]),
                ti.Matrix([[3.0, 0.2, 0.1], [0.2, 5.0, 0.3], [0.1, 0.3, 4.0]]),
                eta,
                kn,
                ks,
                w,
                dw,
                contact,
                ti.Vector([0.3, -1.0 if contact else 1.0, 0.2]),
            )

        def energy(s):
            nn = np.outer(n, n)
            tangent = np.eye(3) - nn
            weight = w + s * dw
            j = kn * (1 if contact else weight) * nn + ks * weight * tangent + eta * acoustic
            delta = np.linalg.solve(j, traction)
            assert int(delta @ n < 0) == contact
            return (
                0.5
                * eta
                * (kn * max(delta @ n, 0) ** 2 + ks * np.linalg.norm(tangent @ delta) ** 2)
            )

        evaluate()
        h = 1e-5
        fd = (energy(h) - energy(-h)) / (2 * h)
        assert result[None] == pytest.approx(fd, rel=2e-6)
    finally:
        gc.collect()
        ti.reset()


@pytest.mark.parametrize("contact", [0, 1])
def test_opening_derivative_pair_matches_the_jump_and_its_finite_difference(contact):
    """``delta`` is the production jump solve and ``delta'`` its damage derivative."""
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    try:
        n = np.array([0.0, 1.0, 0.0])
        acoustic = np.array([[3.0, 0.2, 0.1], [0.2, 5.0, 0.3], [0.1, 0.3, 4.0]])
        traction = np.array([0.3, -1.0 if contact else 1.0, 0.2])
        eta, kn, ks, w, dw = 2.0, 100.0, 40.0, 0.8, -0.7
        opening = ti.Vector.field(3, ti.f64, shape=())
        derivative = ti.Vector.field(3, ti.f64, shape=())

        @ti.kernel
        def evaluate():
            d, dp = cohesive_opening_derivative_ti(
                ti.Vector([0.0, 1.0, 0.0]),
                ti.Matrix([[3.0, 0.2, 0.1], [0.2, 5.0, 0.3], [0.1, 0.3, 4.0]]),
                eta,
                kn,
                ks,
                w,
                dw,
                contact,
                ti.Vector([0.3, -1.0 if contact else 1.0, 0.2]),
            )
            opening[None] = d
            derivative[None] = dp

        def host_delta(s):
            nn = np.outer(n, n)
            tangent = np.eye(3) - nn
            weight = w + s * dw
            j = kn * (1 if contact else weight) * nn + ks * weight * tangent + eta * acoustic
            return np.linalg.solve(j, traction)

        evaluate()
        np.testing.assert_allclose(opening[None].to_numpy(), host_delta(0.0), rtol=1e-12)
        h = 1e-6
        fd = (host_delta(h) - host_delta(-h)) / (2 * h)
        np.testing.assert_allclose(derivative[None].to_numpy(), fd, rtol=1e-7, atol=1e-12)
    finally:
        gc.collect()
        ti.reset()


def test_random_fixed_branches_and_near_complete_damage_match_finite_difference():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    try:
        rng = np.random.default_rng(20260915)
        count = 12
        normals = rng.normal(size=(count, 3))
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        acoustic = np.empty((count, 3, 3))
        traction = np.empty((count, 3))
        eta = rng.uniform(0.7, 3.0, count)
        kn = rng.uniform(70.0, 180.0, count)
        ks = rng.uniform(25.0, 90.0, count)
        weights = rng.uniform(0.15, 0.95, count)
        weights[-2:] = (1.0e-4, 1.0e-7)
        derivatives = -rng.uniform(0.02, 1.1, count)
        contacts = np.arange(count, dtype=np.int32) % 2
        for i in range(count):
            q = rng.normal(size=(3, 3))
            acoustic[i] = q.T @ q + 0.8 * np.eye(3)
            n = normals[i]
            nn = np.outer(n, n)
            tangent = np.eye(3) - nn
            delta = rng.normal(scale=0.04, size=3)
            delta += ((-0.08 if contacts[i] else 0.08) - delta @ n) * n
            j = (
                kn[i] * (1.0 if contacts[i] else weights[i]) * nn
                + ks[i] * weights[i] * tangent
                + eta[i] * acoustic[i]
            )
            traction[i] = j @ delta

        n_field = ti.Vector.field(3, ti.f64, shape=count)
        A_field = ti.Matrix.field(3, 3, ti.f64, shape=count)
        t_field = ti.Vector.field(3, ti.f64, shape=count)
        params_field = ti.Vector.field(5, ti.f64, shape=count)
        contact_field = ti.field(ti.i32, shape=count)
        result = ti.field(ti.f64, shape=count)
        n_field.from_numpy(normals)
        A_field.from_numpy(acoustic)
        t_field.from_numpy(traction)
        params_field.from_numpy(np.column_stack((eta, kn, ks, weights, derivatives)))
        contact_field.from_numpy(contacts)

        @ti.kernel
        def evaluate():
            for i in range(count):
                p = params_field[i]
                result[i] = cohesive_drive_derivative_ti(
                    n_field[i],
                    A_field[i],
                    p[0],
                    p[1],
                    p[2],
                    p[3],
                    p[4],
                    contact_field[i],
                    t_field[i],
                )

        evaluate()
        got = result.to_numpy()
        for i in range(count):
            n = normals[i]
            nn = np.outer(n, n)
            tangent = np.eye(3) - nn

            def energy(s):
                weight = weights[i] + s * derivatives[i]
                j = (
                    kn[i] * (1.0 if contacts[i] else weight) * nn
                    + ks[i] * weight * tangent
                    + eta[i] * acoustic[i]
                )
                delta = np.linalg.solve(j, traction[i])
                assert int(delta @ n < 0.0) == contacts[i]
                return (
                    0.5
                    * eta[i]
                    * (kn[i] * max(delta @ n, 0.0) ** 2 + ks[i] * ((tangent @ delta) ** 2).sum())
                )

            # A five-point stencil avoids cancellation in the nearly fully
            # damaged states while retaining fourth-order truncation error.
            step = 1.0e-4 if weights[i] > 1.0e-5 else 1.0e-6
            fd = (
                -energy(2.0 * step) + 8.0 * energy(step) - 8.0 * energy(-step) + energy(-2.0 * step)
            ) / (12.0 * step)
            assert abs(got[i] - fd) <= 1.0e-8 * max(1.0, abs(fd))
    finally:
        gc.collect()
        ti.reset()


# ---------------------------------------------------------------------------
# Mode-mix coefficient chain
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("damage", [0.0, 0.02, 0.7, 1.0])
def test_domega_coefficient_partial(damage):
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    try:
        result = ti.field(ti.f64, shape=())

        @ti.kernel
        def evaluate():
            result[None] = domega_coefficient_derivative_ti(damage, 1700.0, 2.0, -0.5, 0.0)

        evaluate()
        step = 0.001
        fd = (
            domega_host(damage, 2.0, 1700.0 + step, -0.5, 0.0)
            - domega_host(damage, 2.0, 1700.0 - step, -0.5, 0.0)
        ) / (2 * step)
        assert result[None] == pytest.approx(fd, rel=1e-6, abs=1e-20)
    finally:
        gc.collect()
        ti.reset()


@pytest.mark.parametrize(
    "henv,bhist,accepted,locked",
    [(0.0, 0.0, 0.0, 0), (10.0, 0.7, 0.0, 0), (0.0, 0.0, 1e9, 1), (0.01, 0.0, 0.0, 1)],
)
def test_live_mixity_coefficient_chain(henv, bhist, accepted, locked):
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    try:
        delta = np.array([0.03, 0.1, 0.02])
        tangent = np.array([-0.001, 0.03, 0.01])
        result = ti.field(ti.f64, shape=())

        @ti.kernel
        def evaluate():
            result[None] = refreshed_a1_derivative_ti(
                ti.Vector([0.03, 0.1, 0.02]),
                ti.Vector([-0.001, 0.03, 0.01]),
                ti.Vector([0.0, 1.0, 0.0]),
                100.0,
                40.0,
                0.8,
                -0.7,
                0,
                2.0,
                50.0,
                75.0,
                0.5,
                bhist,
                henv,
                accepted,
                locked,
            )

        def coefficient(s):
            d = delta + s * tangent
            w = 0.8 - 0.7 * s
            normal = w * 100 * d[1]
            shear2 = (40 * w) ** 2 * (d[0] ** 2 + d[2] ** 2)
            b = shear2 / (normal * normal + shear2 + 1e-30)
            h = 100 * d[1] ** 2 + 40 * (d[0] ** 2 + d[2] ** 2)
            strength2 = 1 / ((1 - b) / 50**2 + b / 75**2 + 1e-30)
            keff = 1 / ((1 - b) / 100 + b / 40)
            bnew, _ = update_mode_mix_history_host(bhist, henv, b, h, strength2 / keff)
            value = (
                4
                * 0.5
                * ((1 - bnew) / 50**2 + bnew / 75**2 + 1e-30)
                / ((1 - bnew) / 100 + bnew / 40)
            )
            return max(accepted, value) if locked else value

        evaluate()
        h = 1e-5
        fd = (coefficient(h) - coefficient(-h)) / (2 * h)
        assert result[None] == pytest.approx(fd, rel=1e-7, abs=1e-10)
    finally:
        gc.collect()
        ti.reset()


def test_the_refreshed_derivative_honours_the_latch_mode():
    """The derivative is zero exactly where the applied latch pins ``a1`` at its anchor."""
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    try:
        result = ti.field(ti.f64, shape=())

        def evaluate_at(accepted, locked, mode):
            @ti.kernel
            def run(a1_accepted: ti.f64, lk: ti.i32, md: ti.template()):
                result[None] = refreshed_a1_derivative_ti(
                    ti.Vector([0.03, 0.1, 0.02]),
                    ti.Vector([-0.001, 0.03, 0.01]),
                    ti.Vector([0.0, 1.0, 0.0]),
                    100.0,
                    40.0,
                    0.8,
                    -0.7,
                    0,
                    2.0,
                    50.0,
                    75.0,
                    0.5,
                    0.0,  # b_hist
                    0.0,  # h_env: un-initiated
                    a1_accepted,
                    lk,
                    md,
                )

            run(accepted, locked, mode)
            return result[None]

        # An accepted anchor far above any candidate: the running max pins a1 there.
        high = 1.0e12
        assert evaluate_at(high, 0, A1_LATCH_LIVE) != 0.0
        assert evaluate_at(high, 0, A1_LATCH_MONOTONE) == 0.0
        assert evaluate_at(high, 1, A1_LATCH_LIVE) == 0.0
        assert evaluate_at(high, 1, A1_LATCH_MONOTONE) == 0.0
        # An anchor below the candidate: the max is inactive in both modes.
        assert evaluate_at(0.0, 0, A1_LATCH_LIVE) == evaluate_at(0.0, 0, A1_LATCH_MONOTONE)
        assert evaluate_at(0.0, 0, A1_LATCH_MONOTONE) != 0.0
    finally:
        gc.collect()
        ti.reset()


# ---------------------------------------------------------------------------
# Two planes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("contacts", [(0, 0), (1, 0), (0, 1), (1, 1)])
def test_two_plane_feedback_matches_dense_finite_difference(dtype, contacts):
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=dtype, **_TI_CACHE)
    try:
        n, nf = np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
        att = np.diag([3.0, 5.0, 4.0])
        aff = np.diag([6.0, 4.0, 5.0])
        atf = np.array([[0.4, 0.2, 0.1], [0.3, 0.5, 0.2], [0.1, 0.2, 0.4]])
        eta, etaf, kn, ks, knf, ksf = 2.0, 3.0, 100.0, 40.0, 120.0, 50.0
        w, dw, wf = 0.8, -0.7, 0.65
        ct, cf = contacts

        def system(weight):
            nt, nft = np.outer(n, n), np.outer(nf, nf)
            kt = kn * (1.0 if ct else weight) * nt + ks * weight * (np.eye(3) - nt)
            kf = knf * (1.0 if cf else wf) * nft + ksf * wf * (np.eye(3) - nft)
            return np.block(
                [
                    [kt + eta * att, np.sqrt(eta * etaf) * atf],
                    [np.sqrt(eta * etaf) * atf.T, kf + etaf * aff],
                ]
            )

        # Prescribe openings with strictly consistent signs, then recover the
        # fixed load; this exercises all four smooth contact branches.
        delta = np.array([0.03, -0.1 if ct else 0.1, 0.02])
        deltaf = np.array([-0.08 if cf else 0.08, 0.02, 0.01])
        rhs = system(w) @ np.r_[np.sqrt(eta) * delta, np.sqrt(etaf) * deltaf]
        traction, tractionf = rhs[:3] / np.sqrt(eta), rhs[3:] / np.sqrt(etaf)
        result = ti.field(dtype, shape=())

        @ti.kernel
        def evaluate():
            result[None] = two_plane_drive_derivative_ti(
                ti.Vector(n.tolist()),
                ti.Vector(nf.tolist()),
                ti.Matrix(att.tolist()),
                ti.Matrix(aff.tolist()),
                ti.Matrix(atf.tolist()),
                eta,
                etaf,
                kn,
                ks,
                w,
                dw,
                ct,
                knf,
                ksf,
                wf,
                cf,
                ti.Vector(traction.tolist()),
                ti.Vector(tractionf.tolist()),
            )

        def energy(s):
            z = np.linalg.solve(system(w + s * dw), rhs)
            dt = z[:3] / np.sqrt(eta)
            assert int(dt @ n < 0) == ct
            assert int(z[3:] @ nf < 0) == cf
            return (
                0.5 * eta * (kn * max(dt @ n, 0) ** 2 + ks * np.linalg.norm(dt - (dt @ n) * n) ** 2)
            )

        evaluate()
        fd = (energy(1e-5) - energy(-1e-5)) / 2e-5
        assert result[None] == pytest.approx(fd, rel=3e-6 if dtype == ti.f32 else 1e-9)
    finally:
        gc.collect()
        ti.reset()


@pytest.mark.parametrize("contacts", [(0, 0), (1, 0), (0, 1), (1, 1)])
@pytest.mark.parametrize("wf", [0.72, 1.0e-6])
def test_fiber_plane_feedback_matches_dense_finite_difference_near_complete_damage(contacts, wf):
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    try:
        n = np.array([0.0, 1.0, 0.0])
        nf = np.array([1.0, 0.0, 0.0])
        att = np.array([[3.3, 0.1, 0.2], [0.1, 5.2, 0.1], [0.2, 0.1, 4.1]])
        aff = np.array([[6.4, 0.2, 0.1], [0.2, 4.5, 0.2], [0.1, 0.2, 5.6]])
        atf = np.array([[0.4, 0.2, 0.1], [0.3, 0.5, 0.2], [0.1, 0.2, 0.4]])
        eta, etaf, kn, ks, knf, ksf = 2.0, 3.0, 100.0, 40.0, 120.0, 50.0
        w, dwf = 0.8, -0.37
        ct, cf = contacts

        def system(fiber_weight):
            nt, nft = np.outer(n, n), np.outer(nf, nf)
            kt = kn * (1.0 if ct else w) * nt + ks * w * (np.eye(3) - nt)
            kf = knf * (1.0 if cf else fiber_weight) * nft + ksf * fiber_weight * (np.eye(3) - nft)
            return np.block(
                [
                    [kt + eta * att, np.sqrt(eta * etaf) * atf],
                    [np.sqrt(eta * etaf) * atf.T, kf + etaf * aff],
                ]
            )

        delta = np.array([0.03, -0.1 if ct else 0.1, 0.02])
        deltaf = np.array([-0.08 if cf else 0.08, 0.02, 0.01])
        rhs = system(wf) @ np.r_[np.sqrt(eta) * delta, np.sqrt(etaf) * deltaf]
        traction, tractionf = rhs[:3] / np.sqrt(eta), rhs[3:] / np.sqrt(etaf)
        result = ti.field(ti.f64, shape=())

        @ti.kernel
        def evaluate():
            result[None] = two_plane_fiber_drive_derivative_ti(
                ti.Vector(n.tolist()),
                ti.Vector(nf.tolist()),
                ti.Matrix(att.tolist()),
                ti.Matrix(aff.tolist()),
                ti.Matrix(atf.tolist()),
                eta,
                etaf,
                kn,
                ks,
                w,
                ct,
                knf,
                ksf,
                wf,
                dwf,
                cf,
                ti.Vector(traction.tolist()),
                ti.Vector(tractionf.tolist()),
            )

        def energy(s):
            z = np.linalg.solve(system(wf + s * dwf), rhs)
            df = z[3:] / np.sqrt(etaf)
            assert int(df @ nf < 0) == cf
            dt = df - (df @ nf) * nf
            return 0.5 * etaf * (knf * max(df @ nf, 0) ** 2 + ksf * (dt @ dt))

        evaluate()
        step = 1.0e-7 if wf > 1.0e-5 else 1.0e-8
        fd = (energy(step) - energy(-step)) / (2.0 * step)
        assert abs(float(result[None]) - fd) <= 1.0e-8 * max(1.0, abs(fd))
    finally:
        gc.collect()
        ti.reset()
