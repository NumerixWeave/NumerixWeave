"""Local 6x6 Cholesky of the device laminate: native NW_Engine path against the reference.

The path is chosen when a kernel is compiled, so every run below builds a new kernel (or a
new device) under the path override. ``TI_BACKEND=cuda`` runs it on CUDA.
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit import _nw_engine
from ticonstit.CohesiveVariational import resolve_variational_interface_params
from ticonstit.CompositeLocalEnergyDevice import (
    CHOLESKY_FACTOR,
    CHOLESKY_SOLVE,
    LOCAL_VALID,
    DeviceLocalLaminateEnergy,
    selected_cholesky_path,
)
from ticonstit.utils.elastic_tensor import isotropic_C4_from_KG
from ticonstit.VariationalBulkEnergy import DegradationParameters, VariationalConstituentEnergy

_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}
_EPS = np.finfo(np.float64).eps
_OPERATIONS = (CHOLESKY_FACTOR, CHOLESKY_SOLVE)


@pytest.fixture(autouse=True)
def _taichi():
    cuda = os.environ.get("TI_BACKEND") == "cuda"
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cuda if cuda else ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    if cuda and ti.lang.impl.current_cfg().arch != ti.cuda:
        pytest.fail("CUDA was requested but Taichi selected another backend")
    yield
    gc.collect()
    ti.reset()


def _require_native():
    if _nw_engine.engine() is None:
        pytest.skip("this Taichi has no ti.nw (not NW_Engine)")
    arch = _nw_engine.current_arch_name()
    for operation in _OPERATIONS:
        if not _nw_engine.supports(operation, dtype="f64", arch=arch):
            pytest.skip(f"this Taichi has no native {operation} for f64 on {arch}")


def _laws():
    deg = DegradationParameters(kappa=1e-4, m=2.0, a1=2.0, a2=-0.5, a3=0.0)
    yarn = VariationalConstituentEnergy(isotropic_C4_from_KG(14.0, 6.0), deg, split="full_scalar")
    matrix = VariationalConstituentEnergy(isotropic_C4_from_KG(8.0, 3.0), deg, split="full_scalar")
    return yarn, matrix


def _pure_device():
    yarn, matrix = _laws()
    dims = (1, 1, 1)
    return DeviceLocalLaminateEnergy(
        yarn,
        matrix,
        None,
        fractions_yarn=np.zeros(dims),
        area_density=np.zeros(dims),
        normals=np.zeros((*dims, 3)),
        accepted_interface_damage=np.zeros(dims),
    )


def _factor_and_solve(H, rhs, path):
    """Factor each ``H[n]`` and, where it succeeds, solve with ``rhs[n]``, on ``path``."""
    count = H.shape[0]
    device = _pure_device()
    Hf = ti.Matrix.field(6, 6, ti.f64, shape=count)
    bf = ti.Vector.field(6, ti.f64, shape=count)
    Lf = ti.Matrix.field(6, 6, ti.f64, shape=count)
    xf = ti.Vector.field(6, ti.f64, shape=count)
    valid = ti.field(ti.i32, shape=count)
    pivot = ti.field(ti.f64, shape=count)
    Hf.from_numpy(H)
    bf.from_numpy(rhs)

    @ti.kernel
    def run():
        for n in Hf:
            L, ok, minimum = device._cholesky(Hf[n])
            Lf[n] = L
            valid[n] = ok
            pivot[n] = minimum
            x = ti.Vector.zero(ti.f64, 6)
            if ok == 1:
                x = device._solve_cholesky(L, bf[n])
            xf[n] = x

    previous = _nw_engine.set_path_override(path)
    try:
        run()
    finally:
        _nw_engine.set_path_override(previous)
    return Lf.to_numpy(), valid.to_numpy(), pivot.to_numpy(), xf.to_numpy()


def _well_conditioned(rng, count):
    A = rng.standard_normal((count, 6, 6))
    H = np.einsum("nik,njk->nij", A, A) + 6.0 * np.eye(6)
    # A spread of magnitudes exercises the relative threshold max(1, max|H|).
    return H * np.logspace(-3, 3, count)[:, None, None]


def _failing():
    indefinite = np.diag([4.0, 3.0, -1.0, 2.0, 2.0, 2.0])
    v = np.arange(1.0, 7.0)
    singular = np.outer(v, v)  # rank one: the second pivot is zero up to rounding
    below_threshold = np.eye(6)
    below_threshold[5, 5] = 1e-13  # positive but <= 1e-12 * max(1, max|H|)
    nan = np.eye(6)
    nan[3, 3] = np.nan
    inf = np.eye(6)
    inf[4, 1] = inf[1, 4] = np.inf
    return np.stack([indefinite, singular, below_threshold, nan, inf])


def test_native_cholesky_matches_reference_on_spd_blocks():
    """f64 only: the device laminate is FP64. Tolerance 64 n eps cond(H), relative."""
    _require_native()
    rng = np.random.default_rng(20261206)
    count = 64
    H = _well_conditioned(rng, count)
    rhs = rng.standard_normal((count, 6))
    ref = _factor_and_solve(H, rhs, _nw_engine.REFERENCE)
    nat = _factor_and_solve(H, rhs, _nw_engine.NATIVE)
    np.testing.assert_array_equal(nat[1], ref[1])
    np.testing.assert_array_equal(ref[1], 1)
    for n in range(count):
        tol = 64 * 6 * _EPS * np.linalg.cond(H[n])
        L_ref, L_nat = ref[0][n], nat[0][n]
        assert np.abs(L_nat - L_ref).max() <= tol * np.abs(L_ref).max()
        np.testing.assert_array_equal(np.triu(L_nat, 1), 0.0)
        assert abs(nat[2][n] - ref[2][n]) <= tol * abs(ref[2][n])
        x_ref, x_nat = ref[3][n], nat[3][n]
        assert np.abs(x_nat - x_ref).max() <= tol * np.abs(x_ref).max()
        np.testing.assert_allclose(H[n] @ x_nat, rhs[n], rtol=0, atol=tol * np.abs(rhs[n]).max())


def test_native_cholesky_reports_the_same_failures():
    """Status equality on non-SPD, singular, below-threshold and non-finite blocks.

    The native factor of a failed block is all zeros and its smallest pivot is exactly 0,
    which keeps only "not positive definite"; the reference keeps a partial factor and the
    smallest diagonal value it reached (negative for the indefinite block). Both pivots are
    at or below the threshold.
    """
    _require_native()
    H = _failing()
    rhs = np.ones((H.shape[0], 6))
    ref = _factor_and_solve(H, rhs, _nw_engine.REFERENCE)
    nat = _factor_and_solve(H, rhs, _nw_engine.NATIVE)
    np.testing.assert_array_equal(ref[1], 0)
    np.testing.assert_array_equal(nat[1], ref[1])
    np.testing.assert_array_equal(nat[0], 0.0)
    np.testing.assert_array_equal(nat[2], 0.0)
    finite = np.all(np.isfinite(H), axis=(1, 2))
    peak = np.abs(np.where(finite[:, None, None], H, 0.0)).max(axis=(1, 2))
    threshold = 1e-12 * np.maximum(1.0, peak)
    assert np.all(ref[2][finite] <= threshold[finite])
    assert ref[2][0] == pytest.approx(-1.0)  # indefinite: the depth the native path drops


def _settle(path):
    yarn, matrix = _laws()
    interface = resolve_variational_interface_params(
        {"t0n": 3.0, "t0t": 2.0, "GIc": 0.5, "GIIc": 0.5, "eta": 0.8}
    )
    dims = (4, 1, 1)
    fy = np.array([0.6, 0.4, 1.0, 0.55]).reshape(dims)
    area = np.array([0.7, 0.5, 0.0, 0.0]).reshape(dims)
    normal = np.broadcast_to(np.array([0.3, -0.2, 0.9]), (*dims, 3)).copy()
    normal[2, 0, 0] = 0.0
    zn = np.array([0.12, 0.2, 0.0, 0.0]).reshape(dims)
    dev = DeviceLocalLaminateEnergy(
        yarn,
        matrix,
        interface,
        fractions_yarn=fy,
        area_density=area,
        normals=normal,
        accepted_interface_damage=zn,
    )
    E = np.zeros((*dims, 3, 3))
    E[0, 0, 0] = np.diag([0.0, 0.0, 0.5])  # crosses an indefinite region
    E[1, 0, 0] = np.array(((0.004, -0.0004, 0.0), (-0.0004, 0.003, 0.0), (0.0, 0.0, -0.001)))
    E[2, 0, 0] = np.diag([0.003, -0.001, 0.002])
    E[3, 0, 0] = np.diag([0.004, 0.001, -0.002])
    strain = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    damage = ti.field(ti.f64, shape=dims)
    strain.from_numpy(E)
    damage.from_numpy(np.array([0.1, 0.3, 0.2, 0.15]).reshape(dims))
    direction = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    damage_direction = ti.field(ti.f64, shape=dims)
    stress_action = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    drive_action = ti.field(ti.f64, shape=dims)
    direction.from_numpy(np.broadcast_to(np.diag([0.002, 0.001, -0.001]), (*dims, 3, 3)).copy())
    damage_direction.fill(0.03)
    previous = _nw_engine.set_path_override(path)
    try:
        failures = dev.settle(strain, damage, tolerance=1e-9)
        dev.hessian_action(direction, damage_direction, stress_action, drive_action)
    finally:
        _nw_engine.set_path_override(previous)
    # The device is returned so that it stays alive: its kernels are compiled per instance,
    # and a second device must not inherit the first one's compiled path.
    return dev, (
        failures,
        dev.status.to_numpy(),
        dev.q.to_numpy(),
        dev.min_cholesky_pivot.to_numpy(),
        stress_action.to_numpy(),
        drive_action.to_numpy(),
    )


def test_settlement_and_hessian_action_agree_across_paths():
    """Caller-level parity: same statuses; q, smallest pivots and actions agree to the
    local solver's tolerance (the trust-region path may differ by rounding), using the
    tolerances of the host-oracle comparison of the same configuration."""
    _require_native()
    _ref_device, ref = _settle(_nw_engine.REFERENCE)
    _nat_device, nat = _settle(_nw_engine.NATIVE)
    assert ref[0] == nat[0] == 0
    np.testing.assert_array_equal(nat[1], ref[1])
    np.testing.assert_array_equal(ref[1], LOCAL_VALID)
    np.testing.assert_allclose(nat[2], ref[2], rtol=5e-6, atol=5e-8)
    np.testing.assert_allclose(nat[3], ref[3], rtol=1e-5, atol=1e-10)
    np.testing.assert_allclose(nat[4], ref[4], rtol=2e-7, atol=2e-9)
    np.testing.assert_allclose(nat[5], ref[5], rtol=2e-7, atol=2e-9)


@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda", "metal"], ids=lambda a: f"on_{a}")
def test_default_selection_per_arch(monkeypatch, arch):
    """On an engine that provides the Cholesky pair the default is native in f64 on x64,
    arm64 and CUDA and the reference elsewhere; the reference override and upstream Taichi
    always give the reference."""
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    monkeypatch.setattr(_nw_engine, "engine", lambda: _AnyEngine())
    previous = _nw_engine.set_path_override(None)
    try:
        native = arch in ("x64", "arm64", "cuda")
        expected = _nw_engine.NATIVE if native else _nw_engine.REFERENCE
        for operation in _OPERATIONS:
            assert selected_cholesky_path(operation) == expected
        _nw_engine.set_path_override(_nw_engine.REFERENCE)
        for operation in _OPERATIONS:
            assert selected_cholesky_path(operation) == _nw_engine.REFERENCE
        _nw_engine.set_path_override(None)
        monkeypatch.setattr(_nw_engine, "engine", lambda: None)
        for operation in _OPERATIONS:
            assert selected_cholesky_path(operation) == _nw_engine.REFERENCE
    finally:
        _nw_engine.set_path_override(previous)


def test_reference_override_compiles_the_reference():
    """Under the reference override a compiled kernel takes the reference for both
    operations."""
    previous = _nw_engine.set_path_override(_nw_engine.REFERENCE)
    try:

        def both_reference():
            return all(
                selected_cholesky_path(operation) == _nw_engine.REFERENCE
                for operation in _OPERATIONS
            )

        @ti.kernel
        def probe() -> ti.i32:
            return 1 if ti.static(both_reference()) else 0

        assert probe() == 1
    finally:
        _nw_engine.set_path_override(previous)


class _AnyEngine:
    """An engine that claims every operation at a recent capabilities version."""

    CAPABILITIES_VERSION = 20

    def supports(self, operation, **query):
        return True
