"""One composite boxel under a homogeneous strain path: tifem's call path against ticonstit.

A single HEX8 element cut by an oblique plane gets the affine displacement ``u = eps X`` on all
eight nodes, so every Gauss point sees ``eps`` exactly. The integrator's Gauss-point stress,
interface damage and consistent tangent must match the host oracle
``ticonstit.CompositeLocalCZM.solve_local_czm`` (stress, damage) and ``solve_local_czm_batch``
(exact unsymmetrised tangent) along loading into softening, unloading and reloading, with the
damage committed after every step as an accepted load step does. The element tangent must be
the derivative of the element force (central differences).
"""

import os

import numpy as np
import pytest
import taichi as ti
from _helpers.composite_boxel_column import composite_deck, write_specimen

pytest.importorskip("torch")

from ticonstit.CohesiveChen2021 import resolve_chen2021_params
from ticonstit.CompositeLocalCZM import solve_local_czm, solve_local_czm_batch
from tifem.Sim_managers.config.schema import SimConfig

BLOCK = 8
PARAMS = {"t0n": 30.0e6, "t0t": 40.0e6, "GIc": 100.0, "GIIc": 150.0, "eta_shape": 0.99}
# Amplitudes of the mixed-mode strain direction: into softening, unload, reload past the maximum.
# No unload or reload point may land on the previous maximum (LOAD[-1]): there the trial damage
# equals the accepted damage exactly, the law's ``zhat >= z_n`` switch is a tie, and one ulp of
# rounding (CUDA contracts multiply-adds into FMA) picks the secant tangent on one side and the
# softening tangent on the other. Stress is continuous there; the tangent is not.
LOAD = np.linspace(0.0, 3.0e-3, 13)[1:]
UNLOAD = np.array([2.0e-3, 1.0e-3, 0.3e-3])
RELOAD = np.array([1.5e-3, 2.5e-3, 3.6e-3, 4.2e-3])


def _labels():
    axes = [(np.arange(BLOCK) + 0.5) / BLOCK for _ in range(3)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    return np.where(X + 0.5 * Y + 0.25 * Z < 0.95, 0, 1).astype(np.int64)


def _direction(n):
    helper = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    t = np.cross(n, helper)
    t /= np.linalg.norm(t)
    return np.outer(n, n) + 0.4 * (np.outer(n, t) + np.outer(t, n))


@pytest.fixture
def point(tmp_path, fresh_taichi_cpu_runtime_per_test):
    from tifem.FE_integrators.FE_integrator_Disp_CompositeBoxel import CompositeBoxelIntegrator
    from tifem.Sim_managers.allocation.composite_boxel_geometry import composite_pair_bindings
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    if os.environ.get("TI_BACKEND") == "cuda":
        ti.reset()
        ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False)
    _mesh, geom = write_specimen(tmp_path, _labels(), block=BLOCK)
    assert list(geom.kind) == [1]
    cfg = SimConfig(**composite_deck(tmp_path, interface=PARAMS))
    manager = UnifiedSimManager(config=cfg)
    (binding,) = composite_pair_bindings(cfg)
    params = resolve_chen2021_params({**PARAMS, "eta": PARAMS["eta_shape"]})
    integrator = CompositeBoxelIntegrator(manager, binding, params)
    return manager, integrator, binding, params


def _impose(manager, eps):
    X = manager.position.to_numpy()
    manager.Displacement.from_numpy(X @ eps.T)


def _force(manager, integrator):
    manager.Force.fill(0.0)
    integrator.Calc_Inner_Force()
    return manager.Force.to_numpy().reshape(-1)


def test_gauss_points_follow_the_host_oracle_through_softening_unload_reload(point):
    manager, integrator, b, params = point
    n = b.normal[0]
    direction = _direction(n)
    args = (b.C_plus, b.C_minus, b.c_plus[0], 1.0 - b.c_plus[0], b.a_gamma[0], n)
    z_acc, q_prev, z_max = 0.0, None, 0.0
    worst = {"stress": 0.0, "z": 0.0, "tangent": 0.0}
    for lam in np.concatenate([LOAD, UNLOAD, RELOAD]):
        eps = lam * direction
        _impose(manager, eps)
        integrator.Calc_Element_Stiffness()  # solve with the tangent at this displacement
        _force(manager, integrator)
        ref = solve_local_czm(eps, *args, z_acc, params, q_prev)
        assert ref.converged
        batch = solve_local_czm_batch(
            eps[None], b.C_plus, b.C_minus, b.c_plus[:1], 1.0 - b.c_plus[:1], b.a_gamma[:1],
            n[None], np.array([z_acc]), params, None if q_prev is None else q_prev[None],
        )  # fmt: skip
        stress = manager.Stress.to_numpy()[0]  # (nGP, 6) Voigt [xx, yy, zz, xy, xz, yz]
        ref_v = np.array(
            [ref.stress_bar[i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
        )
        scale = np.abs(ref_v).max()
        worst["stress"] = max(worst["stress"], np.abs(stress - ref_v).max() / scale)
        out = integrator.interface_outputs()
        worst["z"] = max(worst["z"], np.abs(out["interface_z"] - ref.z).max())
        C = integrator.state.C_alg_p2.to_numpy()[: integrator.n_points]
        C_ref = np.asarray(batch.C_alg_p2)[0]
        worst["tangent"] = max(worst["tangent"], np.abs(C - C_ref).max() / np.abs(C_ref).max())
        assert int(np.max(integrator.state.status.to_numpy())) == 0
        integrator.commit_step()
        z_new = float(integrator.accepted_damage().max())
        assert z_new >= z_acc  # irreversibility
        z_acc, q_prev = ref.z, ref.q_l
        z_max = max(z_max, z_acc)
    assert 0.2 < z_max < 1.0, z_max  # the path does reach softening
    # Measured on CPU f64: stress 7.5e-15, z 3.3e-16, tangent 1.5e-15 (z reaches 0.994).
    assert worst["stress"] < 1.0e-10, worst
    assert worst["z"] < 1.0e-10, worst
    assert worst["tangent"] < 1.0e-10, worst


def test_unload_under_frozen_damage_is_secant(point):
    manager, integrator, b, _params = point
    direction = _direction(b.normal[0])
    for lam in LOAD:
        _impose(manager, lam * direction)
        _force(manager, integrator)
        integrator.commit_step()
    z_peak = integrator.accepted_damage().copy()
    _impose(manager, LOAD[-1] * direction)
    _force(manager, integrator)
    s_full = manager.Stress.to_numpy().copy()
    _impose(manager, 0.5 * LOAD[-1] * direction)
    _force(manager, integrator)
    s_half = manager.Stress.to_numpy()
    integrator.commit_step()
    np.testing.assert_array_equal(integrator.accepted_damage(), z_peak)
    np.testing.assert_allclose(s_half, 0.5 * s_full, rtol=1e-10, atol=1e-10 * np.abs(s_full).max())


def test_element_tangent_is_the_derivative_of_the_element_force(point):
    manager, integrator, b, _params = point
    direction = _direction(b.normal[0])
    for lam in LOAD[:7]:
        _impose(manager, lam * direction)
        _force(manager, integrator)
        integrator.commit_step()
    _impose(manager, LOAD[7] * direction)  # on the loading branch: damage grows in this solve
    integrator.Calc_Element_Stiffness()
    assert integrator.interface_outputs()["interface_z"].min() > integrator.accepted_damage().max()
    K = manager.Ktangent.to_numpy()[0]
    U0 = manager.Displacement.to_numpy().copy()
    step = 1.0e-6 * np.abs(U0).max()
    K_fd = np.empty_like(K)
    icon = manager.ICON.to_numpy()[0]
    for col in range(24):
        node, comp = icon[col // 3], col % 3
        cols = []
        for sign in (1.0, -1.0):
            U = U0.copy()
            U[node, comp] += sign * step
            manager.Displacement.from_numpy(U)
            f = _force(manager, integrator).reshape(-1, 3)
            cols.append(f[icon].reshape(-1))
        K_fd[:, col] = (cols[0] - cols[1]) / (2.0 * step)
    rel = np.abs(K - K_fd).max() / np.abs(K).max()
    # Central differences with a relative step of 1e-6 on a smooth branch: truncation is
    # O(1e-12), round-off is about eps / 1e-6 = 2.2e-10 of the force scale. Measured 3.0e-10;
    # the bound keeps a factor of about 30 over that.
    assert rel < 1.0e-8, rel
    assert np.abs(K - K.T).max() / np.abs(K).max() > 1.0e-6  # softening tangent is unsymmetric


def _native_stiffness_available():
    from ticonstit import _nw_engine
    from tifem.FE_integrators import _native_stiffness

    nw = _nw_engine.engine()
    if nw is None or nw.CAPABILITIES_VERSION < _native_stiffness.COLUMN_MIN_CAPABILITIES_VERSION:
        return False
    return _nw_engine.supports(
        _native_stiffness.STIFFNESS_COLUMN, dtype="f64", arch=_nw_engine.current_arch_name()
    )


def _tangent_on_path(manager, integrator, direction, path):
    """Element tangent at the end of the strain path with ``_stiffness_kernel`` compiled on
    ``path``. The load steps and the local solves run on the default selection: the override
    applies to every adapted operation, so it would also switch those of the local CZM solve
    (LU, condensed tangent, 6x6 product) and give the two integrators different ``C_alg``."""
    from ticonstit import _nw_engine

    for lam in LOAD[:7]:
        _impose(manager, lam * direction)
        _force(manager, integrator)
        integrator.commit_step()
    _impose(manager, LOAD[7] * direction)
    manager.GlobalDiag.fill(0.0)
    integrator.solve_local(with_tangent=True)
    previous = _nw_engine.set_path_override(path)
    try:
        integrator._stiffness_kernel()
    finally:
        _nw_engine.set_path_override(previous)
    return manager.Ktangent.to_numpy()[0].copy(), manager.GlobalDiag.to_numpy().copy()


def test_native_stiffness_block_matches_reference_loop(point):
    """``_stiffness_kernel`` with ``ti.nw.elements.stiffness_column`` (``voigt``, f64) against
    its own ``B^T (M C) B`` loop: two integrators on the same strain path into softening, one
    compiled on each path. Skipped without the engine operation (capabilities 47)."""
    from ticonstit import _nw_engine
    from tifem.FE_integrators import _native_stiffness
    from tifem.FE_integrators.FE_integrator_Disp_CompositeBoxel import CompositeBoxelIntegrator

    if not _native_stiffness_available():
        pytest.skip(
            f"needs NW_Engine capabilities >= {_native_stiffness.COLUMN_MIN_CAPABILITIES_VERSION} with "
            f"{_native_stiffness.STIFFNESS_COLUMN} for f64 on this backend"
        )
    manager, reference, b, params = point
    direction = _direction(b.normal[0])
    K_ref, diag_ref = _tangent_on_path(manager, reference, direction, _nw_engine.REFERENCE)
    manager.Displacement.fill(0.0)
    native = CompositeBoxelIntegrator(manager, b, params)
    K_nat, diag_nat = _tangent_on_path(manager, native, direction, _nw_engine.NATIVE)
    # Per Gauss point and node pair: the engine's 6x6 contraction against the 6 + 6 term
    # B^T (M C) B products of the reference, below 64 roundings each; 8 Gauss points.
    bound = 128 * 8 * np.finfo(np.float64).eps * np.abs(K_ref).max()
    assert np.abs(K_nat - K_ref).max() <= bound
    np.testing.assert_allclose(diag_nat, diag_ref, rtol=0, atol=bound)
