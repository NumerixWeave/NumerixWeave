"""Transactional commit on the oriented finite-strain history route (LogStrainHill, LogStrainJ2).

Stress and history commit only once every Gauss point is accepted; a rejection
raises with per-GP reason bits, commits nothing and leaves the operator
reusable. The residual path does no tangent work: each poisoned store kernel is
paired with a liveness control on the path that must reach it. Manager results
match the host reference with identity/rotated orientation parity. One rig per
configuration is cached per module because the total-Lagrangian JIT dominates.
"""

import gc
import os
import shutil
from pathlib import Path
from typing import Any

import meshio
import numpy as np
import pytest
import taichi as ti

pytestmark = pytest.mark.slow

# --------------------------------------------------------------------------- #
# Material / mesh cards — the same two-hex rig and Hill cards as
# tests/integration/time_integration/test_finite_strain_dynamics.py, so numbers
# are directly comparable.
# --------------------------------------------------------------------------- #
E_A = 200.0e9
NU = 0.29
RHO_A = 7850.0
L = 0.025

HE_K = 175.0e9
HE_MU = 80.0e9
HE_H = 1.0e9
HE_TAUY = 250.0e6
HILL_ANISO = {"F": 0.6, "G": 0.45, "Hc": 0.55, "L": 1.7, "M": 1.35, "N": 1.6}
HILL_J2_RECOVERY = {"F": 0.5, "G": 0.5, "Hc": 0.5, "L": 1.5, "M": 1.5, "N": 1.5}

#: An off-axis affine state at which a forced local revert is finite/SPD but
#: grossly outside the yield surface.
F_OFF_AXIS = np.array(
    [[1.06, 0.03, 0.00], [0.00, 0.97, 0.02], [0.01, 0.00, 1.02]],
    dtype=np.float64,
)
#: A safe (still plastic, but ordinary) increment used after a rejection.
F_SAFE = np.array(
    [[1.01, 0.004, 0.00], [0.00, 0.996, 0.003], [0.002, 0.00, 1.005]],
    dtype=np.float64,
)

HEX2_NODES = np.array(
    [
        [0.0, 0.0, 0.0],
        [L, 0.0, 0.0],
        [2 * L, 0.0, 0.0],
        [0.0, L, 0.0],
        [L, L, 0.0],
        [2 * L, L, 0.0],
        [0.0, 0.0, L],
        [L, 0.0, L],
        [2 * L, 0.0, L],
        [0.0, L, L],
        [L, L, L],
        [2 * L, L, L],
    ],
    dtype=np.float64,
)
HEX2_CONN = np.array([[0, 1, 4, 3, 6, 7, 10, 9], [1, 2, 5, 4, 7, 8, 11, 10]], dtype=np.int32)
POINT_SETS = {
    "sym_x": np.array([0, 3, 6, 9], dtype=np.int32),
    "sym_y": np.array([0, 1, 2, 6, 7, 8], dtype=np.int32),
    "bottom": np.array([0, 1, 2, 3, 4, 5], dtype=np.int32),
}

_RIGS: dict[str, Any] = {}
_MESH_DIR: Path | None = None


@pytest.fixture(scope="module", autouse=True)
def _module_taichi():
    """One f64 CPU runtime per module, in the accepted CFG lane.

    TI_CFG_OPTIMIZATION=0 is the lane every recorded number of the oriented
    finite-strain history route was certified in (see
    lesson L126); a CUDA run took this module under
    the default CFG optimizer for the first time and one parity assertion missed by
    6.7e-16 on x64 and CUDA alike. Taichi reads the variable at ``ti.init``, so it
    is set before the init and restored afterwards.
    """
    prev = os.environ.get("TI_CFG_OPTIMIZATION")
    os.environ["TI_CFG_OPTIMIZATION"] = "0"
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=True, log_level=ti.WARN)
    assert ti.lang.impl.current_cfg().cfg_optimization is False, (
        "TI_CFG_OPTIMIZATION=0 did not take effect on the live Taichi config"
    )
    yield
    _RIGS.clear()
    if prev is None:
        os.environ.pop("TI_CFG_OPTIMIZATION", None)
    else:
        os.environ["TI_CFG_OPTIMIZATION"] = prev
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=True, log_level=ti.WARN)


@pytest.fixture(scope="module", autouse=True)
def _mesh_dir(tmp_path_factory):
    global _MESH_DIR
    _MESH_DIR = Path(tmp_path_factory.mktemp("oriented_hist"))
    path = _MESH_DIR / "two_hex.inp"
    meshio.Mesh(
        points=HEX2_NODES.copy(),
        cells=[meshio.CellBlock("hexahedron", HEX2_CONN.copy())],
        point_sets={k: v.copy() for k, v in POINT_SETS.items()},
        cell_sets={"0": [np.array([0, 1], dtype=np.int32)]},
    ).write(str(path))
    (_MESH_DIR / "results").mkdir(exist_ok=True)
    yield _MESH_DIR
    shutil.rmtree(_MESH_DIR / "results", ignore_errors=True)


def _log_strain_hill_material(coeffs: dict[str, float]) -> dict[str, Any]:
    return {
        "id": 0,
        "regions": [0],
        "type": "HyperElastic",
        "HyperElastic": {
            "model": "log_strain_hill",
            "K": HE_K,
            "mu": HE_MU,
            "H": HE_H,
            "tauy0": HE_TAUY,
            **coeffs,
        },
        "Elastic": {"E": E_A, "nu": NU, "rho": RHO_A},
    }


def _build_config(materials, *, analysis_type: str):
    from tifem.Sim_managers.config.schema import SimConfig

    assert _MESH_DIR is not None
    if analysis_type == "explicit_dynamic":
        solver = {
            "time": {"total": 1.0e-6, "dt": 1.0e-9, "cfl_factor": 0.6},
            "mechanical": {"type": "explicit_central_diff"},
        }
    else:
        solver = {
            "time": {"total": 2.0, "n_steps": 2, "dt": 1.0},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1.0e-8,
                "atol": 1.0e-10,
                "maxiter": 50,
            },
        }
    raw = {
        "name": "oriented_hist_two_hex",
        "mesh": {
            "file": str(_MESH_DIR / "two_hex.inp"),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1.0,
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": analysis_type,
            }
        },
        "materials": materials,
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "sym_x",
                    "components": ["x"],
                    "value": 0.0,
                },
                {
                    "field": "displacement",
                    "region": "sym_y",
                    "components": ["y"],
                    "value": 0.0,
                },
                {
                    "field": "displacement",
                    "region": "bottom",
                    "components": ["z"],
                    "value": 0.0,
                },
            ]
        },
        "solver": solver,
        "output": {
            "directory": str(_MESH_DIR / "results"),
            "frequency": 1,
            "format": "vtu",
            "fields": ["displacement", "stress", "strain", "peeq"],
        },
        "optimization": {"ti_type": "f64"},
    }
    return SimConfig(**raw)


def _manager(key: str, materials, *, analysis_type: str):
    if key in _RIGS:
        return _RIGS[key]
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    cfg = _build_config(materials, analysis_type=analysis_type)
    mgr = UnifiedSimManager(config=cfg)
    sim = mgr.components.fe_operators["mechanical"].sim
    _RIGS[key] = (mgr, cfg, sim)
    return _RIGS[key]


def _j2_rig():
    """Exact-isotropic-Hill (J2 limit) explicit-dynamic rig on the oriented-history route."""
    return _manager(
        "hill_j2_expdyn",
        [_log_strain_hill_material(HILL_J2_RECOVERY)],
        analysis_type="explicit_dynamic",
    )


def _j2_tangent_rig():
    """The same J2-limit card on the quasi-static Newton route, which allocates the tangent.

    The explicit route allocates no ``Ktangent`` / ``GlobalDiag`` / ``dU`` (route-gated
    allocation, ``predicates.allocation_route``) and its strategy never calls
    ``update_operator``, so the residual-versus-stiffness dispatch of the oriented-history
    integrator is exercised on the route that reaches both entries on one operator.
    """
    return _manager(
        "hill_j2_quasi_static",
        [_log_strain_hill_material(HILL_J2_RECOVERY)],
        analysis_type="quasi_static",
    )


def _forced_rig():
    """A DEDICATED rig for the ``max_iter = 0`` forced-revert oracle.

    ``block.max_iter`` is a plain Python attribute on a ``@ti.data_oriented``
    object, so Taichi resolves it while the kernel body is being traced and
    BAKES it into the compiled kernel.  Restoring the attribute afterwards
    therefore does NOT restore the compiled behaviour: every later pass through
    the same integrator's already-compiled store kernel keeps solving with
    ``max_iter = 0``.  Measured here — with the forced tests sharing
    ``_j2_rig``, five later tests failed with the forced state's own signature
    (``reason_bits = 80``, ``gate_margin = 0.981``) on states that have nothing
    wrong with them.  The forced oracle therefore gets its own manager, whose
    kernels may be permanently ``max_iter = 0``, and every other test uses a rig
    that has never seen the knob.
    """
    return _manager(
        "hill_j2_forced_revert",
        [_log_strain_hill_material(HILL_J2_RECOVERY)],
        analysis_type="explicit_dynamic",
    )


def _aniso_rig():
    """Genuinely anisotropic Hill card, same route (orientation parity)."""
    return _manager(
        "hill_aniso_expdyn",
        [_log_strain_hill_material(HILL_ANISO)],
        analysis_type="explicit_dynamic",
    )


# --------------------------------------------------------------------------- #
# State drivers.
# --------------------------------------------------------------------------- #
def _virgin_history(sim):
    """``be_t = be_t0 = I`` (Voigt), ``ep_t = ep_t0 = 0``."""
    hist = np.zeros_like(sim.be_t.to_numpy())
    hist[..., :3] = 1.0
    sim.be_t.from_numpy(hist)
    sim.be_t0.from_numpy(hist)
    sim.ep_t.fill(0.0)
    sim.ep_t0.fill(0.0)
    return hist


def _reset(sim):
    for name in (
        "Stress",
        "Stress0",
        "Strain",
        "Strain0",
        "Velocity",
        "Velocity0",
        "Acceleration",
    ):
        field = getattr(sim, name, None)
        if field is not None and hasattr(field, "fill"):
            field.fill(0.0)
    sim.Force.fill(0.0)
    if hasattr(sim, "Ktangent"):
        sim.Ktangent.fill(0.0)
    n = int(sim.Displacement.shape[0])
    sim.Displacement.from_numpy(np.zeros((n, 3)))
    if hasattr(sim, "Displacement0"):
        sim.Displacement0.from_numpy(np.zeros((n, 3)))
    sim.dt = 1.0
    return _virgin_history(sim)


def _impose_F(sim, F):
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    sim.Displacement.from_numpy(np.ascontiguousarray(X @ (F - np.eye(3)).T, dtype=np.float64))


def _set_palette(sim, R):
    sim.R_palette[0] = ti.Matrix(np.asarray(R, dtype=np.float64).tolist())


def _assert_within_ulps(observed, expected, ulps=8, scale=None):
    """Two separately compiled kernels agree: bitwise on arm64, else to ``ulps`` ulps of ``scale``.

    ``scale`` defaults to the largest entry. Pass the operand's magnitude when the result
    inherits its rounding from a larger operand (see lesson L503).

    ``np.array_equal`` holds on arm64 and on CUDA, but on Linux x64 (this module pins
    TI_CFG_OPTIMIZATION=0) the LLVM backend rounds the two kernels differently: misses of two
    and four ulps of the largest entry were measured, so the budget is 8 ulps (the class-D
    budget of L499, widened).
    """
    observed = np.asarray(observed, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if ti.lang.impl.current_cfg().arch == ti.arm64:
        np.testing.assert_array_equal(observed, expected)
        return
    if scale is None:
        scale = max(float(np.max(np.abs(observed))), float(np.max(np.abs(expected))), 1.0e-300)
    np.testing.assert_allclose(
        observed, expected, rtol=0.0, atol=ulps * np.finfo(np.float64).eps * scale
    )


def _rot_z(theta_deg):
    t = np.deg2rad(theta_deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _poison(label):
    def _boom(*_a, **_k):
        raise AssertionError(f"route poison reached: {label}")

    return _boom


# =========================================================================== #
# Stage before commit; targeted failure with diagnostics
# =========================================================================== #
class TestForcedTransaction:
    def test_forced_zero_iteration_transaction_is_rejected_and_commits_nothing(self):
        """``max_iter = 0`` leaves a finite elastic predictor outside the yield surface: the pass raises, commits nothing and clears its scratch."""
        from ticonstit.bricks.hencky_anisotropic import (
            CERT_METRIC_NAMES,
            CERT_YIELD_RESIDUAL,
        )

        mgr, _cfg, sim = _forced_rig()
        op = mgr.components.fe_operators["mechanical"]
        integ = op.integrator
        # Permanent for this rig: the value is baked into the compiled kernel.
        sim.Constit._behaviour.max_iter = 0

        hist = _reset(sim)
        _impose_F(sim, F_OFF_AXIS)
        with pytest.raises(RuntimeError) as excinfo:
            op.assemble_residual(x=None, state=None, out_r=None)

        message = str(excinfo.value)
        assert "REJECTED" in message
        assert "Calc_Inner_Force" in message
        assert "reason_bits" in message

        np.testing.assert_array_equal(sim.be_t.to_numpy(), hist)
        np.testing.assert_array_equal(sim.ep_t.to_numpy(), np.zeros_like(sim.ep_t.to_numpy()))
        np.testing.assert_array_equal(sim.Stress.to_numpy(), np.zeros_like(sim.Stress.to_numpy()))
        np.testing.assert_array_equal(sim.Strain.to_numpy(), np.zeros_like(sim.Strain.to_numpy()))
        np.testing.assert_array_equal(sim.Force.to_numpy(), np.zeros_like(sim.Force.to_numpy()))

        # Targeted diagnosis: every GP (same affine state) fails on the yield residual.
        failure = integ.last_hist_transaction_failure
        assert failure is not None
        assert failure["caller"] == "Calc_Inner_Force"
        n_gp = int(sim.be_t.to_numpy().shape[0] * sim.be_t.to_numpy().shape[1])
        assert failure["failed_gp_count"] == n_gp
        assert (failure["status"] == 0).all()
        assert (failure["reason_bits"] & CERT_YIELD_RESIDUAL).all()
        first = failure["details"][0]
        assert set(first["metrics"]) == set(CERT_METRIC_NAMES)
        assert first["metrics"]["dgamma"] == 0.0
        assert first["metrics"]["gate_margin"] > 0.5

        # No staged candidate survives the rejection.
        assert not integ._tl_hist_be_stage.to_numpy().any()
        assert not integ._tl_hist_ep_stage.to_numpy().any()
        assert not integ._tl_hist_Svoigt.to_numpy().any()
        assert not integ._tl_hist_Spk2.to_numpy().any()
        assert not integ._tl_hist_C6.to_numpy().any()
        assert int(integ._tl_hist_failures[None]) == 0

    def test_the_same_operator_runs_a_safe_increment_after_rejection(self):
        """A rejected operator remains reusable: the same operator subsequently
        runs a safe increment.

        No rebuild, no re-JIT, no new manager: the SAME operator object that
        just raised must accept the next, ordinary increment and commit it.
        """
        from ticonstit.bricks.hencky_anisotropic import CERT_NONFINITE

        mgr, _cfg, sim = _j2_rig()
        op = mgr.components.fe_operators["mechanical"]
        integ = op.integrator

        # The rejection trigger is a PHYSICAL one, not a solver knob: an
        # INVERTED element (``det F < 0``).  ``max_iter`` cannot be used here —
        # Taichi bakes it into the compiled kernel (see ``_forced_rig``), so a
        # rig that has once rejected on ``max_iter = 0`` can never accept
        # anything again and "reusable" would be untestable on it.  An inverted
        # element is rejected by ``_admissible_kinematics`` at run time, on the
        # data, which is exactly the reusability question.
        hist = _reset(sim)
        _impose_F(sim, np.diag([-1.2, 1.0, 1.0]).astype(np.float64))
        with pytest.raises(RuntimeError):
            op.assemble_residual(x=None, state=None, out_r=None)
        failure = integ.last_hist_transaction_failure
        assert failure is not None
        assert (failure["reason_bits"] & CERT_NONFINITE).all(), (
            f"the trigger must be the inadmissible-kinematics leg, got {failure['reason_bits']}"
        )
        # Nothing committed by the rejected pass.
        np.testing.assert_array_equal(sim.be_t.to_numpy(), hist)
        np.testing.assert_array_equal(sim.ep_t.to_numpy(), np.zeros_like(sim.ep_t.to_numpy()))

        # Same operator object, next increment — no rebuild, no re-JIT.
        hist = _reset(sim)
        _impose_F(sim, F_SAFE)
        op.assemble_residual(x=None, state=None, out_r=None)

        be_committed = sim.be_t.to_numpy()
        assert np.isfinite(be_committed).all()
        assert not np.array_equal(be_committed, hist), (
            "an accepted increment must actually advance the history"
        )
        assert sim.ep_t.to_numpy().max() > 0.0
        assert np.isfinite(sim.Stress.to_numpy()).all()
        assert np.abs(sim.Force.to_numpy()).max() > 0.0
        assert integ.last_hist_transaction_failure is None


# =========================================================================== #
# Residual vs stiffness dispatch, zero tangent work
# =========================================================================== #
class TestRoutePoison:
    def test_residual_never_reaches_the_full_tangent_store(self):
        """POISON: ``assemble_residual`` must not touch the tangent store.

        Contract: the explicit residual path does zero R4/tangent/Hessian work.  ``_oriented_hist_stage_tangent_kernel`` is the
        ONLY reachable site of ``eval_pk2_diagnostics`` and of every ``R4`` /
        ``∂S/∂E`` operation in this integrator, so poisoning it poisons the
        whole class of forbidden work.  Paired with
        :meth:`test_tangent_store_poison_is_live_on_the_stiffness_path`.
        """
        mgr, _cfg, sim = _j2_rig()
        op = mgr.components.fe_operators["mechanical"]
        integ = op.integrator
        _reset(sim)
        _impose_F(sim, F_SAFE)
        integ._oriented_hist_stage_tangent_kernel = _poison("_oriented_hist_stage_tangent_kernel")
        try:
            op.assemble_residual(x=None, state=None, out_r=None)
        finally:
            del integ._oriented_hist_stage_tangent_kernel
        assert np.abs(sim.Force.to_numpy()).max() > 0.0

    def test_tangent_store_poison_is_live_on_the_stiffness_path(self):
        """ANTI-VACUITY control for the residual poison test above.

        The explicit route has no stiffness path (no ``Ktangent`` / ``GlobalDiag``), so the
        control runs on the tangent rig, whose integrator is the same oriented-history class
        with the same store-kernel attribute.
        """
        mgr, _cfg, sim = _j2_tangent_rig()
        op = mgr.components.fe_operators["mechanical"]
        integ = op.integrator
        _reset(sim)
        _impose_F(sim, F_SAFE)
        integ._oriented_hist_stage_tangent_kernel = _poison("_oriented_hist_stage_tangent_kernel")
        try:
            with pytest.raises(AssertionError, match="route poison reached"):
                op.update_operator(state=None, policy={"force": True})
        finally:
            del integ._oriented_hist_stage_tangent_kernel

    def test_stiffness_never_reaches_the_tangent_free_store(self):
        """POISON: ``update_operator`` must not use the tangent-free entry.

        Contract: the stiffness path uses the FULL-tangent entry.  A stiffness assembled from a tangent-free store would silently
        reuse a stale or zero ``C6``.  Runs on the tangent rig (the explicit route allocates no
        ``Ktangent``).
        """
        mgr, _cfg, sim = _j2_tangent_rig()
        op = mgr.components.fe_operators["mechanical"]
        integ = op.integrator
        _reset(sim)
        _impose_F(sim, F_SAFE)
        integ._oriented_hist_stage_stress_kernel = _poison("_oriented_hist_stage_stress_kernel")
        try:
            op.update_operator(state=None, policy={"force": True})
        finally:
            del integ._oriented_hist_stage_stress_kernel
        assert np.abs(sim.Ktangent.to_numpy()).max() > 0.0

    def test_stress_store_poison_is_live_on_the_residual_path(self):
        """ANTI-VACUITY control for the stiffness poison test above."""
        for rig in (_j2_rig, _j2_tangent_rig):
            mgr, _cfg, sim = rig()
            op = mgr.components.fe_operators["mechanical"]
            integ = op.integrator
            _reset(sim)
            _impose_F(sim, F_SAFE)
            integ._oriented_hist_stage_stress_kernel = _poison("_oriented_hist_stage_stress_kernel")
            try:
                with pytest.raises(AssertionError, match="route poison reached"):
                    op.assemble_residual(x=None, state=None, out_r=None)
            finally:
                del integ._oriented_hist_stage_stress_kernel


class TestZeroTangentWork:
    def test_explicit_route_allocates_no_tangent_and_writes_no_material_tangent(self):
        """Allocation-level witness that the explicit path builds no tangent.

        Contract: explicit assembly performs no tangent/Hessian work.  The explicit route does
        not even allocate the element tangent ``Ktangent``, its diagonal ``GlobalDiag`` or the
        Newton increment ``dU`` (``AllocationRoute.mech_tangent`` off), and a residual pass
        leaves ``_tl_hist_C6``, the integrator's ONLY material-tangent store on this route,
        exactly zero.  The liveness of the ``C6`` witness is proved on the tangent rig by
        :meth:`test_residual_leaves_the_tangent_scratch_and_ktangent_untouched`.
        """
        mgr, _cfg, sim = _j2_rig()
        op = mgr.components.fe_operators["mechanical"]
        integ = op.integrator
        for name in ("Ktangent", "GlobalDiag", "dU"):
            assert not hasattr(sim, name), f"the explicit route allocated {name}"
        _reset(sim)
        _impose_F(sim, F_SAFE)
        integ._setup_hist_scratch()
        integ._tl_hist_C6.fill(0.0)

        op.assemble_residual(x=None, state=None, out_r=None)

        assert not integ._tl_hist_C6.to_numpy().any(), "the residual path wrote a material tangent"
        assert np.abs(sim.Force.to_numpy()).max() > 0.0

    def test_residual_leaves_the_tangent_scratch_and_ktangent_untouched(self):
        """Data-level witness that the residual entry builds no tangent.

        Contract: residual assembly performs no tangent/Hessian work and leaves
        ``Ktangent`` unchanged.  On the tangent rig (the route that allocates ``Ktangent``)
        a residual pass must leave ``_tl_hist_C6`` exactly zero and must not write a
        single entry of ``Ktangent``.  The stiffness pass afterwards proves both
        witnesses are live (they DO become non-zero when a tangent is genuinely
        assembled), so a green result here cannot come from a dead probe.
        """
        mgr, _cfg, sim = _j2_tangent_rig()
        op = mgr.components.fe_operators["mechanical"]
        integ = op.integrator
        _reset(sim)
        _impose_F(sim, F_SAFE)
        # Force allocation, then zero every witness.
        integ._setup_hist_scratch()
        integ._tl_hist_C6.fill(0.0)
        sim.Ktangent.fill(0.0)

        op.assemble_residual(x=None, state=None, out_r=None)

        assert not integ._tl_hist_C6.to_numpy().any(), "the residual path wrote a material tangent"
        assert not sim.Ktangent.to_numpy().any(), (
            "the residual path wrote the element tangent stiffness"
        )
        assert np.abs(sim.Force.to_numpy()).max() > 0.0

        # Liveness of both witnesses.
        op.update_operator(state=None, policy={"force": True})
        assert integ._tl_hist_C6.to_numpy().any()
        assert sim.Ktangent.to_numpy().any()

    def test_residual_and_stiffness_commit_the_same_history(self):
        """Residual and stiffness passes share the SAME constitutive state policy.

        Both passes start from the same ARCHIVED ``be_t0``/``ep_t0``, so the
        history they commit must be identical — the stiffness pass differs only
        in also assembling the modulus.  A drift here would mean the two entries
        no longer share one accepted state.  Runs on the tangent rig, the route with both
        entries.
        """
        mgr, _cfg, sim = _j2_tangent_rig()
        op = mgr.components.fe_operators["mechanical"]
        _reset(sim)
        _impose_F(sim, F_SAFE)

        op.assemble_residual(x=None, state=None, out_r=None)
        be_res = sim.be_t.to_numpy().copy()
        ep_res = sim.ep_t.to_numpy().copy()
        assert ep_res.max() > 0.0, "the probe must be above yield to discriminate"

        op.update_operator(state=None, policy={"force": True})
        # Same archived input, but two compiled kernels: the residual store calls
        # eval_pk2_stress_diagnostics, the stiffness store eval_pk2_diagnostics (want_tangent
        # is compile-time), so one return map is inlined with different live outputs and
        # rounds differently on Linux x64 (be misses by two to four ulps of |be| = 1.009;
        # CUDA and arm64 bitwise). Eight ulps of the largest entry off arm64.
        _assert_within_ulps(sim.be_t.to_numpy(), be_res)
        # ep is computed from the elastic trial (|be| ~ 1), so it carries ulps of |be|, not of
        # |ep| ~ 7.7e-3 (a Linux x64 ep miss of 5.4e-17 is a quarter ulp of |be| but ten
        # times three ulps of |ep|).
        _assert_within_ulps(sim.ep_t.to_numpy(), ep_res, scale=float(np.abs(be_res).max()))


# =========================================================================== #
# Exact Hill manager / host-reference agreement and orientation parity
# =========================================================================== #
class TestManagerReferenceAgreement:
    def test_exact_hill_manager_matches_the_host_reference(self):
        """Exact Hill manager/host-reference agreement.

        Every Gauss point sees the same affine deformation, so every committed
        Cauchy stress and ``PEEQ`` must equal the independent Taichi-free
        ``LogStrainHill.constitutive_numpy`` answer.  This is only reachable
        once the transaction commits a genuinely converged state.
        """
        mgr, _cfg, sim = _j2_rig()
        op = mgr.components.fe_operators["mechanical"]
        _reset(sim)
        _set_palette(sim, np.eye(3))
        _impose_F(sim, F_OFF_AXIS)
        op.assemble_residual(x=None, state=None, out_r=None)

        P_ref, _dPdF, _be_ref, ep_ref = sim.Constit.constitutive_numpy(
            F_OFF_AXIS, np.eye(3), np.eye(3), 0.0
        )
        assert ep_ref > 0.0
        sigma_ref = P_ref @ F_OFF_AXIS.T / np.linalg.det(F_OFF_AXIS)
        sigma_ref_voigt = sigma_ref[np.array([0, 1, 2, 0, 0, 1]), np.array([0, 1, 2, 1, 2, 2])]

        peeq = sim.ep_t.to_numpy()
        np.testing.assert_allclose(peeq, ep_ref, rtol=1.0e-9)
        stress = sim.Stress.to_numpy()
        scale = np.abs(sigma_ref_voigt).max()
        np.testing.assert_allclose(
            stress,
            np.broadcast_to(sigma_ref_voigt, stress.shape),
            rtol=0.0,
            atol=1.0e-8 * scale,
        )

    def test_identity_and_rotated_orientation_parity(self):
        """Identity and rotated orientation parity.

        With the palette set to ``R`` and the imposed deformation rotated to
        ``F' = R F Rᵀ``, the material frame sees exactly ``F`` again, so the
        committed Cauchy stress must be ``R sigma R^T`` of the identity-palette run
        and ``PEEQ`` must be unchanged.  Orientation applied twice, or not at
        all, breaks this — and the card here is the ANISOTROPIC Hill metric, so
        the test genuinely discriminates (under the J2 limit the law is
        isotropic and the identity would hold regardless).
        """
        mgr, _cfg, sim = _aniso_rig()
        op = mgr.components.fe_operators["mechanical"]
        R = _rot_z(37.0)
        idx_i = np.array([0, 1, 2, 0, 0, 1])
        idx_j = np.array([0, 1, 2, 1, 2, 2])

        _reset(sim)
        _set_palette(sim, np.eye(3))
        _impose_F(sim, F_OFF_AXIS)
        op.assemble_residual(x=None, state=None, out_r=None)
        stress_i = sim.Stress.to_numpy().copy()
        peeq_i = sim.ep_t.to_numpy().copy()
        assert peeq_i.max() > 0.0

        try:
            _reset(sim)
            _set_palette(sim, R)
            _impose_F(sim, R @ F_OFF_AXIS @ R.T)
            op.assemble_residual(x=None, state=None, out_r=None)
            stress_r = sim.Stress.to_numpy().copy()
            peeq_r = sim.ep_t.to_numpy().copy()
        finally:
            _set_palette(sim, np.eye(3))

        np.testing.assert_allclose(peeq_r, peeq_i, rtol=1.0e-9)
        sigma_i = np.zeros((3, 3))
        sigma_i[idx_i, idx_j] = stress_i[0, 0]
        sigma_i[idx_j, idx_i] = stress_i[0, 0]
        expected = R @ sigma_i @ R.T
        expected_voigt = expected[idx_i, idx_j]
        scale = np.abs(expected_voigt).max()
        np.testing.assert_allclose(stress_r[0, 0], expected_voigt, rtol=0.0, atol=1.0e-8 * scale)

    def test_rotated_palette_actually_changes_the_anisotropic_answer(self):
        """Control for the parity test: a rotated palette at the unrotated F moves stress and PEEQ (> 1e-4 relative)."""
        mgr, _cfg, sim = _aniso_rig()
        op = mgr.components.fe_operators["mechanical"]
        R = _rot_z(37.0)

        _reset(sim)
        _set_palette(sim, np.eye(3))
        _impose_F(sim, F_OFF_AXIS)
        op.assemble_residual(x=None, state=None, out_r=None)
        stress_i = sim.Stress.to_numpy().copy()
        peeq_i = sim.ep_t.to_numpy().copy()

        try:
            _reset(sim)
            _set_palette(sim, R)
            _impose_F(sim, F_OFF_AXIS)
            op.assemble_residual(x=None, state=None, out_r=None)
            stress_r = sim.Stress.to_numpy().copy()
            peeq_r = sim.ep_t.to_numpy().copy()
        finally:
            _set_palette(sim, np.eye(3))

        rel_stress = np.abs(stress_r - stress_i).max() / np.abs(stress_i).max()
        rel_peeq = np.abs(peeq_r - peeq_i).max() / np.abs(peeq_i).max()
        assert rel_stress > 1.0e-4, (
            f"orientation must move the stress on this card, got {rel_stress:.3e}"
        )
        assert rel_peeq > 1.0e-4, f"orientation must move PEEQ on this card, got {rel_peeq:.3e}"


# =========================================================================== #
# LogStrainJ2 on the transactional oriented-history route
# =========================================================================== #
def _log_strain_j2_material() -> dict[str, Any]:
    """The ``log_strain_j2`` card. ``LogStrainJ2Params`` forbids extra keys."""
    return {
        "id": 0,
        "regions": [0],
        "type": "HyperElastic",
        "HyperElastic": {
            "model": "log_strain_j2",
            "K": HE_K,
            "mu": HE_MU,
            "H": HE_H,
            "tauy0": HE_TAUY,
        },
        "Elastic": {"E": E_A, "nu": NU, "rho": RHO_A},
    }


def _j2_law_rig():
    """A genuine ``log_strain_j2`` rig on the same oriented-history route."""
    return _manager(
        "logstrainj2_expdyn",
        [_log_strain_j2_material()],
        analysis_type="explicit_dynamic",
    )


def _j2_law_forced_rig():
    """Dedicated rig for the ``max_iter = 0`` oracle — see ``_forced_rig``.

    ``block.max_iter`` is baked into the compiled kernel, so this manager is
    permanently forced and must never be shared with a test that expects a
    healthy return.
    """
    return _manager(
        "logstrainj2_forced_revert",
        [_log_strain_j2_material()],
        analysis_type="explicit_dynamic",
    )


class TestLogStrainJ2Transactional:
    """LogStrainJ2 is on the transactional oriented-history route.

    The capability gate keys off the LAW's methods, not a hardcoded list of law
    names; these tests prove the J2 law is armed and protected by the
    transaction.
    """

    def test_forced_zero_iteration_transaction_is_rejected_and_commits_nothing(self):
        """A forced zero-iteration J2 return is rejected and commits nothing.

        Same oracle as the Hill case: with ``max_iter = 0`` the local return
        reverts to a finite, SPD elastic predictor that is grossly outside the
        yield surface.  An unconditional-commit route would commit that
        non-result silently; it must raise and commit nothing.
        """
        mgr, _cfg, sim = _j2_law_forced_rig()
        op = mgr.components.fe_operators["mechanical"]
        sim.Constit._behaviour.max_iter = 0  # permanent for this rig

        hist = _reset(sim)
        _impose_F(sim, F_OFF_AXIS)
        with pytest.raises(RuntimeError) as excinfo:
            op.assemble_residual(x=None, state=None, out_r=None)

        message = str(excinfo.value)
        assert "REJECTED" in message
        assert "reason_bits" in message

        np.testing.assert_array_equal(sim.be_t.to_numpy(), hist)
        np.testing.assert_array_equal(sim.ep_t.to_numpy(), np.zeros_like(sim.ep_t.to_numpy()))
        np.testing.assert_array_equal(sim.Stress.to_numpy(), np.zeros_like(sim.Stress.to_numpy()))
        np.testing.assert_array_equal(sim.Force.to_numpy(), np.zeros_like(sim.Force.to_numpy()))

    def test_a_healthy_j2_increment_still_commits_plastic_history(self):
        """Anti-vacuity for the rejection test, on the UNFORCED rig.

        A transaction that rejected everything would pass the test above and be
        useless.  The same route, same card, healthy solver, must still commit
        a genuinely plastic state.
        """
        mgr, _cfg, sim = _j2_law_rig()
        op = mgr.components.fe_operators["mechanical"]

        _reset(sim)
        _impose_F(sim, F_OFF_AXIS)
        op.assemble_residual(x=None, state=None, out_r=None)

        ep = sim.ep_t.to_numpy()
        be = sim.be_t.to_numpy()
        force = sim.Force.to_numpy()
        assert np.all(np.isfinite(be)) and np.all(np.isfinite(force))
        assert ep.max() > 0.0, (
            f"the increment committed no plastic flow (max PEEQ = {ep.max():.3e}); "
            "the rejection test above is then vacuous"
        )
        assert np.abs(force).max() > 0.0
