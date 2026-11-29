"""``ReducedCohesiveCorrection`` and ``ReducedFiberCorrection``: construction guards, the scaled
natural map (bounds, fixed voxels, nonfinite reporting) and candidate rollback.
"""

import gc
import os
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from tifft.Sim_managers.wiring.reduced_cohesive_correction import ReducedCohesiveCorrection
from tifft.Sim_managers.wiring.reduced_fiber_correction import ReducedFiberCorrection

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


@pytest.mark.parametrize("unsupported", ["history", "viscosity", "anisotropic", "f32"])
def test_unsupported_physics_fails_before_allocating_solver(unsupported):
    sd = SimpleNamespace(
        default_fp=ti.f64, GOps=SimpleNamespace(formulation="small_strain"), pf_ell_ratio=None
    )
    cfg = SimpleNamespace(kkt_tol=1e-4, viscosity=None, phi_solver=SimpleNamespace(type="fista"))
    bridge = SimpleNamespace(
        sim_data=sd,
        sim_manager=SimpleNamespace(mechanical_mode="linear"),
        irreversibility_mode="bounds",
        cohesive_phase_mass="frozen",
    )
    if unsupported == "history":
        bridge.irreversibility_mode = "history"
    elif unsupported == "viscosity":
        cfg.viscosity = object()
    elif unsupported == "anisotropic":
        sd.pf_ell_ratio = object()
    else:
        sd.default_fp = ti.f32
    with pytest.raises(ValueError):
        ReducedCohesiveCorrection(bridge, SimpleNamespace(_cfg=cfg))


def _supported_stub():
    """A bridge/pff pair that clears every physics guard, so later checks are reached."""
    sd = SimpleNamespace(
        default_fp=ti.f64, GOps=SimpleNamespace(formulation="small_strain"), pf_ell_ratio=None
    )
    cfg = SimpleNamespace(kkt_tol=1e-4, viscosity=None, phi_solver=SimpleNamespace(type="fista"))
    bridge = SimpleNamespace(
        sim_data=sd,
        sim_manager=SimpleNamespace(mechanical_mode="linear"),
        irreversibility_mode="bounds",
        cohesive_phase_mass="frozen",
        domain_manager=SimpleNamespace(domains=[]),
    )
    return bridge, SimpleNamespace(_cfg=cfg)


@pytest.mark.parametrize(
    "enter,leave",
    [
        (1e-1, None),  # half a band is not a band
        (1e-2, 1e-1),  # exit above enter would chatter the support every attempt
        (1e-1, 0.0),  # a zero exit never releases a voxel
    ],
)
def test_residual_support_band_must_be_well_ordered(enter, leave):
    """support_exit <= support_enter, both present, both positive — or refuse to build."""
    bridge, pff = _supported_stub()
    with pytest.raises(ValueError):
        ReducedCohesiveCorrection(bridge, pff, support_enter=enter, support_exit=leave)


def test_residual_support_is_off_by_default():
    """Omitting both thresholds must leave the material-only support untouched."""
    bridge, pff = _supported_stub()
    # No cohesive voxels in the stub, so construction stops at that guard rather than
    # at the band check — which is itself the point: the band is not required.
    with pytest.raises(ValueError, match="participating cohesive voxels"):
        ReducedCohesiveCorrection(bridge, pff)


def test_scaled_natural_map_action_matches_finite_difference():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    try:
        c = ReducedCohesiveCorrection.__new__(ReducedCohesiveCorrection)
        c.tol = 1e-4
        for name in ("phi", "lower", "x", "F", "anchor", "scale", "input", "output", "mass_delta"):
            setattr(c, name, ti.field(ti.f64, shape=5))
        for name in ("mask", "install_free", "natural_free"):
            setattr(c, name, ti.field(ti.i32, shape=5))
        c.mask.from_numpy(np.array([1, 1, 1, 0, 1], dtype=np.int32))
        c.scale.from_numpy(np.array([10.0, 2.0, 3.0, 4.0, 5.0]))
        c.lower.fill(0.1)
        c.anchor.fill(0.2)
        q0 = np.array([3.0, 0.4, 3.3, 0.8, 0.5])
        v = np.array([0.3, -0.1, 0.1, 0.2, 0.1])
        diagonal = np.array([2.0, 1.0, 3.0, 1.0, 2.0])
        rhs_np = np.array([0.5, -2.0, 5.0, 1.0, -0.2])
        ad, rhs = ti.field(ti.f64, shape=5), ti.field(ti.f64, shape=5)
        rhs.from_numpy(rhs_np)

        def evaluate(q):
            c.x.from_numpy(q)
            c.install()
            installed = c.phi.to_numpy()
            assert installed[3] == 0.2
            ad.from_numpy(diagonal * installed)
            c.residual(ad, rhs, 1.0)
            return c.F.to_numpy()

        evaluate(q0)
        vec, out = ti.field(ti.f64, shape=5), ti.field(ti.f64, shape=5)
        vec.from_numpy(v)
        c.direction(vec)
        c.output.from_numpy(diagonal * c.input.to_numpy())
        c.mass_delta.fill(0)
        c.finish_jvp(out, vec, 1.0)
        h = 1e-6
        fd = (evaluate(q0 + h * v) - evaluate(q0 - h * v)) / (2 * h)
        # The last voxel lies on the installation bound but its natural map
        # is strictly bound-active, so the selected derivative is unambiguous.
        np.testing.assert_allclose(out.to_numpy(), fd, rtol=1e-7, atol=1e-6)
        assert out.to_numpy()[3] == v[3]
    finally:
        gc.collect()
        ti.reset()


def test_mass_delta_carries_the_operator_term_the_frozen_action_misses():
    """The JVP is only right on a voxel whose mass_delta is supplied.

    `self.apply` is the FROZEN operator, so any part of the true residual derivative
    it does not carry has to arrive through mass_delta. Off the cohesive support that
    part is `raw - floored`, the tangent-floor correction, which is non-zero whenever
    --phi-tangent-floor is active (it is, in the 146117 arms). A voxel admitted by
    residual support with mass_delta left at 0 therefore gets a WRONG derivative --
    this test is what that failure would look like. see lesson L280
    """
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    try:
        c = ReducedCohesiveCorrection.__new__(ReducedCohesiveCorrection)
        c.tol = 1e-4
        for name in ("phi", "lower", "x", "F", "anchor", "scale", "input", "output", "mass_delta"):
            setattr(c, name, ti.field(ti.f64, shape=4))
        for name in ("mask", "install_free", "natural_free"):
            setattr(c, name, ti.field(ti.i32, shape=4))
        c.mask.from_numpy(np.array([1, 1, 1, 1], dtype=np.int32))
        c.scale.fill(1.0)  # admitted voxels carry scale 1, having no cohesive a1
        c.lower.fill(0.0)
        c.anchor.fill(0.2)
        q0 = np.array([0.30, 0.45, 0.60, 0.25])
        v = np.array([0.3, -0.1, 0.2, 0.1])
        diagonal = np.array([2.0, 1.0, 3.0, 1.5])
        curvature = np.array([0.0, 0.0, 4.0, 4.0])  # the term the frozen action misses
        # Keep every voxel strictly inside its bounds, so natural_free is set and the
        # operator branch of finish_jvp is the one under test rather than the bound one.
        rhs = ti.field(ti.f64, shape=4)
        rhs.from_numpy(diagonal * q0 + 0.5 * curvature * q0**2 - 0.05)
        ad = ti.field(ti.f64, shape=4)

        def evaluate(q):
            c.x.from_numpy(q)
            c.install()
            installed = c.phi.to_numpy()
            # A operator that is NOT linear in d: the extra 0.5*curvature*d^2 has
            # derivative curvature*d, which the frozen action cannot see.
            ad.from_numpy(diagonal * installed + 0.5 * curvature * installed**2)
            c.residual(ad, rhs, 1.0)
            return c.F.to_numpy()

        evaluate(q0)
        installed0 = c.phi.to_numpy()
        vec, out = ti.field(ti.f64, shape=4), ti.field(ti.f64, shape=4)
        vec.from_numpy(v)
        c.direction(vec)
        # The frozen action carries only the linear part.
        c.output.from_numpy(diagonal * c.input.to_numpy())
        h = 1e-6
        fd = (evaluate(q0 + h * v) - evaluate(q0 - h * v)) / (2 * h)

        # Without mass_delta the derivative is wrong exactly where curvature != 0.
        c.mass_delta.fill(0)
        c.finish_jvp(out, vec, 1.0)
        missing = np.abs(out.to_numpy() - fd)
        assert missing[0] < 1e-6 and missing[1] < 1e-6, "linear voxels are unaffected"
        assert missing[2] > 1e3, missing  # a real, large error, not a rounding artifact
        assert missing[3] > 1e3, missing

        # Supplying it recovers the true derivative.
        c.mass_delta.from_numpy(curvature * installed0)
        c.finish_jvp(out, vec, 1.0)
        np.testing.assert_allclose(out.to_numpy(), fd, rtol=1e-7, atol=1e-6)
    finally:
        gc.collect()
        ti.reset()


def test_candidate_scale_change_is_rejected():
    c = ReducedCohesiveCorrection.__new__(ReducedCohesiveCorrection)
    c.evaluations, c.max_evaluations, c.step = 0, 10, 0
    c.sd = SimpleNamespace(_pf_mass_scale=1.0)
    c.phi = object()
    c.b = SimpleNamespace(
        restore_candidate_checkpoint=lambda **kw: None,
        gather_damage_from_full=lambda: None,
        update_history_for_domain=lambda: None,
        pff_state_provider=lambda step: {"stress": None, "strain": None},
    )
    scale = [2.0]
    c.pff = SimpleNamespace(
        _ensure_workspace=lambda phi: None,
        _operator_builder=lambda *args: None,
        _rhs_builder=lambda *args: None,
        _apply_operator=lambda *args: None,
        _residual_scale=lambda *args: scale[0],
    )
    c.install = lambda: None
    c.check_coefficients = lambda: None
    c.residual = lambda *args: None
    c.evaluate()
    c.evaluate()
    scale[0] = 3.0
    with pytest.raises(RuntimeError, match="certificate_scale_changed"):
        c.evaluate()
    c.sd._pf_mass_scale = 0.0
    with pytest.raises(RuntimeError, match="nonunit_mass_scale"):
        c.evaluate()


def test_progress_uses_evaluated_reference_and_detects_nonfinite_participants():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    try:
        c = ReducedCohesiveCorrection.__new__(ReducedCohesiveCorrection)
        c.domains = []
        for name in ("phi", "anchor", "progress_reference", "F"):
            setattr(c, name, ti.field(ti.f64, shape=2))
        c.mask = ti.field(ti.i32, shape=2)
        c.progress_stats = ti.field(ti.f64, shape=5)
        c.mask.from_numpy(np.array([1, 0], dtype=np.int32))
        c.anchor.fill(0.2)
        c.phi.fill(0.25)
        c.progress_reference.copy_from(c.phi)
        c.F.from_numpy(np.array([2.0, np.nan]))
        result = c.progress()
        assert result["damage_delta_inf"] == 0
        assert result["participating_l2"] == 2
        assert result["finite"]
        c.F.from_numpy(np.array([np.nan, 0.0]))
        assert not c.progress()["finite"]
    finally:
        gc.collect()
        ti.reset()


def test_coefficient_guard_scopes_selected_voxels_and_names_real_changes():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    try:
        c = ReducedCohesiveCorrection.__new__(ReducedCohesiveCorrection)
        c.sd = SimpleNamespace(_unflatten=lambda k: k)
        c.mask = ti.field(ti.i32, shape=3)
        c.mask.from_numpy(np.array([1, 0, 1], dtype=np.int32))
        indices = ti.field(ti.i32, shape=3)
        indices.from_numpy(np.arange(3, dtype=np.int32))
        dofs = ti.field(ti.i32, shape=3)
        dofs.from_numpy(np.array([2, 0, 1], dtype=np.int32))
        live, saved = ti.field(ti.f64, shape=3), ti.field(ti.f64, shape=3)
        saved.fill(1)
        live.from_numpy(np.array([2.0, 1.0, 1.0]))
        c.coefficient_snapshots = [(live, saved, None)]
        c.coefficient_names = ["yarn.1.fiber.contact_state"]
        c.coefficient_scopes = [(indices, dofs)]
        c.coefficient_counts = ti.field(ti.i32, shape=1)
        c.check_coefficients()  # changed fiber dof0 belongs to fixed transverse voxel1
        live.from_numpy(np.array([2.0, 1.0, 3.0]))
        with pytest.raises(RuntimeError, match="branch_or_coefficient_change"):
            c.check_coefficients()
        assert c.coefficient_changes == [
            {"field": "yarn.1.fiber.contact_state", "changed_entries": 1}
        ]
        c.coefficient_scopes = [None]  # accepted anchors remain guarded everywhere
        with pytest.raises(RuntimeError):
            c.check_coefficients()
        assert c.coefficient_changes[0]["changed_entries"] == 2
    finally:
        gc.collect()
        ti.reset()


def test_measuring_coefficients_reports_without_rejecting():
    """The same comparison, taken without raising.

    `attempt` uses it once per attempt to record how stale the incoming coefficients
    already were, before re-baselining the guard after the first refresh. Production
    refreshes them inside the mechanics call, before FISTA moves damage, so the live
    values arrive one FISTA step behind and a guard baselined on them rejects before
    Newton moves a DOF. see lesson L282
    """
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    try:
        c = ReducedCohesiveCorrection.__new__(ReducedCohesiveCorrection)
        c.sd = SimpleNamespace(_unflatten=lambda k: k)
        c.mask = ti.field(ti.i32, shape=3)
        c.mask.fill(1)
        live, saved = ti.field(ti.f64, shape=3), ti.field(ti.f64, shape=3)
        saved.fill(1.0)
        live.from_numpy(np.array([1.0, 2.0, 3.0]))  # two entries drifted
        c.coefficient_snapshots = [(live, saved, None)]
        c.coefficient_names = ["composite.4.a1"]
        c.coefficient_scopes = [None]
        c.coefficient_counts = ti.field(ti.i32, shape=1)

        drift = c.measure_coefficients()  # must NOT raise
        assert drift == [{"field": "composite.4.a1", "changed_entries": 2}]
        with pytest.raises(RuntimeError, match="branch_or_coefficient_change"):
            c.check_coefficients()

        # Re-baselining on the refreshed values is what makes the guard measure Newton.
        saved.copy_from(live)
        assert c.measure_coefficients() == []
        c.check_coefficients()  # silent now
        live.from_numpy(np.array([1.0, np.nan, 1.0]))
        with pytest.raises(RuntimeError):
            c.check_coefficients()
        matrix, reference = (
            ti.Matrix.field(3, 3, ti.f64, shape=1),
            ti.Matrix.field(3, 3, ti.f64, shape=1),
        )
        reference.fill(1)
        values = np.ones((1, 3, 3))
        values[0, 1, 2] = np.nan
        matrix.from_numpy(values)
        c.coefficient_snapshots = [(matrix, reference, None)]
        with pytest.raises(RuntimeError):
            c.check_coefficients()
    finally:
        gc.collect()
        ti.reset()


def test_fiber_compact_map_bounds_scaling_and_nonfinite_reporting():
    c = ReducedFiberCorrection.__new__(ReducedFiberCorrection)
    c.tol = 1e-5
    for name in ("phi", "lower", "x", "F", "scale", "reference", "ad"):
        setattr(c, name, ti.field(ti.f64, shape=4))
    c.stats = ti.field(ti.f64, shape=4)
    rhs = ti.field(ti.f64, shape=4)
    lower = np.array([0.0, 0.3, 0.5, 1.0])
    scale = np.array([1.0, 2.0, 10.0, 3.0])
    raw = np.array([-0.1, 0.4, 1.2, 1.0])
    force = np.array([-0.2, 0.8, -0.3, 2.0])
    c.lower.from_numpy(lower)
    c.scale.from_numpy(scale)
    c.x.from_numpy(raw * scale)
    c.install()
    np.testing.assert_allclose(c.phi.to_numpy(), np.clip(raw, lower, 1.0))
    c.ad.from_numpy(force)
    rhs.fill(0)
    c.residual(rhs, 2.0)
    expected = (raw - np.clip(raw - force / 2.0, lower, 1.0)) / c.tol
    np.testing.assert_allclose(c.F.to_numpy(), expected)
    c.reference.copy_from(c.phi)
    assert c.progress()["finite"]
    values = c.F.to_numpy()
    values[1] = np.nan
    c.F.from_numpy(values)
    assert not c.progress()["finite"]


def test_fiber_budget_exhaustion_restores_candidate():
    c = ReducedFiberCorrection.__new__(ReducedFiberCorrection)
    events = []
    c.b = SimpleNamespace(
        in_load_step_transaction=True,
        in_candidate_checkpoint=False,
        allocate_candidate_checkpoint=lambda: events.append("allocate"),
        begin_candidate_checkpoint=lambda: events.append("begin"),
        abandon_candidate_checkpoint=lambda: events.append("restore"),
        mechanical_certificate=lambda: {"residual_threshold": 1e-6},
    )
    c.pack = lambda: None

    def exhausted():
        raise RuntimeError("reduced_fiber_evaluation_budget")

    c.evaluate = exhausted
    result = c.attempt(0)
    assert result["accepted"] is False
    assert result["reason"] == "reduced_fiber_evaluation_budget"
    assert events == ["allocate", "begin", "restore"]
