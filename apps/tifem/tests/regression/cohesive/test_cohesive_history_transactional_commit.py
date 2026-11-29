"""Cohesive history is transactional: residual probes never commit, accepted steps do (issue #445).

``Calc_Inner_Force_Cohesive(commit=False)`` stages the irreversible update in
trial buffers; ``commit_history`` (and ``MechanicalOperatorPartial.commit_step``)
advances ``max_delta`` / ``damage``; the default ``commit=True`` keeps the
monotone direct-driver behaviour.
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit.Cohesive import CohesiveLaw
from tifem.Elements.CohesiveInterface import CohesiveInterface
from tifem.fe_operators.adapters import MechanicalOperatorPartial
from tifem.Ref_elements.face_elements import FaceQuad4

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


def _cohesive_params() -> dict[str, float]:
    """Self-consistent bilinear-triangle probe set (delta_nf > delta_n0)."""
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


@pytest.fixture(autouse=True)
def ti_scope():
    """Fresh f64 CPU runtime; teardown re-inits so later tests find a live one."""
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)


# A single COH3D8 element: one Q4 face bonding 4 bottom nodes (z=0) to 4 top
# nodes (also z=0 in the reference config; the opening is applied via U on the
# top nodes only).
_BOT = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
_X = np.vstack([_BOT, _BOT])  # top face coincident in reference config
_CONN = np.arange(8, dtype=np.int32).reshape(1, 8)


def _make_element(law_kind: str = "bilinear") -> CohesiveInterface:
    face = FaceQuad4(rule="newton_cotes")
    law = CohesiveLaw(params=_cohesive_params(), law_kind=law_kind)
    coh = CohesiveInterface(n_elements=1, face=face, law=law)
    coh.set_connectivity(_CONN)
    return coh


def _fields():
    pos = ti.Vector.field(3, dtype=ti.f64, shape=8)
    pos.from_numpy(_X)
    U = ti.Vector.field(3, dtype=ti.f64, shape=8)
    F = ti.Vector.field(3, dtype=ti.f64, shape=8)
    U.fill(0.0)
    F.fill(0.0)
    return pos, U, F


def _open_top(U, delta_n: float) -> None:
    """Prescribe a pure-mode-I opening ``delta_n`` on the top face (nodes 4..7)."""
    u = np.zeros((8, 3), dtype=np.float64)
    u[4:, 2] = delta_n
    U.from_numpy(u)


class TestCohesiveHistoryTransactional:
    def test_commit_history_advances_accepted_state(self):
        """A ``commit=False`` probe leaves history at zero; ``commit_history(X, U)`` promotes the accepted opening."""
        p = _cohesive_params()
        coh = _make_element()
        pos, U, F = _fields()
        delta_n0 = p["sigma_n"] / p["K_n"]
        accept = 3.0 * delta_n0  # well onto the softening branch

        # A trial probe first (must not commit), then the accepted commit.
        _open_top(U, 8.0 * delta_n0)
        F.fill(0.0)
        coh.Calc_Inner_Force_Cohesive(pos, U, F, 0.0, commit=False)
        assert coh.max_delta.to_numpy().max() == 0.0

        _open_top(U, accept)
        coh.commit_history(pos, U, 0.0)
        assert coh.max_delta.to_numpy().max() == pytest.approx(accept, rel=1e-12)
        assert coh.damage.to_numpy().max() > 0.0, "accepted step did not damage"

    def test_rejected_trial_after_accept_is_idempotent(self):
        """A rejected larger trial after an accepted step leaves history and the accepted residual bit-identical."""
        p = _cohesive_params()
        coh = _make_element()
        pos, U, F = _fields()
        delta_n0 = p["sigma_n"] / p["K_n"]
        accept = 2.0 * delta_n0

        # Accept a step, then record the residual at the accepted opening.
        _open_top(U, accept)
        coh.commit_history(pos, U, 0.0)
        md_ref = coh.max_delta.to_numpy().copy()
        dm_ref = coh.damage.to_numpy().copy()

        _open_top(U, accept)
        F.fill(0.0)
        coh.Calc_Inner_Force_Cohesive(pos, U, F, 0.0, commit=False)
        f_ref = F.to_numpy().copy()

        # A rejected line-search trial at a much larger opening (commit=False).
        _open_top(U, 10.0 * delta_n0)
        F.fill(0.0)
        coh.Calc_Inner_Force_Cohesive(pos, U, F, 0.0, commit=False)

        # Committed history is untouched by the rejected trial ...
        np.testing.assert_array_equal(coh.max_delta.to_numpy(), md_ref)
        np.testing.assert_array_equal(coh.damage.to_numpy(), dm_ref)

        # ... and the residual re-evaluated at the accepted opening is identical
        # (idempotency: the rejected trial left no trace).
        _open_top(U, accept)
        F.fill(0.0)
        coh.Calc_Inner_Force_Cohesive(pos, U, F, 0.0, commit=False)
        np.testing.assert_array_equal(F.to_numpy(), f_ref)

    def test_default_commit_true_advances_history(self):
        p = _cohesive_params()
        coh = _make_element()
        pos, U, F = _fields()
        delta_n0 = p["sigma_n"] / p["K_n"]

        _open_top(U, 3.0 * delta_n0)
        F.fill(0.0)
        coh.Calc_Inner_Force_Cohesive(pos, U, F, 0.0)  # commit=True default
        assert coh.max_delta.to_numpy().max() == pytest.approx(3.0 * delta_n0, rel=1e-12)
        assert coh.damage.to_numpy().max() > 0.0

    def test_commit_history_requires_both_or_neither_xu(self):
        """Exactly one of X / U would promote stale trial history, so it is rejected."""
        coh = _make_element()
        pos, U, _ = _fields()
        with pytest.raises(ValueError, match="both X and U"):
            coh.commit_history(X=pos)
        with pytest.raises(ValueError, match="both X and U"):
            coh.commit_history(U=U)
        # Both (re-evaluate + promote) and neither (pure promote) are valid.
        coh.commit_history(pos, U, 0.0)
        coh.commit_history()


# ==============================================================================
# Operator-seam idempotency (the production residual path + commit_step)
# ==============================================================================
@ti.data_oriented
class _ZeroBulkIntegrator:
    """Trivial bulk integrator exposing the four methods the operator calls.

    Contributes no bulk force / stiffness (so the cohesive contribution is the
    whole residual) but follows the production preconditioner contract
    (``Calc_Element_Stiffness`` zeros ``sim.GlobalDiag``).  Enough to drive the
    real :class:`MechanicalOperatorPartial` residual / tangent seams.
    """

    def __init__(self, sim) -> None:
        self.sim = sim

    @ti.kernel
    def Calc_Inner_Force(self):  # bulk force = 0 (cohesive-only residual)
        pass

    @ti.kernel
    def _zero_diag(self):
        for n in range(self.sim.Nnodes):
            for c in ti.static(range(3)):
                self.sim.GlobalDiag[n][c] = 0.0

    def Calc_Element_Stiffness(self):
        self._zero_diag()

    @ti.kernel
    def Mat_Vec_Ku(self, x: ti.template(), Ax: ti.template()):
        Ax.fill(0.0)

    @ti.kernel
    def Precon_Ku(self, r: ti.template(), z: ti.template()):
        for n in range(self.sim.Nnodes):
            for c in ti.static(range(3)):
                z[n][c] = r[n][c]


class _MiniSim:
    """Minimal sim surface the mechanical operator reads."""

    def __init__(self, coh) -> None:
        self.Nnodes = 8
        self.position = ti.Vector.field(3, dtype=ti.f64, shape=8)
        self.Displacement = ti.Vector.field(3, dtype=ti.f64, shape=8)
        self.Force = ti.Vector.field(3, dtype=ti.f64, shape=8)
        self.GlobalDiag = ti.Vector.field(3, dtype=ti.f64, shape=8)
        self.position.from_numpy(_X)
        self.Displacement.fill(0.0)
        self.Force.fill(0.0)
        self.GlobalDiag.fill(0.0)
        self.cohesive_element = coh


class TestOperatorResidualIdempotent:
    """The production ``assemble_residual`` seam is idempotent; ``commit_step`` commits."""

    def test_assemble_residual_is_idempotent_and_commit_step_advances(self):
        p = _cohesive_params()
        coh = _make_element()
        sim = _MiniSim(coh)
        op = MechanicalOperatorPartial(sim, _ZeroBulkIntegrator(sim), formulation="small_strain")
        # The operator must actually resolve the cohesive element (not skip it).
        assert op._cohesive is coh

        delta_n0 = p["sigma_n"] / p["K_n"]
        out_r = ti.Vector.field(3, dtype=ti.f64, shape=8)

        # Repeated residual assembly at a large softening trial opening: the
        # committed cohesive history must stay at zero (idempotent residual).
        _open_top(sim.Displacement, 6.0 * delta_n0)
        for _ in range(3):
            op.assemble_residual(sim.Displacement, sim, out_r)
        assert coh.max_delta.to_numpy().max() == 0.0
        assert coh.damage.to_numpy().max() == 0.0
        # The residual is non-trivial (cohesive force present), so the invariance
        # above is a real idempotency result, not a vacuous zero-force one.
        assert np.abs(out_r.to_numpy()).max() > 0.0

        # An accepted step (commit_step at the converged displacement) advances it.
        op.commit_step(sim)
        assert coh.max_delta.to_numpy().max() == pytest.approx(6.0 * delta_n0, rel=1e-12)
        assert coh.damage.to_numpy().max() > 0.0
