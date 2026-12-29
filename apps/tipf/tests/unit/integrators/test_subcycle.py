"""``SubcycledConcentrationStage``: sub-step count, bitwise ``n_sub == 1`` path, rollback ladder.

A scalar fake model with a hand-written explicit diffusion stands in for KKS; the loud
failure path uses a model whose ``compute_c`` plants a NaN until the sub-step is small enough.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from tipf.integrators import SubcycledConcentrationStage, SubcyclePolicy


@ti.data_oriented
class _DiffusionModel:
    """Periodic 1-species forward-Euler diffusion with the stage's model surface."""

    def __init__(self, n: int = 16, D: float = 1.0, nan_until_substeps: int = 0) -> None:
        self.n = n
        self.D = float(D)
        self.dx = 1.0
        self.dt = ti.field(ti.f64, shape=())
        self.c = ti.Vector.field(1, ti.f64, shape=(n, n))
        self.c_i = ti.Matrix.field(2, 1, ti.f64, shape=(n, n))
        self.c_new = ti.Vector.field(1, ti.f64, shape=(n, n))
        self.repartitions = 0
        self.compute_c_calls = 0
        self.nonconverged = 0
        # Plant a NaN while the sub-step count is below this (0: never).
        self.nan_until_substeps = nan_until_substeps
        self._nan_flag = ti.field(ti.i32, shape=())

    @property
    def dt_c(self) -> float:
        return self.dx**2 / (4.0 * self.D)

    def repartition(self) -> None:
        self.repartitions += 1
        self._repartition()

    @ti.kernel
    def _repartition(self):
        for I in ti.grouped(self.c):
            self.c_i[I][0, 0] = 0.5 * self.c[I][0]
            self.c_i[I][1, 0] = 1.5 * self.c[I][0]

    def compute_c(self) -> None:
        self.compute_c_calls += 1
        self._nan_flag[None] = 1 if self.current_substeps() < self.nan_until_substeps else 0
        self._step()
        self._copy_back()

    def current_substeps(self) -> int:
        dt = float(self.dt[None])
        return round(self.macro_dt / dt) if dt > 0 else 1

    @ti.kernel
    def _step(self):
        n = ti.static(self.n)
        for i, j in self.c:
            lap = (
                self.c[(i + 1) % n, j][0]
                + self.c[(i - 1 + n) % n, j][0]
                + self.c[i, (j + 1) % n][0]
                + self.c[i, (j - 1 + n) % n][0]
                - 4.0 * self.c[i, j][0]
            ) / (self.dx * self.dx)
            val = self.c[i, j][0] + self.dt[None] * self.D * lap
            if self._nan_flag[None] == 1 and i == 0 and j == 0:
                val = val / 0.0
            self.c_new[i, j][0] = val

    @ti.kernel
    def _copy_back(self):
        for I in ti.grouped(self.c):
            self.c[I] = self.c_new[I]

    def nonfinite_state_fields(self) -> tuple[str, ...]:
        return ("c",) if not np.isfinite(self.c.to_numpy()).all() else ()

    def partition_nonconverged_count(self) -> int:
        return self.nonconverged


class _Writeback:
    def __init__(self) -> None:
        self.calls = 0

    def final_writeback(self) -> None:
        self.calls += 1


def _seed(model: _DiffusionModel, macro_dt: float) -> np.ndarray:
    rng = np.random.default_rng(3)
    c0 = rng.uniform(0.1, 0.9, (model.n, model.n, 1))
    model.c.from_numpy(c0)
    model.dt[None] = macro_dt
    model.macro_dt = macro_dt
    return c0


@pytest.fixture
def ti_cpu(taichi_initialized):
    if taichi_initialized is None:
        pytest.skip("taichi not installed")


def test_policy_validation():
    SubcyclePolicy()
    for bad in ({"substeps": 0}, {"safety": 0.0}, {"cut_factor": 1}, {"max_substeps": 0}):
        with pytest.raises(ValueError):
            SubcyclePolicy(**bad)


def test_planned_substeps_auto_and_fixed(ti_cpu):
    m = _DiffusionModel()
    stage = SubcycledConcentrationStage(m, SubcyclePolicy())
    assert stage.planned_substeps(7.3 * m.dt_c) == 8
    assert stage.planned_substeps(8.0 * m.dt_c) == 8  # exact multiple, not 9
    assert stage.planned_substeps(0.2 * m.dt_c) == 1
    assert (
        SubcycledConcentrationStage(m, SubcyclePolicy(safety=2.0)).planned_substeps(7.3 * m.dt_c)
        == 4
    )
    assert (
        SubcycledConcentrationStage(m, SubcyclePolicy(substeps=3)).planned_substeps(50 * m.dt_c)
        == 3
    )


def test_single_substep_is_exactly_compute_c(ti_cpu):
    m = _DiffusionModel()
    c0 = _seed(m, 0.5 * m.dt_c)
    wb = _Writeback()
    stage = SubcycledConcentrationStage(m, SubcyclePolicy(), boundary_plan=wb)
    stage()
    once = m.c.to_numpy().copy()
    assert stage.last.n_sub == 1 and stage.last.retries == 0
    assert m.repartitions == 0 and m.compute_c_calls == 1 and wb.calls == 1
    m.c.from_numpy(c0)
    m.compute_c()
    np.testing.assert_array_equal(m.c.to_numpy(), once)


def test_subcycle_equals_n_explicit_substeps_and_restores_dt(ti_cpu):
    m = _DiffusionModel()
    c0 = _seed(m, 10.0 * m.dt_c)
    wb = _Writeback()
    stage = SubcycledConcentrationStage(m, SubcyclePolicy(), boundary_plan=wb)
    stage()
    assert stage.last.n_sub == 10
    assert m.repartitions == 9 and m.compute_c_calls == 10 and wb.calls == 10
    assert float(m.dt[None]) == 10.0 * m.dt_c
    sub = m.c.to_numpy().copy()
    # Reference: ten explicit steps at dt / 10 by hand.
    m.c.from_numpy(c0)
    m.dt[None] = m.dt_c
    for _ in range(10):
        m.compute_c()
    np.testing.assert_allclose(sub, m.c.to_numpy(), rtol=1e-14, atol=1e-15)
    assert abs(sub.sum() - c0.sum()) <= 1e-12 * abs(c0.sum())  # periodic: mass to round-off


def test_ladder_retries_then_succeeds_and_restores_state_on_retry(ti_cpu):
    # NaN planted until the sub-step count reaches 40: 10 -> 20 -> 40.
    m = _DiffusionModel(nan_until_substeps=40)
    _seed(m, 10.0 * m.dt_c)
    stage = SubcycledConcentrationStage(m, SubcyclePolicy())
    stage()
    assert stage.last.n_sub == 40 and stage.last.retries == 2
    assert np.isfinite(m.c.to_numpy()).all()
    assert float(m.dt[None]) == 10.0 * m.dt_c


def test_ladder_exhaustion_raises_and_restores_dt(ti_cpu):
    m = _DiffusionModel(nan_until_substeps=10_000)
    c0 = _seed(m, 10.0 * m.dt_c)
    stage = SubcycledConcentrationStage(m, SubcyclePolicy(max_substeps=40))
    with pytest.raises(RuntimeError, match=r"n_sub=40.*dt/dt_c=10.*max_substeps=40"):
        stage()
    assert float(m.dt[None]) == 10.0 * m.dt_c
    # The state is the rolled-back step-start concentration.
    np.testing.assert_array_equal(m.c.to_numpy(), c0)


def test_partition_nonconvergence_is_reported_and_only_retried_on_request(ti_cpu):
    m = _DiffusionModel()
    _seed(m, 4.0 * m.dt_c)
    original = m.repartition

    def flaky_repartition() -> None:
        m.nonconverged += 1
        original()

    m.repartition = flaky_repartition
    stage = SubcycledConcentrationStage(m, SubcyclePolicy())
    stage()
    assert stage.last.retries == 0 and stage.last.partition_nonconverged == 3
    strict = SubcycledConcentrationStage(
        m, SubcyclePolicy(max_substeps=8, retry_on_partition_nonconvergence=True)
    )
    with pytest.raises(RuntimeError):
        strict()


class _LoggedOps:
    """Rank operations that log, with a second rank whose state is bad for ``bad`` attempts."""

    def __init__(self, log: list[str], bad: int = 0) -> None:
        self.log = log
        self.bad = bad

    def refresh(self, name: str) -> None:
        self.log.append(name)

    def sum_over_ranks(self, values: tuple[float, ...]) -> tuple[float, ...]:
        self.log.append("sum")
        remote, self.bad = self.bad > 0, self.bad - 1
        return values[0] + float(remote), values[1] + 5.0


def _logged(model: _DiffusionModel, log: list[str]) -> _DiffusionModel:
    for name in ("repartition", "compute_c"):
        original = getattr(model, name)

        def stage(name: str = name, original=original) -> None:
            log.append(name)
            original()

        setattr(model, name, stage)
    return model


def test_a_substep_refreshes_after_the_repartition_and_before_the_update(ti_cpu):
    log: list[str] = []
    m = _logged(_DiffusionModel(), log)
    _seed(m, 3.0 * m.dt_c)
    stage = SubcycledConcentrationStage(m, SubcyclePolicy(), ops=_LoggedOps(log))
    stage()
    later = ["repartition", "D_phi_i", "c_i", "compute_c"]
    # The strategy exchanged the fields the first sub-step reads.
    assert log == ["compute_c", *later, *later, "sum"]
    assert stage.last.partition_nonconverged == 5


def test_a_bad_state_on_another_rank_forces_the_retry_here(ti_cpu):
    log: list[str] = []
    m = _logged(_DiffusionModel(), log)
    c0 = _seed(m, 2.0 * m.dt_c)
    stage = SubcycledConcentrationStage(m, SubcyclePolicy(), ops=_LoggedOps(log, bad=1))
    stage()
    assert stage.last.n_sub == 4 and stage.last.retries == 1
    second = log[log.index("sum") + 1 :]
    # The first sub-step of a retry refreshes: the abandoned attempt overwrote both fields.
    assert second[:3] == ["D_phi_i", "c_i", "compute_c"]
    assert second.count("compute_c") == 4 and second.count("D_phi_i") == 4

    always = _LoggedOps([], bad=100)
    m.c.from_numpy(c0)
    exhausted = SubcycledConcentrationStage(m, SubcyclePolicy(max_substeps=4), ops=always)
    with pytest.raises(RuntimeError, match=r"n_sub=4.*retries=1"):
        exhausted()
    np.testing.assert_array_equal(m.c.to_numpy(), c0)


def test_every_retry_restores_the_coefficient_before_its_first_substep(ti_cpu):
    log: list[str] = []
    m = _logged(_DiffusionModel(), log)
    _seed(m, 2.0 * m.dt_c)
    m.D_phi_i = m.c_i
    with pytest.raises(TypeError, match="needs restore_coefficient"):
        SubcycledConcentrationStage(m, SubcyclePolicy())
    ops = _LoggedOps(log, bad=2)
    stage = SubcycledConcentrationStage(
        m, SubcyclePolicy(), ops=ops, restore_coefficient=lambda: log.append("restore")
    )
    stage()
    assert stage.last.retries == 2 and log.count("restore") == 2
    for index in (i for i, name in enumerate(log) if name == "restore"):
        assert log[index - 1 : index + 4] == ["sum", "restore", "D_phi_i", "c_i", "compute_c"]

    log.clear()
    ops.bad = 0
    stage()
    assert stage.last.retries == 0 and "restore" not in log


def test_unconverged_partitions_on_another_rank_count_on_request(ti_cpu):
    m = _DiffusionModel()
    _seed(m, 2.0 * m.dt_c)
    policy = SubcyclePolicy(max_substeps=2, retry_on_partition_nonconvergence=True)
    # Nothing fails here; the sum over the ranks reports five unconverged calls.
    stage = SubcycledConcentrationStage(m, policy, ops=_LoggedOps([]))
    with pytest.raises(RuntimeError, match="unconverged partition"):
        stage()


def test_missing_model_surface_is_rejected(ti_cpu):
    class Bare:
        pass

    with pytest.raises(TypeError, match=r"model\.dt"):
        SubcycledConcentrationStage(Bare(), SubcyclePolicy())
