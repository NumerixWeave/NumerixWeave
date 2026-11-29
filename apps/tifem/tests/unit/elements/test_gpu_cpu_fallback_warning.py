"""GPUCPUFallbackWarning: message, category, stacklevel and filtering, plus where hot paths emit it."""

from __future__ import annotations

import warnings
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from tifem.utils.gpu_warnings import GPUCPUFallbackWarning, warn_gpu_cpu_fallback


class _FakeTaichiField:
    """Minimal stand-in for a Taichi field with to_numpy/from_numpy."""

    def __init__(self, data: np.ndarray) -> None:
        self._data = data.copy()

    @property
    def shape(self):
        return self._data.shape

    @property
    def dtype(self):
        return self._data.dtype

    def to_numpy(self) -> np.ndarray:
        return self._data.copy()

    def from_numpy(self, arr: np.ndarray) -> None:
        self._data = np.asarray(arr, dtype=self._data.dtype).reshape(self._data.shape)

    @property
    def size(self) -> int:
        return self._data.size


class _FakeSim:
    """Minimal sim object with commonly used fields."""

    def __init__(self, n_nodes: int = 4, n_dofs_per_node: int = 3) -> None:
        shape = (n_nodes, n_dofs_per_node)
        self.Displacement = _FakeTaichiField(np.zeros(shape))
        self.Displacement0 = _FakeTaichiField(np.zeros(shape))
        self.Velocity = _FakeTaichiField(np.zeros(shape))
        self.Velocity0 = _FakeTaichiField(np.zeros(shape))
        self.Acceleration = _FakeTaichiField(np.zeros(shape))
        self.Force = _FakeTaichiField(np.zeros(shape))
        self.Temperature = _FakeTaichiField(np.zeros(n_nodes))
        self.Temperature0 = _FakeTaichiField(np.zeros(n_nodes))


def _make_minimal_config(analysis_type: str = "quasi_static") -> MagicMock:
    cfg = MagicMock()
    cfg.physics.mechanics.analysis_type = analysis_type
    cfg.physics.mechanics.formulation = "total_lagrangian"
    cfg.physics.damage = None
    cfg.solver.mechanical.rtol = 1e-6
    cfg.solver.mechanical.atol = 1e-8
    cfg.solver.mechanical.maxiter = 3
    cfg.solver.time.cfl_factor = 0.8
    cfg.solver.newmark.beta = 0.25
    cfg.solver.newmark.gamma = 0.5
    cfg.solver.thermal = MagicMock(rtol=1e-8, maxiter=500, type="implicit")
    cfg.physics.thermal = MagicMock()
    cfg.materials = []
    return cfg


def _make_solver_set(nonlinear=None, linear=None, thermal=None) -> MagicMock:
    ss = MagicMock()
    ss.nonlinear = nonlinear
    ss.linear = linear
    ss.thermal = thermal
    return ss


def _import_mechanical():
    from tifem.Sim_managers.strategies.sub_solvers.mechanical import MechanicalSubSolver

    return MechanicalSubSolver


def _import_thermal():
    from tifem.Sim_managers.strategies.sub_solvers.thermal import ThermalSubSolver

    return ThermalSubSolver


def _import_checkpoint():
    from tifem.Sim_managers.strategies.checkpoint import CheckpointManager

    return CheckpointManager


def _gpu_warnings(caught):
    return [str(w.message) for w in caught if issubclass(w.category, GPUCPUFallbackWarning)]


class TestHotPathEmission:
    def test_numpy_residual_bridge_does_not_warn(self):
        sim = _FakeSim()
        op = MagicMock()
        op.assemble_residual = MagicMock(side_effect=lambda u, s, f: None)
        solver = _import_mechanical()(op, _make_solver_set(), _make_minimal_config(), sim)
        x_np = sim.Displacement.to_numpy().ravel()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", GPUCPUFallbackWarning)
            residual = solver._eval_residual(x_np)

        assert residual.shape == x_np.shape
        assert _gpu_warnings(caught) == []

    def test_thermal_implicit_step_does_not_warn(self):
        op = MagicMock()
        op.assemble_residual = MagicMock(return_value=np.zeros(4))
        solver = _import_thermal()(op, _make_solver_set(), _make_minimal_config(), _FakeSim())

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", GPUCPUFallbackWarning)
            result = solver._implicit_step(t=0.0, dt=1.0)

        assert result.converged is True
        assert _gpu_warnings(caught) == []

    def test_checkpoint_save_and_load_warn_about_their_transfers(self, tmp_path):
        def manager(restart_from):
            cfg = MagicMock()
            cfg.checkpoint_frequency = 1
            cfg.checkpoint_directory = str(tmp_path / "checkpoints")
            cfg.keep_last = 5
            cfg.restart_from = restart_from
            return _import_checkpoint()(cfg, frozenset(["Displacement"]), config_hash="abc")

        sim = _FakeSim()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", GPUCPUFallbackWarning)
            manager(None).save(sim, step=1, time=0.01, dt=1e-3)
        assert any("checkpoint save" in m and "to_numpy" in m for m in _gpu_warnings(caught))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", GPUCPUFallbackWarning)
            manager(str(tmp_path / "checkpoints")).load(sim, step=1)
        assert any("checkpoint load" in m and "from_numpy" in m for m in _gpu_warnings(caught))


class TestWarnGpuCpuFallback:
    def test_message_names_operation_and_hot_path_with_advice(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", GPUCPUFallbackWarning)
            warn_gpu_cpu_fallback("Newton loop", "Displacement.to_numpy()")

        assert len(caught) == 1
        assert caught[0].category is GPUCPUFallbackWarning
        assert issubclass(GPUCPUFallbackWarning, UserWarning)
        msg = str(caught[0].message)
        assert msg.startswith("GPU->CPU fallback:")
        assert "Newton loop" in msg and "Displacement.to_numpy()" in msg
        assert "consider" in msg.lower()

    def test_once_filter_collapses_repeats_per_hot_path(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("once", GPUCPUFallbackWarning)
            for _ in range(5):
                warn_gpu_cpu_fallback("Newton loop", "Displacement.to_numpy()")
            warn_gpu_cpu_fallback("thermal integration", "Temperature.to_numpy()")

        messages = [str(w.message) for w in caught]
        assert sum("Newton loop" in m for m in messages) == 1
        assert sum("thermal integration" in m for m in messages) == 1

    def test_warning_points_at_the_caller(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", GPUCPUFallbackWarning)
            warn_gpu_cpu_fallback("Newton loop", "Displacement.to_numpy()", stacklevel=2)

        assert len(caught) == 1
        assert Path(caught[0].filename).resolve() == Path(__file__).resolve()

    def test_category_can_be_silenced_without_hiding_other_user_warnings(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warnings.filterwarnings("ignore", category=GPUCPUFallbackWarning)
            warn_gpu_cpu_fallback("Newton loop", "Displacement.to_numpy()")
            warnings.warn("other", UserWarning, stacklevel=2)

        assert [w.category for w in caught] == [UserWarning]
