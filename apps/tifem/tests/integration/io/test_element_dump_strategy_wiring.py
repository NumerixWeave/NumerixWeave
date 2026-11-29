"""Element-dump wiring from config to an on-disk round trip.

The strategy builds ``ElementDumpManager`` from config and collects F, PK2 and C_PK2 from the
dump-capable integrator; on a 2x2x2 hex8 mesh F matches the analytic uniaxial gradient and
the dump round-trips through disk (PK1 = F PK2).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import meshio
import numpy as np
import pytest

from tifem.IOPost.element_dump import (
    ElementDumpManager,
    load_element_dump,
    to_PK1,
)
from tifem.Sim_managers.config.schema import (
    ElementDumpConfig,
    SimConfig,
)
from tifem.Sim_managers.strategies.base import SolveStrategyBase, StepResult


# ===========================================================================
# Strategy-wiring (host-only, no Taichi)
# ===========================================================================
class _NoopStrategy(SolveStrategyBase):
    """Smallest possible concrete strategy — enough to exercise __init__."""

    def initialize(self) -> None:  # type: ignore[override]
        pass

    def _step(self) -> StepResult:  # type: ignore[override]
        return StepResult(step=0, time=0.0, dt=0.0, converged=True)

    def _get_output_fields(self) -> dict[str, np.ndarray]:  # type: ignore[override]
        return {}


def _make_min_config(*, with_element_dump: bool) -> SimConfig:
    """Smallest valid SimConfig with optional element_dump block."""
    output_block: dict = {"format": "npz"}
    if with_element_dump:
        output_block["element_dump"] = {
            "enabled": True,
            "steps": [1, 5],
            "quantities": ["F", "PK2", "C_PK2"],
        }
    raw = {
        "name": "elem_dump_wiring",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {
                "formulation": "total_lagrangian",
                "analysis_type": "quasi_static",
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [1],
                "type": "PowerLawSimp",
                "Physical": {"cp": 460.0},  # plastic-work heating gate
                "Elastic": {"E": 210e9, "nu": 0.3, "rho": 7850.0},
                "Plastic": {"sigma0": 250e6, "K": 800e6, "n": 0.2},
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "bottom",
                    "components": ["x", "y", "z"],
                    "value": 0.0,
                }
            ]
        },
        "solver": {"time": {"total": 1.0, "dt": 0.001}},
        "output": output_block,
    }
    return SimConfig(**raw)


class TestStrategyWiring:
    """Host-only verification of the run-loop wiring."""

    def test_manager_none_when_disabled(self) -> None:
        cfg = _make_min_config(with_element_dump=False)
        strat = _NoopStrategy(cfg, components=MagicMock())
        assert strat.element_dump_manager is None
        assert strat._element_dump_mgr is None

    def test_manager_constructed_when_enabled(self, tmp_path: Path) -> None:
        cfg = _make_min_config(with_element_dump=True)
        # Redirect the output dir so the manager creates files under tmp.
        cfg.output.directory = tmp_path / "results"
        strat = _NoopStrategy(cfg, components=MagicMock())
        mgr = strat.element_dump_manager
        assert isinstance(mgr, ElementDumpManager)
        assert mgr.requested_steps == frozenset({1, 5})
        assert mgr.quantities == ("F", "PK2", "C_PK2")
        assert mgr.root == (tmp_path / "results" / "element_dumps")

    def test_finds_integrator_with_collect(self) -> None:
        """Walks fe_operators looking for an integrator with collect_element_dump."""
        cfg = _make_min_config(with_element_dump=False)
        capable = MagicMock()
        capable.collect_element_dump = MagicMock(return_value={})
        op_a = MagicMock(spec=["integrator"])
        op_a.integrator = MagicMock(spec=[])  # has no collect method
        op_b = MagicMock(spec=["integrator"])
        op_b.integrator = capable
        components = MagicMock()
        components.fe_operators = {"thermal": op_a, "mechanical": op_b}

        strat = _NoopStrategy(cfg, components=components)
        found = strat._find_dump_capable_integrator()
        assert found is capable

    def test_finds_returns_none_when_no_match(self) -> None:
        cfg = _make_min_config(with_element_dump=False)
        op = MagicMock(spec=["integrator"])
        op.integrator = MagicMock(spec=[])  # no collect_element_dump
        components = MagicMock()
        components.fe_operators = {"thermal": op}
        strat = _NoopStrategy(cfg, components=components)
        assert strat._find_dump_capable_integrator() is None

    def test_collect_raises_when_manager_none(self) -> None:
        cfg = _make_min_config(with_element_dump=False)
        strat = _NoopStrategy(cfg, components=MagicMock())
        with pytest.raises(RuntimeError, match="manager is None"):
            strat._collect_element_dump_fields()

    def test_collect_raises_when_no_capable_integrator(self, tmp_path: Path) -> None:
        cfg = _make_min_config(with_element_dump=True)
        cfg.output.directory = tmp_path / "results"
        op = MagicMock(spec=["integrator"])
        op.integrator = MagicMock(spec=[])  # no collect method
        components = MagicMock()
        components.fe_operators = {"thermal": op}
        strat = _NoopStrategy(cfg, components=components)
        with pytest.raises(RuntimeError, match="no integrator on this strategy exposes collect"):
            strat._collect_element_dump_fields()

    def test_collect_delegates_with_configured_quantities(self, tmp_path: Path) -> None:
        cfg = _make_min_config(with_element_dump=True)
        cfg.output.directory = tmp_path / "results"
        # The integrator returns a known-shape dict; the strategy should
        # pass the configured quantity tuple straight through.
        fake_arrays = {
            "F": np.ones((1, 1, 3, 3)),
            "PK2": np.zeros((1, 1, 3, 3)),
            "C_PK2": np.eye(6)[None, None],
        }
        capable = MagicMock()
        capable.collect_element_dump = MagicMock(return_value=fake_arrays)
        op = MagicMock(spec=["integrator"])
        op.integrator = capable
        components = MagicMock()
        components.fe_operators = {"mechanical": op}
        strat = _NoopStrategy(cfg, components=components)

        result = strat._collect_element_dump_fields()

        capable.collect_element_dump.assert_called_once_with(("F", "PK2", "C_PK2"))
        assert result is fake_arrays


# ===========================================================================
# End-to-end (Taichi-backed): real integrator, real kernel, real disk round-trip
# ===========================================================================
# Material + mesh constants — mirror test_jacobi_precon_multi_element.
E_VAL = 200.0e9
NU_VAL = 0.29
RHO_VAL = 7850.0
SIGMA0_VAL = 250.0e6
K_HARD = 500.0e6
N_HARD = 0.25
L = 0.025
N_PER_SIDE = 3
N_ELEM_PER_SIDE = N_PER_SIDE - 1


def _build_2x2x2_mesh() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """2×2×2 hex8 unit cube — lifted from test_jacobi_precon_multi_element."""
    coords = []
    for k in range(N_PER_SIDE):
        for j in range(N_PER_SIDE):
            for i in range(N_PER_SIDE):
                coords.append((i * (L / 2), j * (L / 2), k * (L / 2)))
    points = np.asarray(coords, dtype=np.float64)

    def lin(i: int, j: int, k: int) -> int:
        return k * 9 + j * 3 + i

    conn: list[list[int]] = []
    for k in range(N_ELEM_PER_SIDE):
        for j in range(N_ELEM_PER_SIDE):
            for i in range(N_ELEM_PER_SIDE):
                conn.append(
                    [
                        lin(i, j, k),
                        lin(i + 1, j, k),
                        lin(i + 1, j + 1, k),
                        lin(i, j + 1, k),
                        lin(i, j, k + 1),
                        lin(i + 1, j, k + 1),
                        lin(i + 1, j + 1, k + 1),
                        lin(i, j + 1, k + 1),
                    ]
                )
    conn_np = np.asarray(conn, dtype=np.int32)

    def face(mask) -> np.ndarray:
        return np.asarray([n for n, p in enumerate(points) if mask(p)], dtype=np.int32)

    point_sets = {
        "face_x0": face(lambda p: p[0] == 0.0),
        "face_x1": face(lambda p: p[0] == L),
        "face_y0": face(lambda p: p[1] == 0.0),
        "face_y1": face(lambda p: p[1] == L),
        "face_z0": face(lambda p: p[2] == 0.0),
        "face_z1": face(lambda p: p[2] == L),
        "sym_x": face(lambda p: p[0] == 0.0),
        "sym_y": face(lambda p: p[1] == 0.0),
        "bottom": face(lambda p: p[2] == 0.0),
        "top": face(lambda p: p[2] == L),
    }
    return points, conn_np, point_sets


def _write_2x2x2_mesh(path: Path) -> Path:
    if path.suffix != ".inp":
        path = path.with_suffix(".inp")
    points, conn, point_sets = _build_2x2x2_mesh()
    cell_sets = {"0": [np.arange(conn.shape[0], dtype=np.int32)]}
    mesh = meshio.Mesh(
        points=points,
        cells=[meshio.CellBlock("hexahedron", conn.copy())],
        point_sets={k: v.copy() for k, v in point_sets.items()},
        cell_sets=cell_sets,
    )
    mesh.write(str(path))
    return path


def _build_dump_config(mesh_path: Path, results_dir: Path, dump_steps: list[int]) -> SimConfig:
    raw = {
        "name": "elem_dump_e2e",
        "mesh": {
            "file": str(mesh_path),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1.0,
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "quasi_static",
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "PowerLawSimp",
                "Elastic": {"E": E_VAL, "nu": NU_VAL, "rho": RHO_VAL},
                "Plastic": {"sigma0": SIGMA0_VAL, "K": K_HARD, "n": N_HARD},
                "Thermal": {
                    "thermal_expansion": 12.0e-6,
                    "specific_heat": 460.0,
                    "QT_factor": 0.0,
                    "conductivity": 45.0,
                },
            }
        ],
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
            ],
        },
        "solver": {
            "time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1.0e-8,
                "atol": 1.0e-10,
                "maxiter": 50,
            },
        },
        "output": {
            "directory": str(results_dir),
            "frequency": 1,
            "format": "npz",
            "fields": ["displacement", "stress", "strain"],
            "element_dump": {
                "enabled": True,
                "steps": dump_steps,
                "quantities": ["F", "PK2", "C_PK2"],
            },
        },
        "optimization": {"ti_type": "f64"},
    }
    return SimConfig(**raw)


@pytest.fixture
def e2e_manager(tmp_path: Path) -> Any:
    """UnifiedSimManager on the 2×2×2 mesh with element_dump enabled.

    The actual run loop isn't invoked here — we drive the integrator
    directly via the same field-level pattern used in
    ``test_jacobi_precon_multi_element``. This keeps the test focused on
    the dump itself (kernel + writer + loader) rather than re-litigating
    the solver.
    """
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh_path = _write_2x2x2_mesh(tmp_path / "cube.inp")
    results = tmp_path / "results"
    results.mkdir(exist_ok=True)
    cfg = _build_dump_config(mesh_path, results, dump_steps=[0])
    mgr = UnifiedSimManager(config=cfg)
    yield mgr
    shutil.rmtree(results, ignore_errors=True)


def _set_uniaxial_F(sim: Any, eps_xx: float) -> None:
    """Apply F = diag(1 + eps_xx, 1, 1) via a linear displacement field."""
    H = np.zeros((3, 3))
    H[0, 0] = eps_xx
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    U = X @ H.T
    sim.Displacement.from_numpy(U.astype(np.float64))
    sim.dU.fill(0.0)


def _reset_state(sim: Any) -> None:
    sim.Stress.fill(0.0)
    sim.Strain.fill(0.0)
    if hasattr(sim, "Stress0"):
        sim.Stress0.fill(0.0)
    if hasattr(sim, "Strain0"):
        sim.Strain0.fill(0.0)
    if hasattr(sim, "PEEQ"):
        sim.PEEQ.fill(0.0)
    if hasattr(sim, "EPrate"):
        sim.EPrate.fill(0.0)
    if hasattr(sim, "El_Temp"):
        sim.El_Temp.fill(0.0)


class TestEndToEnd:
    """Real Taichi-backed integrator + on-disk round-trip."""

    def test_uniaxial_F_matches_analytical(self, e2e_manager: Any) -> None:
        """Drive a small uniaxial stretch, collect F via the mixin, verify ``F == diag(1+ε, 1, 1)`` at every GP within rtol=1e-10."""
        mech = e2e_manager.components.fe_operators["mechanical"]
        sim = mech.sim
        integrator = mech.integrator

        eps_xx = 1.0e-5  # small enough to stay elastic
        _reset_state(sim)
        _set_uniaxial_F(sim, eps_xx)
        sim.dt = 1.0
        # Trigger one assembly so _tl_Cmat / _tl_Spk2 are populated.
        mech.update_operator(state=None)

        arrays = integrator.collect_element_dump(["F", "PK2", "C_PK2"])

        F = arrays["F"]
        # F shape: (NELM, nGP, 3, 3). For this hex8 mesh the integrator's
        # nGP is 1 (single-point integration on the assembly path); the
        # value of F is identical at every GP under a uniform gradient.
        expected = np.broadcast_to(np.diag([1.0 + eps_xx, 1.0, 1.0]), F.shape)
        np.testing.assert_allclose(F, expected, rtol=1e-10, atol=1e-13)

        # PK2 + C_PK2 shapes look right and contain finite numbers.
        assert arrays["PK2"].shape == F.shape
        assert arrays["C_PK2"].shape[-2:] == (6, 6)
        assert np.all(np.isfinite(arrays["PK2"]))
        assert np.all(np.isfinite(arrays["C_PK2"]))

    def test_full_write_then_load_round_trip(self, e2e_manager: Any, tmp_path: Path) -> None:
        """Write via ElementDumpManager + load via load_element_dump, assert byte equality for the stored set and that PK1 derived on load equals F @ PK2 from the integrator side."""
        mech = e2e_manager.components.fe_operators["mechanical"]
        sim = mech.sim
        integrator = mech.integrator

        eps_xx = 1.0e-4
        _reset_state(sim)
        _set_uniaxial_F(sim, eps_xx)
        sim.dt = 1.0
        mech.update_operator(state=None)

        arrays = integrator.collect_element_dump(["F", "PK2", "C_PK2"])

        # Use a dedicated dump root distinct from the simulation's
        # configured results dir so we don't collide with anything the
        # factory writes itself.
        cfg = ElementDumpConfig(enabled=True, steps=[0], quantities=["F", "PK2", "C_PK2"])
        mgr = ElementDumpManager(cfg, parent_dir=tmp_path / "dump")
        mgr.write_step(0, time=0.0, arrays=arrays, dt=1.0)
        mgr.close()

        loaded = load_element_dump(mgr.root, step=0)
        for q in ("F", "PK2", "C_PK2"):
            np.testing.assert_array_equal(loaded[q], arrays[q])

        # Derived PK1 matches the same einsum applied in-memory.
        derived = loaded["PK1"]
        independent = to_PK1(arrays["F"], arrays["PK2"])
        np.testing.assert_allclose(derived, independent, rtol=1e-14)
