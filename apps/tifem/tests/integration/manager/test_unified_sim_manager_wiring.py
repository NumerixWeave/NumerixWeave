"""``UnifiedSimManager`` orchestration with mocked dependencies.

It accepts a config or a path (not both, not neither), passes sim/mesh/fields to the component
factory, asks the orchestrator for a strategy, runs it, and builds from a legacy config.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tifem.Sim_managers.config.schema import (
    BCConfig,
    ElasticParams,
    MaterialConfig,
    MechanicalSolverConfig,
    MechanicsConfig,
    MeshConfig,
    OptimizationConfig,
    OutputConfig,
    PhysicsConfig,
    SimConfig,
    SolverConfig,
    TimeConfig,
)
from tifem.Sim_managers.unified_manager import UnifiedSimManager


# ---------------------------------------------------------------------------
# Helpers — use SimpleNamespace to avoid @ti.data_oriented issues
# ---------------------------------------------------------------------------
def _make_sim_config(
    *,
    analysis_type: str = "quasi_static",
    n_steps: int = 10,
) -> SimConfig:
    return SimConfig(
        name="test_unified",
        mesh=MeshConfig(file=Path("test.inp"), element_type="hex8"),
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(
                enabled=True,
                analysis_type=analysis_type,
            ),
        ),
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
            )
        ],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(total=1.0, dt=0.1, n_steps=n_steps),
            mechanical=MechanicalSolverConfig(type="newton_krylov"),
        ),
        output=OutputConfig(directory=Path("/tmp/test_unified")),
        optimization=OptimizationConfig(ti_type="f64"),
    )


def _make_mesh_mock():
    """SimpleNamespace mesh honoring the current manager-domain contract."""
    nelm = 10
    nnodes = 27
    nverts = 8
    connectivity = np.zeros((nelm, nverts), dtype=np.int32)

    mesh = SimpleNamespace(
        NELM=nelm,
        Nnodes=nnodes,
        el_type_names=["hex8"],
        El_dict={
            "hex8": {
                "num_els": nelm,
                "global_offset": 0,
                "cell_sets": {1: list(range(nelm))},
                "connectivity": connectivity,
                "el_nverts": nverts,
            }
        },
        XYZnp=np.zeros((nnodes, 3), dtype=np.float64),
        domain_manager=None,
    )

    etype_id = np.zeros(nelm, dtype=np.int32)
    conn_per_type = {0: connectivity}

    def get_connectivity_per_type():
        return conn_per_type

    def get_etype_id_array():
        return etype_id.copy()

    def compute_centroids():
        return np.zeros((nelm, 3), dtype=np.float64)

    def build_domain_manager(mat_id_array, phys_id_array, **kwargs):
        mesh.domain_manager = SimpleNamespace(
            mat_id=np.array(mat_id_array, copy=True),
            phys_id=np.array(phys_id_array, copy=True),
            nnodes=mesh.Nnodes,
            domains=[],
            kwargs=kwargs,
        )
        return mesh.domain_manager

    mesh.get_connectivity_per_type = get_connectivity_per_type
    mesh.get_etype_id_array = get_etype_id_array
    mesh.compute_centroids = compute_centroids
    mesh.build_domain_manager = build_domain_manager
    return mesh


def _make_element_mock():
    """SimpleNamespace element — no arbitrary attributes."""
    return SimpleNamespace(nGP=8, nverts=8)


def _make_fields_mock():
    """SimpleNamespace fields — must not trigger @ti.data_oriented."""
    return SimpleNamespace(
        ICON=SimpleNamespace(name="ICON"),
        position=SimpleNamespace(name="position"),
    )


def _make_components_mock():
    """SimpleNamespace components."""
    return SimpleNamespace(
        element=SimpleNamespace(),
        mesh=SimpleNamespace(),
        materials={0: SimpleNamespace()},
        solvers=SimpleNamespace(linear=None, nonlinear=None, damage=None),
        fe_operators={"mechanical": SimpleNamespace()},
        bc_context=SimpleNamespace(),
        time_bcs=[],
        fields=None,
    )


def _noop_populate_mesh_fields(self, mesh):
    """Real no-op matching the wrapped method shape for unit tests."""
    return None


@pytest.fixture
def mock_deps():
    """Mock all heavy dependencies for UnifiedSimManager.__init__.

    Uses SimpleNamespace for objects assigned to self.* to avoid
    @ti.data_oriented __getattribute__ issues with MagicMock.
    """
    mock_mesh = _make_mesh_mock()
    mock_elem = _make_element_mock()
    mock_flds = _make_fields_mock()
    mock_comp = _make_components_mock()
    mock_strat = SimpleNamespace(execute=MagicMock())

    with (
        patch(
            "tifem.Sim_managers.factories.mesh_factory.MeshFactory.create",
            return_value=mock_mesh,
        ) as mock_mesh_factory,
        patch(
            "tifem.Sim_managers.factories.element_factory.ElementFactory.create",
            return_value=mock_elem,
        ),
        patch(
            "tifem.Sim_managers.allocation.field_allocator.FieldAllocator.allocate",
            return_value=mock_flds,
        ),
        patch.object(
            UnifiedSimManager,
            "_populate_mesh_fields",
            new=_noop_populate_mesh_fields,
        ),
        patch(
            "tifem.Sim_managers.unified_manager.ComponentFactory",
        ) as mock_cf,
        patch(
            "tifem.Sim_managers.unified_manager.SolveStrategyOrchestrator",
        ) as mock_orch,
    ):
        mock_cf.build.return_value = mock_comp
        mock_orch.create.return_value = mock_strat

        yield {
            "mesh": mock_mesh,
            "mesh_factory": mock_mesh_factory,
            "element": mock_elem,
            "fields": mock_flds,
            "components": mock_comp,
            "strategy": mock_strat,
            "populate_mesh_fields": _noop_populate_mesh_fields,
            "comp_factory": mock_cf,
            "orchestrator": mock_orch,
        }


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------
class TestUnifiedManagerInit:
    def test_init_with_config(self, mock_deps):
        config = _make_sim_config()
        mgr = UnifiedSimManager(config=config)
        assert mgr.config is config
        assert mgr.NELM == 10
        assert mgr.Nnodes == 27
        assert mgr.nverts == 8

    def test_init_with_path(self, mock_deps):
        config = _make_sim_config()
        with patch(
            "tifem.Sim_managers.unified_manager.ConfigLoader",
        ) as mock_loader:
            mock_loader.load.return_value = config
            mgr = UnifiedSimManager(config_path="test.yaml")
        mock_loader.load.assert_called_once_with("test.yaml")
        assert mgr.config is config

    def test_both_args_raises(self):
        config = _make_sim_config()
        with pytest.raises(ValueError, match="not both"):
            UnifiedSimManager(config_path="test.yaml", config=config)

    def test_no_args_raises(self):
        with pytest.raises(ValueError, match="Must provide"):
            UnifiedSimManager()


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------
class TestStrategySelection:
    def test_orchestrator_called(self, mock_deps):
        config = _make_sim_config()
        UnifiedSimManager(config=config)
        mock_deps["orchestrator"].create.assert_called_once_with(
            config=config,
            components=mock_deps["components"],
        )


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
class TestRun:
    def test_run_calls_execute(self, mock_deps):
        mgr = UnifiedSimManager(config=_make_sim_config())
        mgr.run()
        mock_deps["strategy"].execute.assert_called_once()


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------
class TestComponentAssembly:
    def test_build_passes_sim(self, mock_deps):
        mgr = UnifiedSimManager(config=_make_sim_config())
        call_kwargs = mock_deps["comp_factory"].build.call_args.kwargs
        assert call_kwargs["sim"] is mgr

    def test_build_passes_mesh_and_fields(self, mock_deps):
        UnifiedSimManager(config=_make_sim_config())
        call_kwargs = mock_deps["comp_factory"].build.call_args.kwargs
        assert call_kwargs["mesh"] is mock_deps["mesh"]
        assert call_kwargs["fields"] is mock_deps["fields"]


# ---------------------------------------------------------------------------
# Legacy conversion
# ---------------------------------------------------------------------------
class TestFromLegacy:
    def test_from_legacy_creates_manager(self, mock_deps):
        mgr = UnifiedSimManager.from_legacy(
            "Sim_QS_Mech",
            mesh_file="cube.inp",
            Element_Type=type("Hexahedron8R", (), {}),
            steps=10,
        )
        assert mgr.config.physics.mechanics.analysis_type == "quasi_static"
        assert isinstance(mgr, UnifiedSimManager)
