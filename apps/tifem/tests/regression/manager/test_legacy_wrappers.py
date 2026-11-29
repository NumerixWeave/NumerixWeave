"""Legacy manager classes warn, build the ``config_from_legacy`` config and delegate to ``UnifiedSimManager``."""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tifem.Sim_managers.config.migration import config_from_legacy
from tifem.Sim_managers.legacy.wrappers import (
    Sim_Dyn_GTN,
    Sim_EVP_PFF,
    Sim_QS_Mech,
    Sim_QS_Mech_optimized,
    Sim_Unified,
    Sim_ViscoPlastic,
    SimHeatExplicit,
    SimHeatImplicit,
)
from tifem.Sim_managers.unified_manager import UnifiedSimManager


@pytest.fixture
def mock_deps():
    """Patch the heavy ``UnifiedSimManager.__init__`` collaborators (SimpleNamespace, not @ti.data_oriented)."""
    mock_mesh = SimpleNamespace(NELM=10, Nnodes=27)
    mock_mesh.build_domain_manager = MagicMock()
    mock_mesh.domain_manager = SimpleNamespace(domains=[])
    mock_comp = SimpleNamespace(
        element=SimpleNamespace(),
        mesh=SimpleNamespace(),
        materials={0: SimpleNamespace()},
        solvers=SimpleNamespace(linear=None, nonlinear=None, damage=None),
        fe_operators={"mechanical": SimpleNamespace()},
        bc_context=SimpleNamespace(),
        time_bcs=[],
        fields=None,
    )
    mock_strat = SimpleNamespace(execute=MagicMock())

    with (
        patch(
            "tifem.Sim_managers.factories.mesh_factory.MeshFactory.create",
            return_value=mock_mesh,
        ),
        patch("tifem.Mesh.Mesh_base.MeshClass_base", return_value=mock_mesh),
        patch(
            "tifem.Sim_managers.factories.element_factory.ElementFactory.create",
            return_value=SimpleNamespace(nGP=8, nverts=8),
        ),
        patch(
            "tifem.Sim_managers.allocation.field_allocator.FieldAllocator.allocate",
            return_value=SimpleNamespace(
                ICON=SimpleNamespace(name="ICON"), position=SimpleNamespace(name="position")
            ),
        ),
        patch(
            "tifem.Sim_managers.allocation.mat_phys_id_builder.build",
            return_value=(np.zeros(10, np.int32), np.zeros(10, np.int32)),
        ),
        # A real function, not a MagicMock: @ti.data_oriented asserts inspect.isfunction.
        patch(
            "tifem.Sim_managers.unified_manager.UnifiedSimManager._populate_mesh_fields",
            new=lambda self, mesh: None,
        ),
        patch("tifem.Sim_managers.unified_manager.ComponentFactory") as mock_cf,
        patch("tifem.Sim_managers.unified_manager.SolveStrategyOrchestrator") as mock_orch,
    ):
        mock_cf.build.return_value = mock_comp
        mock_orch.create.return_value = mock_strat
        yield {"components": mock_comp, "strategy": mock_strat}


_HEX8 = type("Hexahedron8R", (), {})
_MESH_KWARGS = {"mesh_file": "cube.inp", "Element_Type": _HEX8}

WRAPPERS = [
    (Sim_QS_Mech, {**_MESH_KWARGS, "steps": 10}),
    (Sim_QS_Mech_optimized, {**_MESH_KWARGS, "steps": 10}),
    (Sim_EVP_PFF, {**_MESH_KWARGS, "steps": 100}),
    (Sim_ViscoPlastic, {**_MESH_KWARGS, "target_time": 1.0}),
    (SimHeatImplicit, {}),
    (SimHeatExplicit, {}),
    (Sim_Unified, {"solver_config": {"coupling": "staggered", "dt_base": 0.01}}),
]
_IDS = [cls.__name__ for cls, _ in WRAPPERS]


@pytest.mark.parametrize(("cls", "kwargs"), WRAPPERS, ids=_IDS)
def test_wrapper_emits_one_deprecation_warning_naming_itself(mock_deps, cls, kwargs):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cls(**kwargs)

    dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
    assert len(dep_warnings) == 1
    msg = str(dep_warnings[0].message)
    assert cls.__name__ in msg
    assert "UnifiedSimManager" in msg
    assert "config.yaml" in msg


@pytest.mark.parametrize(("cls", "kwargs"), WRAPPERS, ids=_IDS)
def test_wrapper_config_matches_config_from_legacy_and_from_legacy(mock_deps, cls, kwargs):
    expected = config_from_legacy(cls.__name__, **kwargs).model_dump()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        wrapper = cls(**kwargs)
        direct = UnifiedSimManager.from_legacy(cls.__name__, **kwargs)

    assert isinstance(wrapper, UnifiedSimManager)
    assert wrapper.config.model_dump() == expected
    assert direct.config.model_dump() == expected


def test_dyn_gtn_wrapper_warns_then_refuses_without_a_gtn_law(mock_deps):
    """``Sim_Dyn_GTN`` arguments carry no GTN law, so the wrapper and ``from_legacy`` refuse."""
    kwargs = {**_MESH_KWARGS, "steps": 100}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="Sim_Dyn_GTN cannot be converted"):
            Sim_Dyn_GTN(**kwargs)

    dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
    assert len(dep_warnings) == 1
    assert "Sim_Dyn_GTN" in str(dep_warnings[0].message)
    with pytest.raises(ValueError, match="requires one"):
        UnifiedSimManager.from_legacy("Sim_Dyn_GTN", **kwargs)


def test_run_delegates_to_strategy_execute(mock_deps):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        mgr = Sim_QS_Mech(**_MESH_KWARGS, steps=10)
    assert mgr.strategy is mock_deps["strategy"]
    assert mgr.components is mock_deps["components"]
    mgr.run()
    mock_deps["strategy"].execute.assert_called_once()


def test_wrappers_are_exported_from_sim_managers():
    import tifem.Sim_managers as sim_managers

    for cls in [*(c for c, _ in WRAPPERS), Sim_Dyn_GTN]:
        assert getattr(sim_managers, cls.__name__) is cls
    assert sim_managers.UnifiedSimManager is UnifiedSimManager
