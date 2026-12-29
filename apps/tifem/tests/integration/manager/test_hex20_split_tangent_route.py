"""Tangent assembly selected for an ordinary HEX20 total-Lagrangian configuration.

``ElementFactory`` gives these runs 8 stiffness points. The selection tests build the manager on
the test backend, then build its operators again under the CUDA rule with no override, so the
factory itself must select the split form and allocate its workspace. Nothing compiles there.
One run then checks that the split form reaches the element loop's solution.
"""

import numpy as np
import pytest
import taichi as ti
from _helpers import hw_tangent as hw

from ticonstit import _nw_engine
from tifem.FE_integrators import _native_stiffness
from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.factories.operator_factory import FEOperatorFactory
from tifem.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

NELM = 3


@pytest.fixture(autouse=True)
def _restore_overrides():
    path = _nw_engine.set_path_override(None)
    form = _native_stiffness.set_form_override(None)
    yield
    _nw_engine.set_path_override(path)
    _native_stiffness.set_form_override(form)


class _FakeEngine:
    CAPABILITIES_VERSION = 47

    def supports(self, operation, **query):
        return True


def _elastic_card(material_id, young):
    return {
        "id": material_id,
        "regions": [material_id],
        "type": "Elastic",
        "Elastic": {"E": young, "nu": 0.3, "rho": 7850.0},
    }


def _manager(directory, cards, *, element_type="hex20", dirichlet=None, **settings):
    """Manager of a clamped column of three elements, dealt to ``cards`` in turn."""
    meshio = pytest.importorskip("meshio")
    directory.mkdir()
    path = directory / "column.inp"
    if element_type == "hex20":
        mesh = meshio.read(hw.write_hex20_column(path, NELM))
        owner = np.arange(NELM) % len(cards)
        mesh.cell_sets = {
            str(card["id"]): [np.flatnonzero(owner == slot)] for slot, card in enumerate(cards)
        }
        meshio.write(path, mesh, file_format="abaqus")
    else:
        hw.write_hex8_cube(path, 2)
    formulation = settings.pop("formulation", "total_lagrangian")
    settings.setdefault("tl_tangent", "symmetric")
    raw = hw.raw_config(
        path,
        directory / "out",
        element_type=element_type,
        materials=cards,
        dirichlet=dirichlet,
        **settings,
    )
    raw["physics"]["mechanics"]["formulation"] = formulation
    return UnifiedSimManager(config=SimConfig(**raw))


def _split_workspace(sim):
    return getattr(getattr(sim, "_execution_storage", None), "_split", None)


def _rebuild_on_cuda(manager, monkeypatch):
    """The factory's integrators under the CUDA rule, with the engine's columns available."""
    sim = manager.components.fe_operators["mechanical"].sim
    if _split_workspace(sim) is not None:
        # A CUDA run with a capable engine has already allocated through the same hook.
        assert _nw_engine.current_arch_name() == "cuda"
        sim._execution_storage._split = None
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: "cuda")
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine())
    operator = FEOperatorFactory.create(manager.config, sim)["mechanical"]
    owners = getattr(operator, "group_operators", (operator,))
    return sim, [owner.integrator for owner in owners]


@pytest.mark.parametrize(
    ("cards", "tl_tangent", "pk1"),
    [
        pytest.param([_elastic_card(0, 2.0e11)], "symmetric", False, id="elastic"),
        pytest.param(
            [_elastic_card(0, 2.0e11), _elastic_card(7, 1.0e11)],
            "symmetric",
            False,
            id="elastic-two-cards",
        ),
        pytest.param([hw.power_law_card(0)], "symmetric", False, id="plastic"),
        pytest.param([hw.power_law_card(0)], "consistent", True, id="plastic-consistent"),
        pytest.param(
            [hw.power_law_card(0), hw.power_law_card(7, sigma0=600.0e6)],
            "consistent",
            True,
            id="plastic-consistent-two-cards",
        ),
    ],
)
def test_configured_hex20_run_selects_the_split_form(tmp_path, monkeypatch, cards, tl_tangent, pk1):
    manager = _manager(tmp_path / "model", cards, tl_tangent=tl_tangent)
    assert (manager.element.nverts, manager.element.nGP) == (20, 8)
    sim, integrators = _rebuild_on_cuda(manager, monkeypatch)
    assert len(integrators) == len(cards)
    for integrator in integrators:
        assert integrator._tl_tangent_is_pk1() is pk1
        assert integrator._tl_split_route()
    workspace = _split_workspace(sim)
    assert (workspace.rows, workspace.nverts, workspace.ngp) == (NELM, 20, 8)
    # Every group looks up the workspace the factory allocated.
    assert all(integrator._split_workspace() is workspace for integrator in integrators)
    # The reference path override still selects the element loop.
    _nw_engine.set_path_override(_nw_engine.REFERENCE)
    assert not any(integrator._tl_split_route() for integrator in integrators)


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param({"formulation": "small_strain"}, id="small-strain"),
        pytest.param({"element_type": "hex8"}, id="hex8"),
    ],
)
def test_other_configurations_keep_the_element_loop(tmp_path, monkeypatch, settings):
    manager = _manager(tmp_path / "model", [_elastic_card(0, 2.0e11)], **settings)
    sim, integrators = _rebuild_on_cuda(manager, monkeypatch)
    assert not any(integrator._tl_split_route() for integrator in integrators)
    assert _split_workspace(sim) is None


def test_split_run_reaches_the_element_loop_solution(tmp_path, monkeypatch):
    """Two elastic cards at 5 % stretch, one element per pass, against the element loop.

    On CUDA with a capable engine the split run uses no override. Elsewhere it is forced.
    """
    cards = [_elastic_card(0, 2.0e11), _elastic_card(7, 1.0e11)]
    monkeypatch.setattr(_native_stiffness, "SPLIT_BATCH", 1)
    selected = _native_stiffness.split_assembly(_native_stiffness.STIFFNESS_COLUMN, ti.f64, 20, 8)
    solutions = {}
    for form in (_native_stiffness.LOOP, _native_stiffness.SPLIT):
        forced = None if selected and form == _native_stiffness.SPLIT else form
        _native_stiffness.set_form_override(forced)
        directory = tmp_path / form
        mesh_height = _column_height(tmp_path / f"{form}_height.inp")
        dirichlet = [
            {
                "field": "displacement",
                "region": "bottom",
                "components": ["x", "y", "z"],
                "value": 0.0,
            },
            {
                "field": "displacement",
                "region": "top",
                "components": ["z"],
                "value": 0.05 * mesh_height,
            },
        ]
        manager = _manager(directory, cards, dirichlet=dirichlet)
        operator = manager.components.fe_operators["mechanical"]
        splits = [sub.integrator._tl_split_route() for sub in operator.group_operators]
        assert splits == [form == _native_stiffness.SPLIT] * 2
        monkeypatch.setattr(manager.strategy.output_manager, "should_write", lambda *_: False)
        manager.run()
        solutions[form] = manager.Displacement.to_numpy()
    loop, split = solutions[_native_stiffness.LOOP], solutions[_native_stiffness.SPLIT]
    assert np.abs(loop[:, 0]).max() > 1e-3 * np.abs(loop).max()  # lateral contraction
    # Both runs stop at a relative residual of 1e-10; the tangent changes only the path there.
    np.testing.assert_allclose(split, loop, rtol=0.0, atol=1e-8 * np.abs(loop).max())


def _column_height(path):
    import meshio

    z = meshio.read(hw.write_hex20_column(path, NELM)).points[:, 2]
    return float(np.ptp(z))
