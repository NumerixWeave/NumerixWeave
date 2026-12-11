"""``ComponentFactory.build``: DomainManager, per-material moduli, density and thermal wiring.

After materials it builds the DomainManager in call order, attaches ``K/mu/rho_by_mat`` +
``mat_id_ti`` that PF kernels index per element, resolves density/specific heat through
``Physical`` (failing loud for dynamic runs without one) and refuses a thermal run whose
material lacks a Thermal block.
"""

from __future__ import annotations

import gc
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import taichi as ti

from tifem.bc_loads import BCContext
from tifem.Mesh.DomainManager import DomainManager
from tifem.Sim_managers.config.loader import ConfigError
from tifem.Sim_managers.config.schema import (
    ElasticParams,
    MaterialConfig,
    NeoHookeanParams,
    PhysicalParams,
    ThermalMaterialParams,
)
from tifem.Sim_managers.factories import component_factory as cf
from tifem.Sim_managers.factories.material_factory import _material_config_to_dict

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


@pytest.fixture(autouse=True)
def _fresh_taichi():
    """Every test starts with a clean Taichi runtime.

    ``DomainManager`` allocates Taichi fields during ``build_domains``; a
    pre-existing runtime from another test module can leak domain kernels
    and cause cross-test pollution.
    """
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)


# ---------------------------------------------------------------------------
# Mesh fixture helpers — light-weight SimpleNamespace mesh that honours the
# full contract needed by mat_phys_id_builder + DomainManager.
# ---------------------------------------------------------------------------


def _make_mesh(cell_sets_per_type: dict[str, dict[int, list[int]]]):
    """Build a SimpleNamespace mesh carrying the subset of the MeshClass_base
    contract that the DomainManager build exercises.

    The returned mesh:
      * exposes ``NELM``, ``el_type_names``, ``El_dict`` — consumed by
        ``mat_phys_id_builder.build``.
      * exposes ``get_connectivity_per_type``, ``get_etype_id_array``,
        ``compute_centroids``, ``Nnodes`` — consumed by
        ``MeshClass_base.build_domain_manager`` to construct ``DomainManager``.
      * exposes a ``build_domain_manager(mat_id, phys_id)`` method with the
        same semantics as the real one.
    """
    el_type_names = list(cell_sets_per_type.keys())
    El_dict: dict[str, dict] = {}
    offset = 0
    nelm = 0
    for et in el_type_names:
        cs = cell_sets_per_type[et]
        all_local: list[int] = []
        for indices in cs.values():
            all_local.extend(indices)
        num_els = max(all_local) + 1 if all_local else 0
        # Minimal connectivity matrix — DomainManager only inspects the shape
        # while building domain ranges; vertex values are not dereferenced
        # when the mesh has a single node (``Nnodes=1``) and ``enable_*=False``.
        nverts = 8
        connectivity = np.zeros((num_els, nverts), dtype=np.int32)
        El_dict[et] = {
            "num_els": num_els,
            "global_offset": offset,
            "cell_sets": {region_id: list(idxs) for region_id, idxs in cs.items()},
            "connectivity": connectivity,
            "el_nverts": nverts,
        }
        offset += num_els
        nelm += num_els

    mesh = SimpleNamespace(
        NELM=nelm,
        Nnodes=1,
        el_type_names=el_type_names,
        El_dict=El_dict,
        domain_manager=None,
    )

    # Build the auxiliary arrays DomainManager needs.
    etype_name_to_id = {name: i for i, name in enumerate(el_type_names)}
    etype_id = np.empty(nelm, dtype=np.int32)
    conn_per_type: dict[int, np.ndarray] = {}
    for et in el_type_names:
        entry = El_dict[et]
        off = entry["global_offset"]
        n = entry["num_els"]
        etype_id[off : off + n] = etype_name_to_id[et]
        conn_per_type[etype_name_to_id[et]] = entry["connectivity"]

    def get_connectivity_per_type():
        return conn_per_type

    def get_etype_id_array():
        return etype_id.copy()

    def compute_centroids():
        return np.zeros((nelm, 3), dtype=np.float64)

    def build_domain_manager(mat_id_array, phys_id_array, **kwargs):
        dm = DomainManager(
            conn_per_type=get_connectivity_per_type(),
            etype_id=get_etype_id_array(),
            mat_id=mat_id_array,
            phys_id=phys_id_array,
            centroids=compute_centroids(),
            nnodes=mesh.Nnodes,
            enable_permutation=kwargs.pop("enable_permutation", False),
            enable_morton_sort=kwargs.pop("enable_morton_sort", False),
            **kwargs,
        )
        dm.build_domains()
        dm.validate_all()
        mesh.domain_manager = dm
        return dm

    mesh.get_connectivity_per_type = get_connectivity_per_type
    mesh.get_etype_id_array = get_etype_id_array
    mesh.compute_centroids = compute_centroids
    mesh.build_domain_manager = build_domain_manager
    return mesh


def _make_mat(mat_index: int, regions: list[int], *, has_plastic=False, has_pff=False):
    """Minimal ``MaterialConfig``-shaped namespace for ``mat_phys_id_builder``."""
    return SimpleNamespace(
        id=mat_index,
        regions=regions,
        Plastic=SimpleNamespace() if has_plastic else None,
        PF_model=SimpleNamespace() if has_pff else None,
        Thermal=None,
    )


def _make_config(materials: list):
    config = MagicMock()
    config.optimization.ti_type = "f64"
    config.materials = materials
    # Explicitly disable thermal physics so ComponentFactory skips the
    # ThermalBase branch (which would otherwise require every material to
    # carry an Elastic.rho and a Thermal block).
    config.physics.thermal = None
    # Not a composite-boxel run: an auto-created mock attribute would read as a
    # composite_boxel block and send the build into the geometry-file checks.
    config.composite_boxel = None
    return config


# ---------------------------------------------------------------------------
# Downstream-factory stubs: replace Solver / Operator / BC factories with
# sentinels so the test isolates the DomainManager wiring step from the rest
# of the build graph.
# ---------------------------------------------------------------------------


def _patch_downstream_factories():
    """Context-manager stack of the patches that stub out step 4/5/6/7.

    Returned as a tuple of ``unittest.mock.patch`` objects so tests can
    enter them via ``with ExitStack``. Each downstream factory is replaced
    by a ``MagicMock`` — the operators dict is a real dict so the
    ``op.bc_context = bc_context`` wiring loop (step 7) still executes
    without raising.
    """
    mech_op = SimpleNamespace(bc_context=None)
    operators = {"mechanical": mech_op}
    return [
        patch(
            "tifem.Sim_managers.factories.solver_factory.SolverFactory.create",
            return_value=MagicMock(name="solvers"),
        ),
        patch(
            "tifem.Sim_managers.factories.operator_factory.FEOperatorFactory.create",
            return_value=operators,
        ),
        patch(
            "tifem.Sim_managers.factories.bc_factory.BCContextFactory.create",
            return_value=(BCContext(), []),
        ),
        patch(
            "tifem.Sim_managers.factories.material_factory.MaterialFactory.create",
            return_value={0: MagicMock(name="mat0"), 1: MagicMock(name="mat1")},
        ),
        patch(
            "tifem.Sim_managers.factories.element_factory.ElementFactory.create",
            return_value=MagicMock(name="element"),
        ),
        patch(
            "tifem.Sim_managers.factories.component_factory._populate_constit_param_fields",
        ),
    ]


# ===========================================================================
# TestComponentFactoryBuildsDomainManager
# ===========================================================================


class TestComponentFactoryBuildsDomainManager:
    """ComponentFactory validates domain ownership before constructing material objects."""

    def test_two_material_elastic_sim_domain_manager_populated(self):
        """2-material elastic sim end-to-end."""
        from tifem.Sim_managers.factories.component_factory import ComponentFactory

        mesh = _make_mesh({"hexahedron": {1: [0, 1], 2: [2, 3]}})
        mat0 = _make_mat(0, regions=[1])
        mat1 = _make_mat(1, regions=[2])
        config = _make_config([mat0, mat1])
        sim = SimpleNamespace(Nnodes=1, NELM=4, ndof_damage=None)

        patches = _patch_downstream_factories()
        for p in patches:
            p.start()
        try:
            ComponentFactory.build(config, sim, mesh=mesh)
        finally:
            for p in patches:
                p.stop()

        assert sim.domain_manager is not None, "sim.domain_manager was not assigned"
        assert isinstance(sim.domain_manager, DomainManager)
        # Both materials are elastic-only and share etype=hex → expect 2
        # distinct domains because mat_id differs.
        assert len(sim.domain_manager.domains) == 2, (
            f"Expected 2 domains (one per material x etype), got "
            f"{len(sim.domain_manager.domains)}: {sim.domain_manager.domains!r}"
        )
        # sim.domain_manager must be the same instance mesh.build_domain_manager
        # assigned to mesh.domain_manager — no accidental copy.
        assert sim.domain_manager is mesh.domain_manager

    def test_single_material_sim_domain_manager_populated(self):
        """single-material sim is regression-safe."""
        from tifem.Sim_managers.factories.component_factory import ComponentFactory

        mesh = _make_mesh({"hexahedron": {1: [0, 1, 2, 3]}})
        mat0 = _make_mat(0, regions=[1])
        config = _make_config([mat0])
        sim = SimpleNamespace(Nnodes=1, NELM=4, ndof_damage=None)

        # Single-material path uses a {0: mat} dict (one entry) for
        # MaterialFactory's return value; override the default 2-entry stub.
        patches = _patch_downstream_factories()
        patches[3] = patch(
            "tifem.Sim_managers.factories.material_factory.MaterialFactory.create",
            return_value={0: MagicMock(name="mat0")},
        )
        for p in patches:
            p.start()
        try:
            ComponentFactory.build(config, sim, mesh=mesh)
        finally:
            for p in patches:
                p.stop()

        assert sim.domain_manager is not None
        assert len(sim.domain_manager.domains) == 1, (
            f"Single-material sim should produce 1 domain, got {len(sim.domain_manager.domains)}"
        )

    def test_backward_compat_constit_materials_still_wired(self):
        """Legacy ``sim.Constit`` / ``sim._materials`` stay populated."""
        from tifem.Sim_managers.factories.component_factory import ComponentFactory

        mesh = _make_mesh({"hexahedron": {1: [0, 1], 2: [2, 3]}})
        mat0 = _make_mat(0, regions=[1])
        mat1 = _make_mat(1, regions=[2])
        config = _make_config([mat0, mat1])
        sim = SimpleNamespace(Nnodes=1, NELM=4, ndof_damage=None)

        patches = _patch_downstream_factories()
        for p in patches:
            p.start()
        try:
            ComponentFactory.build(config, sim, mesh=mesh)
        finally:
            for p in patches:
                p.stop()

        assert sim.Constit is not None, "sim.Constit was not wired"
        assert hasattr(sim, "_materials"), "sim._materials was not wired"
        assert len(sim._materials) == 2, (
            f"sim._materials should carry both materials, got {sim._materials!r}"
        )
        # sim.domain_manager was also populated alongside legacy wiring.
        assert sim.domain_manager is not None

    def test_domain_refusal_precedes_material_construction(self):
        from tifem.Sim_managers.factories.component_factory import ComponentFactory

        mesh = _make_mesh({"hexahedron": {1: [0, 1]}})
        config = _make_config([_make_mat(7, regions=[1])])
        sim = SimpleNamespace(Nnodes=1, NELM=2, ndof_damage=None)
        with (
            patch("tifem.Sim_managers.factories.element_factory.ElementFactory.create"),
            patch("tifem.Sim_managers.factories.material_factory.MaterialFactory.create") as build,
            patch(
                "tifem.Sim_managers.config.material_traits.validate_domain_material_routes",
                side_effect=NotImplementedError("material ID 7 in domain 0: unsupported channels"),
            ),
            pytest.raises(RuntimeError, match="material ID 7 in domain 0"),
        ):
            ComponentFactory.build(config, sim, mesh=mesh)
        build.assert_not_called()

    def test_call_order_correct(self):
        """Correct call sequence in ``ComponentFactory.build``."""
        from tifem.Sim_managers.factories.component_factory import ComponentFactory

        mesh = _make_mesh({"hexahedron": {1: [0, 1], 2: [2, 3]}})
        mat0 = _make_mat(0, regions=[1])
        mat1 = _make_mat(1, regions=[2])
        config = _make_config([mat0, mat1])
        sim = SimpleNamespace(Nnodes=1, NELM=4, ndof_damage=None)

        calls: list[str] = []

        # Wrap mesh.build_domain_manager so we can record when it fires
        # relative to the downstream factories.
        real_build_dm = mesh.build_domain_manager

        def recording_build_dm(mat_id_array, phys_id_array, **kwargs):
            calls.append("mesh.build_domain_manager")
            return real_build_dm(mat_id_array, phys_id_array, **kwargs)

        mesh.build_domain_manager = recording_build_dm

        mat_factory_stub = MagicMock(return_value={0: MagicMock(), 1: MagicMock()})
        mat_factory_stub.side_effect = lambda *a, **kw: (
            calls.append("MaterialFactory.create") or {0: MagicMock(), 1: MagicMock()}
        )

        # Capture the real ``build`` BEFORE the patch replaces it, so the
        # recording wrapper can delegate without falling into its own
        # patched binding (otherwise infinite recursion).
        from tifem.Sim_managers.allocation import (
            mat_phys_id_builder as _mpib_module,
        )

        _real_mpib_build = _mpib_module.build

        def _build_mat_phys_ids_wrapper(cfg, ms):
            calls.append("mat_phys_id_builder.build")
            return _real_mpib_build(cfg, ms)

        solver_stub = MagicMock()
        solver_stub.side_effect = lambda *a, **kw: (
            calls.append("SolverFactory.create") or MagicMock()
        )
        operator_stub = MagicMock()
        operator_stub.side_effect = lambda *a, **kw: (
            calls.append("FEOperatorFactory.create")
            or {"mechanical": SimpleNamespace(bc_context=None)}
        )
        bc_stub = MagicMock()
        bc_stub.side_effect = lambda *a, **kw: (
            calls.append("BCContextFactory.create") or (BCContext(), [])
        )

        with (
            patch(
                "tifem.Sim_managers.factories.element_factory.ElementFactory.create",
                return_value=MagicMock(),
            ),
            patch(
                "tifem.Sim_managers.factories.material_factory.MaterialFactory.create",
                mat_factory_stub,
            ),
            patch(
                "tifem.Sim_managers.allocation.mat_phys_id_builder.build",
                _build_mat_phys_ids_wrapper,
            ),
            patch(
                "tifem.Sim_managers.factories.solver_factory.SolverFactory.create",
                solver_stub,
            ),
            patch(
                "tifem.Sim_managers.factories.operator_factory.FEOperatorFactory.create",
                operator_stub,
            ),
            patch(
                "tifem.Sim_managers.factories.bc_factory.BCContextFactory.create",
                bc_stub,
            ),
            patch(
                "tifem.Sim_managers.factories.component_factory._populate_constit_param_fields",
            ),
        ):
            ComponentFactory.build(config, sim, mesh=mesh)

        # Assert strict relative order of the steps we care about. Other
        # calls (ElementFactory) may appear earlier; we only validate the
        # DomainManager → materials → downstream ordering.
        def idx(name: str) -> int:
            assert name in calls, f"{name} was never invoked; calls={calls!r}"
            return calls.index(name)

        assert idx("mesh.build_domain_manager") < idx("MaterialFactory.create")
        assert idx("mat_phys_id_builder.build") < idx("mesh.build_domain_manager")
        assert idx("mesh.build_domain_manager") < idx("FEOperatorFactory.create")
        assert idx("FEOperatorFactory.create") < idx("BCContextFactory.create")
        # SolverFactory runs after DomainManager but its placement relative to
        # FEOperatorFactory is fixed in the factory — guard that too.
        assert idx("mesh.build_domain_manager") < idx("SolverFactory.create")
        assert idx("SolverFactory.create") < idx("FEOperatorFactory.create")


def _make_mesh_pfmat(cell_sets_per_type: dict[str, dict[int, list[int]]]):
    """Build a SimpleNamespace mesh satisfying the contract consumed by
    ``mat_phys_id_builder.build`` + ``mesh.build_domain_manager``.
    """
    el_type_names = list(cell_sets_per_type.keys())
    El_dict: dict[str, dict] = {}
    offset = 0
    nelm = 0
    for et in el_type_names:
        cs = cell_sets_per_type[et]
        all_local: list[int] = []
        for indices in cs.values():
            all_local.extend(indices)
        num_els = max(all_local) + 1 if all_local else 0
        nverts = 8
        connectivity = np.zeros((num_els, nverts), dtype=np.int32)
        El_dict[et] = {
            "num_els": num_els,
            "global_offset": offset,
            "cell_sets": {region_id: list(idxs) for region_id, idxs in cs.items()},
            "connectivity": connectivity,
            "el_nverts": nverts,
        }
        offset += num_els
        nelm += num_els

    mesh = SimpleNamespace(
        NELM=nelm,
        Nnodes=1,
        el_type_names=el_type_names,
        El_dict=El_dict,
        domain_manager=None,
    )

    etype_name_to_id = {name: i for i, name in enumerate(el_type_names)}
    etype_id = np.empty(nelm, dtype=np.int32)
    conn_per_type: dict[int, np.ndarray] = {}
    for et in el_type_names:
        entry = El_dict[et]
        off = entry["global_offset"]
        n = entry["num_els"]
        etype_id[off : off + n] = etype_name_to_id[et]
        conn_per_type[etype_name_to_id[et]] = entry["connectivity"]

    def get_connectivity_per_type():
        return conn_per_type

    def get_etype_id_array():
        return etype_id.copy()

    def compute_centroids():
        return np.zeros((nelm, 3), dtype=np.float64)

    def build_domain_manager(mat_id_array, phys_id_array, **kwargs):
        # We intentionally disable permutation so that the ``mat_id_ti``
        # field (built in ORIGINAL element order by
        # ``ComponentFactory._populate_per_material_elastic_fields``) lines
        # up deterministically with the caller's expectation of which
        # element index holds which material.
        dm = DomainManager(
            conn_per_type=get_connectivity_per_type(),
            etype_id=get_etype_id_array(),
            mat_id=mat_id_array,
            phys_id=phys_id_array,
            centroids=compute_centroids(),
            nnodes=mesh.Nnodes,
            enable_permutation=kwargs.pop("enable_permutation", False),
            enable_morton_sort=kwargs.pop("enable_morton_sort", False),
            **kwargs,
        )
        dm.build_domains()
        dm.validate_all()
        mesh.domain_manager = dm
        return dm

    mesh.get_connectivity_per_type = get_connectivity_per_type
    mesh.get_etype_id_array = get_etype_id_array
    mesh.compute_centroids = compute_centroids
    mesh.build_domain_manager = build_domain_manager
    return mesh


def _make_mat_ns(mat_index: int, regions: list[int], *, has_pf: bool = False):
    """Minimal MaterialConfig-shaped namespace for ``mat_phys_id_builder``.

    We don't need the full pydantic schema here — the builder only reads
    ``.id``, ``.regions``, ``.Plastic``, ``.PF_model``.
    """
    return SimpleNamespace(
        id=mat_index,
        regions=regions,
        Plastic=None,
        PF_model=SimpleNamespace() if has_pf else None,
        Thermal=None,
    )


def _constit_with_moduli(K: float, mu: float, rho: float):
    """Build a minimal constit object exposing ``.StressModel.elastic.K/.mu/.rho``.

    The real factory (``MaterialFactory.create`` → ``Mat_Obj_builder.
    build_material_objects`` → ``SM_factory.StressModel``) produces objects
    with exactly this dotted path — see
    ``thirdparty/ticonstit/src/ticonstit/Stress_models/ElasticIsotropic.py``
    lines 46-47. The SimpleNamespace stand-in lets us validate the
    ComponentFactory wiring without spinning up all of ticonstit.
    """
    return SimpleNamespace(
        StressModel=SimpleNamespace(
            elastic=SimpleNamespace(K=float(K), mu=float(mu), rho=float(rho))
        )
    )


def _make_config_pfmat(materials: list):
    config = MagicMock()
    config.optimization.ti_type = "f64"
    config.materials = materials
    # Disable thermal physics so ComponentFactory skips ThermalBase.
    config.physics.thermal = None
    config.composite_boxel = None
    return config


def _patch_downstream_factories_pfmat(materials_dict: dict[int, object]):
    """Stub out step 4/5/6/7 factories so the test isolates the lookup wiring.

    ``materials_dict`` must be keyed by MaterialConfig.id (matching the real
    ``MaterialFactory.create`` contract) and carry objects that expose
    ``.StressModel.elastic.K`` / ``.StressModel.elastic.mu`` /
    ``.StressModel.elastic.rho``.
    """
    operators = {"mechanical": SimpleNamespace(bc_context=None)}
    return [
        patch(
            "tifem.Sim_managers.factories.solver_factory.SolverFactory.create",
            return_value=MagicMock(name="solvers"),
        ),
        patch(
            "tifem.Sim_managers.factories.operator_factory.FEOperatorFactory.create",
            return_value=operators,
        ),
        patch(
            "tifem.Sim_managers.factories.bc_factory.BCContextFactory.create",
            return_value=(BCContext(), []),
        ),
        patch(
            "tifem.Sim_managers.factories.material_factory.MaterialFactory.create",
            return_value=materials_dict,
        ),
        patch(
            "tifem.Sim_managers.factories.element_factory.ElementFactory.create",
            return_value=MagicMock(name="element"),
        ),
        patch(
            "tifem.Sim_managers.factories.component_factory._populate_constit_param_fields",
        ),
    ]


@ti.data_oriented
class _PerElementModuliReader:
    """Minimal Taichi-accessible object that fires a kernel reading
    ``sim.K_by_mat[sim.mat_id_ti[e]]``, ``sim.mu_by_mat[...]``, and
    ``sim.rho_by_mat[...]`` for every element ``e`` into output fields.

    Mirrors the lookup in ``_pf_base.PF_R`` / ``_pf_base.PF_K``.
    """

    def __init__(self, sim):
        self.Sim = sim
        self.nelm = int(sim.domain_manager.NELM)
        self.K_out = ti.field(ti.f64, shape=self.nelm)
        self.mu_out = ti.field(ti.f64, shape=self.nelm)
        self.rho_out = ti.field(ti.f64, shape=self.nelm)
        self.mat_out = ti.field(ti.i32, shape=self.nelm)

    @ti.kernel
    def read(self):
        for element in ti.ndrange(self.nelm):
            mid = self.Sim.mat_id_ti[element]
            self.mat_out[element] = mid
            self.K_out[element] = self.Sim.K_by_mat[mid]
            self.mu_out[element] = self.Sim.mu_by_mat[mid]
            self.rho_out[element] = self.Sim.rho_by_mat[mid]


def _build_sim_with_per_material_fields(
    *,
    region_map: dict[str, dict[int, list[int]]],
    material_specs: list[tuple[int, list[int], bool, float, float, float]],
):
    """Construct a ``sim`` via ``ComponentFactory.build`` with per-material fields.

    Parameters
    ----------
    region_map
        ``{el_type: {region_id: [local_elem_indices]}}`` — drives mesh
        construction and ``cell_sets``.
    material_specs
        List of ``(mat_id, regions, has_pf, K, mu, rho)`` tuples. One entry per
        material. ``mat_id`` matches ``MaterialConfig.id``; ``regions``
        drives ``mat_phys_id_builder.build``; ``K``/``mu``/``rho`` are the elastic
        properties the simulated constitutive object exposes.

    Returns
    -------
    (sim, mesh, reader)
        ``sim`` with ``K_by_mat`` / ``mu_by_mat`` / ``rho_by_mat`` /
        ``mat_id_ti`` attached,
        the constructed ``mesh`` (contains ``domain_manager``), and a
        ``_PerElementModuliReader`` ready to run.
    """
    from tifem.Sim_managers.factories.component_factory import ComponentFactory

    mesh = _make_mesh_pfmat(region_map)
    materials_ns = [
        _make_mat_ns(mid, regions, has_pf=has_pf)
        for (mid, regions, has_pf, _K, _mu, _rho) in material_specs
    ]
    config = _make_config_pfmat(materials_ns)
    materials_dict = {
        mid: _constit_with_moduli(K, mu, rho)
        for (mid, _regions, _has_pf, K, mu, rho) in material_specs
    }

    sim = SimpleNamespace(Nnodes=1, NELM=mesh.NELM, ndof_damage=None)

    patches = _patch_downstream_factories_pfmat(materials_dict)
    for p in patches:
        p.start()
    try:
        ComponentFactory.build(config, sim, mesh=mesh)
    finally:
        for p in patches:
            p.stop()

    assert hasattr(sim, "K_by_mat"), "ComponentFactory must attach sim.K_by_mat"
    assert hasattr(sim, "mu_by_mat"), "ComponentFactory must attach sim.mu_by_mat"
    assert hasattr(sim, "rho_by_mat"), "ComponentFactory must attach sim.rho_by_mat"
    assert hasattr(sim, "mat_id_ti"), "ComponentFactory must attach sim.mat_id_ti"

    reader = _PerElementModuliReader(sim)
    return sim, mesh, reader


class TestPerMaterialModuliFields:
    """Per-material PF moduli dispatch and multi-material PF config acceptance."""

    def test_two_materials_with_pf_dispatches_per_material(self):
        """per-element elastic moduli dispatch via the per-material Taichi fields."""
        # Numerically distinct stiff / soft materials.
        #   Stiff: E = 420000, nu = 0.3 → K = 350000, mu ≈ 161538.46
        #   Soft:  E = 100000, nu = 0.3 → K ≈ 83333.33, mu ≈ 38461.54
        K_stiff, mu_stiff = 350_000.0, 420_000.0 / (2.0 * (1.0 + 0.3))
        K_soft, mu_soft = (
            100_000.0 / (3.0 * (1.0 - 2.0 * 0.3)),
            100_000.0 / (2.0 * (1.0 + 0.3)),
        )

        # -- Single-material stiff-only (reference run #1) --
        _sim_stiff, _mesh_stiff, reader_stiff = _build_sim_with_per_material_fields(
            region_map={"hexahedron": {1: [0, 1, 2, 3]}},
            material_specs=[(0, [1], True, K_stiff, mu_stiff, 7800.0)],
        )
        reader_stiff.read()
        K_stiff_vec = reader_stiff.K_out.to_numpy()
        mu_stiff_vec = reader_stiff.mu_out.to_numpy()
        rho_stiff_vec = reader_stiff.rho_out.to_numpy()
        assert np.allclose(K_stiff_vec, K_stiff), (
            f"Stiff-only run: every element should see K={K_stiff}, got {K_stiff_vec}"
        )
        assert np.allclose(mu_stiff_vec, mu_stiff)
        assert np.allclose(rho_stiff_vec, 7800.0)

        # Re-init taichi between sims (each sim allocates its own fields).
        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)

        # -- Single-material soft-only (reference run #2) --
        _sim_soft, _mesh_soft, reader_soft = _build_sim_with_per_material_fields(
            region_map={"hexahedron": {1: [0, 1, 2, 3]}},
            material_specs=[(0, [1], True, K_soft, mu_soft, 5000.0)],
        )
        reader_soft.read()
        K_soft_vec = reader_soft.K_out.to_numpy()
        mu_soft_vec = reader_soft.mu_out.to_numpy()
        rho_soft_vec = reader_soft.rho_out.to_numpy()
        assert np.allclose(K_soft_vec, K_soft)
        assert np.allclose(mu_soft_vec, mu_soft)
        assert np.allclose(rho_soft_vec, 5000.0)

        # Stiff vs soft must be distinguishable (otherwise the per-material
        # contrast has collapsed and the test is not verifying anything).
        assert not np.allclose(K_stiff_vec, K_soft_vec)
        assert not np.allclose(mu_stiff_vec, mu_soft_vec)

        # Re-init for the mixed sim.
        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)

        # -- Mixed 2-material (stiff in region 1, soft in region 2) --
        # Elements [0, 1] → region 1 → stiff (mat_idx 0)
        # Elements [2, 3] → region 2 → soft  (mat_idx 1)
        _sim_mixed, _mesh_mixed, reader_mixed = _build_sim_with_per_material_fields(
            region_map={"hexahedron": {1: [0, 1], 2: [2, 3]}},
            material_specs=[
                (0, [1], True, K_stiff, mu_stiff, 7800.0),
                (1, [2], True, K_soft, mu_soft, 5000.0),
            ],
        )
        reader_mixed.read()
        K_mixed = reader_mixed.K_out.to_numpy()
        mu_mixed = reader_mixed.mu_out.to_numpy()
        rho_mixed = reader_mixed.rho_out.to_numpy()
        mat_mixed = reader_mixed.mat_out.to_numpy()

        # Region 1 elements pick up the stiff moduli; region 2 the soft.
        assert np.allclose(K_mixed[[0, 1]], K_stiff), (
            f"Mixed-sim region-1 elements should see K_stiff={K_stiff}, got {K_mixed[[0, 1]]}"
        )
        assert np.allclose(K_mixed[[2, 3]], K_soft), (
            f"Mixed-sim region-2 elements should see K_soft={K_soft}, got {K_mixed[[2, 3]]}"
        )
        assert np.allclose(mu_mixed[[0, 1]], mu_stiff)
        assert np.allclose(mu_mixed[[2, 3]], mu_soft)
        assert np.allclose(rho_mixed[[0, 1]], 7800.0)
        assert np.allclose(rho_mixed[[2, 3]], 5000.0)

        # mat_id_ti reports list-indices (0 = stiff, 1 = soft) — same
        # convention that ``mat_phys_id_builder.build`` writes.
        assert (mat_mixed[[0, 1]] == 0).all(), (
            f"Region-1 elements should have mat_id=0 (stiff), got {mat_mixed[[0, 1]]}"
        )
        assert (mat_mixed[[2, 3]] == 1).all(), (
            f"Region-2 elements should have mat_id=1 (soft), got {mat_mixed[[2, 3]]}"
        )

    def test_two_materials_with_pf_does_not_raise_config_error(self):
        """multi-material PFF configs are no longer rejected."""
        from pathlib import Path

        from tifem.Sim_managers.config.schema import (
            BCConfig,
            ElasticParams,
            MaterialConfig,
            MechanicsConfig,
            MeshConfig,
            PFModelParams,
            PFParams,
            PhysicsConfig,
            SimConfig,
            SolverConfig,
            TimeConfig,
        )

        mat0 = MaterialConfig(
            id=0,
            regions=[1],
            type="Elastic",
            Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
            PF_model=PFModelParams(
                pf_type="asb",
                params=PFParams(Gc=1.0, ell=1e-3, xi=1.0, a1=1.0, a2=0.0),
            ),
        )
        mat1 = MaterialConfig(
            id=1,
            regions=[2],
            type="Elastic",
            Elastic=ElasticParams(E=100000.0, nu=0.3, rho=5000.0),
            PF_model=None,
        )

        # Should NOT raise — the former validator is deleted.
        cfg = SimConfig(
            name="multi_pf_allowed",
            mesh=MeshConfig(file=Path("test.inp"), element_type="hex8"),
            physics=PhysicsConfig(mechanics=MechanicsConfig(enabled=True)),
            materials=[mat0, mat1],
            boundary_conditions=BCConfig(),
            solver=SolverConfig(time=TimeConfig(total=1.0, dt=0.01)),
            # the canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
            allow_pfczm_nonconvex_onset=True,
        )
        assert len(cfg.materials) == 2
        assert cfg.materials[0].PF_model is not None
        assert cfg.materials[1].PF_model is None

    def test_domain_manager_get_elastic_moduli_returns_per_element(self):
        """per-element ``(K, mu, rho)`` lookup via ``sim.K_by_mat`` / ``sim.mu_by_mat`` / ``sim.rho_by_mat`` / ``sim.mat_id_ti`` inside a Taichi kernel."""
        # Two materials with distinct E values → distinct (K, mu).
        # Mat 0: E=300000, nu=0.25 → K = 200000, mu = 120000
        K0, mu0 = 200_000.0, 120_000.0
        # Mat 1: E=150000, nu=0.2  → K = 83333.33..., mu = 62500
        K1, mu1 = 150_000.0 / (3.0 * (1.0 - 2.0 * 0.2)), 62_500.0
        assert not np.isclose(K0, K1)
        assert not np.isclose(mu0, mu1)

        sim, _mesh, reader = _build_sim_with_per_material_fields(
            region_map={"hexahedron": {1: [0, 1], 2: [2, 3]}},
            material_specs=[
                (0, [1], False, K0, mu0, 7800.0),
                (1, [2], False, K1, mu1, 5000.0),
            ],
        )

        # Field shapes
        assert sim.K_by_mat.shape == (2,)
        assert sim.mu_by_mat.shape == (2,)
        assert sim.rho_by_mat.shape == (2,)
        assert sim.mat_id_ti.shape == (_mesh.NELM,)

        # K_by_mat / mu_by_mat / rho_by_mat hold the materials in list order.
        assert np.isclose(sim.K_by_mat[0], K0)
        assert np.isclose(sim.K_by_mat[1], K1)
        assert np.isclose(sim.mu_by_mat[0], mu0)
        assert np.isclose(sim.mu_by_mat[1], mu1)
        assert np.isclose(sim.rho_by_mat[0], 7800.0)
        assert np.isclose(sim.rho_by_mat[1], 5000.0)

        # Per-element lookup through a kernel: elements in region 1 (indices
        # 0, 1) land on mat_idx 0; elements in region 2 (indices 2, 3) on
        # mat_idx 1.
        reader.read()
        K_out = reader.K_out.to_numpy()
        mu_out = reader.mu_out.to_numpy()
        rho_out = reader.rho_out.to_numpy()
        mat_out = reader.mat_out.to_numpy()

        assert (mat_out[[0, 1]] == 0).all()
        assert (mat_out[[2, 3]] == 1).all()
        assert np.allclose(K_out[[0, 1]], K0)
        assert np.allclose(K_out[[2, 3]], K1)
        assert np.allclose(mu_out[[0, 1]], mu0)
        assert np.allclose(mu_out[[2, 3]], mu1)
        assert np.allclose(rho_out[[0, 1]], 7800.0)
        assert np.allclose(rho_out[[2, 3]], 5000.0)


def _make_thermal_mat_cfg(
    *,
    mat_id: int = 0,
    k: float = 45.0,
    rho: float = 7850.0,
    Cp: float = 460.0,
) -> SimpleNamespace:
    """Material stub with a valid Thermal block."""
    thermal = SimpleNamespace(
        conductivity=k,
        specific_heat=Cp,
        thermal_expansion=0.0,
        QT_factor=0.9,
    )
    elastic = SimpleNamespace(rho=rho, E=210e9, nu=0.3)
    return SimpleNamespace(id=mat_id, Thermal=thermal, Elastic=elastic)


def _make_non_thermal_mat_cfg(*, mat_id: int = 1, rho: float = 7800.0) -> SimpleNamespace:
    """Material stub WITHOUT a Thermal block (Thermal=None)."""
    elastic = SimpleNamespace(rho=rho, E=210e9, nu=0.3)
    return SimpleNamespace(id=mat_id, Thermal=None, Elastic=elastic)


def _patch_all_factories(monkeypatch):
    """Stub every sub-factory so the test exercises only the host-side thermal wiring."""
    fake_element = object()
    fake_mesh = object()
    fake_first_mat = MagicMock(name="material_0")
    fake_materials = {0: fake_first_mat}
    fake_solvers = SimpleNamespace(preconditioner=None)
    fake_bc_context = BCContext()
    fake_operators = {"mechanical": SimpleNamespace(bc_context=None)}

    monkeypatch.setattr(
        "tifem.Sim_managers.factories.element_factory.ElementFactory.create",
        lambda mesh_cfg, physics, ti_type: fake_element,
    )
    monkeypatch.setattr(
        "tifem.Sim_managers.factories.mesh_factory.MeshFactory.create",
        lambda config: fake_mesh,
    )
    monkeypatch.setattr(
        "tifem.Sim_managers.factories.material_factory.MaterialFactory.create",
        lambda materials_cfg, ti_type: fake_materials,
    )
    monkeypatch.setattr(
        "tifem.Sim_managers.factories.solver_factory.SolverFactory.create",
        lambda *a, **kw: fake_solvers,
    )
    monkeypatch.setattr(
        "tifem.Sim_managers.factories.operator_factory.FEOperatorFactory.create",
        lambda config, sim: fake_operators,
    )
    monkeypatch.setattr(
        "tifem.Sim_managers.factories.bc_factory.BCContextFactory.create",
        lambda config, mesh, nnodes, dim, ti_type: (fake_bc_context, []),
    )


def _make_config_thermal(*, materials, thermal_enabled: bool):
    """MagicMock SimConfig stub with specified materials + physics.thermal flag."""
    config = MagicMock()
    config.optimization.ti_type = "f64"
    config.materials = materials
    if thermal_enabled:
        # A real ThermalConfig instance with enabled=True.
        config.physics.thermal = SimpleNamespace(enabled=True)
    else:
        config.physics.thermal = None
    config.composite_boxel = None
    return config


def _make_sim():
    return SimpleNamespace(Nnodes=8, NELM=1, ndof_damage=None, Constit=None)


class TestThermalBlockRequired:
    """ConfigError when thermal physics is on and a material lacks a Thermal block."""

    def test_two_materials_one_missing_thermal_raises(self, monkeypatch):
        """Two materials with thermal physics on: the one without a Thermal block raises ConfigError naming it."""
        from tifem.Sim_managers.config.loader import ConfigError
        from tifem.Sim_managers.factories import component_factory as cf

        _patch_all_factories(monkeypatch)

        mat0 = _make_thermal_mat_cfg(mat_id=0, k=45.0, rho=7850.0, Cp=460.0)
        mat1 = _make_non_thermal_mat_cfg(mat_id=1)  # missing Thermal block
        config = _make_config_thermal(materials=[mat0, mat1], thermal_enabled=True)

        with pytest.raises(ConfigError) as excinfo:
            cf.ComponentFactory.build(config, _make_sim())

        msg = str(excinfo.value)
        # Offending material index must be named explicitly.
        assert "Material 1" in msg, (
            f"ConfigError must name the offending material index; got: {msg!r}"
        )
        # Error must mention thermal physics so users know why this is fatal.
        assert "thermal" in msg.lower(), f"ConfigError must mention thermal physics; got: {msg!r}"


STEEL_RHO = 7850.0


STEEL_CP = 460.0


def _sim_with_domain(n_elem: int = 2):
    dm = SimpleNamespace(NELM=n_elem, mat_id_orig=np.zeros(n_elem, dtype=np.int64))
    return SimpleNamespace(domain_manager=dm)


def _config(materials, analysis_type: str = "quasi_static"):
    return SimpleNamespace(
        materials=materials,
        physics=SimpleNamespace(mechanics=SimpleNamespace(analysis_type=analysis_type)),
    )


def _populate(*, materials_cfg, constitutive, analysis_type="quasi_static"):
    sim = _sim_with_domain()
    cf._populate_per_material_elastic_fields(
        sim=sim,
        config=_config(materials_cfg, analysis_type),
        materials=constitutive,
        ti_type=ti.f64,
    )
    return sim


def _hyperelastic_card(*, rho: float | None) -> MaterialConfig:
    """A card with NO ``Elastic`` block -- density only reachable via Physical."""
    return MaterialConfig(
        id=0,
        regions=[1],
        type="HyperElastic",
        HyperElastic=NeoHookeanParams(model="neo_hookean", mu=80.0e9, kappa=170.0e9),
        Physical=None if rho is None else PhysicalParams(rho=rho),
    )


class TestDensityLadder:
    def test_physical_rho_reaches_rho_by_mat_with_no_elastic_block(self):
        """The shape the block exists for: a HyperElastic card carrying a density."""
        law = SimpleNamespace()  # no StressModel, like every finite-strain brick
        sim = _populate(materials_cfg=[_hyperelastic_card(rho=STEEL_RHO)], constitutive={0: law})
        assert sim.rho_by_mat.to_numpy()[0] == pytest.approx(STEEL_RHO)

    def test_physical_rho_is_preferred_over_a_zeroed_constitutive_object(self):
        """``Physical`` is the source of truth, so it is consulted FIRST."""
        law = SimpleNamespace(
            StressModel=SimpleNamespace(elastic=SimpleNamespace(K=1.0e11, mu=8.0e10, rho=0.0))
        )
        card = MaterialConfig(
            id=0,
            regions=[1],
            type="Elastic",
            Elastic=ElasticParams(E=200.0e9, nu=0.3, rho=STEEL_RHO),
        )
        sim = _populate(materials_cfg=[card], constitutive={0: law})
        assert sim.rho_by_mat.to_numpy()[0] == pytest.approx(STEEL_RHO)

    def test_unresolved_density_is_not_reported_as_zero_on_a_dynamic_run(self):
        """The terminal fallback is a sentinel, so the gate can name the material."""
        law = SimpleNamespace()
        with pytest.raises(ConfigError) as excinfo:
            _populate(
                materials_cfg=[_hyperelastic_card(rho=None)],
                constitutive={0: law},
                analysis_type="explicit_dynamic",
            )
        msg = str(excinfo.value)
        assert "Material 0" in msg and "id=0" in msg, msg
        assert "type=HyperElastic" in msg, msg
        assert "explicit_dynamic" in msg, msg

    def test_quasi_static_tolerates_an_unresolved_density(self):
        law = SimpleNamespace()
        sim = _populate(materials_cfg=[_hyperelastic_card(rho=None)], constitutive={0: law})
        assert sim.rho_by_mat.to_numpy()[0] == 0.0

    def test_resolved_density_passes_the_dynamic_gate(self):
        law = SimpleNamespace()
        sim = _populate(
            materials_cfg=[_hyperelastic_card(rho=STEEL_RHO)],
            constitutive={0: law},
            analysis_type="explicit_dynamic",
        )
        assert sim.rho_by_mat.to_numpy()[0] == pytest.approx(STEEL_RHO)


def _plain_law():
    """A constitutive stand-in whose elastic law needs no per-GP stiffness field."""
    return MagicMock(name="law", **{"StressModel.elastic.requires_gp_index": False})


def _patch_all_factories_density(monkeypatch, materials):
    """Stub every sub-factory: the thermal wiring runs host-side, before them."""
    monkeypatch.setattr(
        "tifem.Sim_managers.factories.element_factory.ElementFactory.create",
        lambda mesh_cfg, physics, ti_type: object(),
    )
    monkeypatch.setattr(
        "tifem.Sim_managers.factories.mesh_factory.MeshFactory.create",
        lambda config: object(),
    )
    monkeypatch.setattr(
        "tifem.Sim_managers.factories.material_factory.MaterialFactory.create",
        lambda materials_cfg, ti_type: materials,
    )
    monkeypatch.setattr(
        "tifem.Sim_managers.factories.solver_factory.SolverFactory.create",
        lambda *a, **kw: SimpleNamespace(preconditioner=None),
    )
    monkeypatch.setattr(
        "tifem.Sim_managers.factories.operator_factory.FEOperatorFactory.create",
        lambda config, sim: {"mechanical": SimpleNamespace(bc_context=None)},
    )
    monkeypatch.setattr(
        "tifem.Sim_managers.factories.bc_factory.BCContextFactory.create",
        lambda config, mesh, nnodes, dim, ti_type: (BCContext(), []),
    )


def _thermal_config(cards):
    config = MagicMock()
    config.optimization.ti_type = "f64"
    config.materials = cards
    config.physics.thermal = SimpleNamespace(enabled=True)
    config.composite_boxel = None
    return config


class TestPhysicalCardThermalWiring:
    def test_physical_only_card_wires_thermal_without_an_elastic_block(self, monkeypatch):
        """A card with ``Physical: {rho, cp}`` and no ``Elastic`` must be accepted."""
        card = MaterialConfig(
            id=0,
            regions=[1],
            type="HyperElastic",
            HyperElastic=NeoHookeanParams(model="neo_hookean", mu=80.0e9, kappa=170.0e9),
            Physical=PhysicalParams(rho=STEEL_RHO, cp=STEEL_CP),
            Thermal=ThermalMaterialParams(conductivity=45.0),
        )
        assert card.Elastic is None, "the point of the card is the missing block"
        _patch_all_factories_density(monkeypatch, {0: _plain_law()})
        sim = SimpleNamespace(Nnodes=8, NELM=1, ndof_damage=None, Constit=None)

        cf.ComponentFactory.build(_thermal_config([card]), sim)

        ct = sim.Constit_Thermal
        assert float(ct.density[0]) == pytest.approx(STEEL_RHO)
        assert float(ct.specific_heat[0]) == pytest.approx(STEEL_CP)
        assert float(ct.conductivity[0]) == pytest.approx(45.0)

    def test_card_with_no_density_at_all_still_raises_naming_the_material(self, monkeypatch):
        """Re-keying the gate must not blunt it: no density anywhere still fails."""
        card = MaterialConfig(
            id=4,
            regions=[1],
            type="HyperElastic",
            HyperElastic=NeoHookeanParams(model="neo_hookean", mu=80.0e9, kappa=170.0e9),
            Physical=PhysicalParams(cp=STEEL_CP),
            Thermal=ThermalMaterialParams(conductivity=45.0),
        )
        _patch_all_factories_density(monkeypatch, {4: _plain_law()})
        sim = SimpleNamespace(Nnodes=8, NELM=1, ndof_damage=None, Constit=None)

        with pytest.raises(ConfigError) as excinfo:
            cf.ComponentFactory.build(_thermal_config([card]), sim)
        msg = str(excinfo.value)
        assert "Material 0" in msg and "id=4" in msg, msg
        assert "rho" in msg, msg


class TestThermalDictSynthesis:
    def test_cp_without_a_thermal_block_reaches_ticonstit(self):
        """``Physical.cp`` with no ``Thermal`` block: the adiabatic shape."""
        card = MaterialConfig(
            id=0,
            regions=[1],
            type="Elastic",
            Elastic=ElasticParams(E=200.0e9, nu=0.3, rho=STEEL_RHO),
            Physical=PhysicalParams(cp=STEEL_CP, taylor_quinney=0.85),
        )
        assert card.Thermal is None
        d = _material_config_to_dict(card)
        assert d["Thermal"] == {"specific_heat": STEEL_CP, "QT_factor": 0.85}

    def test_no_thermal_dict_is_invented_when_physical_carries_no_cp(self):
        """Density alone must NOT synthesize a block."""
        card = MaterialConfig(
            id=0,
            regions=[1],
            type="Elastic",
            Elastic=ElasticParams(E=200.0e9, nu=0.3, rho=STEEL_RHO),
        )
        assert "Thermal" not in _material_config_to_dict(card)

    def test_a_declared_thermal_block_is_left_exactly_as_it_was(self):
        card = MaterialConfig(
            id=0,
            regions=[1],
            type="Elastic",
            Elastic=ElasticParams(E=200.0e9, nu=0.3, rho=STEEL_RHO),
            Thermal=ThermalMaterialParams(conductivity=45.0, specific_heat=STEEL_CP, QT_factor=0.5),
        )
        d = _material_config_to_dict(card)
        assert d["Thermal"]["specific_heat"] == pytest.approx(STEEL_CP)
        assert d["Thermal"]["QT_factor"] == pytest.approx(0.5)
        assert d["Thermal"]["conductivity"] == pytest.approx(45.0)
