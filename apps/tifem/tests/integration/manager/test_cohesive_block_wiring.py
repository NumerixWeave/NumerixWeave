"""Cohesive blocks from the mesh loader through ``ComponentFactory`` into ``sim.cohesive_element``.

The loader routes authored quad faces into ``El_dict`` only; the factory builds the
``CohesiveInterface`` from the right face provider, keys the cohesive law before the bulk law,
keeps the block out of the bulk DomainManager and fails loud on an unresolvable block.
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

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


@pytest.fixture(autouse=True)
def _fresh_taichi():
    """Every test starts with a clean Taichi runtime.

    Both ``DomainManager`` (in ``build_domains``) and ``CohesiveInterface`` /
    ``CohesiveLaw`` allocate Taichi fields, so a leaked runtime from another
    module can pollute these tests.
    """
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield
    # Re-init after the teardown reset so Taichi is LIVE when the fixture returns:
    # the conftest session fixture inits once, and a bare ti.reset() here would
    # leave Taichi uninitialized for the next test in a full-suite collection
    # (the known isolation-offender pattern).
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

# Cohesive parameters for a real ticonstit CohesiveLaw (bilinear default).
_COHESIVE_PARAMS = {
    "sigma_n": 30.0e6,
    "sigma_s": 60.0e6,
    "G_Ic": 280.0,
    "G_IIc": 800.0,
    "K_n": 1.0e12,
    "K_s": 1.0e12,
}


def _make_cohesive_law():
    """Build a real ticonstit CohesiveLaw (so isinstance detection is faithful)."""
    from ticonstit.Cohesive import CohesiveLaw

    return CohesiveLaw(params=dict(_COHESIVE_PARAMS), law_kind="bilinear")


def _make_mesh(
    *,
    bulk_cell_sets: dict[int, list[int]],
    cohesive_block: str | None = None,
    cohesive_conn: np.ndarray | None = None,
    nnodes: int = 64,
):
    """Build a SimpleNamespace mesh carrying the bulk + (optional) cohesive block.

    The bulk ``hexahedron`` block is registered in ``el_type_names`` / ``NELM``
    (so ``mat_phys_id_builder`` / ``DomainManager`` see it). The cohesive block,
    when present, is added to ``El_dict`` ONLY — never to ``el_type_names`` /
    ``NELM`` — mirroring the real loader, which keeps face blocks out of the
    bulk element-type set.
    """
    bulk_name = "hexahedron"
    all_local: list[int] = []
    for idxs in bulk_cell_sets.values():
        all_local.extend(idxs)
    num_bulk = max(all_local) + 1 if all_local else 0
    nverts = 8
    bulk_conn = np.zeros((num_bulk, nverts), dtype=np.int32)

    El_dict: dict[str, dict] = {
        bulk_name: {
            "num_els": num_bulk,
            "global_offset": 0,
            "cell_sets": {rid: list(idxs) for rid, idxs in bulk_cell_sets.items()},
            "connectivity": bulk_conn,
            "el_nverts": nverts,
        }
    }

    el_type_names = [bulk_name]
    nelm = num_bulk

    if cohesive_block is not None:
        assert cohesive_conn is not None
        El_dict[cohesive_block] = {
            "num_els": cohesive_conn.shape[0],
            "connectivity": np.asarray(cohesive_conn, dtype=np.int32),
            "el_nverts": cohesive_conn.shape[1],
            # No "global_offset" / "cell_sets": the cohesive block is NOT a
            # bulk volume block. It is intentionally absent from el_type_names.
        }

    mesh = SimpleNamespace(
        NELM=nelm,
        Nnodes=nnodes,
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


def _make_bulk_mat(mat_index: int, regions: list[int]):
    """Minimal MaterialConfig-shaped namespace for mat_phys_id_builder."""
    return SimpleNamespace(
        id=mat_index,
        regions=regions,
        Plastic=None,
        PF_model=None,
        Thermal=None,
        Elastic=SimpleNamespace(rho=2700.0, K=70.0e9, mu=26.0e9),
    )


def _make_config(materials: list, *, cohesive_block: str | None, quadrature="newton_cotes"):
    config = MagicMock()
    config.optimization.ti_type = "f64"
    config.materials = materials
    config.physics.thermal = None
    # Not a composite-boxel run: an auto-created mock attribute would read as a
    # composite_boxel block and send the build into the geometry-file checks.
    config.composite_boxel = None
    config.mesh.cohesive_block = cohesive_block
    config.mesh.cohesive_quadrature = quadrature
    return config


def _cohesive_connectivity(n_elem: int, nface: int, *, start: int = 0) -> np.ndarray:
    """Synthetic (n_elem, 2*nface) bottom-then-top connectivity, non-negative."""
    width = 2 * nface
    conn = np.arange(start, start + n_elem * width, dtype=np.int32).reshape(n_elem, width)
    return conn


def _patch_downstream(mat_create_return):
    """Patch Element / Material / Solver / Operator / BC factories.

    The operator factory is replaced by a recorder that captures the ``sim``
    it was handed, so a test can assert ``sim.cohesive_element`` was visible to
    it. Material factory returns whatever the caller
    supplies (cohesive-or-not).
    """
    captured: dict[str, object] = {}

    def _operator_create(config, sim):
        captured["operator_sim"] = sim
        captured["operator_cohesive_element"] = getattr(sim, "cohesive_element", "MISSING")
        return {"mechanical": SimpleNamespace(bc_context=None)}

    patches = [
        patch(
            "tifem.Sim_managers.factories.element_factory.ElementFactory.create",
            return_value=MagicMock(name="element"),
        ),
        patch(
            "tifem.Sim_managers.factories.material_factory.MaterialFactory.create",
            return_value=mat_create_return,
        ),
        patch(
            "tifem.Sim_managers.factories.solver_factory.SolverFactory.create",
            return_value=MagicMock(name="solvers"),
        ),
        patch(
            "tifem.Sim_managers.factories.operator_factory.FEOperatorFactory.create",
            side_effect=_operator_create,
        ),
        patch(
            "tifem.Sim_managers.factories.bc_factory.BCContextFactory.create",
            return_value=(BCContext(), []),
        ),
        patch(
            "tifem.Sim_managers.factories.component_factory._populate_constit_param_fields",
        ),
    ]
    return patches, captured


# ===========================================================================
class TestCohesiveBlockInComponentFactory:
    """component_factory builds the cohesive element + excludes its block from bulk."""

    def test_component_factory_builds_cohesive_element(self):
        """sim.cohesive_element is a CohesiveInterface from the right face provider + quadrature, with connectivity from mesh.El_dict['cohesive_quad8'] and the injected CohesiveLaw, and it is passed to the operator factory."""
        from tifem.Elements.CohesiveInterface import CohesiveInterface
        from tifem.Sim_managers.factories.component_factory import ComponentFactory

        n_coh, nface = 3, 8  # quad8 cohesive faces -> FaceQuad8
        coh_conn = _cohesive_connectivity(n_coh, nface)
        mesh = _make_mesh(
            bulk_cell_sets={1: [0, 1, 2, 3]},
            cohesive_block="cohesive_quad8",
            cohesive_conn=coh_conn,
            nnodes=int(coh_conn.max()) + 1,
        )
        law = _make_cohesive_law()
        # Cohesive law co-keyed with a bulk material object.
        mat_create_return = {0: MagicMock(name="bulk_mat"), 1: law}
        config = _make_config(
            [_make_bulk_mat(0, regions=[1])],
            cohesive_block="cohesive_quad8",
            quadrature="newton_cotes",
        )
        sim = SimpleNamespace(Nnodes=mesh.Nnodes, NELM=mesh.NELM, ndof_damage=None)

        patches, captured = _patch_downstream(mat_create_return)
        for p in patches:
            p.start()
        try:
            ComponentFactory.build(config, sim, mesh=mesh)
        finally:
            for p in patches:
                p.stop()

        # Element built and stored on sim.
        assert isinstance(sim.cohesive_element, CohesiveInterface)
        ce = sim.cohesive_element
        # Face provider matches block element type (quad8 -> 8 face nodes).
        assert ce.nface == nface
        assert ce.nnodes == 2 * nface
        # Newton-Cotes Q8 face has 8 quadrature points (nodal rule).
        assert ce.face.rule == "newton_cotes"
        assert ce.nGP == 8
        # Injected law is the very CohesiveLaw object built by MaterialFactory.
        assert ce.law is law
        # Connectivity loaded from the cohesive_quad8 block, exact values.
        assert ce.n_elements == n_coh
        np.testing.assert_array_equal(ce.connectivity.to_numpy(), coh_conn)
        # The operator factory saw sim.cohesive_element.
        assert captured["operator_cohesive_element"] is ce

    def test_component_factory_builds_quad4_cohesive_element(self):
        """A quad4 cohesive block selects FaceQuad4 (nface=4) with the gauss rule."""
        from tifem.Elements.CohesiveInterface import CohesiveInterface
        from tifem.Sim_managers.factories.component_factory import ComponentFactory

        n_coh, nface = 2, 4  # quad4 cohesive faces -> FaceQuad4
        coh_conn = _cohesive_connectivity(n_coh, nface)
        mesh = _make_mesh(
            bulk_cell_sets={1: [0, 1, 2, 3]},
            cohesive_block="cohesive_quad4",
            cohesive_conn=coh_conn,
            nnodes=int(coh_conn.max()) + 1,
        )
        law = _make_cohesive_law()
        config = _make_config(
            [_make_bulk_mat(0, regions=[1])],
            cohesive_block="cohesive_quad4",
            quadrature="gauss",
        )
        sim = SimpleNamespace(Nnodes=mesh.Nnodes, NELM=mesh.NELM, ndof_damage=None)

        patches, _ = _patch_downstream({0: MagicMock(name="bulk_mat"), 1: law})
        for p in patches:
            p.start()
        try:
            ComponentFactory.build(config, sim, mesh=mesh)
        finally:
            for p in patches:
                p.stop()

        assert isinstance(sim.cohesive_element, CohesiveInterface)
        assert sim.cohesive_element.nface == 4
        assert sim.cohesive_element.face.rule == "gauss"
        # 2x2 Gauss on a quad face -> 4 quadrature points.
        assert sim.cohesive_element.nGP == 4

    def test_cohesive_block_excluded_from_bulk_domain_manager(self):
        """The cohesive block is excluded from bulk material/phys-id assignment."""
        from tifem.Sim_managers.factories.component_factory import ComponentFactory

        # Bulk: 4 hex elements over nodes 0..63. Cohesive nodes are 100+ so a
        # leak would be observable as a node-id range collision too.
        n_bulk = 4
        n_coh, nface = 3, 8
        coh_conn = _cohesive_connectivity(n_coh, nface, start=100)
        mesh = _make_mesh(
            bulk_cell_sets={1: list(range(n_bulk))},
            cohesive_block="cohesive_quad8",
            cohesive_conn=coh_conn,
            nnodes=int(coh_conn.max()) + 1,
        )
        law = _make_cohesive_law()
        config = _make_config(
            [_make_bulk_mat(0, regions=[1])],
            cohesive_block="cohesive_quad8",
        )
        sim = SimpleNamespace(Nnodes=mesh.Nnodes, NELM=mesh.NELM, ndof_damage=None)

        patches, _ = _patch_downstream({0: MagicMock(name="bulk_mat"), 1: law})
        for p in patches:
            p.start()
        try:
            ComponentFactory.build(config, sim, mesh=mesh)
        finally:
            for p in patches:
                p.stop()

        dm = sim.domain_manager
        assert dm is not None
        # The DomainManager covers ONLY the bulk elements — the cohesive block
        # is not counted (excluded by construction; asserted by the factory).
        assert n_bulk == dm.NELM
        # mat_id / phys_id arrays are sized to the bulk element count only.
        assert dm.mat_id_orig.shape[0] == n_bulk
        assert dm.phys_id_orig.shape[0] == n_bulk
        # No cohesive node (>=100) appears in any bulk domain connectivity.
        for did in range(len(dm.domains)):
            conn = dm.get_domain_conn(did)
            if conn.size:
                assert conn.max() < 100, (
                    "A cohesive node leaked into a bulk domain connectivity — "
                    "the cohesive block was not excluded from the bulk DomainManager."
                )
        # And the cohesive element itself was still built (coexistence holds).
        assert sim.cohesive_element is not None
        assert sim.cohesive_element.n_elements == n_coh

    def test_cohesive_block_in_el_type_names_raises(self):
        """If the cohesive block leaks into mesh.el_type_names, the factory raises."""
        from tifem.Sim_managers.factories.component_factory import ComponentFactory

        coh_conn = _cohesive_connectivity(2, 8)
        mesh = _make_mesh(
            bulk_cell_sets={1: [0, 1, 2, 3]},
            cohesive_block="cohesive_quad8",
            cohesive_conn=coh_conn,
            nnodes=int(coh_conn.max()) + 1,
        )
        # Inject the leak: register the cohesive block in the bulk el_type_names.
        mesh.el_type_names.append("cohesive_quad8")
        law = _make_cohesive_law()
        config = _make_config(
            [_make_bulk_mat(0, regions=[1])],
            cohesive_block="cohesive_quad8",
        )
        sim = SimpleNamespace(Nnodes=mesh.Nnodes, NELM=mesh.NELM, ndof_damage=None)

        patches, _ = _patch_downstream({0: MagicMock(name="bulk_mat"), 1: law})
        for p in patches:
            p.start()
        try:
            with pytest.raises(RuntimeError, match="el_type_names"):
                ComponentFactory.build(config, sim, mesh=mesh)
        finally:
            for p in patches:
                p.stop()

    def test_bulk_only_config_unaffected(self):
        """No cohesive block configured -> sim.cohesive_element is None, bulk unchanged."""
        from tifem.Sim_managers.factories.component_factory import ComponentFactory

        mesh = _make_mesh(bulk_cell_sets={1: [0, 1, 2, 3]}, nnodes=64)
        config = _make_config(
            [_make_bulk_mat(0, regions=[1])],
            cohesive_block=None,
        )
        sim = SimpleNamespace(Nnodes=mesh.Nnodes, NELM=mesh.NELM, ndof_damage=None)

        patches, captured = _patch_downstream({0: MagicMock(name="bulk_mat")})
        for p in patches:
            p.start()
        try:
            ComponentFactory.build(config, sim, mesh=mesh)
        finally:
            for p in patches:
                p.stop()

        # No cohesive element built.
        assert sim.cohesive_element is None
        # Operator factory still saw a (None) cohesive_element attribute — the
        # bulk path is unchanged, the seam guard keys off None.
        assert captured["operator_cohesive_element"] is None
        # Bulk DomainManager still built normally (single material -> 1 domain).
        assert sim.domain_manager is not None
        assert len(sim.domain_manager.domains) == 1

    def test_cohesive_block_configured_but_absent_from_mesh_raises(self):
        """cohesive_block set in config but unresolvable -> FAIL LOUD."""
        from tifem.Sim_managers.factories.component_factory import ComponentFactory

        # Mesh has NO cohesive block in El_dict and NO surfaces to derive it
        # from, even though config names one.
        mesh = _make_mesh(bulk_cell_sets={1: [0, 1, 2, 3]}, nnodes=64)
        law = _make_cohesive_law()
        config = _make_config(
            [_make_bulk_mat(0, regions=[1])],
            cohesive_block="cohesive_quad8",
        )
        sim = SimpleNamespace(Nnodes=mesh.Nnodes, NELM=mesh.NELM, ndof_damage=None)

        patches, _ = _patch_downstream({0: MagicMock(name="bulk_mat"), 1: law})
        for p in patches:
            p.start()
        try:
            with pytest.raises(RuntimeError, match="could not be resolved"):
                ComponentFactory.build(config, sim, mesh=mesh)
        finally:
            for p in patches:
                p.stop()

    def test_real_material_factory_keys_cohesive_before_bulk(self):
        """The REAL MaterialFactory keys the cohesive law BEFORE the bulk Elastic in its returned dict — its partition order is HyperElastic -> Cohesive -> EVP/Elastic, so build_cohesive_objects runs first."""
        from ticonstit.Cohesive import CohesiveLaw
        from tifem.Sim_managers.config.schema import (
            CohesiveParams,
            ElasticParams,
            MaterialConfig,
        )
        from tifem.Sim_managers.factories.material_factory import MaterialFactory

        elastic = MaterialConfig(
            id=0,
            regions=[1],
            type="Elastic",
            Elastic=ElasticParams(E=210e9, nu=0.3, rho=7800.0),
        )
        cohesive = MaterialConfig(
            id=1,
            regions=[2],
            type="Cohesive",
            Cohesive=CohesiveParams(
                sigma_n=30e6,
                sigma_s=60e6,
                G_Ic=280.0,
                G_IIc=800.0,
                K_n=1e12,
                K_s=1e12,
            ),
        )
        # Bulk passed FIRST in the input list — the partition still builds cohesive
        # first, so the dict's first value is the CohesiveLaw.
        result = MaterialFactory.create([elastic, cohesive])
        assert isinstance(next(iter(result.values())), CohesiveLaw), (
            "Expected the cohesive law keyed first (partition order). If this "
            "changes, revisit the sim.Constit selection guard in component_factory."
        )
        assert 0 in result and 1 in result

    def test_sim_constit_excludes_cohesive_when_keyed_first(self):
        """sim.Constit must be the BULK object even when MaterialFactory keys the cohesive law FIRST."""
        from ticonstit.Cohesive import CohesiveLaw
        from tifem.Sim_managers.factories.component_factory import ComponentFactory

        n_coh, nface = 2, 8
        coh_conn = _cohesive_connectivity(n_coh, nface)
        mesh = _make_mesh(
            bulk_cell_sets={1: [0, 1, 2, 3]},
            cohesive_block="cohesive_quad8",
            cohesive_conn=coh_conn,
            nnodes=int(coh_conn.max()) + 1,
        )
        law = _make_cohesive_law()
        bulk_constit = MagicMock(name="bulk_constit")
        # Cohesive keyed FIRST, exactly as the real MaterialFactory orders it.
        mat_create_return = {1: law, 0: bulk_constit}
        config = _make_config(
            [_make_bulk_mat(0, regions=[1])],
            cohesive_block="cohesive_quad8",
        )
        sim = SimpleNamespace(Nnodes=mesh.Nnodes, NELM=mesh.NELM, ndof_damage=None)

        patches, _ = _patch_downstream(mat_create_return)
        for p in patches:
            p.start()
        try:
            ComponentFactory.build(config, sim, mesh=mesh)
        finally:
            for p in patches:
                p.stop()

        # sim.Constit is the BULK object, never the cohesive law.
        assert sim.Constit is bulk_constit
        assert not isinstance(sim.Constit, CohesiveLaw)
        # The cohesive law is still reachable via sim._materials (co-keyed by id).
        assert any(isinstance(v, CohesiveLaw) for v in sim._materials.values())
        # And the cohesive element was still built (coexistence holds).
        assert sim.cohesive_element is not None


def _make_namespace_mesh(*, cohesive_block: str | None, cohesive_conn=None, nnodes):
    """Lightweight SimpleNamespace mesh honouring the El_dict / DomainManager subset.

    A single bulk ``hexahedron`` block (in ``el_type_names`` / ``NELM``) plus an
    optional cohesive block added to ``El_dict`` ONLY (never to
    ``el_type_names`` / ``NELM``), mirroring the real loader.
    """
    bulk_name = "hexahedron"
    num_bulk = 4
    nverts = 8
    bulk_conn = np.zeros((num_bulk, nverts), dtype=np.int32)

    El_dict: dict[str, dict] = {
        bulk_name: {
            "num_els": num_bulk,
            "global_offset": 0,
            "cell_sets": {1: [0, 1, 2, 3]},
            "connectivity": bulk_conn,
            "el_nverts": nverts,
        }
    }
    if cohesive_block is not None and cohesive_conn is not None:
        El_dict[cohesive_block] = {
            "num_els": cohesive_conn.shape[0],
            "connectivity": np.asarray(cohesive_conn, dtype=np.int32),
            "el_nverts": cohesive_conn.shape[1],
            "global_offset": None,
            "cell_sets": {},
        }

    el_type_names = [bulk_name]
    nelm = num_bulk

    mesh = SimpleNamespace(
        NELM=nelm,
        Nnodes=nnodes,
        el_type_names=el_type_names,
        El_dict=El_dict,
        surfaces={},
        domain_manager=None,
    )

    etype_id = np.zeros(nelm, dtype=np.int32)
    conn_per_type = {0: bulk_conn}

    mesh.get_connectivity_per_type = lambda: conn_per_type
    mesh.get_etype_id_array = lambda: etype_id.copy()
    mesh.compute_centroids = lambda: np.zeros((nelm, 3), dtype=np.float64)

    def build_domain_manager(mat_id_array, phys_id_array, **kwargs):
        dm = DomainManager(
            conn_per_type=conn_per_type,
            etype_id=etype_id.copy(),
            mat_id=mat_id_array,
            phys_id=phys_id_array,
            centroids=np.zeros((nelm, 3), dtype=np.float64),
            nnodes=mesh.Nnodes,
            enable_permutation=kwargs.pop("enable_permutation", False),
            enable_morton_sort=kwargs.pop("enable_morton_sort", False),
            **kwargs,
        )
        dm.build_domains()
        dm.validate_all()
        mesh.domain_manager = dm
        return dm

    mesh.build_domain_manager = build_domain_manager
    return mesh


# A single hex8 cube (nodes 0-7) plus 2 cohesive quad8 interface elements.
# The interface elements are authored as two coincident quad8 face cell-sets:
#   - "cohesive_quad8"     -> rows [0, 1] of the quad8 block (bottom faces)
#   - "cohesive_quad8_top" -> rows [2, 3] of the quad8 block (top faces)
# Node coordinates are placeholders (geometry is irrelevant to El_dict
# population); only connectivity / cell-set membership matters here.
# meshio's Abaqus reader uppercases ELSET names, so the loaded cohesive block
# name is the uppercased form of what the .inp authored.
_COH_BLOCK = "COHESIVE_QUAD8"


_N_COH = 2  # cohesive interface elements


_NFACE = 8  # quad8 -> 8 face nodes -> paired width 16


def _write_cohesive_mesh(tmp_path):
    """Author a tiny Abaqus ``.inp`` with a bulk hex + paired quad8 face sets.

    Abaqus ``.inp`` is used (not ``.vtu``) because it round-trips named element
    sets through meshio as ``cell_sets`` — the surface-only formats (VTU/VTK)
    drop ``cell_sets``, converting them to ``cell_data``, which would defeat the
    loader's surface-building path this test must exercise.

    Layout (Abaqus 1-based node ids):
      - nodes 1..8   : the single ``C3D8`` hexahedron's corners,
      - nodes 9..40  : 32 nodes feeding four ``S8R`` quad8 faces.
    Cohesive faces are authored as two named element sets:
      - ``COHESIVE_QUAD8``     -> face elements 2,3 (bottom faces),
      - ``COHESIVE_QUAD8_TOP`` -> face elements 4,5 (top faces).
    meshio maps each ELSET to local row indices in the ``quad8`` block:
    ``[0, 1]`` (bottom) and ``[2, 3]`` (top). On load, ``read_mesh`` surfaces
    both as ``(2, 8)`` arrays; ``populate_cohesive_block`` concatenates them
    column-wise into ``(2, 16)`` bottom-then-top connectivity.
    """
    n_nodes = 8 + 4 * _NFACE
    lines = ["*HEADING", "cohesive loader test", "*NODE"]
    for i in range(1, n_nodes + 1):
        lines.append(f"{i}, {float(i)}, 0.0, 0.0")  # arbitrary non-degenerate coords
    # Bulk hexahedron (element 1), nodes 1..8.
    lines.append("*ELEMENT, TYPE=C3D8, ELSET=BULK")
    lines.append("1, " + ", ".join(str(n) for n in range(1, 9)))
    # Four quad8 faces (elements 2..5), nodes 9..40, eight per face.
    lines.append("*ELEMENT, TYPE=S8R")
    for e in range(4):
        face_nodes = range(9 + e * _NFACE, 9 + e * _NFACE + _NFACE)
        lines.append(f"{2 + e}, " + ", ".join(str(n) for n in face_nodes))
    # Coincident cohesive face sets: bottom = {2,3}, top = {4,5}.
    lines.append("*ELSET, ELSET=COHESIVE_QUAD8")
    lines.append("2, 3")
    lines.append("*ELSET, ELSET=COHESIVE_QUAD8_TOP")
    lines.append("4, 5")

    path = tmp_path / "cohesive_block.inp"
    path.write_text("\n".join(lines) + "\n")
    return path


# ===========================================================================
class TestCohesiveBlockFromLoadedMesh:
    """Mesh loader cohesive block population + fail-loud guard."""

    def test_loaded_mesh_populates_el_dict_cohesive_block(self, tmp_path):
        """A real loaded mesh with an authored cohesive block populates mesh.El_dict[block] with bottom-then-top paired connectivity (n_elem, 2*nface), and component_factory builds sim.cohesive_element."""
        from tifem.Elements.CohesiveInterface import CohesiveInterface
        from tifem.Sim_managers.factories.component_factory import ComponentFactory
        from tifem.Sim_managers.factories.mesh_factory import MeshFactory

        mesh_path = _write_cohesive_mesh(tmp_path)

        # Config-aware load: MeshFactory.create reads cohesive_block and calls
        # populate_cohesive_block. Use a real-ish config namespace for the mesh.
        load_cfg = SimpleNamespace(
            mesh=SimpleNamespace(
                file=str(mesh_path),
                scale_factor=1.0,
                dim=3,
                cohesive_block=_COH_BLOCK,
                cohesive_quadrature="newton_cotes",
            )
        )
        mesh = MeshFactory.create(load_cfg)

        # El_dict population: bottom-then-top paired connectivity (n_elem, 2*nface).
        assert _COH_BLOCK in mesh.El_dict
        conn = mesh.El_dict[_COH_BLOCK]["connectivity"]
        assert conn.shape == (_N_COH, 2 * _NFACE)
        # 0-based after meshio: bottom faces (elements 2,3) use nodes 8..23,
        # top faces (elements 4,5) use nodes 24..39.
        expected_bottom = np.arange(8, 8 + _N_COH * _NFACE).reshape(_N_COH, _NFACE)
        expected_top = np.arange(8 + 2 * _NFACE, 8 + 4 * _NFACE).reshape(_N_COH, _NFACE)
        np.testing.assert_array_equal(conn[:, :_NFACE], expected_bottom)
        np.testing.assert_array_equal(conn[:, _NFACE:], expected_top)

        # Now build the cohesive element from the loaded mesh.
        law = _make_cohesive_law()
        config = _make_config(
            [_make_bulk_mat(0, regions=[0])],
            cohesive_block=_COH_BLOCK,
            quadrature="newton_cotes",
        )
        sim = SimpleNamespace(Nnodes=mesh.Nnodes, NELM=mesh.NELM, ndof_damage=None)

        patches, captured = _patch_downstream({0: MagicMock(name="bulk_mat"), 1: law})
        for p in patches:
            p.start()
        try:
            ComponentFactory.build(config, sim, mesh=mesh)
        finally:
            for p in patches:
                p.stop()

        assert isinstance(sim.cohesive_element, CohesiveInterface)
        assert sim.cohesive_element is not None
        assert sim.cohesive_element.n_elements == _N_COH
        assert sim.cohesive_element.nface == _NFACE
        np.testing.assert_array_equal(sim.cohesive_element.connectivity.to_numpy(), conn)
        # The operator factory saw the built cohesive element.
        assert captured["operator_cohesive_element"] is sim.cohesive_element

    def test_non_str_cohesive_block_does_not_raise(self):
        """A NON-str ``cohesive_block`` (e.g. a MagicMock auto-attribute on a stand-in config, as used by bulk-only operator tests) must be treated as 'not configured' and NOT trip the fail-loud raise."""
        from tifem.Sim_managers.factories.component_factory import (
            _build_cohesive_element,
        )

        # MagicMock config -> config.mesh.cohesive_block is a truthy, NON-str mock.
        config = MagicMock()
        sim = SimpleNamespace(cohesive_element=None)
        mesh = MagicMock()

        # Must NOT raise and must leave the cohesive element unset (silent no-op).
        _build_cohesive_element(config=config, sim=sim, mesh=mesh, materials={}, ti_type=ti.f64)
        assert sim.cohesive_element is None

    def test_cohesive_element_honours_f32_ti_type(self):
        """Under an f32 workspace precision, the CohesiveInterface element built by the component factory must allocate its fields as f32, not silently default to f64."""
        from tifem.Sim_managers.factories.component_factory import (
            _build_cohesive_element,
        )

        # A tiny 2-element quad8 cohesive block (paired width 16 -> nface=8).
        conn = np.arange(_N_COH * 2 * _NFACE, dtype=np.int32).reshape(_N_COH, 2 * _NFACE)
        mesh = _make_namespace_mesh(cohesive_block=_COH_BLOCK, cohesive_conn=conn, nnodes=64)
        config = _make_config(
            [_make_bulk_mat(0, regions=[0])],
            cohesive_block=_COH_BLOCK,
            quadrature="newton_cotes",
        )
        materials = {1: _make_cohesive_law()}
        sim = SimpleNamespace(cohesive_element=None)

        _build_cohesive_element(
            config=config, sim=sim, mesh=mesh, materials=materials, ti_type=ti.f32
        )

        elem = sim.cohesive_element
        assert elem is not None
        assert elem.dtype is ti.f32
        # The dense tangent, history, and force-buffer fields must all be f32.
        assert elem.Ktangent.dtype == ti.f32
        assert elem.max_delta.dtype == ti.f32
        assert elem.f_elem.dtype == ti.f32

    def test_cohesive_block_excluded_from_bulk_el_type_names(self, tmp_path):
        """The cohesive face block stays out of mesh.el_type_names / NELM (bulk-exclusion invariant preserved) even after population, on a REAL loaded mesh."""
        from tifem.Sim_managers.factories.mesh_factory import MeshFactory

        mesh_path = _write_cohesive_mesh(tmp_path)
        load_cfg = SimpleNamespace(
            mesh=SimpleNamespace(
                file=str(mesh_path),
                scale_factor=1.0,
                dim=3,
                cohesive_block=_COH_BLOCK,
                cohesive_quadrature="newton_cotes",
            )
        )

        n_bulk = 1  # only the single hexahedron is a bulk element
        mesh = MeshFactory.create(load_cfg)

        # The cohesive block lives in El_dict ...
        assert _COH_BLOCK in mesh.El_dict
        # ... but NEVER in the bulk element-type set / NELM / N_el_types.
        assert _COH_BLOCK not in mesh.el_type_names
        assert n_bulk == mesh.NELM
        assert mesh.N_el_types == 1
        # The cohesive block carries no bulk global_offset / cell_sets.
        assert mesh.El_dict[_COH_BLOCK]["global_offset"] is None
        assert mesh.El_dict[_COH_BLOCK]["cell_sets"] == {}
        # And bulk bookkeeping (el_type_of_elem) covers only the bulk elements.
        assert len(mesh.el_type_of_elem) == n_bulk
        assert all(name == "hexahedron" for name in mesh.el_type_of_elem)
