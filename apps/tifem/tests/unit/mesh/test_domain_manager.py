"""DomainManager groups elements by (etype, material, physics), permutes them and builds compact DOF maps."""

import itertools

import numpy as np
import pytest
import taichi as ti

from tifem.Mesh.DomainManager import DomainInfo, DomainManager


@pytest.fixture
def simple_mesh():
    """100 elements, two 8-vertex element types, two materials, three physics sets."""
    NELM = 100
    nverts = 8
    Nnodes = 150

    np.random.seed(42)
    conn = np.random.randint(0, Nnodes, size=(NELM, nverts), dtype=np.int32)

    etype_id = np.zeros(NELM, dtype=np.int32)
    etype_id[50:] = 1

    conn_per_type = {0: conn[:50], 1: conn[50:]}

    mat_id = np.zeros(NELM, dtype=np.int32)
    mat_id[60:] = 1

    phys_id = np.full(NELM, DomainManager.PHYS_ELASTIC, dtype=np.int32)
    phys_id[30:60] |= DomainManager.PHYS_PLASTIC
    phys_id[60:] |= DomainManager.PHYS_PFF

    centroids = np.random.rand(NELM, 3).astype(np.float64) * 10.0

    return {
        "conn_per_type": conn_per_type,
        "conn_flat": conn,
        "etype_id": etype_id,
        "mat_id": mat_id,
        "phys_id": phys_id,
        "centroids": centroids,
        "NELM": NELM,
        "nverts": nverts,
        "Nnodes": Nnodes,
    }


@pytest.fixture
def mixed_mesh():
    """60 HEX8 + 40 TET10 elements, three materials."""
    n_hex8 = 60
    n_tet10 = 40
    NELM = n_hex8 + n_tet10
    Nnodes = 200

    np.random.seed(123)
    conn_hex8 = np.random.randint(0, Nnodes, size=(n_hex8, 8), dtype=np.int32)
    conn_tet10 = np.random.randint(0, Nnodes, size=(n_tet10, 10), dtype=np.int32)

    conn_per_type = {0: conn_hex8, 1: conn_tet10}

    etype_id = np.zeros(NELM, dtype=np.int32)
    etype_id[n_hex8:] = 1

    mat_id = np.zeros(NELM, dtype=np.int32)
    mat_id[30:70] = 1
    mat_id[70:] = 2

    phys_id = np.full(NELM, DomainManager.PHYS_ELASTIC, dtype=np.int32)
    phys_id[20:50] |= DomainManager.PHYS_PLASTIC
    phys_id[70:] |= DomainManager.PHYS_PFF

    centroids = np.random.rand(NELM, 3).astype(np.float64) * 10.0

    return {
        "conn_per_type": conn_per_type,
        "etype_id": etype_id,
        "mat_id": mat_id,
        "phys_id": phys_id,
        "centroids": centroids,
        "NELM": NELM,
        "Nnodes": Nnodes,
        "n_hex8": n_hex8,
        "n_tet10": n_tet10,
    }


@pytest.fixture
def domain_manager(simple_mesh):
    dm = DomainManager(
        conn_per_type=simple_mesh["conn_per_type"],
        etype_id=simple_mesh["etype_id"],
        mat_id=simple_mesh["mat_id"],
        phys_id=simple_mesh["phys_id"],
        centroids=simple_mesh["centroids"],
        enable_permutation=True,
        enable_morton_sort=True,
        min_domain_size=10,
        nnodes=simple_mesh["Nnodes"],
    )
    dm.build_domains()
    return dm


@pytest.fixture
def mixed_domain_manager(mixed_mesh):
    dm = DomainManager(
        conn_per_type=mixed_mesh["conn_per_type"],
        etype_id=mixed_mesh["etype_id"],
        mat_id=mixed_mesh["mat_id"],
        phys_id=mixed_mesh["phys_id"],
        centroids=mixed_mesh["centroids"],
        enable_permutation=True,
        enable_morton_sort=True,
        min_domain_size=10,
        nnodes=mixed_mesh["Nnodes"],
    )
    dm.build_domains()
    return dm


@pytest.fixture(params=["simple", "mixed"])
def any_dm(request, domain_manager, mixed_domain_manager, simple_mesh, mixed_mesh):
    if request.param == "simple":
        return domain_manager, simple_mesh
    return mixed_domain_manager, mixed_mesh


def _orig_conn(mesh, e_orig):
    et = mesh["etype_id"][e_orig]
    local_idx = np.sum(mesh["etype_id"][:e_orig] == et)
    return mesh["conn_per_type"][et][local_idx]


@pytest.mark.parametrize(
    ("mesh_name", "nverts"), [("simple", {0: 8, 1: 8}), ("mixed", {0: 8, 1: 10})]
)
def test_init_records_vertex_counts_per_type(request, mesh_name, nverts):
    mesh = request.getfixturevalue(f"{mesh_name}_mesh")
    dm = DomainManager(
        conn_per_type=mesh["conn_per_type"],
        etype_id=mesh["etype_id"],
        mat_id=mesh["mat_id"],
        phys_id=mesh["phys_id"],
        nnodes=mesh["Nnodes"],
    )
    assert mesh["NELM"] == dm.NELM
    assert dm.nverts_per_type == nverts
    assert dm.Nnodes == mesh["Nnodes"]
    assert dm.perm2orig is None


@pytest.mark.parametrize(
    ("n_conn", "n_phys", "match"),
    [(10, 15, None), (5, 10, "Total elements")],
    ids=["phys_id_size", "conn_count"],
)
def test_init_rejects_inconsistent_sizes(n_conn, n_phys, match):
    conn_per_type = {0: np.random.randint(0, 20, size=(n_conn, 8), dtype=np.int32)}
    zeros = np.zeros(10, dtype=np.int32)
    with pytest.raises(AssertionError, match=match):
        DomainManager(conn_per_type, zeros, zeros, np.zeros(n_phys, dtype=np.int32))


def test_domains_partition_elements_contiguously_with_unique_keys(any_dm):
    dm, mesh = any_dm
    domains = sorted(dm.domains, key=lambda d: d.start)
    assert sum(d.nelem for d in domains) == mesh["NELM"]
    assert domains[0].start == 0
    assert domains[-1].end == mesh["NELM"]
    for left, right in itertools.pairwise(domains):
        assert left.end == right.start
    keys = [d.key for d in domains]
    assert len(keys) == len(set(keys))
    assert dm.validate_all() is True


def test_permutation_maps_are_mutual_inverses(domain_manager):
    perm2orig, orig2perm = domain_manager.get_perm_maps()
    n = domain_manager.NELM
    assert sorted(perm2orig) == list(range(n))
    np.testing.assert_array_equal(orig2perm[perm2orig], np.arange(n))


def test_domain_connectivity_preserves_element_nodes(any_dm):
    dm, mesh = any_dm
    all_conn = dm.get_all_domain_conn()
    assert set(all_conn) == {d.did for d in dm.domains}
    for domain in dm.domains:
        conn = dm.get_domain_conn(domain.did)
        assert conn.shape == (domain.nelem, dm.nverts_per_type[domain.etype])
        np.testing.assert_array_equal(all_conn[domain.did], conn)
        for i, e_orig in enumerate(dm.perm2orig[domain.start : domain.end]):
            assert set(conn[i]) == set(_orig_conn(mesh, e_orig))


def test_permutation_disabled_gives_identity(simple_mesh):
    dm = DomainManager(
        conn_per_type=simple_mesh["conn_per_type"],
        etype_id=simple_mesh["etype_id"],
        mat_id=simple_mesh["mat_id"],
        phys_id=simple_mesh["phys_id"],
        enable_permutation=False,
        nnodes=simple_mesh["Nnodes"],
    )
    dm.build_domains()
    np.testing.assert_array_equal(dm.perm2orig, np.arange(simple_mesh["NELM"]))
    np.testing.assert_array_equal(dm.orig2perm, np.arange(simple_mesh["NELM"]))


@pytest.fixture
def interleaved_mesh():
    return {
        "conn_per_type": {0: np.arange(40).reshape(5, 8), 1: np.arange(40, 70).reshape(3, 10)},
        "etype_id": np.array([0, 0, 1, 0, 0, 1, 1, 0]),
        "mat_id": np.array([7, 7, 101, 7, 7, 101, 101, 7]),
        "phys_id": np.array([1, 1, 3, 3, 1, 3, 3, 3]),
        "centroids": np.column_stack(([3, 3, 7, 5, 1, 6, 2, 0], np.zeros((8, 2)))),
    }


@pytest.mark.parametrize("enable_morton", [False, True])
@pytest.mark.parametrize("enable_permutation", [False, True])
def test_interleaved_ownership_and_connectivity(
    interleaved_mesh, enable_permutation, enable_morton
):
    dm = DomainManager(
        **interleaved_mesh,
        enable_permutation=enable_permutation,
        enable_morton_sort=enable_morton,
        min_domain_size=1,
    )
    dm.build_domains()

    key_a, key_b, key_c = (0, 7, 1), (1, 101, 3), (0, 7, 3)
    if enable_permutation:
        expected_domains = [(key_a, 0, 3), (key_b, 3, 6), (key_c, 6, 8)]
        expected_order = [4, 0, 1, 6, 5, 2, 7, 3] if enable_morton else [0, 1, 4, 2, 5, 6, 3, 7]
        assert dm.get_domain_by_key(*key_a) is dm.domains[0]
        assert dm.get_domains_by_key(*key_a) == [dm.domains[0]]
    else:
        expected_domains = [
            (key_a, 0, 2),
            (key_b, 2, 3),
            (key_c, 3, 4),
            (key_a, 4, 5),
            (key_b, 5, 7),
            (key_c, 7, 8),
        ]
        expected_order = list(range(8))
        assert dm.get_domains_by_key(*key_a) == [dm.domains[0], dm.domains[3]]
        with pytest.raises(ValueError, match="Ambiguous domain key"):
            dm.get_domain_by_key(*key_a)
    assert dm.get_domain_by_key(0, 101, 1) is None
    assert dm.get_domains_by_key(0, 101, 1) == []
    assert dm.enable_morton_sort is (enable_permutation and enable_morton)
    assert [(d.key, d.start, d.end) for d in dm.domains] == expected_domains
    np.testing.assert_array_equal(dm.perm2orig, expected_order)
    np.testing.assert_array_equal(dm.orig2perm, np.argsort(expected_order))
    for domain in dm.domains:
        elements = expected_order[domain.start : domain.end]
        np.testing.assert_array_equal(dm.get_elements_of_domain(domain.did, space="orig"), elements)
        np.testing.assert_array_equal(
            dm.get_domain_conn(domain.did), [_orig_conn(interleaved_mesh, e) for e in elements]
        )
    original = np.arange(16).reshape(8, 2)
    permuted = dm.map_element_orig_to_perm(original)
    np.testing.assert_array_equal(permuted, original[expected_order])
    np.testing.assert_array_equal(dm.map_element_perm_to_orig(permuted), original)
    assert dm.validate_all()


@pytest.mark.parametrize(
    ("metadata", "message"), [("etype", "element type"), ("mat", "material"), ("phys", "physics")]
)
@pytest.mark.parametrize("space", ["orig", "perm"])
def test_validation_rejects_mismatched_member(interleaved_mesh, metadata, message, space):
    dm = DomainManager(**interleaved_mesh, min_domain_size=1)
    dm.build_domains()
    member = int(dm.perm2orig[1]) if space == "orig" else 1
    getattr(dm, f"{metadata}_id_{space}")[member] += 1
    with pytest.raises(AssertionError, match=f"mismatched .*{message}"):
        dm.validate_all()


def test_validation_rejects_gaps_and_invalid_inverses(interleaved_mesh):
    dm = DomainManager(**interleaved_mesh, min_domain_size=1)
    dm.build_domains()
    dm.domains[1].start += 1
    with pytest.raises(AssertionError, match="Gap/overlap"):
        dm.validate_all()

    dm.build_domains()
    dm.orig2perm[0] = dm.orig2perm[1]
    with pytest.raises(AssertionError, match="mutual inverses"):
        dm.validate_all()


@pytest.mark.parametrize("domain_count", [1, 2, 8, 32, 128])
def test_setup_compares_domain_ids_in_one_pass(domain_count, monkeypatch):
    n = 256
    material_ids = np.arange(n) % domain_count
    dm = DomainManager(
        {0: np.arange(n * 8).reshape(n, 8)},
        np.zeros(n, dtype=np.int32),
        material_ids,
        np.ones(n, dtype=np.int32),
        np.column_stack((np.arange(n)[::-1], np.zeros((n, 2)))),
        min_domain_size=1,
    )
    comparisons = []

    class CountedDomainIds(np.ndarray):
        def __eq__(self, other):
            comparisons.append(self.size)
            return super().__eq__(other)

        def __ne__(self, other):
            comparisons.append(self.size)
            return super().__ne__(other)

    assign_ids = dm._assign_domain_ids

    def track_comparisons(keys):
        unique_keys, domain_ids = assign_ids(keys)
        return unique_keys, domain_ids.view(CountedDomainIds)

    monkeypatch.setattr(dm, "_assign_domain_ids", track_comparisons)
    dm.build_domains()
    assert len(dm.domains) == domain_count
    assert sum(comparisons) == n - 1
    for domain in dm.domains:
        np.testing.assert_array_equal(
            dm.get_elements_of_domain(domain.did, space="orig"),
            np.arange(n - domain_count + domain.mat, -1, -domain_count),
        )


def test_rebuild_invalidates_validation_and_active_dof_maps(interleaved_mesh, capsys):
    dm = DomainManager(**interleaved_mesh, min_domain_size=1)
    dm.build_domains()
    assert dm.validate_all()
    selected = dm.build_dof_map("plastic", lambda d: d.has_physics(DomainManager.PHYS_PLASTIC))
    assert selected.ndof > 0

    dm.enable_permutation = False
    dm.phys_id_orig.fill(DomainManager.PHYS_ELASTIC)
    dm.build_domains()
    np.testing.assert_array_equal(dm.perm2orig, np.arange(dm.NELM))
    assert dm.dof_maps == {}
    assert not dm.get_domains_with_physics(DomainManager.PHYS_PLASTIC)
    dm.print_summary()
    output = capsys.readouterr().out
    assert "Validated: False" in output
    assert "Morton sort enabled: False" in output
    assert dm.validate_all()


def test_morton_keys_fit_bit_budget(simple_mesh):
    dm = DomainManager(
        conn_per_type=simple_mesh["conn_per_type"],
        etype_id=simple_mesh["etype_id"],
        mat_id=simple_mesh["mat_id"],
        phys_id=simple_mesh["phys_id"],
        centroids=simple_mesh["centroids"],
        nnodes=simple_mesh["Nnodes"],
    )
    keys = dm._compute_morton_keys(simple_mesh["centroids"])
    assert keys.shape == (simple_mesh["NELM"],)
    assert keys.dtype == np.uint64
    assert keys.max() <= (1 << (3 * dm.morton_bits)) - 1


def test_morton_sort_disabled_without_centroids(simple_mesh):
    dm = DomainManager(
        conn_per_type=simple_mesh["conn_per_type"],
        etype_id=simple_mesh["etype_id"],
        mat_id=simple_mesh["mat_id"],
        phys_id=simple_mesh["phys_id"],
        centroids=None,
        enable_permutation=True,
        enable_morton_sort=True,
        nnodes=simple_mesh["Nnodes"],
    )
    dm.build_domains()
    assert dm.enable_morton_sort is False


def test_element_arrays_permute_and_map_back(domain_manager, simple_mesh):
    n = simple_mesh["NELM"]
    p2o = domain_manager.perm2orig
    data = np.arange(n, dtype=np.float32)
    np.testing.assert_array_equal(domain_manager.permute_element_array(data), data[p2o])
    gp = np.random.rand(n, 8, 6).astype(np.float32)
    np.testing.assert_allclose(domain_manager.permute_element_gp_array(gp), gp[p2o])
    np.testing.assert_array_equal(domain_manager.map_element_orig_to_perm(data), data[p2o])
    np.testing.assert_array_equal(
        domain_manager.map_element_perm_to_orig(data), data[domain_manager.orig2perm]
    )


def test_get_elements_of_domain_in_both_spaces(domain_manager):
    for domain in domain_manager.domains:
        perm = domain_manager.get_elements_of_domain(domain.did, space="perm")
        orig = domain_manager.get_elements_of_domain(domain.did, space="orig")
        np.testing.assert_array_equal(perm, np.arange(domain.start, domain.end))
        np.testing.assert_array_equal(perm, domain_manager.orig2perm[orig])


def test_dof_map_over_all_elements_covers_every_domain(any_dm):
    dm, _ = any_dm
    dofmap = dm.build_dof_map("u", lambda d: d.has_physics(DomainManager.PHYS_ELASTIC))
    assert 0 < dofmap.ndof <= dm.Nnodes
    assert dofmap.nodes.shape == dofmap.dof2node.shape == (dofmap.ndof,)
    assert dofmap.node2dof.shape == (dm.Nnodes,)
    for domain in dm.domains:
        assert dofmap.conn_dof_per_domain[domain.did].shape == (
            domain.nelem,
            dm.nverts_per_type[domain.etype],
        )
    assert dm.validate_dof_map(dofmap) is True


def test_partial_dof_map_is_compact_and_consistent(domain_manager):
    dm = domain_manager
    pff = dm.build_dof_map("phi", lambda d: d.has_physics(DomainManager.PHYS_PFF))
    assert 0 < pff.ndof < dm.Nnodes
    assert np.all(pff.nodes[:-1] <= pff.nodes[1:])

    dofmap = dm.build_dof_map("p", lambda d: d.phys & DomainManager.PHYS_PLASTIC)
    np.testing.assert_array_equal(dofmap.node2dof[dofmap.dof2node], np.arange(dofmap.ndof))
    for domain in dm.domains:
        conn = dm.get_domain_conn(domain.did)
        np.testing.assert_array_equal(dofmap.conn_dof_per_domain[domain.did], dofmap.node2dof[conn])


def test_dof_map_with_no_matching_elements_warns(domain_manager, monkeypatch):
    def unexpected_field(*args, **kwargs):
        pytest.fail("An empty selection must not allocate Taichi fields")

    monkeypatch.setattr(ti, "field", unexpected_field)
    with pytest.warns(UserWarning, match="No elements match predicate"):
        dofmap = domain_manager.build_dof_map("empty", lambda _: False, create_ti_fields=True)
    assert dofmap.ndof == 0
    assert dofmap.node2dof_ti is None
    assert dofmap.conn_dof_ti_per_domain == {}
    np.testing.assert_array_equal(dofmap.node2dof, -np.ones(domain_manager.Nnodes))
    for conn in dofmap.conn_dof_per_domain.values():
        np.testing.assert_array_equal(conn, -np.ones(conn.shape))
    assert domain_manager.validate_dof_map(dofmap)


def test_domain_lookup_by_key_and_physics(domain_manager):
    domain0 = domain_manager.domains[0]
    assert domain_manager.get_domain_by_key(*domain0.key).did == domain0.did
    for flag in (DomainManager.PHYS_PLASTIC, DomainManager.PHYS_PFF):
        found = domain_manager.get_domains_with_physics(flag)
        assert found
        assert all(d.has_physics(flag) for d in found)


def test_domain_info_properties():
    domain = DomainInfo(did=0, etype=1, mat=2, phys=0x07, start=10, end=20)
    assert domain.nelem == 10
    assert domain.key == (1, 2, 0x07)
    assert [domain.has_physics(f) for f in (0x01, 0x02, 0x04, 0x08)] == [True, True, True, False]


def test_uniform_mesh_forms_one_domain(simple_mesh):
    n = simple_mesh["NELM"]
    dm = DomainManager(
        conn_per_type={0: simple_mesh["conn_flat"]},
        etype_id=np.zeros(n, dtype=np.int32),
        mat_id=np.zeros(n, dtype=np.int32),
        phys_id=np.ones(n, dtype=np.int32),
        nnodes=simple_mesh["Nnodes"],
    )
    dm.build_domains()
    assert [(d.start, d.end) for d in dm.domains] == [(0, n)]


def test_domains_below_min_size_warn(simple_mesh):
    n = simple_mesh["NELM"]
    dm = DomainManager(
        conn_per_type={i: simple_mesh["conn_flat"][i : i + 1] for i in range(n)},
        etype_id=np.arange(n, dtype=np.int32),
        mat_id=np.zeros(n, dtype=np.int32),
        phys_id=np.ones(n, dtype=np.int32),
        min_domain_size=10,
        nnodes=simple_mesh["Nnodes"],
    )
    with pytest.warns(UserWarning, match="domains with <"):
        dm.build_domains()
    assert len(dm.domains) == n


@pytest.mark.parametrize("enable_permutation", [False, True])
def test_empty_mesh_builds_no_domains_or_fields(enable_permutation, monkeypatch):
    def unexpected_field(*args, **kwargs):
        pytest.fail("An empty mesh must not allocate Taichi fields")

    monkeypatch.setattr(ti, "field", unexpected_field)
    empty = np.empty(0, dtype=np.int32)
    dm = DomainManager(
        {0: np.empty((0, 8), dtype=np.int32)},
        empty,
        empty,
        empty,
        centroids=np.empty((0, 3)),
        enable_permutation=enable_permutation,
    )
    dm.build_domains()
    assert dm.NELM == dm.Nnodes == 0
    assert dm.domains == []
    np.testing.assert_array_equal(dm.perm2orig, empty)
    np.testing.assert_array_equal(dm.orig2perm, empty)
    with pytest.warns(UserWarning, match="No elements match predicate"):
        dofmap = dm.build_dof_map("empty", lambda _: True, create_ti_fields=True)
    assert dofmap.ndof == 0
    assert dofmap.node2dof_ti is None
    assert dofmap.conn_dof_ti_per_domain == {}
    assert dm.create_ti_int_field_from_np(empty) is None
    assert dm.validate_all()
    dm.print_summary()


def test_print_summary(domain_manager, capsys):
    domain_manager.print_summary()
    out = capsys.readouterr().out
    assert "DomainManager Summary" in out
    assert f"Elements: {domain_manager.NELM}" in out
    assert f"Domains: {len(domain_manager.domains)}" in out
