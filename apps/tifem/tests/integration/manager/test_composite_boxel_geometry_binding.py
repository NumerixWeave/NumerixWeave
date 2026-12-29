"""Composite-boxel geometry against the mesh: element ownership and the per-pair bindings.

The tiprpo geometry file must describe the configured voxel mesh element by element; pair
elements are bookkept under the card of their lower phase and bound to the pair's geometry and
phase stiffnesses.
"""

import numpy as np
import pytest
from _helpers.composite_boxel_column import (
    BLOCK,
    H,
    column_labels,
    composite_deck,
    uniaxial_strain_bcs,
    write_specimen,
)

pytest.importorskip("torch")

from tifem.Sim_managers.config.schema import SimConfig


def _config(tmp_path, labels, **kwargs):
    write_specimen(tmp_path, labels)
    return SimConfig(**composite_deck(tmp_path, dirichlet=uniaxial_strain_bcs(1.0e-7), **kwargs))


def test_pair_bindings_carry_the_geometry_and_the_phase_stiffness(tmp_path):
    from ticonstit.utils.elastic_tensor import isotropic_C4_from_Ev
    from tifem.Sim_managers.allocation.composite_boxel_geometry import composite_pair_bindings

    cfg = _config(tmp_path, column_labels(6, 2.75))
    (binding,) = composite_pair_bindings(cfg)
    assert binding.pair_code == 0 and binding.region == 4
    assert (binding.plus_phase, binding.minus_phase) == (0, 1)
    np.testing.assert_array_equal(binding.element_ids, [2])
    assert binding.c_plus[0] == 0.75
    np.testing.assert_allclose(binding.normal[0], [1.0, 0.0, 0.0], atol=1e-12)
    # A plane normal to x cuts the full h x h face: a_gamma = h^2 / h^3.
    np.testing.assert_allclose(binding.a_gamma[0], 1.0 / H, rtol=1e-12)
    np.testing.assert_array_equal(binding.C_plus, isotropic_C4_from_Ev(100.0e9, 0.0))
    np.testing.assert_array_equal(binding.C_minus, isotropic_C4_from_Ev(40.0e9, 0.0))


def test_pair_elements_are_owned_by_the_lower_phase_card(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    from tifem.Sim_managers.allocation.mat_phys_id_builder import build

    cfg = _config(tmp_path, column_labels(6, 2.75))
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory

    mesh = MeshFactory.create(cfg)
    mat_id, _phys = build(cfg, mesh)
    np.testing.assert_array_equal(mat_id, [0, 0, 0, 1, 1, 1])


def _build_mat_ids(cfg):
    from tifem.Sim_managers.allocation.mat_phys_id_builder import build
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory

    return build(cfg, MeshFactory.create(cfg))


def test_missing_geometry_file_is_refused(tmp_path, fresh_taichi_cpu_runtime_per_test):
    cfg = _config(tmp_path, column_labels(6, 2.75))
    (tmp_path / "geometry.npz").unlink()
    with pytest.raises(ValueError, match="geometry file not found"):
        _build_mat_ids(cfg)


def test_geometry_of_another_mesh_is_refused(tmp_path, fresh_taichi_cpu_runtime_per_test):
    from tiprpo.pre.microstructure.composite_boxel_mesh import (
        composite_boxel_geometry,
        write_composite_boxel_geometry,
    )

    cfg = _config(tmp_path, column_labels(6, 2.75))
    other = composite_boxel_geometry(column_labels(6, 3.25), BLOCK, H)
    write_composite_boxel_geometry(tmp_path / "geometry.npz", other)
    with pytest.raises(ValueError, match="does not match the mesh regions"):
        _build_mat_ids(cfg)


def test_geometry_with_another_element_count_is_refused(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    from tiprpo.pre.microstructure.composite_boxel_mesh import (
        composite_boxel_geometry,
        write_composite_boxel_geometry,
    )

    cfg = _config(tmp_path, column_labels(6, 2.75))
    other = composite_boxel_geometry(column_labels(5, 2.75), BLOCK, H)
    write_composite_boxel_geometry(tmp_path / "geometry.npz", other)
    with pytest.raises(ValueError, match="has 5 elements but the mesh has 6"):
        _build_mat_ids(cfg)


def test_multiphase_elements_are_refused(tmp_path, fresh_taichi_cpu_runtime_per_test):
    labels = column_labels(4, 1.75)
    labels[BLOCK, 0, 0] = 2  # element 1 now holds phases 0, 1 and 2
    write_specimen(tmp_path, labels)
    raw = composite_deck(
        tmp_path,
        phases=(0, 1, 2),
        moduli={0: 100.0e9, 1: 40.0e9, 2: 10.0e9},
        dirichlet=uniaxial_strain_bcs(1.0e-7),
    )
    cfg = SimConfig(**raw)
    with pytest.raises(ValueError, match="three or more phases"):
        _build_mat_ids(cfg)


def test_pair_phase_without_a_card_is_refused(tmp_path, fresh_taichi_cpu_runtime_per_test):
    labels = np.zeros((4 * BLOCK, BLOCK, BLOCK), dtype=np.int64)
    labels[2 * BLOCK - 1] = 2  # element 1 is cut between phases 0 and 2; no card has phase 2
    write_specimen(tmp_path, labels)
    cfg = SimConfig(**composite_deck(tmp_path, dirichlet=uniaxial_strain_bcs(1.0e-7)))
    with pytest.raises(ValueError, match="no material card claims"):
        _build_mat_ids(cfg)


def test_mesh_scaled_away_from_the_geometry_units_is_refused(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """A millimetre mesh with scale_factor 1e-3 against a millimetre geometry file.

    The node coordinates end up in metres but a_gamma stays per millimetre: the jump strain and
    the dissipation would be off by 1000, so the mismatch is refused with both sizes named.
    """
    write_specimen(tmp_path, column_labels(6, 2.75), h=1.0)
    raw = composite_deck(tmp_path, dirichlet=uniaxial_strain_bcs(1.0e-7))
    raw["mesh"]["scale_factor"] = 1.0e-3
    with pytest.raises(ValueError, match=r"element_size_xyz=\(1\.0, 1\.0, 1\.0\).*size \(0\.001"):
        _build_mat_ids(SimConfig(**raw))


def test_mesh_elements_permuted_within_a_region_are_refused(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    import meshio

    write_specimen(tmp_path, column_labels(6, 2.75))
    mesh = meshio.read(tmp_path / "specimen.inp")
    cells = mesh.cells[0].data.copy()
    cells[[3, 5]] = cells[[5, 3]]  # both in region 1: regions still match the geometry file
    mesh.cells[0] = meshio.CellBlock(mesh.cells[0].type, cells)
    meshio.write(tmp_path / "specimen.inp", mesh, file_format="abaqus")
    cfg = SimConfig(**composite_deck(tmp_path, dirichlet=uniaxial_strain_bcs(1.0e-7)))
    with pytest.raises(ValueError, match=r"grid order does not match the mesh: element [35] "):
        _build_mat_ids(cfg)


def test_sliver_phase_fraction_is_refused(tmp_path, fresh_taichi_cpu_runtime_per_test):
    import dataclasses

    from tiprpo.pre.microstructure.composite_boxel_mesh import write_composite_boxel_geometry

    _mesh, geom = write_specimen(tmp_path, column_labels(6, 2.75))
    c = geom.c_plus.copy()
    c[2] = 5.0e-4
    write_composite_boxel_geometry(tmp_path / "geometry.npz", dataclasses.replace(geom, c_plus=c))
    cfg = SimConfig(**composite_deck(tmp_path, dirichlet=uniaxial_strain_bcs(1.0e-7)))
    with pytest.raises(ValueError, match=r"phase fraction 0\.0005 below 0\.001"):
        _build_mat_ids(cfg)


def _three_phase_labels():
    """Phase 0 up to x = 2.75 h, phase 1 up to 4.5 h, phase 2 beyond: two pair elements."""
    labels = column_labels(6, 2.75)
    labels[round(4.5 * BLOCK) :] = 2
    return labels


def test_two_pair_codes_and_a_plus_phase_override_bind_their_own_geometry(tmp_path):
    from ticonstit.utils.elastic_tensor import isotropic_C4_from_Ev
    from tifem.Sim_managers.allocation.composite_boxel_geometry import composite_pair_bindings

    moduli = {0: 100.0e9, 1: 40.0e9, 2: 70.0e9}
    write_specimen(tmp_path, _three_phase_labels(), pairs=[(1, 0)])
    cfg = SimConfig(
        **composite_deck(
            tmp_path, phases=(0, 1, 2), moduli=moduli, dirichlet=uniaxial_strain_bcs(1.0e-7)
        )
    )
    by_pair = {(b.plus_phase, b.minus_phase): b for b in composite_pair_bindings(cfg)}
    assert set(by_pair) == {(1, 0), (1, 2)}
    flipped, default = by_pair[(1, 0)], by_pair[(1, 2)]
    np.testing.assert_array_equal(flipped.element_ids, [2])
    np.testing.assert_array_equal(default.element_ids, [4])
    assert flipped.region != default.region
    # The plus phase is phase 1 in both: its fraction, and the normal pointing out of it.
    assert flipped.c_plus[0] == 0.25 and default.c_plus[0] == 0.5
    np.testing.assert_allclose(flipped.normal[0], [-1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(default.normal[0], [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_array_equal(flipped.C_plus, isotropic_C4_from_Ev(40.0e9, 0.0))
    np.testing.assert_array_equal(flipped.C_minus, isotropic_C4_from_Ev(100.0e9, 0.0))
    np.testing.assert_array_equal(default.C_minus, isotropic_C4_from_Ev(70.0e9, 0.0))


def test_mesh_split_into_two_element_blocks_gives_the_same_assignment(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """Blocks of one element type are joined in file order, so the numbering does not change."""
    import meshio

    write_specimen(tmp_path, column_labels(6, 2.75))
    cfg = SimConfig(**composite_deck(tmp_path, dirichlet=uniaxial_strain_bcs(1.0e-7)))
    whole = _build_mat_ids(cfg)
    mesh = meshio.read(tmp_path / "specimen.inp")
    cells = mesh.cells[0].data
    block_type = mesh.cells[0].type
    mesh = meshio.Mesh(
        mesh.points,
        [meshio.CellBlock(block_type, cells[:3]), meshio.CellBlock(block_type, cells[3:])],
        point_sets=mesh.point_sets,
        cell_sets={
            name: [ids[ids < 3], ids[ids >= 3] - 3]
            for name, (ids,) in ((k, v) for k, v in mesh.cell_sets.items() if len(v) == 1)
        },
    )
    meshio.write(tmp_path / "specimen.inp", mesh, file_format="abaqus")
    assert len(meshio.read(tmp_path / "specimen.inp").cells) == 2
    split = _build_mat_ids(cfg)
    assert len(np.unique(whole[0])) > 1
    for got, want in zip(split, whole, strict=True):
        np.testing.assert_array_equal(got, want)


def test_geometry_without_a_pair_element_is_refused(tmp_path):
    from tifem.Sim_managers.allocation.composite_boxel_geometry import (
        CompositeGeometryError,
        composite_pair_bindings,
    )

    cfg = _config(tmp_path, column_labels(6, 3.0))  # the phase change is on an element face
    with pytest.raises(CompositeGeometryError, match="geometry file has no pair element"):
        composite_pair_bindings(cfg)


def test_compact_field_storage_is_refused(tmp_path):
    from types import SimpleNamespace

    from tifem.Sim_managers.factories.composite_boxel_route import (
        build_composite_boxel_operator,
    )

    cfg = _config(tmp_path, column_labels(6, 2.75))
    sim = SimpleNamespace(fields=SimpleNamespace(metadata=SimpleNamespace(mode="compact")))
    with pytest.raises(NotImplementedError, match="global field storage"):
        build_composite_boxel_operator(cfg, sim)
