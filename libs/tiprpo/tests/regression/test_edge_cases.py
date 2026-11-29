"""Mesh pre/post edge cases: zero-node patches, derived von Mises and Green-Lagrange VTU fields."""

from __future__ import annotations

import gc

import numpy as np
import pytest
import taichi as ti

from tiprpo.post.fast_dump import FastDumpManager
from tiprpo.post.mesh.vtu_assembler import VTUAssembler
from tiprpo.pre.mesh.quadrature_table import QuadratureTable
from tiprpo.pre.mesh.topology import MeshTopology

_UNIT_HEX_X0 = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ],
    dtype=np.float32,
)
_UNIT_HEX_CONN = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)
_UNIAXIAL_100 = np.array([[[100.0, 0.0, 0.0, 0.0, 0.0, 0.0]]], dtype=np.float32)


@pytest.fixture(scope="module", autouse=True)
def _taichi_cpu():
    gc.collect()
    ti.init(arch=ti.cpu)
    yield


def _bare_assembler(**attrs) -> VTUAssembler:
    assembler = object.__new__(VTUAssembler)
    for name, value in attrs.items():
        setattr(assembler, name, value)
    return assembler


def _dump_unit_hex(dump_dir, fields: dict[str, np.ndarray]) -> None:
    writer = FastDumpManager(dump_dir, nGP=1, use_async=False)
    writer.write_mesh_once(_UNIT_HEX_X0, _UNIT_HEX_CONN, np.array([12], dtype=np.uint8))
    writer.begin_step(0, time=0.0, dt=1.0e-7)
    for name, value in fields.items():
        writer.dump_field(value, name)
    writer.end_step()
    writer.close()


def test_mesh_topology_zero_node_incidence_preserves_length() -> None:
    topo = MeshTopology(conn=np.empty((0, 8), dtype=np.int32), Np=0)

    assert topo._get_node2ele_1ring() == []
    node_ptr, flat = topo.build_node_patches()
    assert node_ptr.tolist() == [0]
    assert flat.size == 0


def test_vtu_assembler_zero_node_patch_cache_preserves_length() -> None:
    assembler = _bare_assembler(
        Np=0,
        Ne=0,
        nv=8,
        conn=np.empty((0, 8), dtype=np.int32),
        Patch_Size=1,
        _node2ele_1ring=None,
        _node2ele_halo={},
    )

    assembler._ensure_node_patches()

    assert assembler._node2ele_1ring == []
    assert assembler._node2ele_halo[1] == []


def test_von_mises_is_derived_from_gauss_point_voigt_stress() -> None:
    kind, values = _bare_assembler(nGP=1)._derive_von_mises_field(_UNIAXIAL_100)

    assert kind == "gp"
    assert values.shape == (1, 1)
    np.testing.assert_allclose(values[0, 0], 100.0)


def test_green_lagrange_is_derived_from_a_uniform_extension() -> None:
    assembler = _bare_assembler(
        Np=8,
        Ne=1,
        nGP=1,
        conn=_UNIT_HEX_CONN,
        X0=_UNIT_HEX_X0,
        dNg=QuadratureTable(nv=8, nGP=1).dNg,
    )
    displacement = np.zeros((8, 3), dtype=np.float32)
    displacement[:, 0] = 0.1 * _UNIT_HEX_X0[:, 0]

    kind, values = assembler._derive_green_lagrange_field(displacement)

    assert kind == "gp"
    assert values.shape == (1, 1, 6)
    # E_xx = 0.1 + 0.1**2 / 2
    np.testing.assert_allclose(values[0, 0], [0.105, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1.0e-5)


@pytest.mark.parametrize(
    ("field", "assemble_kwargs"),
    [
        ("von_mises", {"do_SPR": True, "spr_fields": ["stress"]}),
        ("green_lagrange", {"do_SPR": False}),
    ],
)
def test_requested_derived_field_is_written(tmp_path, field, assemble_kwargs) -> None:
    displacement = np.zeros((8, 3), dtype=np.float32)
    displacement[:, 0] = 0.1 * _UNIT_HEX_X0[:, 0]
    dump_dir = tmp_path / "dump"
    _dump_unit_hex(dump_dir, {"displacement": displacement, "stress": _UNIAXIAL_100})

    out_dir = VTUAssembler(dump_dir).assemble(
        include_fields=[field], gp_mode="none", **assemble_kwargs
    )

    vtu_text = (out_dir / "time_0.000000000000e00_step_000000.vtu").read_text(
        encoding="utf-8", errors="ignore"
    )
    assert f'Name="{field}"' in vtu_text
