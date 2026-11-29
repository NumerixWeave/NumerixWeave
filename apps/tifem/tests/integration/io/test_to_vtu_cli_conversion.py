"""``tifem-to-vtu`` converts a fast-dump directory into VTU files (raw appended data) and a PVD series."""

import numpy as np

from tifem.cli.to_vtu import main
from tifem.IOPost.Output_New import FastDumpManager

# One HEX8 element on the unit cube.
_CONN = np.arange(8, dtype=np.int32).reshape(1, 8)
_X0 = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=np.float32,
)


def _write_dump(dump_dir):
    writer = FastDumpManager(dump_dir, nGP=8, use_async=False)
    writer.write_mesh_once(_X0, _CONN, np.array([12], dtype=np.uint8))
    for step, time in ((0, 0.0), (1, 1.0)):
        writer.begin_step(step, time=time, dt=1.0)
        writer.dump_field(np.zeros((8, 3), dtype=np.float32), "U")
        writer.end_step()
    writer.close()


def test_cli_writes_readable_vtu_files_and_pvd(tmp_path, taichi_initialized, capsys):
    dump_dir = tmp_path / "dump"
    _write_dump(dump_dir)

    code = main([str(dump_dir), "--no-spr", "--gp-mode", "none", "--arch", "cpu"])

    assert code == 0
    out_dir = dump_dir / "vtu"
    vtu_files = sorted(out_dir.glob("*.vtu"))
    assert len(vtu_files) == 2
    for vtu in vtu_files:
        header = vtu.read_bytes().split(b"<AppendedData", 1)[0].decode("utf-8")
        assert 'NumberOfPoints="8"' in header
        assert 'NumberOfCells="1"' in header
        assert 'Name="U"' in header
    assert "step_000001" in (out_dir / "series.pvd").read_text(encoding="utf-8")
    assert str(out_dir / "series.pvd") in capsys.readouterr().out
