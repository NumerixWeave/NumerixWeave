"""SlabOutputContext.prepare clears what an earlier run left in its directory.

A one-rank serial context runs the collective recovery in process. The leftovers are those of
a run that failed or was killed: a manifest and the file it published, temporaries, shards,
and serial-format handoff archives that no manifest lists (an export interrupted between its
two renames).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import tidist
from tipf.parallel.export import HANDOFF_MANIFEST, SHARD_DIR
from tipf.parallel.output import SlabOutputContext


def test_prepare_removes_unlisted_handoff_archives_and_every_leftover(tmp_path) -> None:
    (tmp_path / SHARD_DIR).mkdir()
    (tmp_path / SHARD_DIR / "handoff_label_rank0000.npz").write_bytes(b"shard")
    (tmp_path / "handoff_label.npz").write_bytes(b"complete but unlisted")
    (tmp_path / "handoff_continuous.npz").write_bytes(b"complete but unlisted")
    (tmp_path / ".handoff_continuous.npz.partial").write_bytes(b"half")
    (tmp_path / "stale_index.pvti").write_text("<VTKFile/>")
    (tmp_path / HANDOFF_MANIFEST).write_text(json.dumps({"published": ["stale_index.pvti"]}))
    (tmp_path / "parallel.json").write_text("{}")

    output = SlabOutputContext(tidist.serial_context(), SimpleNamespace(), tmp_path, chunk_bytes=64)
    output.prepare()

    assert sorted(p.name for p in tmp_path.iterdir()) == ["parallel.json", SHARD_DIR]
    assert not any((tmp_path / SHARD_DIR).iterdir())
