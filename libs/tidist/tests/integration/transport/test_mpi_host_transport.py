"""The ``host`` transport over mpi4py, under ``mpiexec -n 2 python -m mpi4py``.

Runs only where both mpi4py and an ``mpiexec`` are installed (developer machines, cluster
containers); CI has neither.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import tidist

pytestmark = pytest.mark.mpi

_MPIEXEC = shutil.which("mpiexec")
_SRC = str(Path(tidist.__file__).resolve().parents[1])

PROGRAM = textwrap.dedent(
    """
    import numpy as np

    import tidist
    from tidist.transport import Message, TransportTimeout

    ctx = tidist.init("host", host_backend="mpi", timeout=60)
    t = ctx.transport
    assert t.name() == "mpi" and ctx.size == 2
    peer = 1 - ctx.rank
    for k, dtype in enumerate(("float32", "float64", "int32", "int64", "int8")):
        out = (np.arange(5) + 10 * ctx.rank).astype(dtype)
        inn = np.zeros(5, dtype=dtype)
        t.exchange([Message(peer, k, out), Message(peer, 20, np.zeros(0))],
                   [Message(peer, 20, np.zeros(0)), Message(peer, k, inn)])
        assert np.array_equal(inn, (np.arange(5) + 10 * peer).astype(dtype)), dtype
    assert t.allgather_object(ctx.rank) == [0, 1]
    assert t.allgather_array(np.array([ctx.rank], dtype=np.int64)).tolist() == [[0], [1]]
    t.barrier()
    try:
        t.exchange([], [Message(peer, 30, np.zeros(1))], timeout=0.5)
        raise AssertionError("no timeout")
    except TransportTimeout:
        pass
    print(f"mpi rank {ctx.rank} ok", flush=True)
    """
)


@pytest.mark.skipif(
    _MPIEXEC is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpi4py and mpiexec",
)
def test_mpi_exchange_collectives_and_timeout(tmp_path):
    script = tmp_path / "program.py"
    script.write_text(PROGRAM)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([_SRC, os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run(
        [_MPIEXEC, "-n", "2", sys.executable, "-m", "mpi4py", str(script)],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "mpi rank 0 ok" in done.stdout and "mpi rank 1 ok" in done.stdout
