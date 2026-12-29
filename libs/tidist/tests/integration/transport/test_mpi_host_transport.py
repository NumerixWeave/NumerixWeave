"""The ``host`` transport over mpi4py, under ``mpiexec -n 2 python -m mpi4py``.

The exchange runs only where both mpi4py and an ``mpiexec`` are installed (developer
machines, cluster containers); CI has neither. The launcher search is tested everywhere.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import tidist


def _launcher_banner(path):
    """The lowercased ``--version`` output of ``path``, or ``None`` when it does not run."""
    try:
        done = subprocess.run([str(path), "--version"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    return (done.stdout + done.stderr).strip().lower()


def _mpi_launcher(directories=None):
    """The first MPI launcher in ``directories`` that is not Slurm's, with its banner.

    Defaults to ``/opt/openmpi/*/bin`` and then the ``PATH``. Some clusters install an
    ``mpiexec`` that only forwards to ``srun``; it is recognised by resolving to ``srun`` or
    by a version banner that starts with ``slurm``, which is how ``srun --version`` begins.
    A real launcher may sit beside ``srun`` in one directory. MPICH's banner names Slurm
    among its resource managers, so only the start of the banner is tested.

    Returns:
        ``(path, banner)``, or ``(None, "")`` when there is none.
    """
    if directories is None:
        directories = [*sorted(Path("/opt/openmpi").glob("*/bin")), *os.get_exec_path()]
    for directory in directories:
        for name in ("mpiexec", "mpirun"):
            path = Path(directory) / name
            if not (path.is_file() and os.access(path, os.X_OK)):
                continue
            if path.resolve().name == "srun":
                continue
            banner = _launcher_banner(path)
            if banner is not None and not banner.startswith("slurm"):
                return str(path), banner
    return None, ""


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


def _executable(path, text):
    path.write_text(text)
    path.chmod(0o755)
    return path


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")
def test_launcher_is_identified_by_banner_not_by_its_directory(tmp_path):
    shared = tmp_path / "bin"
    shared.mkdir()
    srun = _executable(shared / "srun", "#!/bin/sh\necho 'slurm 23.11.4'\n")
    mpiexec = _executable(shared / "mpiexec", "#!/bin/sh\necho 'mpiexec (Open MPI) 5.0.7'\n")
    assert _mpi_launcher([shared]) == (str(mpiexec), "mpiexec (open mpi) 5.0.7")

    wrapper = tmp_path / "wrapper"
    wrapper.mkdir()
    _executable(wrapper / "mpiexec", '#!/bin/sh\nexec "$(dirname "$0")/srun" "$@"\n')
    _executable(wrapper / "srun", "#!/bin/sh\necho 'slurm 23.11.4'\n")
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "mpirun").symlink_to(srun)
    assert _mpi_launcher([wrapper, linked]) == (None, "")
    assert _mpi_launcher([wrapper, linked, shared])[0] == str(mpiexec)


@pytest.mark.mpi
def test_mpi_exchange_collectives_and_timeout(tmp_path):
    launcher, banner = _mpi_launcher()
    if launcher is None or importlib.util.find_spec("mpi4py") is None:
        pytest.skip("needs mpi4py and mpiexec")
    script = tmp_path / "program.py"
    script.write_text(PROGRAM)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([_SRC, os.environ.get("PYTHONPATH", "")])}
    flags = (
        ["--oversubscribe"]
        if any(name in banner for name in ("open mpi", "prrte", "openrte"))
        else []
    )
    done = subprocess.run(
        [launcher, "-n", "2", *flags, sys.executable, "-m", "mpi4py", str(script)],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "mpi rank 0 ok" in done.stdout and "mpi rank 1 ok" in done.stdout
