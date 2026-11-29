"""Capture a Taichi ``print_ir`` dump of a command, in a subprocess, at file-descriptor level.

Taichi's C++ prints the IR bodies straight to the process's stdout file descriptor and the
stage titles to stderr, so ``contextlib.redirect_stdout`` captures nothing (the first
#934 capture came back empty). The command therefore runs in a subprocess whose fds 1 and
2 both point at the dump file (``> dump 2>&1``), which keeps every stage title just before
its body.

Environment set for the child (Taichi reads ``TI_<CONFIG KEY>`` in ``ti.init``):

- ``TI_PRINT_IR=1``.
- ``TI_OFFLINE_CACHE=0``: a kernel loaded from the offline cache is not compiled and
  prints no IR at all.
- ``TI_NUM_COMPILE_THREADS=1``: the per-task ``offload_to_executable`` sequences run on
  compile threads; one thread keeps their blocks from interleaving.
- ``TI_LOG_LEVEL=info``: the stage titles are info-level log lines, so an inherited
  quieter level (a job environment that exports ``TI_LOG_LEVEL=error``) would leave the
  IR bodies in the dump but drop every title. An inherited ``trace`` or ``debug`` is kept,
  since both still print info lines.
- ``PYTHONUNBUFFERED=1``.
- optional ``TI_CFG_OPTIMIZATION=0`` (the bounded lane that keeps the dead stores, L494)
  and ``TI_ARCH``.

Caveat: an explicit ``ti.init`` keyword beats its environment variable (only ``TI_ARCH``
overrides the ``arch`` keyword), and Taichi then logs ``Environment variable TI_X=...
overridden by ti.init argument "x"``. ``summarize_dump`` lists those lines; a script that
passes ``offline_cache=True``, ``print_ir=False`` or ``log_level=ti.WARN`` (no stage titles)
must be edited instead.

A pytest target gets ``-s`` appended (unless it already has ``-s``/``--capture``):
pytest's own fd-level capture would otherwise swallow the IR.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .ir_text import BLOCK_START, STAGE_TITLE

DEFAULT_ENV = {
    "TI_PRINT_IR": "1",
    "TI_OFFLINE_CACHE": "0",
    "TI_NUM_COMPILE_THREADS": "1",
    "TI_LOG_LEVEL": "info",
    "PYTHONUNBUFFERED": "1",
}
# Inherited log levels that still print the info-level stage titles.
_VERBOSE_LOG_LEVELS = frozenset({"trace", "debug"})
_OVERRIDDEN = re.compile(r"Environment variable (TI_\w+=\S*) overridden by ti\.init argument")


def build_env(
    *,
    cfg_off: bool = False,
    arch: str | None = None,
    extra: Mapping[str, str] | None = None,
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Child environment: the caller's, with the capture settings forced on top.

    The caller's Taichi cache and log settings never reach the child: the cache is off and
    the log level is at least ``info``. ``extra`` is applied last and can override anything.
    """
    env = dict(os.environ if base is None else base)
    inherited_level = env.get("TI_LOG_LEVEL", "").strip().lower()
    env.update(DEFAULT_ENV)
    if inherited_level in _VERBOSE_LOG_LEVELS:
        env["TI_LOG_LEVEL"] = inherited_level
    if cfg_off:
        env["TI_CFG_OPTIMIZATION"] = "0"
    if arch:
        env["TI_ARCH"] = arch
    env.update(extra or {})
    return env


def is_pytest(cmd: Sequence[str]) -> bool:
    names = [Path(c).name for c in cmd]
    if any(n in ("pytest", "py.test") for n in names[:1]):
        return True
    return any(cmd[i] == "-m" and cmd[i + 1] == "pytest" for i in range(len(cmd) - 1))


def prepare_command(cmd: Sequence[str]) -> list[str]:
    """Run a bare ``*.py`` with this interpreter; give a pytest target ``-s``."""
    cmd = list(cmd)
    if not cmd:
        raise ValueError("empty command")
    if cmd[0].endswith(".py"):
        cmd.insert(0, sys.executable)
    if is_pytest(cmd) and not any(c == "-s" or c.startswith("--capture") for c in cmd):
        cmd.append("-s")
    return cmd


@dataclass
class DumpSummary:
    path: Path
    size: int = 0
    blocks: int = 0
    titles: int = 0
    overridden: list[str] = field(default_factory=list)

    def warnings(self) -> list[str]:
        out = []
        if not self.blocks:
            out.append(
                "no kernel blocks: no compile printed IR. Check that the kernel is not "
                "loaded from the offline cache (an explicit offline_cache=True beats "
                "TI_OFFLINE_CACHE=0), that pytest runs with -s, and that print_ir is not "
                "forced off in ti.init."
            )
        elif not self.titles:
            out.append(
                "kernel blocks but no stage titles: every block will be attributed to '?'. "
                "The log level is above info (an explicit ti.init(log_level=...) beats "
                "TI_LOG_LEVEL, and --env TI_LOG_LEVEL=... replaces the info level capture "
                "sets), or stderr was not merged into the dump."
            )
        out += [f"ti.init argument beats {v}" for v in self.overridden]
        return out


def summarize_dump(path: str | Path) -> DumpSummary:
    path = Path(path)
    s = DumpSummary(path, size=path.stat().st_size if path.exists() else 0)
    if not s.size:
        return s
    with open(path, errors="replace") as fh:
        for line in fh:
            if line.startswith(BLOCK_START):
                s.blocks += 1
            elif STAGE_TITLE.search(line):
                s.titles += 1
            else:
                m = _OVERRIDDEN.search(line)
                if m and m.group(1) not in s.overridden:
                    s.overridden.append(m.group(1))
    return s


@dataclass
class CaptureResult:
    command: list[str]
    returncode: int | None  # None on timeout
    timed_out: bool
    summary: DumpSummary

    @property
    def exit_status(self) -> int:
        """Shell-style status: 124 on timeout, 128 + N when killed by signal N."""
        if self.timed_out:
            return 124
        rc = self.returncode or 0
        return 128 - rc if rc < 0 else rc

    def describe(self) -> str:
        s = self.summary
        if self.timed_out:
            status = "timed out (killed)"
        elif self.returncode is not None and self.returncode < 0:
            sig = -self.returncode
            try:
                name = signal.Signals(sig).name
            except ValueError:
                name = str(sig)
            status = f"killed by signal {name}"
            if sig == signal.SIGABRT:
                status += (
                    " (the Linux StoreInst::AssertOK abort of #909 / L494 / L496 looks like this)"
                )
        else:
            status = f"exit code {self.returncode}"
        lines = [
            f"dump {s.path}: {s.size} B, {s.blocks} kernel blocks, {s.titles} stage titles; {status}"
        ]
        lines += [f"warning: {w}" for w in s.warnings()]
        return "\n".join(lines)


def run_capture(
    cmd: Sequence[str],
    dump: str | Path,
    *,
    cfg_off: bool = False,
    arch: str | None = None,
    extra_env: Mapping[str, str] | None = None,
    timeout: float | None = None,
    cwd: str | Path | None = None,
) -> CaptureResult:
    """Run ``cmd`` with stdout and stderr both redirected (fd level) into ``dump``."""
    cmd = prepare_command(cmd)
    dump = Path(dump)
    dump.parent.mkdir(parents=True, exist_ok=True)
    env = build_env(cfg_off=cfg_off, arch=arch, extra=extra_env)
    timed_out = False
    with open(dump, "wb") as fh:
        proc = subprocess.Popen(
            cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=cwd, start_new_session=True
        )
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)  # the whole group: pytest workers too
            except (ProcessLookupError, AttributeError):
                proc.kill()
            proc.wait()
            rc = None
    return CaptureResult(cmd, rc, timed_out, summarize_dump(dump))
