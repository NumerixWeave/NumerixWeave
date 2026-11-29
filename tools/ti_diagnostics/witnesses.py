"""Tiny witness kernels for the two Taichi 1.7.4 defects the diagnostics look for.

Each witness compiles in seconds on the CPU. ``taichi`` is imported inside the functions,
so importing this module (and the rest of the package) never needs Taichi.

- ``stores``: a scalar local reassigned with a vector (``a, _ = scalar pair`` then
  ``b, _ = vector pair``). The frontend accepts it and the CHI IR carries a ``local store``
  of a ``Tensor (3) f64`` into an ``f64`` slot (#909, L494, L496). macOS arm64 compiles it;
  the Linux wheel aborts the process at the first launch (``StoreInst::AssertOK``). Only the
  bounded lane (``TI_CFG_OPTIMIZATION=0``) keeps the dead store in the printed IR.
- ``offload``: a top-level kernel body with a scalar ``i32`` local and a ``Vector(81) f64``
  local used across two non-static loops. The offload pass splits the body into four
  tasks and moves both locals to the global temporary buffer (#934, L497). It does NOT
  reproduce the misaligned offset: here Taichi 1.7.4 places the tensor at 648 (a multiple
  of its own size), not at 4. The 4-mod-8 placement of the real hill48 kernel comes from an
  allocation path these few lines do not reach; the alignment check is covered by a
  fixture cut from that kernel's layout.
- ``offload-nested``: the same body inside ``for _ in range(1):``: no global temporaries.
  This is the #934 fix pattern.

The witnesses do not set ``print_ir`` or ``offline_cache`` themselves: run them through
``python -m tools.ti_diagnostics witness <name>``, which sets ``TI_PRINT_IR=1`` and
``TI_OFFLINE_CACHE=0`` in a subprocess. Run directly, this file takes the witness name as
its only argument (``TI_ARCH`` picks the backend, CPU by default).
"""

from __future__ import annotations

import signal
import sys
from dataclasses import dataclass
from pathlib import Path

WITNESSES = ("stores", "offload", "offload-nested")


def _init():
    import taichi as ti

    ti.init(arch=ti.cpu, default_fp=ti.f64)
    return ti


def stores_witness() -> float:
    """Compile and run the reused-throwaway-name kernel; return ``out[0]`` (``1.0 + 3.0``)."""
    ti = _init()

    @ti.func
    def scalar_pair():
        return 1.0, 2.0

    @ti.func
    def vector_pair():
        return 3.0, ti.Vector([4.0, 5.0, 6.0])

    out = ti.field(ti.f64, shape=1)

    @ti.kernel
    def reused_name_witness():
        a, _ = scalar_pair()
        b, _ = vector_pair()  # a Tensor(3) f64 stored into the f64 slot of ``_``
        out[0] = a + b

    reused_name_witness()
    ti.sync()
    return float(out[0])


def offload_witness(nested: bool = False) -> list[float]:
    """Compile and run the top-level (or wrapped) two-loop kernel; return ``out[[0, 1, 80, 81]]``."""
    ti = _init()
    flag_f = ti.field(ti.i32, shape=())
    out = ti.field(ti.f64, shape=82)
    flag_f[None] = 1

    @ti.kernel
    def offload_toplevel_witness():
        flag = flag_f[None]
        v = ti.Vector.zero(ti.f64, 81)
        for n in range(81):
            if flag == 1:
                v[n] = 0.5 * n
        for n in range(81):
            out[n] = v[n]
        out[81] = flag

    @ti.kernel
    def offload_nested_witness():
        for _ in range(1):
            flag = flag_f[None]
            v = ti.Vector.zero(ti.f64, 81)
            for n in range(81):
                if flag == 1:
                    v[n] = 0.5 * n
            for n in range(81):
                out[n] = v[n]
            out[81] = flag

    (offload_nested_witness if nested else offload_toplevel_witness)()
    ti.sync()
    values = out.to_numpy()
    return [float(values[i]) for i in (0, 1, 80, 81)]


def run(name: str) -> str:
    """Run one witness by name and return a one-line result."""
    if name == "stores":
        return f"stores out[0]={stores_witness()}"
    if name in ("offload", "offload-nested"):
        return f"{name} out[0,1,80,81]={offload_witness(nested=name == 'offload-nested')}"
    raise ValueError(f"unknown witness {name!r}; expected one of {WITNESSES}")


@dataclass
class SelfCheck:
    name: str
    ok: bool
    text: str
    capture: object  # capture.CaptureResult


def self_check(
    name: str, dump: str | Path, *, arch: str | None = None, timeout: float | None = 300
) -> SelfCheck:
    """Capture one witness in a subprocess and check that the analysis sees its pattern.

    ``stores`` runs in the bounded lane (``TI_CFG_OPTIMIZATION=0``) and passes when the
    scanner reports the ``Tensor (3) f64`` into ``*f64`` store; off macOS the compile may
    abort instead (SIGABRT, L494), which also counts as the pattern. ``offload`` passes
    when the kernel has several tasks and at least one global temporary,
    ``offload-nested`` when it has no global temporary.
    """
    # Package imports here, so this file still runs as a stand-alone script.
    from .capture import run_capture
    from .offload import analyze_dump, format_report
    from .stores import format_result, scan_dump

    if name not in WITNESSES:
        raise ValueError(f"unknown witness {name!r}; expected one of {WITNESSES}")
    cap = run_capture(
        [sys.executable, str(Path(__file__).resolve()), name],
        dump,
        cfg_off=name == "stores",
        arch=arch,
        timeout=timeout,
    )
    lines = [cap.describe()]
    if name == "stores":
        if cap.returncode is not None and cap.returncode < 0:
            ok = cap.returncode == -signal.SIGABRT
            lines.append(
                "the witness aborted the compile: the Linux behaviour of the pattern (L494)"
                if ok
                else "the witness died with an unexpected signal"
            )
        else:
            res = scan_dump(dump)
            lines.append(format_result(res))
            ok = cap.returncode == 0 and any(
                k.startswith("reused_name_witness") for k, *_ in res.mismatches
            )
    else:
        kernel = (
            "offload_nested_witness" if name == "offload-nested" else "offload_toplevel_witness"
        )
        reports = analyze_dump(dump, kernel=kernel)
        lines += [format_report(r) for r in reports]
        if cap.returncode != 0 or len(reports) != 1:
            ok = False
        elif name == "offload":
            ok = len(reports[0].tasks) > 1 and len(reports[0].layout) > 0
        else:
            ok = len(reports[0].layout) == 0
    lines.append(f"witness {name}: {'pattern seen' if ok else 'pattern NOT seen'}")
    return SelfCheck(name, ok, "\n".join(lines), cap)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in WITNESSES:
        print(f"usage: witnesses.py {{{'|'.join(WITNESSES)}}}", file=sys.stderr)
        sys.exit(2)
    print("WITNESS", run(sys.argv[1]), flush=True)
