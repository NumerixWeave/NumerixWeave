"""TiFEM capability child process that runs one simulation from a YAML path.

Usage: ``python -m tifem.capabilities.support.runner_subprocess <yaml_path>``.
stdout is line-buffered so per-step progress streams to the parent; exit code
is 0 on success, non-zero with a traceback on stderr otherwise.
"""

from __future__ import annotations

import os
import sys
import traceback

# Keep the Taichi banner out of the event stream even outside the package context.
os.environ.setdefault("ENABLE_TAICHI_HEADER_PRINT", "False")


def _reconfigure_line_buffered() -> None:
    """Force stdout/stderr to line buffering; a pipe would otherwise block-buffer the event stream."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(line_buffering=True)
            except (ValueError, OSError):
                # Stream may be detached; the parent's ``bufsize=1`` is the primary guarantee.
                pass


def main(argv: list[str]) -> int:
    """Run one simulation; ``argv`` excludes the program name and holds exactly the YAML path."""
    _reconfigure_line_buffered()

    if len(argv) != 1:
        print(
            "usage: python -m tifem.capabilities.support.runner_subprocess <yaml_path>",
            file=sys.stderr,
            flush=True,
        )
        return 2

    yaml_path = argv[0]

    try:
        # Deferred imports: misuse fails fast without the Taichi import.
        import taichi as ti

        from tifem.Sim_managers.config.loader import ConfigLoader
        from tifem.Sim_managers.unified_manager import UnifiedSimManager

        # UnifiedSimManager does not call ti.init(); mirror the demo run.py (CPU default, TI_BACKEND, f64).
        backend_name = os.environ.get("TI_BACKEND", "cpu").lower()
        backend = {
            "cpu": ti.cpu,
            "cuda": ti.cuda,
            "metal": ti.metal,
            "vulkan": ti.vulkan,
        }.get(backend_name, ti.cpu)
        print(f"[runner] ti.init(arch={backend_name})", flush=True)
        ti.init(arch=backend, default_fp=ti.f64)

        print(f"[runner] loading config: {yaml_path}", flush=True)
        config = ConfigLoader.load(yaml_path)

        print("[runner] building UnifiedSimManager", flush=True)
        manager = UnifiedSimManager(config=config)

        print("[runner] starting run()", flush=True)
        manager.run()

        print("[runner] run() completed", flush=True)
        return 0
    except BaseException as e:
        if isinstance(e, SystemExit) and (e.code == 0 or e.code is None):
            return 0
        # Non-zero exits and interrupts: traceback to stderr, merged into the parent's pipe.
        print("[runner] run() failed:", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.stderr.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
