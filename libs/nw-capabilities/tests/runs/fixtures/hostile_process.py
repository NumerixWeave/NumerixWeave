"""Real subprocess fixture for process-tree and event-stream tests."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def _structured(payload: dict[str, object]) -> None:
    print(f"NW_RUN_EVENT {json.dumps(payload, separators=(',', ':'))}", flush=True)


def _forever() -> None:
    while True:
        time.sleep(0.05)


def _ignore_termination() -> None:
    if os.name != "nt":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode")
    parser.add_argument("--tag", default="run")
    parser.add_argument("--pid-file", type=Path)
    parser.add_argument("--child-pid-file", type=Path)
    parser.add_argument("--outside", type=Path)
    args = parser.parse_args()

    if args.pid_file is not None:
        args.pid_file.write_text(str(os.getpid()), encoding="utf-8")

    if args.mode == "events":
        print(f"{args.tag}:stdout", flush=True)
        print(f"{args.tag}:stderr", file=sys.stderr, flush=True)
        _structured(
            {
                "kind": "progress",
                "progress": {"fraction": 0.5, "stage": args.tag},
            }
        )
        Path("result.txt").write_text(f"result:{args.tag}\n", encoding="utf-8")
        _structured(
            {
                "kind": "artifact",
                "artifact": {
                    "name": "result",
                    "path": "result.txt",
                    "media_type": "text/plain",
                },
            }
        )
        return 0

    if args.mode == "staged":
        content = Path("case.txt").read_text(encoding="utf-8")
        Path("result.txt").write_text(content.upper(), encoding="utf-8")
        return 0

    if args.mode == "artifact-escape":
        _structured(
            {
                "kind": "artifact",
                "artifact": {"name": "escape", "path": "../outside.txt"},
            }
        )
        return 0

    if args.mode == "artifact-symlink":
        assert args.outside is not None
        Path("leak.txt").symlink_to(args.outside)
        _structured(
            {
                "kind": "artifact",
                "artifact": {"name": "leak", "path": "leak.txt"},
            }
        )
        return 0

    if args.mode == "concurrent":
        for index in range(4):
            print(f"{args.tag}:{index}", flush=True)
            time.sleep(0.02)
        return 0

    if args.mode == "crash":
        print("crashing now", flush=True)
        return 7

    if args.mode == "sleep":
        _forever()

    if args.mode == "child":
        _forever()

    if args.mode == "descendant":
        assert args.child_pid_file is not None
        subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "child",
                "--pid-file",
                str(args.child_pid_file),
            ]
        )
        print("descendant-started", flush=True)
        _forever()

    if args.mode == "ignore-term-tree":
        assert args.child_pid_file is not None
        child_code = (
            "import os,signal,time,pathlib;"
            f"pathlib.Path({str(args.child_pid_file)!r}).write_text(str(os.getpid()));"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
            "time.sleep(3600)"
        )
        subprocess.Popen([sys.executable, "-c", child_code])
        _ignore_termination()
        print("ignore-tree-started", flush=True)
        _forever()

    if args.mode == "large-output":
        print("x" * 100_000, flush=True)
        _forever()

    if args.mode == "event-flood":
        for _ in range(20_000):
            print("x", flush=True)
        return 0

    if args.mode == "structured-event-flood":
        for index in range(20_000):
            _structured(
                {
                    "kind": "progress",
                    "progress": {"fraction": 0.5, "step": index, "total_steps": 20_000},
                }
            )
        return 0

    raise ValueError(f"unknown mode {args.mode!r}")


if __name__ == "__main__":
    raise SystemExit(main())
