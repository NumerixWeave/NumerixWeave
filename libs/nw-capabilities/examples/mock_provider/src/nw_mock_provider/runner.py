"""Deterministic subprocess used by the reference mock provider's run contract."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _emit_event(event: dict[str, Any]) -> None:
    print(f"NW_RUN_EVENT {json.dumps(event, separators=(',', ':'), sort_keys=True)}", flush=True)


def _complete() -> int:
    case = json.loads(Path("case.json").read_text(encoding="utf-8"))
    _emit_event(
        {
            "kind": "progress",
            "progress": {"fraction": 0.5, "stage": "mock run started"},
        }
    )
    result = {"mode": case["mode"], "status": "completed"}
    Path("result.json").write_text(
        json.dumps(result, separators=(",", ":"), sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _emit_event(
        {
            "artifact": {"name": "result", "path": "result.json"},
            "kind": "artifact",
        }
    )
    return 0


def _wait() -> int:
    _emit_event(
        {
            "kind": "progress",
            "progress": {"fraction": 0.1, "stage": "mock run waiting"},
        }
    )
    while True:
        time.sleep(0.05)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("complete", "wait"))
    args = parser.parse_args(argv)
    return _wait() if args.mode == "wait" else _complete()


if __name__ == "__main__":
    raise SystemExit(main())
