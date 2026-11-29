#!/usr/bin/env python3
"""Drift check for committed Taichi thermodynamics outputs.

Runs ``tools/regenerate_thermodynamics.py`` in dry-run mode (in-memory)
and compares each emitted source string against the committed file under
``libs/ticonstit/.../thermodynamics/generated/``. If anything differs,
emits a unified diff on stderr and exits 1.

Determinism note
----------------
The ``_MANIFEST.json`` stores two fields that legitimately vary across
environments without indicating real drift:

  * ``generated_at`` — ISO timestamp; the regenerator stamps "now".
  * ``sympy_version`` — set by the runtime environment. A fresh CI runner
    pulling a newer sympy bump would otherwise trip a false-positive
    drift. The actual generator output is verified bytewise via the
    per-file ``sha256``, so the version field is metadata.

The checker therefore compares:

  * the *source content* of each generated file (byte-exact); and
  * every manifest field EXCEPT ``generated_at`` and ``sympy_version``
    (both masked).

Exit codes
----------
::

    0  no drift — committed files match what the regenerator would produce
    1  drift detected — diff written to stderr
    2  infrastructure error (missing sympy, broken generator, missing
       manifest, etc.)

CI runs this tool as the drift gate for the generated thermodynamics sources.
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

# Import the regenerator as a sibling module without requiring the tools/
# directory to be a Python package. The script is invoked as
# `python tools/check_thermodynamics_generated.py`, so we extend sys.path
# inline to mirror that working layout.
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import regenerate_thermodynamics as regen  # noqa: E402 (deliberate late import)

_NONDETERMINISTIC_FIELDS = frozenset({"generated_at", "sympy_version"})


def _mask_nondeterministic(manifest: dict) -> dict:
    """Return a copy of *manifest* with non-deterministic fields stripped.

    Two manifest fields legitimately vary across environments without
    indicating real codegen drift:

      * ``generated_at`` — the regenerator stamps "now" each invocation.
      * ``sympy_version`` — set by the runtime environment; a fresh CI
        runner pulling a newer sympy bump would otherwise trip a
        false-positive drift.

    The actual emitted source is verified bytewise via the per-file
    ``sha256``, so both fields are metadata; we mask them so that drift
    detection compares only fields that genuinely indicate stale codegen.
    """
    masked = {"generated_files": []}
    for entry in manifest.get("generated_files", []):
        masked["generated_files"].append(
            {k: v for k, v in entry.items() if k not in _NONDETERMINISTIC_FIELDS}
        )
    return masked


# Backwards-compatibility alias: older callers (or tests) may import the
# pre-rename function. Kept as a thin shim so the rename does not break
# external consumers.
_mask_timestamp = _mask_nondeterministic


def check(*, verbose: bool = False) -> tuple[int, list[str]]:
    """Compare in-memory regeneration against committed outputs.

    Returns
    -------
    (exit_code, messages)
        ``exit_code`` follows the script's contract (0/1/2). ``messages``
        is a list of human-readable diff lines suitable for stderr.
    """
    try:
        files = regen.run_generators()
    except ImportError as exc:
        return 2, [f"error: sympy is required ({exc})"]
    except RuntimeError as exc:
        return 2, [f"error: {exc}"]

    diffs: list[str] = []

    # --- per-file content comparison -------------------------------------
    for f in files:
        on_disk = regen.GENERATED_DIR / f.path
        if not on_disk.exists():
            diffs.append(f"missing: {on_disk} (regenerator would emit this file)")
            continue
        committed = on_disk.read_text()
        if committed != f.content:
            diffs.extend(
                difflib.unified_diff(
                    committed.splitlines(keepends=True),
                    f.content.splitlines(keepends=True),
                    fromfile=f"committed/{f.path}",
                    tofile=f"regenerated/{f.path}",
                )
            )

    # --- manifest comparison (non-deterministic fields masked) -----------
    if not regen.MANIFEST_PATH.exists():
        # A missing manifest is an infrastructure problem, not codegen
        # drift: the regenerator was either never run or its output got
        # deleted. Exit 2 separates this from "the committed source is
        # stale relative to the generator" (which is what exit 1 means).
        return 2, [
            f"error: {regen.MANIFEST_PATH} not found.\n"
            f"  Run `python tools/regenerate_thermodynamics.py` to create it."
        ]

    committed_manifest = json.loads(regen.MANIFEST_PATH.read_text())
    fresh_manifest = regen.build_manifest(files)
    if _mask_nondeterministic(committed_manifest) != _mask_nondeterministic(fresh_manifest):
        diffs.extend(
            difflib.unified_diff(
                json.dumps(
                    _mask_nondeterministic(committed_manifest),
                    indent=2,
                    sort_keys=True,
                ).splitlines(keepends=True),
                json.dumps(
                    _mask_nondeterministic(fresh_manifest),
                    indent=2,
                    sort_keys=True,
                ).splitlines(keepends=True),
                fromfile="committed/_MANIFEST.json (generated_at + sympy_version masked)",
                tofile="regenerated/_MANIFEST.json (generated_at + sympy_version masked)",
            )
        )

    if diffs:
        return 1, diffs

    if verbose:
        return 0, [f"ok: {len(files)} generated file(s) match the regenerator output."]
    return 0, []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check committed thermodynamics outputs are up-to-date."
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Print a summary on success.")
    args = parser.parse_args(argv)

    code, messages = check(verbose=args.verbose)
    if code == 0:
        for line in messages:
            sys.stdout.write(line + ("\n" if not line.endswith("\n") else ""))
        return 0

    stream = sys.stderr
    if code == 1:
        stream.write(
            "DRIFT: committed thermodynamics outputs do not match the regenerator.\n"
            "Run `python tools/regenerate_thermodynamics.py` and commit the diff.\n"
            "\n"
        )
    for line in messages:
        stream.write(line if line.endswith("\n") else line + "\n")
    return code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
