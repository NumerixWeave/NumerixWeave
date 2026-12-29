"""Check a package of laws and elements: ``python -m ticonstit.user_law.check TARGET``.

``TARGET`` is the name of an installed distribution, or a package folder: write a folder with
a path separator, such as ``./my_laws``. The static check
covers every item. Each ``hardening/1`` and ``local_residual/1`` item that passes it is then
compiled and evaluated on the CPU (:mod:`ticonstit.user_law._check_device` lists the limits).
An ``element/1`` item has no code: its static check rebuilds the shape functions from the
basis and assembles the element on a distorted sample (positive Jacobian, positive lumped
mass, six rigid-body modes), so nothing is left to compile. The exit code is 0 when nothing
failed, else 1.

``--list`` shows the installed laws and elements, and for a refused one the reason.

A package that passes agreed with its own formula at the points tested. An error in a range
too narrow to be sampled can pass, and whether the formula is the right physics is not tested.
"""

import argparse
import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .packages import (
    RUNNABLE_KINDS,
    LawPackage,
    LawPackageError,
    PackageLawSpec,
    installed_element,
    installed_law,
    law_packages,
    source_package,
)
from .target_package import ELEMENT_KINDS, MANIFEST, check_package, item_group

# Seconds the two device processes of one law may take together. They need one to a few
# minutes; the limit only turns an endless compile or loop into a failure.
TIMEOUT_S = 900
# Lines of a failed process that are shown.
ERROR_LINES = 12
STATIC_ONLY = "static check only"
# An element is data; its static check is all there is to check.
NO_CODE = "no code, nothing to run"


def _row(item, check, value, ok=True, limit="", detail=""):
    return {"item": item, "check": check, "value": value, "limit": limit, "ok": ok,
            "detail": detail}  # fmt: skip


def find_packages(target: str) -> list[LawPackage]:
    """The package in a folder, or those of an installed distribution; ``FileNotFoundError``
    when there is neither. ``target`` is a folder when it contains a path separator or is
    ``.``, and otherwise only if no distribution has that name."""
    if target in (".", "..") or os.sep in target or "/" in target:
        return [source_package(target)]

    def key(name):
        return re.sub(r"[-_.]+", "-", name).lower()

    found = [p for p in law_packages() if key(p.distribution) == key(target)]
    if not found and Path(target).is_dir():
        return [source_package(target)]
    if not found:
        known = sorted({p.distribution for p in law_packages()})
        raise FileNotFoundError(
            f"{target!r} is neither a folder nor an installed distribution with laws or "
            f"elements; installed: {known}"
        )
    return found


class _Child:
    """The device checks of one law in a process of its own.

    The child gets the checked files themselves, not their paths. It ends when the pipe to
    its standard input closes, which happens at the latest when this process ends, however
    that comes about.
    """

    def __init__(self, law: PackageLawSpec, default_fp: str, folder: Path):
        origin = law.provenance
        self.rows, self.arrays = folder / f"{default_fp}.json", folder / f"{default_fp}.npz"
        job = {
            "distribution": origin.distribution,
            "version": origin.distribution_version,
            "package": str(law.root),
            "item": law.name,
            "files": {name: raw.decode("utf-8") for name, raw in law.files.items()},
            "default_fp": default_fp,
            "rows": str(self.rows),
            "arrays": str(self.arrays),
        }
        path = folder / f"{default_fp}.job.json"
        path.write_text(json.dumps(job), encoding="utf-8")
        # The child must import the same ticonstit, also when this process extended sys.path.
        search = os.pathsep.join(os.path.abspath(p) for p in sys.path)
        self.log = folder / f"{default_fp}.log"
        with self.log.open("w", encoding="utf-8") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-W", "ignore", "-m", f"{__package__}._check_device", str(path)],
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=folder,
                env={**os.environ, "PYTHONPATH": search},
            )

    def wait(self, deadline: float) -> str:
        """Wait until ``deadline``; the reason of a failure, empty after success."""
        try:
            code = self.process.wait(timeout=max(0.0, deadline - time.monotonic()))
            reason = f"ended with code {code}" if code else ""
        except subprocess.TimeoutExpired:
            self.stop()
            reason = f"was stopped; the device checks may take {TIMEOUT_S} s"
        if not reason:
            return ""
        lines = self.log.read_text("utf-8", errors="replace").splitlines()
        shown = [line for line in lines if line.strip()][-ERROR_LINES:]
        return "\n".join([f"the process {reason}", *shown])

    def stop(self) -> None:
        self.process.kill()
        self.process.wait()
        self.process.stdin.close()


def device_rows(law: PackageLawSpec) -> list[dict]:
    """The device checks of one law. The two precisions run side by side."""
    from ._check_device import RTOL_PRECISION, relative_error

    name = law.name
    with tempfile.TemporaryDirectory(prefix="nw_law_check_") as folder:
        deadline = time.monotonic() + TIMEOUT_S
        children: dict[str, _Child] = {}
        try:
            for fp in ("f64", "f32"):
                children[fp] = _Child(law, fp, Path(folder))
            faults = {fp: child.wait(deadline) for fp, child in children.items()}
        finally:  # also when the check is interrupted or the second start fails
            for child in children.values():
                child.stop()
        rows = [
            _row(name, f"device run, default_fp {fp}", "failed", False, detail=fault)
            for fp, fault in faults.items()
            if fault
        ]
        if not faults["f64"]:
            text = children["f64"].rows.read_text("utf-8")
            rows += [{"item": name, **row} for row in json.loads(text)]
        if any(faults.values()):
            return rows
        a, b = (np.load(children[fp].arrays) for fp in ("f64", "f32"))
        with a, b:
            # R and dR in Pa are compared to their own size, the rest is already scaled.
            errors = {k: relative_error(a[k], b[k], 0.0 if k in ("R", "dR") else 1.0) for k in a}
            for k in {"R", "dR"} & errors.keys():
                errors[k] = np.where(a[k] == b[k], 0.0, errors[k])
    worst = max(errors, key=lambda k: errors[k].max())
    error = float(errors[worst].max())
    ok = error <= RTOL_PRECISION
    detail = "" if ok else f"largest for {worst}: a constant takes the default precision"
    rows.append(_row(name, "same result with default_fp f32 and f64", f"{error:.1e}", ok,
                     f"{RTOL_PRECISION:.0e}", detail))  # fmt: skip
    return rows


def check(package: LawPackage) -> list[dict]:
    """All checks of one package, as rows of the printed table."""
    if package.root is None:
        return [_row("(package)", "installed files", "not found", False, detail=package.fault)]
    files: dict[str, bytes] = {}
    problems = check_package(package.root, entry_points=package.entry_points, files=files)
    items = package.items(files.get(MANIFEST))
    rows = []

    def add_static(name, found):
        rows.append(_row(name, "static check", f"{len(found)} problem(s)", not found,
                         detail="\n".join(map(str, found))))  # fmt: skip

    named = [(item_group(item), item["name"]) for item in items]
    own = {key: [p for p in problems if p.item is not None and p.concerns(*key)] for key in named}
    shared = [p for p in problems if not any(p in found for found in own.values())]
    if shared or not items:
        add_static("(package)", shared)
        rows[-1]["ok"] = False
    for item, key in zip(items, named, strict=True):
        name = item["name"]
        add_static(name, own[key])
        if item.get("kind") in ELEMENT_KINDS:
            if not (own[key] or shared):
                rows.append(_row(name, f"{item['kind']}: {NO_CODE}", ""))
        elif item.get("kind") not in RUNNABLE_KINDS:
            rows.append(_row(name, f"{item.get('kind')}: {STATIC_ONLY}", ""))
        elif own[key] or shared:
            rows.append(_row(name, "device checks", "not run", False))
        else:
            try:
                law = PackageLawSpec(package, name, files)
            except LawPackageError as exc:
                rows.append(_row(name, "usable as a law", "no", False,
                                 detail="\n".join(exc.errors)))  # fmt: skip
            else:
                print(f"{name}: compiling and running, about a minute or more ...",
                      file=sys.stderr, flush=True)  # fmt: skip
                rows.extend(device_rows(law))
    return rows


def summary(rows) -> str:
    """The last line. A package of which no law ran has not simply passed."""
    failed = sum(not row["ok"] for row in rows)
    if failed:
        return f"{failed} check(s) failed"
    static = sum(row["check"].endswith(STATIC_ONLY) for row in rows)
    note = f"{static} item(s) of a kind that cannot be run yet had the static check only"
    if len({row["item"] for row in rows}) == static:
        return f"nothing failed; {note}"
    return f"passed; {note}" if static else "passed"


def format_rows(rows) -> str:
    columns = ("item", "check", "value", "limit")
    table = [columns, *([str(row[c]) for c in columns] for row in rows)]
    widths = [max(len(line[i]) for line in table) for i in range(len(columns))]
    marks = ["", *("ok" if row["ok"] else "FAILED" for row in rows)]
    lines = []
    for line, mark, detail in zip(table, marks, ["", *(r["detail"] for r in rows)], strict=True):
        text = "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True))
        lines.append(f"{text}  {mark}".rstrip())
        lines += [f"    {part}" for part in detail.splitlines()]
    return "\n".join(lines)


def list_installed() -> str:
    """One line per installed law, with the reason for each one that is refused."""
    lines = []
    for package in law_packages():
        if package.root is None:
            lines += [f"{package.label}: cannot be used", f"    {package.fault}"]
        for name in package.names("laws"):
            try:
                installed_law(name)
                lines.append(f"{name}: usable, {package.label}")
            except LawPackageError as exc:
                lines.append(f"{name}: refused, {package.label}")
                lines += [f"    {part}" for error in exc.errors for part in error.splitlines()]
        for name in package.names("elements"):
            try:
                installed_element(name)
                lines.append(f"{name}: element, usable, {package.label}")
            except LawPackageError as exc:
                lines.append(f"{name}: element, refused, {package.label}")
                lines += [f"    {part}" for error in exc.errors for part in error.splitlines()]
    return "\n".join(lines) or "no installed distribution offers laws or elements"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ticonstit.user_law.check",
        description="Check a package of laws and elements (numerixweave-target/1).",
    )
    parser.add_argument("target", nargs="?", help="installed distribution or package folder")
    parser.add_argument(
        "--list", action="store_true", help="show the installed laws and elements and exit"
    )
    arguments = parser.parse_args(argv)
    if arguments.list:
        print(list_installed())
        return 0
    if arguments.target is None:
        parser.error("give a distribution, a folder or --list")
    with _terminated_like_interrupted():
        try:
            packages = find_packages(arguments.target)
        except (OSError, RuntimeError) as exc:
            print(exc)
            return 1
        rows = []
        for package in packages:
            print(f"{package.label}, {package.root}", flush=True)
            found = check(package)
            print(format_rows(found))
            rows += found
    print(summary(rows))
    return 0 if all(row["ok"] for row in rows) else 1


@contextlib.contextmanager
def _terminated_like_interrupted():
    """SIGTERM and SIGHUP raise ``SystemExit`` inside the block, so that the device processes
    and the temporary folder are removed as after Ctrl-C."""

    def leave(number, frame):
        sys.exit(128 + number)

    numbers = [getattr(signal, n) for n in ("SIGTERM", "SIGHUP") if hasattr(signal, n)]
    before = {number: signal.signal(number, leave) for number in numbers}
    try:
        yield
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


if __name__ == "__main__":
    sys.exit(main())
