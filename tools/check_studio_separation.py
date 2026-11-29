#!/usr/bin/env python3
"""Executable repository-separation and retired-GUI absence check."""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

APP_IDS = frozenset({"tifem", "tifft", "tipf"})
CAPABILITY_SOURCE = Path("libs/nw-capabilities/src/nw_capabilities")
AUTHORITATIVE_OPENAPI = Path("libs/nw-capabilities/src/nw_capabilities/openapi-v1.json")
STUDIO_OPENAPI = Path("protocol/openapi-v1.json")
STUDIO_PROTOCOL_CHECK = Path("scripts/check_protocol_sync.mjs")
NUMERIXWEAVE_REPOSITORY = "NumerixWeave/NumerixWeave"
STUDIO_REPOSITORY = "NumerixWeave/NW_Studio"


def legacy_gui_violations(repo_root: Path) -> list[str]:
    """Return tracked files or working-tree entries under the retired gui/."""
    result = subprocess.run(
        ["git", "ls-files", "--", "gui"],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or f"git diff exited {result.returncode}"
        return [f"cannot inspect retired gui/ paths: {detail}"]
    tracked = [path for path in result.stdout.splitlines() if path and (repo_root / path).exists()]
    if tracked:
        return [f"retired gui/ path is still tracked: {path}" for path in tracked]
    gui_root = repo_root / "gui"
    if gui_root.exists():
        return ["retired gui/ directory still exists in the working tree"]
    return []


def capability_boundary_violations(repo_root: Path) -> list[str]:
    """Reject app imports and literal app-id dispatch in generic protocol code."""

    source_root = repo_root / CAPABILITY_SOURCE
    failures: list[str] = []
    for path in sorted(source_root.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf8"), filename=str(path))
        except (OSError, SyntaxError) as error:
            failures.append(f"{path.relative_to(repo_root)}: cannot scan Python AST: {error}")
            continue
        for node in ast.walk(tree):
            imported = _imported_app(node)
            if imported is not None:
                failures.append(
                    f"{path.relative_to(repo_root)}:{node.lineno}: generic capability code imports {imported}"
                )
            if isinstance(node, (ast.If, ast.IfExp)):
                app_ids = _literal_app_ids(node.test)
                if app_ids:
                    failures.append(
                        f"{path.relative_to(repo_root)}:{node.lineno}: generic app-id branch on "
                        f"{', '.join(sorted(app_ids))}"
                    )
            if isinstance(node, ast.Match):
                for case in node.cases:
                    app_ids = _literal_app_ids(case.pattern)
                    if app_ids:
                        failures.append(
                            f"{path.relative_to(repo_root)}:{node.lineno}: generic app-id match on "
                            f"{', '.join(sorted(app_ids))}"
                        )
                        break
    return failures


def studio_scan_violations(studio_root: Path) -> list[str]:
    """Run Studio's own independent source/dependency/submodule scan."""

    scan = studio_root / "scripts/check_source_imports.mjs"
    if not scan.is_file():
        return [f"Studio boundary scanner is missing: {scan}"]
    result = subprocess.run(
        ["node", str(scan)],
        cwd=studio_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return []
    detail = (result.stderr or result.stdout).strip()
    return [f"Studio source/dependency boundary scan failed: {detail}"]


def checkout_ref_violations(repo_root: Path, expected_ref: str, label: str) -> list[str]:
    """Require a checkout HEAD to resolve exactly to its declared provenance ref."""

    if re.fullmatch(r"[0-9a-fA-F]{40}", expected_ref) is None:
        return [f"{label} ref must be an exact 40-character commit SHA, got {expected_ref!r}"]
    resolved: dict[str, str] = {}
    for name, ref in (("HEAD", "HEAD"), ("declared ref", f"{expected_ref}^{{commit}}")):
        result = subprocess.run(
            ["git", "rev-parse", "--verify", ref],
            cwd=repo_root,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or f"git rev-parse exited {result.returncode}"
            return [f"cannot verify {label} {name} {ref!r}: {detail}"]
        resolved[name] = result.stdout.strip()
    if resolved["HEAD"] != resolved["declared ref"]:
        return [
            f"{label} HEAD {resolved['HEAD']} does not match declared ref "
            f"{expected_ref} ({resolved['declared ref']})"
        ]
    return []


def checkout_repository_violations(
    repo_root: Path, expected_repository: str, label: str
) -> list[str]:
    """Require origin to identify the declared GitHub repository."""

    result = subprocess.run(
        ["git", "remote", "get-url", "origin"],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or f"git remote exited {result.returncode}"
        return [f"cannot verify {label} repository provenance: {detail}"]
    remote = result.stdout.strip().removesuffix(".git").rstrip("/")
    accepted = {
        f"https://github.com/{expected_repository}",
        f"ssh://git@github.com/{expected_repository}",
        f"git@github.com:{expected_repository}",
    }
    if remote not in accepted:
        return [f"{label} origin {result.stdout.strip()!r} does not identify {expected_repository}"]
    return []


def checkout_input_violations(repo_root: Path, relative_path: Path, label: str) -> list[str]:
    """Require a combined-gate input to be tracked and unchanged from HEAD."""

    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", str(relative_path)],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if tracked.returncode != 0:
        return [f"{label} input is not tracked at the declared commit: {relative_path}"]
    clean = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", str(relative_path)],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if clean.returncode == 0:
        return []
    if clean.returncode == 1:
        return [f"{label} input differs from the declared commit: {relative_path}"]
    detail = clean.stderr.strip() or f"git diff exited {clean.returncode}"
    return [f"cannot verify {label} input {relative_path}: {detail}"]


def protocol_artifact_violations(repo_root: Path, studio_root: Path) -> list[str]:
    """Validate and byte-compare the real protocol artifacts in two checkouts."""

    artifacts = (
        ("NumerixWeave authoritative", repo_root / AUTHORITATIVE_OPENAPI),
        ("Studio vendored", studio_root / STUDIO_OPENAPI),
    )
    contents: dict[str, bytes] = {}
    failures: list[str] = []
    for label, path in artifacts:
        try:
            payload = path.read_bytes()
        except OSError as error:
            failures.append(f"{label} OpenAPI artifact is unavailable at {path}: {error}")
            continue
        try:
            parsed = json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            failures.append(f"{label} OpenAPI artifact is malformed at {path}: {error}")
            continue
        if not isinstance(parsed, dict) or not str(parsed.get("openapi", "")).startswith("3."):
            failures.append(f"{label} artifact is not an OpenAPI 3 document: {path}")
            continue
        contents[label] = payload
    if failures:
        return failures
    if contents["NumerixWeave authoritative"] != contents["Studio vendored"]:
        return [
            "Studio protocol/openapi-v1.json differs byte-for-byte from NumerixWeave's "
            "authoritative libs/nw-capabilities/src/nw_capabilities/openapi-v1.json"
        ]
    return []


def studio_protocol_sync_violations(repo_root: Path, studio_root: Path) -> list[str]:
    """Invoke Studio's check:protocol-sync package command against NumerixWeave."""

    package_json = studio_root / "package.json"
    check_script = studio_root / STUDIO_PROTOCOL_CHECK
    if not package_json.is_file():
        return [f"Studio package command manifest is missing: {package_json}"]
    try:
        package = json.loads(package_json.read_text(encoding="utf8"))
    except (OSError, json.JSONDecodeError) as error:
        return [f"Studio package command manifest is malformed: {error}"]
    command = package.get("scripts", {}).get("check:protocol-sync")
    if not isinstance(command, str) or not command.strip():
        return ["Studio package.json does not define check:protocol-sync"]
    if not check_script.is_file():
        return [f"Studio protocol-sync implementation is missing: {check_script}"]

    authoritative = (repo_root / AUTHORITATIVE_OPENAPI).resolve()
    try:
        result = subprocess.run(
            [
                "pnpm",
                "--dir",
                str(studio_root),
                "check:protocol-sync",
                "--",
                "--authoritative",
                str(authoritative),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as error:
        return [f"cannot invoke Studio check:protocol-sync: {error}"]
    if result.returncode == 0:
        return []
    detail = (result.stderr or result.stdout).strip()
    return [f"Studio check:protocol-sync failed: {detail}"]


def _imported_app(node: ast.AST) -> str | None:
    if isinstance(node, ast.Import):
        roots = {alias.name.split(".", 1)[0] for alias in node.names}
    elif isinstance(node, ast.ImportFrom) and node.module:
        roots = {node.module.split(".", 1)[0]}
    else:
        return None
    return next(iter(sorted(roots & APP_IDS)), None)


def _literal_app_ids(node: ast.AST) -> set[str]:
    return {
        child.value.lower()
        for child in ast.walk(node)
        if isinstance(child, ast.Constant)
        and isinstance(child.value, str)
        and child.value.lower() in APP_IDS
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--studio-root", type=Path)
    parser.add_argument("--numerixweave-ref")
    parser.add_argument("--studio-ref")
    args = parser.parse_args(argv)
    root = args.root.resolve()

    failures = legacy_gui_violations(root)
    failures.extend(capability_boundary_violations(root))
    if args.studio_root is not None:
        if not args.numerixweave_ref or not args.studio_ref:
            parser.error(
                "--studio-root requires --numerixweave-ref and --studio-ref provenance inputs"
            )
        studio_root = args.studio_root.resolve()
        failures.extend(
            checkout_repository_violations(root, NUMERIXWEAVE_REPOSITORY, "NumerixWeave")
        )
        failures.extend(checkout_repository_violations(studio_root, STUDIO_REPOSITORY, "Studio"))
        failures.extend(checkout_ref_violations(root, args.numerixweave_ref, "NumerixWeave"))
        failures.extend(checkout_ref_violations(studio_root, args.studio_ref, "Studio"))
        failures.extend(
            checkout_input_violations(root, AUTHORITATIVE_OPENAPI, "NumerixWeave OpenAPI")
        )
        for relative_path, label in (
            (STUDIO_OPENAPI, "Studio OpenAPI"),
            (Path("package.json"), "Studio command manifest"),
            (STUDIO_PROTOCOL_CHECK, "Studio protocol-sync implementation"),
        ):
            failures.extend(checkout_input_violations(studio_root, relative_path, label))
        failures.extend(studio_scan_violations(studio_root))
        artifact_failures = protocol_artifact_violations(root, studio_root)
        failures.extend(artifact_failures)
        if not artifact_failures:
            failures.extend(studio_protocol_sync_violations(root, studio_root))

    if failures:
        print("Studio separation gate failed:", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        return 1
    checked = "retired GUI absence and generic capability boundaries"
    if args.studio_root is not None:
        checked += ", Studio boundaries, checkout refs, and cross-repository protocol sync"
    print(f"Studio separation gate passed: {checked}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
