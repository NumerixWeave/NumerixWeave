#!/usr/bin/env python3
"""Refuse files above a size limit unless they are named in the allowlist.

Bulk data belongs outside Git: keep the bytes on My Book or the cluster and
commit a manifest with path, bytes and sha256 (DATA_MANIFEST.md, the FE2
LOCAL_ONLY_MANIFEST_*.json files). This check stops a large file before it
reaches history, where it can no longer be removed from main.

Modes:
  --staged  check files added or modified in the index (the pre-commit hook)
  --all     check every file in the index (CI)

A file over the limit passes only when its repo-relative path is listed in
``tools/large_files_allowlist.txt``. In --staged mode the allowlist is read
from the index, so a commit that adds a large file must also name it there.

Exit codes: 0 clean, 1 file over the limit, 2 git error.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ALLOWLIST = "tools/large_files_allowlist.txt"
DEFAULT_LIMIT_MIB = 20.0


def git(repo: Path, *args: str, input: bytes | None = None) -> bytes:
    proc = subprocess.run(["git", *args], cwd=repo, input=input, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.decode().strip()}")
    return proc.stdout


def index_entries(repo: Path, paths: list[str] | None) -> dict[str, str]:
    """repo-relative path -> blob id, from the index (all paths when None)."""
    args = ["ls-files", "-s", "-z"]
    if paths is not None:
        if not paths:
            return {}
        args += ["--", *paths]
    entries = {}
    for rec in git(repo, *args).split(b"\0"):
        if not rec:
            continue
        meta, _, path = rec.partition(b"\t")
        mode, blob, _stage = meta.split()
        if mode == b"160000":  # submodule commit, not a blob
            continue
        entries[path.decode()] = blob.decode()
    return entries


def blob_sizes(repo: Path, entries: dict[str, str]) -> dict[str, int]:
    if not entries:
        return {}
    blobs = list(entries.values())
    out = git(
        repo, "cat-file", "--batch-check=%(objectsize)", input="\n".join(blobs).encode() + b"\n"
    )
    sizes = [int(line) for line in out.decode().split()]
    return dict(zip(entries, sizes, strict=True))


def staged_paths(repo: Path) -> list[str]:
    # --relative: paths relative to ``repo`` and limited to it, so a tree that sits in a
    # folder of a larger checkout is checked on its own, with the same paths as ls-files.
    out = git(repo, "diff", "--cached", "--relative", "--name-only", "--diff-filter=AMR", "-z")
    return [p for p in out.decode().split("\0") if p]


def read_allowlist(repo: Path, from_index: bool) -> set[str]:
    if from_index:
        # Only the staged allowlist counts; an unstaged edit cannot admit a file.
        # ``:./<path>`` names the index entry relative to ``repo``, not to the top level.
        proc = subprocess.run(["git", "show", f":./{ALLOWLIST}"], cwd=repo, capture_output=True)
        text = proc.stdout.decode() if proc.returncode == 0 else ""
    else:
        path = repo / ALLOWLIST
        text = path.read_text(encoding="utf-8") if path.exists() else ""
    return {
        line.split("#", 1)[0].strip() for line in text.splitlines() if line.split("#", 1)[0].strip()
    }


def oversized(repo: Path, staged: bool, limit_bytes: int) -> list[tuple[str, int]]:
    paths = staged_paths(repo) if staged else None
    sizes = blob_sizes(repo, index_entries(repo, paths))
    allowed = read_allowlist(repo, from_index=staged)
    return sorted(
        ((p, s) for p, s in sizes.items() if s > limit_bytes and p not in allowed),
        key=lambda item: -item[1],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true", help="check staged additions/changes")
    mode.add_argument("--all", action="store_true", help="check every file in the index")
    parser.add_argument("--limit-mib", type=float, default=DEFAULT_LIMIT_MIB)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)

    limit_bytes = int(args.limit_mib * 1024 * 1024)
    try:
        bad = oversized(args.repo, args.staged, limit_bytes)
    except RuntimeError as exc:
        print(f"check_file_sizes: {exc}", file=sys.stderr)
        return 2
    if not bad:
        return 0
    print(f"check_file_sizes: {len(bad)} file(s) over {args.limit_mib:g} MiB:", file=sys.stderr)
    for path, size in bad:
        print(f"  {size / 1048576:8.1f} MiB  {path}", file=sys.stderr)
    print(
        "Keep the bytes out of Git and commit a manifest entry (path, bytes, sha256) instead,\n"
        f"or, if the file must be versioned, add its path to {ALLOWLIST} in the same commit.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
