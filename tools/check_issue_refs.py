#!/usr/bin/env python3
"""Check that every issue or pull-request number cited in the tree has an entry in ISSUES.md.

Source, tests and docs cite numbers from the project's development tracker
(``#533``, ``issue #977``, ``.../issues/909``). Those numbers are not tickets of
the public repository's tracker, so ``ISSUES.md`` at the repository root lists
each cited number with a public-facing description. This script fails when a
file cites a number that ``ISSUES.md`` does not define.

What counts as a citation (see ``iter_citations``):

  * a bare ``#N`` with two to four digits that is not part of a word, an HTML
    entity, a Markdown anchor (``](#4-foo)``) or a longer identifier;
  * ``issue N`` / ``issues #N`` / ``PR #N`` / ``pull request N`` (one to four
    digits);
  * ``.../issues/N`` and ``.../pull/N`` links, unless the link names a
    repository other than this one (``NumerixWeave/NumerixWeave``).

Excluded as false positives: lines carrying ``base64,`` data, CSS colours
(``color: #555;``, ``#000``), links into other projects (for example Taichi), and the few
(path, number) pairs in ``NOT_TRACKER_NUMBERS`` that are not tracker numbers
(a diagnostic's own numbering, a lesson quoting another project's ticket).

What counts as an entry in ``ISSUES.md``: a heading that starts with ``### #N`` or ``#### #N``,
a table row that starts with ``| #N`` or ``| [#N]``, or a list item that starts
with ``- #N``.

The scanned set is every file tracked under the root (the repository root, or
the folder that holds the public tree inside a larger checkout) except
``ISSUES.md`` itself and this tool with its test.

Usage::

    python tools/check_issue_refs.py              # check the git checkout at the repo root
    python tools/check_issue_refs.py --root PATH  # check another checkout
    python tools/check_issue_refs.py --list       # print every cited number with its files
    python tools/check_issue_refs.py --check-open [--repo OWNER/NAME]
                                                  # also report open tracker issues that have
                                                  # no entry (needs the gh CLI; informational)

Exit codes::

    0  every cited number has an entry (``--check-open`` never changes the exit code)
    1  at least one cited number has no entry (report on stderr)
    2  usage error, missing ISSUES.md or ``git ls-files`` failure
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

# Files that talk about the mechanism itself and so would cite example numbers.
SELF_PATHS: tuple[str, ...] = (
    "ISSUES.md",
    "tools/check_issue_refs.py",
    "tools/tests/test_check_issue_refs.py",
)

# (path suffix, number) pairs that look like a citation but are not tracker numbers.
NOT_TRACKER_NUMBERS: frozenset[tuple[str, int]] = frozenset(
    {
        # Numbering of a diagnostic round inside the demo README ("issue 3 of the diagnostic").
        ("examples/fem/demos/10_qs_tl_powerlaw_plastic/README.md", 3),
        # Taichi's own ticket and pull-request numbers, quoted in a lesson.
        (".knowledge/lessons/L126.json", 8675),
        (".knowledge/lessons/L126.json", 8691),
    }
)

# Open tracker issues that are deliberately not listed in ISSUES.md (internal planning and
# private-research items); ``--check-open`` does not report them as missing.
UNPUBLISHED_OPEN_ISSUES: frozenset[int] = frozenset({435, 438, 439, 440, 441, 894, 933, 1015, 1033})

_BARE = re.compile(r"(?<![\w&#])(?<!\]\()#(\d{2,4})\b(?![-\w])")
_KEYWORD = re.compile(r"(?i)\b(?:issues?|pull request|PRs?)\s*#?(\d{1,4})\b")
_ATTACHED = re.compile(r"\bissue(\d{2,4})\b")
_LINK = re.compile(
    r"(?:https?://github\.com/([\w.-]+/[\w.-]+)/|(?<![\w/]))(?:issues|pull)/(\d{1,4})\b"
)
_CSS_COLOUR = re.compile(r":\s*#\d{3}\s*[;}]")
_COLOUR_LIKE = {"000", "111", "222", "333"}
_OWN_REPO = "NumerixWeave/NumerixWeave"
_ENTRY = re.compile(r"^(?:#{3,4} |\| \[?|- )#(\d+)\b", re.MULTILINE)


def is_excluded(path: str) -> bool:
    """True when ``path`` (root-relative, forward slashes) is one of ``SELF_PATHS``."""
    return path in SELF_PATHS


def iter_citations(text: str, path: str = "") -> Iterator[tuple[int, int]]:
    """Yield ``(line_number, issue_number)`` for each tracker citation in ``text``."""
    for lineno, line in enumerate(text.splitlines(), start=1):
        if "base64," in line:
            continue
        line = _CSS_COLOUR.sub(" ", line)
        numbers: list[int] = []
        for match in _LINK.finditer(line):
            if match.group(1) in (None, _OWN_REPO):
                numbers.append(int(match.group(2)))
        for pattern in (_KEYWORD, _ATTACHED):
            numbers.extend(int(m.group(1)) for m in pattern.finditer(line))
        for match in _BARE.finditer(line):
            if match.group(1) not in _COLOUR_LIKE:
                numbers.append(int(match.group(1)))
        for number in sorted(set(numbers)):
            if number == 0 or (path, number) in NOT_TRACKER_NUMBERS:
                continue
            yield lineno, number


def tracked_files(root: Path) -> list[str]:
    """Return the tracked paths under ``root``, relative to it.

    ``git -C root ls-files`` lists only the files below ``root``, so a public tree
    that sits in a folder of a larger checkout is scanned on its own. Raises
    ``RuntimeError`` when git fails (for example outside a checkout).
    """
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode(errors="replace").strip() or "git ls-files failed")
    return [p for p in proc.stdout.decode().split("\0") if p]


def collect_citations(root: Path, paths: Iterable[str] | None = None) -> dict[int, dict[str, int]]:
    """Map each cited number to ``{path: count}`` over the tracked files under ``root``."""
    found: dict[int, dict[str, int]] = defaultdict(dict)
    for rel in paths if paths is not None else tracked_files(root):
        if is_excluded(rel):
            continue
        try:
            data = (root / rel).read_bytes()
        except OSError:
            continue
        if b"\0" in data:
            continue
        text = data.decode("utf-8", errors="replace")
        for _, number in iter_citations(text, rel):
            found[number][rel] = found[number].get(rel, 0) + 1
    return dict(found)


def defined_numbers(issues_md: str) -> set[int]:
    """Numbers that ``ISSUES.md`` defines (headings, table rows, list items)."""
    return {int(m.group(1)) for m in _ENTRY.finditer(issues_md)}


def open_issue_numbers(repo: str | None = None) -> list[tuple[int, str]] | None:
    """Return ``(number, title)`` of the open issues of a tracker, or ``None`` without ``gh``.

    Uses ``gh issue list`` for ``repo`` (default: the repository of the working directory).
    Any failure (``gh`` missing, not logged in, offline) returns ``None``: the report is a
    convenience for refreshing ``ISSUES.md`` and must never break a run.
    """
    cmd = ["gh", "issue", "list", "--state", "open", "--limit", "1000", "--json", "number,title"]
    if repo:
        cmd += ["--repo", repo]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False, timeout=60)
        if proc.returncode != 0:
            return None
        rows = json.loads(proc.stdout.decode())
        return [(int(row["number"]), str(row["title"])) for row in rows]
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
        return None


def missing_open_issues(
    open_rows: Iterable[tuple[int, str]], defined: set[int]
) -> list[tuple[int, str]]:
    """Open issues (number, title) without an entry and not in ``UNPUBLISHED_OPEN_ISSUES``."""
    return sorted(
        (n, t) for n, t in open_rows if n not in defined and n not in UNPUBLISHED_OPEN_ISSUES
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument(
        "--list", action="store_true", help="print every cited number and its files"
    )
    parser.add_argument(
        "--check-open",
        action="store_true",
        help="also list open tracker issues without an entry (informational, needs gh)",
    )
    parser.add_argument("--repo", default=None, help="OWNER/NAME for --check-open")
    args = parser.parse_args(argv)
    root: Path = args.root.resolve()

    try:
        cited = collect_citations(root)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.list:
        for number in sorted(cited):
            files = cited[number]
            print(f"#{number}\t{sum(files.values())}\t{', '.join(sorted(files))}")
        return 0

    issues_file = root / "ISSUES.md"
    if not issues_file.is_file():
        print(f"error: {issues_file} not found", file=sys.stderr)
        return 2

    defined = defined_numbers(issues_file.read_text(encoding="utf-8"))
    if args.check_open:
        rows = open_issue_numbers(args.repo)
        if rows is None:
            print("note: gh is unavailable, open issues not checked")
        else:
            absent = missing_open_issues(rows, defined)
            for number, title in absent:
                print(f"note: open issue #{number} has no entry in ISSUES.md: {title}")
            print(f"note: {len(absent)} of {len(rows)} open issues have no entry")
    missing = sorted(set(cited) - defined)
    if missing:
        print("Cited issue numbers without an entry in ISSUES.md:", file=sys.stderr)
        for number in missing:
            where = ", ".join(sorted(cited[number])[:3])
            print(f"  #{number}  ({where})", file=sys.stderr)
        return 1
    print(f"ok: {len(cited)} cited numbers, all listed in ISSUES.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
