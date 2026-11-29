"""tools/check_issue_refs.py: citation patterns, ISSUES.md parsing, exit codes, and the real tree."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import check_issue_refs as cir


def _in_git_checkout(path: Path) -> bool:
    """True when ``path`` is inside a git work tree (it need not be the top level)."""
    proc = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and proc.stdout.strip() == "true"


def _numbers(text: str, path: str = "x.py") -> list[int]:
    return [n for _, n in cir.iter_citations(text, path)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("# off-toggle path skips get_G (#338)", [338]),
        ("see issue #977 item 6", [977]),
        ("Issue 909 is open", [909]),
        ("tracked in issues #228 / #229", [228, 229]),
        ("#228/#229 baselines", [228, 229]),
        ("fixed in PR #698", [698]),
        ("[issue 909](https://github.com/NumerixWeave/NumerixWeave/issues/909)", [909]),
        ("https://github.com/NumerixWeave/NumerixWeave/pull/843", [843]),
        ("a test_issue533_hourglass helper", []),
        ("a case named issue533", [533]),
    ],
)
def test_citations_found(text: str, expected: list[int]) -> None:
    assert sorted(_numbers(text)) == sorted(expected)


@pytest.mark.parametrize(
    "text",
    [
        "[§ 4.3](#43-elastic-trial-strength)",
        "color: #555; background: #000",
        "&#1234; entity",
        "a one digit list marker #1 and #9",
        "see https://github.com/taichi-dev/taichi/issues/8675",
        "see https://github.com/taichi-dev/taichi/pull/8691",
        'src="data:image/png;base64,iVBORw0KGgo issue 1234"',
        "version 1.2.3 and issue-tracker",
    ],
)
def test_false_positives_ignored(text: str) -> None:
    assert _numbers(text) == []


def test_known_non_tracker_pairs_are_excluded() -> None:
    path = "examples/fem/demos/10_qs_tl_powerlaw_plastic/README.md"
    assert _numbers("fix lands in Phase B (issue 3 of the diagnostic)", path) == []
    assert _numbers("fix lands in Phase B (issue 3 of the diagnostic)", "other.md") == [3]


def test_only_the_mechanism_files_are_excluded() -> None:
    assert cir.is_excluded("ISSUES.md")
    assert cir.is_excluded("tools/check_issue_refs.py")
    assert cir.is_excluded("tools/tests/test_check_issue_refs.py")
    assert not cir.is_excluded("apps/tifem/src/tifem/x.py")
    assert not cir.is_excluded("CHANGELOG.md")
    assert not cir.is_excluded("developers/notes.md")


def test_defined_numbers_reads_headings_table_rows_and_list_items() -> None:
    text = (
        "### #12 — Title\n"
        "#### #345 — Title\n"
        "| #67 | PR title | 2026-01-01 |\n"
        "| [#89](x) | PR title | 2026-01-01 |\n"
        "- #1011 — needs wording\n"
        "Some prose mentioning #999.\n"
    )
    assert cir.defined_numbers(text) == {12, 345, 67, 89, 1011}


def test_missing_open_issues_skips_defined_and_unpublished() -> None:
    rows = [(1, "a"), (2, "b"), (435, "internal"), (7, "c")]
    assert cir.missing_open_issues(rows, {2}) == [(1, "a"), (7, "c")]


def test_collect_citations_skips_binary_excluded_and_unreadable(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("# issue #101\n# #101 again\n", encoding="utf-8")
    (tmp_path / "b.bin").write_bytes(b"\0issue #202")
    (tmp_path / "ISSUES.md").write_text("### #303 — listed\n", encoding="utf-8")
    found = cir.collect_citations(tmp_path, ["a.py", "b.bin", "ISSUES.md", "missing.py"])
    assert found == {101: {"a.py": 2}}


def _git_repo(root: Path, files: dict[str, str]) -> None:
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)


def test_main_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _git_repo(tmp_path, {"src/a.py": "# issue #101\n"})
    assert cir.main(["--root", str(tmp_path)]) == 2  # no ISSUES.md
    (tmp_path / "ISSUES.md").write_text("### #7 — other\n", encoding="utf-8")
    assert cir.main(["--root", str(tmp_path)]) == 1
    assert "#101" in capsys.readouterr().err
    (tmp_path / "ISSUES.md").write_text("### #101 — cited\n", encoding="utf-8")
    assert cir.main(["--root", str(tmp_path)]) == 0


def test_main_outside_git_checkout_is_a_usage_error(tmp_path: Path) -> None:
    (tmp_path / "ISSUES.md").write_text("### #1 — x\n", encoding="utf-8")
    assert cir.main(["--root", str(tmp_path)]) == 2


def test_repository_cites_only_listed_issues() -> None:
    """Every issue or PR number cited by a public file has an entry in ISSUES.md."""
    if not _in_git_checkout(REPO_ROOT):
        pytest.skip("not a git checkout")
    cited = cir.collect_citations(REPO_ROOT)
    defined = cir.defined_numbers((REPO_ROOT / "ISSUES.md").read_text(encoding="utf-8"))
    missing = {n: sorted(files)[:3] for n, files in cited.items() if n not in defined}
    assert not missing, f"cited without an entry in ISSUES.md: {missing}"
