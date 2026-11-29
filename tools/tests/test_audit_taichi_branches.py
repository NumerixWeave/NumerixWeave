"""tools/audit_taichi_branches.py: Taichi branch inventory, suggestions, reports and discovery."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS_DIR))

import audit_taichi_branches as audit


def _write(root: Path, name: str, source: str) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


def test_ast_audit_resolves_aliases_and_scopes_nested_functions(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "sample.py",
        """\
import taichi as tc
from taichi import func as device_func, static as compile_time

@tc.kernel
def advance(flag: int):
    if tc.static(flag == 0):
        pass
    elif flag > 0:
        pass

    def python_helper():
        if flag:
            pass

@device_func
def choose(flag: int):
    if compile_time(flag == 1):
        return 1
    return 0

def ordinary(flag: int):
    if flag:
        return 1
""",
    )

    result = audit.audit_paths([tmp_path], root=tmp_path, use_rg=False)

    assert not result.issues
    assert [item.qualname for item in result.callables] == ["advance", "choose"]
    advance, choose = result.callables
    assert advance.decorator == "ti.kernel"
    assert [(branch.line, branch.static) for branch in advance.branches] == [
        (6, True),
        (8, False),
    ]
    assert [branch.static for branch in choose.branches] == [True]
    assert len(result.non_static_branches) == 1


def test_inventory_keeps_clean_methods_and_syntactic_ti_snippets(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "snippet.py",
        """\
class Model:
    @ti.func
    def clean(self):
        return 1

    @ti.kernel
    def runtime(self, flag: int):
        if flag:
            pass
""",
    )

    result = audit.audit_paths([tmp_path], root=tmp_path, use_rg=False)

    assert [item.qualname for item in result.callables] == ["Model.clean", "Model.runtime"]
    assert result.callables[0].branches == ()
    assert result.callables[0].resolution == "syntactic-ti"
    assert result.callables[1].branches[0].condition == "flag"


def test_json_inventory_and_fail_on_findings_exit_contract(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(
        tmp_path,
        "runtime.py",
        """\
import taichi as ti

@ti.func
def choose(flag: int):
    if flag:
        return 1
    return 0
""",
    )
    monkeypatch.setattr(audit, "repo_root", lambda: tmp_path)

    assert audit.main(["--json", "--no-rg"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["callables"] == 1
    assert payload["summary"]["non_static_branches"] == 1
    assert payload["callables"][0]["branches"][0]["condition"] == "flag"

    assert audit.main(["--summary-only", "--no-rg", "--fail-on-findings"]) == 1
    assert "1 non-static branches" in capsys.readouterr().out


def test_html_report_contains_collapsible_escaped_source(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "html_sample.py",
        """\
import taichi as ti

@ti.kernel
def run(flag: int):
    marker = "<unsafe>"
    if flag > 0:
        marker = "active"

@ti.func
def clean():
    return 1
""",
    )
    result = audit.audit_paths([tmp_path], root=tmp_path, use_rg=False)

    report = audit.render_html_report(result)

    assert '<details class="callable-card" data-kind="ti.kernel"' in report
    assert "run" in report
    assert "clean" not in report
    assert "@ti.kernel" in report
    assert "if flag &gt; 0:" in report
    assert "&lt;unsafe&gt;" in report
    assert 'class="source-line branch-non-static"' in report
    assert 'href="#card-1-L6"' in report
    assert 'id="card-1-L6"' in report
    assert "Focused suggestion" in report
    assert "5 &times; 10<sup>5</sup>+ assessment" in report
    assert f'href="{audit._vscode_href(result, result.callables[0])}"' in report
    assert "Open in VS Code" in report


def test_suggestions_distinguish_compile_time_amortized_and_per_lane_branches(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "suggestions.py",
        """\
import taichi as ti

@ti.func
def specialized(dim: ti.template()):
    if dim == 2:
        return 1
    return 0

@ti.kernel
def launch_choice(flag: int):
    if flag:
        pass

@ti.func
def predicated(value: float):
    out = 0.0
    if value > 0.0:
        out = 1.0
    else:
        out = -1.0
    return out

@ti.func
def off_diagonal(i: int, j: int):
    if i != j:
        return 1
    return 0

@ti.func
def stencil_relation(i: int, j: int):
    if j == i + 1:
        return 1
    return 0

@ti.func
def diagonal_only(i: int, j: int):
    if i == j:
        return 1
    return 0

@ti.func
def triangular(row: int, column: int):
    if column < row:
        return 1
    return 0

@ti.func
def data_order(D_i, D_j):
    if D_i.max() >= D_j.max():
        return 1
    return 0

@ti.func
def optional_read(dof: int, values: ti.template()):
    out = 0.0
    if dof >= 0:
        out = values[dof]
    return out

@ti.kernel
def stencil_boundary(n: int):
    for i in range(n):
        if i > 0:
            pass
        if i < n - 1:
            pass

@ti.kernel
def masked(mask: ti.template()):
    for I in mask:
        if mask[I]:
            pass

@ti.kernel
def per_lane(n: int):
    for i in range(n):
        if i % 2:
            pass
""",
    )

    result = audit.audit_paths([tmp_path], root=tmp_path, use_rg=False)
    suggestions = {item.qualname: item.suggestion for item in result.callables if item.suggestion}

    assert suggestions["specialized"].category == "compile-time"
    assert suggestions["specialized"].negligible_at_large_batch
    assert suggestions["launch_choice"].category == "amortized-kernel-scope"
    assert suggestions["launch_choice"].negligible_at_large_batch
    assert suggestions["predicated"].category == "predication-candidate"
    assert not suggestions["predicated"].negligible_at_large_batch
    assert suggestions["off_diagonal"].category == "iteration-space"
    assert "custom (i, j) list" in suggestions["off_diagonal"].action
    assert "correction pass" in suggestions["off_diagonal"].action
    assert not suggestions["off_diagonal"].negligible_at_large_batch
    assert suggestions["stencil_relation"].category == "iteration-space"
    assert "relation/stencil offsets" in suggestions["stencil_relation"].action
    assert suggestions["diagonal_only"].category == "iteration-space"
    assert "one-index pass" in suggestions["diagonal_only"].action
    assert suggestions["triangular"].category == "iteration-space"
    assert "compact triangular index" in suggestions["triangular"].action
    assert "remains about 50%" in suggestions["triangular"].scaling
    assert suggestions["data_order"].category == "profile-required"
    assert suggestions["optional_read"].category == "sentinel-index-access"
    assert "safe nonnegative index" in suggestions["optional_read"].action
    assert suggestions["stencil_boundary"].category == "boundary-domain-split"
    assert "[1, n-1)" in suggestions["stencil_boundary"].action
    assert suggestions["masked"].category == "state-divergence"
    assert "compact active-index list" in suggestions["masked"].action
    assert suggestions["per_lane"].category == "profile-required"
    assert not suggestions["per_lane"].negligible_at_large_batch


def test_static_sentinel_gather_gets_vector_mask_and_safe_index_advice(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "radiation.py",
        """\
import taichi as ti

class Radiation:
    @ti.kernel
    def assemble(self, T: ti.template()):
        for face_idx in range(self.n_faces):
            T_sum = 0.0
            n_valid = 0
            for i in ti.static(range(self.n_nodes_per_face)):
                node = self.bc_face_nodes[face_idx, i]
                if node >= 0:
                    T_sum += T[node]
                    n_valid += 1
""",
    )

    result = audit.audit_paths([tmp_path], root=tmp_path, use_rg=False)
    callable_audit = result.callables[0]
    suggestion = callable_audit.suggestion

    assert len(callable_audit.branches) == 1
    assert callable_audit.branches[0].loop_depth == 2
    assert suggestion is not None
    assert suggestion.category == "sentinel-masked-reduction"
    assert "local ti.Vector" in suggestion.action
    assert "safe_nodes = ti.select(valid, nodes, 0)" in suggestion.action
    assert "masked_values = ti.select(valid, gathered_values, 0)" in suggestion.action
    assert "raw -1 field lookup" in suggestion.action
    assert "compact face-node connectivity" in suggestion.action
    assert "four million" in suggestion.scaling
    assert not suggestion.negligible_at_large_batch


def test_html_cli_writes_report_without_printing_each_finding(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(
        tmp_path,
        "runtime.py",
        """\
import taichi as ti

@ti.func
def choose(flag: int):
    if flag:
        return 1
    return 0
""",
    )
    monkeypatch.setattr(audit, "repo_root", lambda: tmp_path)
    report_path = tmp_path / "reports" / "branches.html"

    assert audit.main(["--html", str(report_path), "--no-rg"]) == 0

    captured = capsys.readouterr()
    assert report_path.is_file()
    assert "HTML report:" in captured.out
    assert "Taichi branch audit:" in captured.out
    assert "non-static if in" not in captured.out


def test_parse_error_returns_exit_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path, "broken.py", "@ti.kernel\ndef broken(:\n")
    monkeypatch.setattr(audit, "repo_root", lambda: tmp_path)

    assert audit.main(["--summary-only", "--no-rg"]) == 2
    captured = capsys.readouterr()
    assert "0/1 files parsed" in captured.out
    assert "broken.py" in captured.err


def test_non_python_explicit_input_is_an_issue(tmp_path: Path) -> None:
    text = _write(tmp_path, "notes.txt", "@ti.kernel\n")

    files, method, issues = audit.discover_python_files([text], use_rg=False)

    assert files == []
    assert method == "explicit"
    assert len(issues) == 1
    assert "not Python" in issues[0].message


def test_directory_discovery_excludes_tests_by_default_but_can_include_them(
    tmp_path: Path,
) -> None:
    production = _write(tmp_path, "src/runtime.py", "@ti.kernel\ndef production(): pass\n")
    directory_test = _write(
        tmp_path, "tests/kernel_fixture.py", "@ti.kernel\ndef directory_only(): pass\n"
    )
    named_test = _write(tmp_path, "src/test_runtime.py", "@ti.kernel\ndef named_only(): pass\n")
    suffix_test = _write(tmp_path, "src/runtime_test.py", "@ti.kernel\ndef suffix_only(): pass\n")
    conftest = _write(tmp_path, "src/conftest.py", "@ti.kernel\ndef fixture_only(): pass\n")

    files, _, issues = audit.discover_python_files([tmp_path], use_rg=False)
    all_files, _, all_issues = audit.discover_python_files(
        [tmp_path], use_rg=False, include_tests=True
    )
    explicit, method, explicit_issues = audit.discover_python_files([named_test], use_rg=False)

    assert files == [production]
    assert all_files == sorted([production, directory_test, named_test, suffix_test, conftest])
    assert explicit == [named_test]
    assert method == "explicit"
    assert issues == all_issues == explicit_issues == []


def test_ripgrep_execution_error_falls_back_to_pathlib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    included = _write(tmp_path, "source.py", "@ti.kernel\ndef run(): pass\n")
    monkeypatch.setattr(audit.shutil, "which", lambda _: "/fake/rg")
    monkeypatch.setattr(
        audit.subprocess,
        "run",
        lambda *args, **kwargs: audit.subprocess.CompletedProcess(args, 2, "", "failure"),
    )

    files, method, issues = audit.discover_python_files([tmp_path], use_rg=True)

    assert files == [included]
    assert method == "pathlib"
    assert issues == []


@pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep is not installed")
def test_ripgrep_and_pathlib_discovery_agree_on_hidden_sources(tmp_path: Path) -> None:
    included = _write(tmp_path, "source.py", "@ti.kernel\ndef run(): pass\n")
    hidden = _write(tmp_path, ".analysis/sample.py", "@ti.kernel\ndef run(): pass\n")
    _write(tmp_path, ".git/ignored.py", "@ti.kernel\ndef ignored(): pass\n")
    _write(tmp_path, "__pycache__/ignored.py", "@ti.kernel\ndef ignored(): pass\n")

    rg_files, rg_method, rg_issues = audit.discover_python_files([tmp_path], use_rg=True)
    path_files, path_method, path_issues = audit.discover_python_files([tmp_path], use_rg=False)

    assert rg_files == path_files == [included]
    assert rg_method == "ripgrep"
    assert path_method == "pathlib"
    assert rg_issues == path_issues == []

    rg_hidden, _, _ = audit.discover_python_files([tmp_path], use_rg=True, include_hidden=True)
    path_hidden, _, _ = audit.discover_python_files([tmp_path], use_rg=False, include_hidden=True)
    assert rg_hidden == path_hidden == [hidden, included]
