"""tools/check_dependency_graph.py: workspace DAG rules, Taichi backend, INV-IMP-4, CLI exit codes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS_DIR))

import check_dependency_graph as cdg

# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _write_member(
    root: Path,
    tier: str,
    name: str,
    deps: list[str] | None = None,
    extras: dict[str, list[str]] | None = None,
) -> Path:
    """Create a minimal pyproject.toml under ``root/<tier>/<name>/``."""
    pkg_dir = root / tier / name
    pkg_dir.mkdir(parents=True, exist_ok=True)

    deps_str = ",\n    ".join(f'"{d}"' for d in (deps or []))
    lines = [
        "[build-system]",
        'requires = ["uv_build>=0.9.24,<0.10.0"]',
        'build-backend = "uv_build"',
        "",
        "[project]",
        f'name = "{name}"',
        'version = "0.0.0"',
        f"dependencies = [\n    {deps_str}\n]" if deps else "dependencies = []",
    ]
    if extras:
        lines.append("")
        lines.append("[project.optional-dependencies]")
        for extra_name, extra_deps in extras.items():
            items = ",\n    ".join(f'"{d}"' for d in extra_deps)
            lines.append(f"{extra_name} = [\n    {items}\n]")

    if tier == "bundles":
        # INV-DG-5: a bundle builds a metadata-only wheel.
        lines += ["", "[tool.uv.build-backend]", "module-name = []"]

    pp = pkg_dir / "pyproject.toml"
    pp.write_text("\n".join(lines) + "\n")
    return pp


@pytest.fixture
def compliant_workspace(tmp_path: Path) -> Path:
    """A minimal NumerixWeave-shaped workspace that passes every rule."""
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname='ws'\nversion='0'\ndependencies=['taichi']\n"
    )
    _write_member(tmp_path, "libs", "ticonstit", deps=["numpy"])
    _write_member(tmp_path, "libs", "tisolvers", deps=["numpy"])
    _write_member(
        tmp_path,
        "apps",
        "tifem",
        deps=["ticonstit>=0.0.0,<0.1", "tisolvers>=0.0.0,<0.1"],
        extras={"viz": ["pyvista>=0.45"], "ml": ["torch>=2.6.0"]},
    )
    _write_member(
        tmp_path,
        "apps",
        "tifft",
        deps=["ticonstit>=0.0.0,<0.1", "tisolvers>=0.0.0,<0.1", "torch>=2.6.0"],
    )
    _write_member(
        tmp_path,
        "bundles",
        "numerixweave-engine",
        deps=[
            "nw-engine",
            "tifem[viz,notebooks]>=0.0.0,<0.1",
            "ticonstit>=0.0.0,<0.1",
            "tisolvers>=0.0.0,<0.1",
        ],
    )
    return tmp_path


# ---------------------------------------------------------------------------
# Unit tests — parsing helpers
# ---------------------------------------------------------------------------


class TestDepSpecParsing:
    @pytest.mark.parametrize(
        ("spec", "expected"),
        [
            ("tifem", "tifem"),
            ("tifem>=0.4", "tifem"),
            ("tifem[viz,mesh]>=0.4", "tifem"),
            ("nw-tifem[viz,mesh]>=0.6.0", "nw-tifem"),
            ("mlx>=0.18; sys_platform == 'darwin'", "mlx"),
            ("  torch_geometric>=2.3  ", "torch_geometric"),
            ("taichi>=1.7.3,<2", "taichi"),
            ("trame-vuetify>=3.2.1", "trame-vuetify"),
        ],
    )
    def test_extract_dep_name(self, spec: str, expected: str) -> None:
        assert cdg.extract_dep_name(spec) == expected

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("ticonstit", "ticonstit"),
            ("TiConstit", "ticonstit"),
            ("NW_TiConstit", "nw-ticonstit"),
            ("numerixweave_engine", "numerixweave-engine"),
            ("numerixweave.engine", "numerixweave-engine"),
            ("TORCH__GEOMETRIC..", "torch-geometric-"),  # trailing marker preserved as PEP 503
        ],
    )
    def test_canonicalize(self, raw: str, expected: str) -> None:
        assert cdg.canonicalize(raw) == expected


# ---------------------------------------------------------------------------
# Unit tests — check_workspace happy path
# ---------------------------------------------------------------------------


class TestHappyPath:
    def test_compliant_workspace_zero_violations(self, compliant_workspace: Path) -> None:
        result = cdg.check_workspace(compliant_workspace)
        assert result.ok, (
            f"expected clean workspace, got {len(result.violations)} "
            f"violations: {[v.format_human() for v in result.violations]}"
        )
        assert len(result.members) == 5
        tiers = sorted(m.tier for m in result.members)
        assert tiers == ["apps", "apps", "bundles", "libs", "libs"]

    def test_main_returns_zero_on_clean_workspace(
        self, compliant_workspace: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exit_code = cdg.main(["--root", str(compliant_workspace)])
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "no dependency-graph violations" in captured.out


# ---------------------------------------------------------------------------
# Unit tests — rule violations
# ---------------------------------------------------------------------------


class TestR1LibraryLeafRule:
    def test_lib_depending_on_lib_is_violation(self, compliant_workspace: Path) -> None:
        _write_member(
            compliant_workspace,
            "libs",
            "tisolvers",
            deps=["taichi>=1.7.3", "numpy", "ticonstit"],  # ← forbidden
        )
        result = cdg.check_workspace(compliant_workspace)
        assert len(result.violations) == 1
        v = result.violations[0]
        assert v.source.raw_name == "tisolvers"
        assert v.dep_owner.raw_name == "ticonstit"
        assert v.location == "dependencies"
        assert "R1" in v.rule_label

    def test_lib_depending_on_app_is_violation(self, compliant_workspace: Path) -> None:
        _write_member(
            compliant_workspace,
            "libs",
            "ticonstit",
            deps=["taichi>=1.7.3", "numpy", "tifem"],  # ← forbidden
        )
        result = cdg.check_workspace(compliant_workspace)
        assert len(result.violations) == 1
        v = result.violations[0]
        assert v.source.raw_name == "ticonstit"
        assert v.dep_owner.tier == "apps"
        assert "R1" in v.rule_label

    def test_violation_inside_extras_is_caught(self, compliant_workspace: Path) -> None:
        _write_member(
            compliant_workspace,
            "libs",
            "ticonstit",
            deps=["taichi>=1.7.3"],
            extras={"bad": ["tisolvers>=0.1"]},  # ← forbidden
        )
        result = cdg.check_workspace(compliant_workspace)
        assert len(result.violations) == 1
        assert result.violations[0].location == "optional-dependencies.bad"


class TestSelfReferenceIdiom:
    def test_full_extra_referencing_self_is_allowed(self, compliant_workspace: Path) -> None:
        """A full extra may select other extras on the same package."""
        _write_member(
            compliant_workspace,
            "apps",
            "tifem",
            deps=["ticonstit>=0.0.0,<0.1", "tisolvers>=0.0.0,<0.1"],
            extras={
                "viz": ["pyvista"],
                "mesh": ["pygmsh"],
                "full": ["tifem[viz,mesh]"],
            },
        )
        result = cdg.check_workspace(compliant_workspace)
        assert result.ok, [v.format_human() for v in result.violations]


class TestR2NoAppToAppRule:
    def test_app_depending_on_app_is_violation(self, compliant_workspace: Path) -> None:
        _write_member(
            compliant_workspace,
            "apps",
            "tifem",
            deps=["taichi>=1.7.3", "ticonstit", "tisolvers", "tifft"],  # ← forbidden
        )
        result = cdg.check_workspace(compliant_workspace)
        assert len(result.violations) == 1
        v = result.violations[0]
        assert v.source.raw_name == "tifem"
        assert v.dep_owner.raw_name == "tifft"
        assert "R2" in v.rule_label


class TestR3BundleRule:
    def test_bundle_depending_on_bundle_is_violation(self, compliant_workspace: Path) -> None:
        # The second bundle must exist so the dep resolves to a workspace member.
        _write_member(
            compliant_workspace,
            "bundles",
            "numerixweave-fft",
            deps=["tifft[viz]"],
        )
        _write_member(
            compliant_workspace,
            "bundles",
            "numerixweave-engine",
            deps=["tifem[viz]", "numerixweave-fft"],  # ← forbidden
        )
        result = cdg.check_workspace(compliant_workspace)
        assert any(
            "R3" in v.rule_label and v.dep_owner.raw_name == "numerixweave-fft"
            for v in result.violations
        ), f"expected R3 violation, got: {[v.format_human() for v in result.violations]}"


class TestR5WorkspaceBounds:
    """INV-DG-4: >= the member's version, < its next minor (0.x) or next major (>=1)."""

    @pytest.mark.parametrize(
        ("version", "expected"),
        [("0.16.2", (0, 17)), ("0.2", (0, 3)), ("0.0.0", (0, 1)), ("1.4.0", (2,)), ("2", (3,))],
    )
    def test_expected_upper_bound(self, version: str, expected: tuple[int, ...]) -> None:
        assert cdg.expected_upper_bound(version) == expected

    @pytest.mark.parametrize(
        ("requirement", "version", "problem"),
        [
            ("nw-ticonstit>=0.16.2,<0.17", "0.16.2", None),
            ("nw-ticonstit[x]>=0.16.0, <0.17; python_version < '3.14'", "0.16.2", None),
            ("nw-tifem>=1.2,<2", "1.4.0", None),
            ("nw-ticonstit", "0.16.2", "exactly one"),
            ("nw-ticonstit>=0.16.2", "0.16.2", "exactly one"),
            ("nw-ticonstit>=0.16.2,<0.18", "0.16.2", "upper bound must be <0.17"),
            ("nw-ticonstit>=0.17,<0.18", "0.16.2", "lower bound 0.17 excludes"),
            ("nw-ticonstit~=0.16.2", "0.16.2", "use only"),
            ("nw-tifem>=1.2,<1.5", "1.4.0", "upper bound must be <2"),
        ],
    )
    def test_bound_problem(self, requirement: str, version: str, problem: str | None) -> None:
        found = cdg.bound_problem(requirement, version)
        if problem is None:
            assert found is None
        else:
            assert found is not None and problem in found

    def test_unbounded_app_requirement_is_a_violation(self, compliant_workspace: Path) -> None:
        _write_member(
            compliant_workspace,
            "apps",
            "tifem",
            deps=["ticonstit", "tisolvers>=0.0.0,<0.1"],
            extras={"gui": ["tisolvers>=0.0.0,<0.2"]},
        )
        result = cdg.check_workspace(compliant_workspace)
        assert result.violations == []
        found = sorted((v.requirement, v.location) for v in result.bound_violations)
        assert found == [
            ("ticonstit", "dependencies"),
            ("tisolvers>=0.0.0,<0.2", "optional-dependencies.gui"),
        ]
        assert cdg.main(["--root", str(compliant_workspace)]) == 1

    def test_bundle_requirements_are_checked(self, compliant_workspace: Path) -> None:
        _write_member(compliant_workspace, "bundles", "numerixweave-engine", deps=["tifem[viz]"])
        result = cdg.check_workspace(compliant_workspace)
        assert [v.source for v in result.bound_violations] == ["numerixweave-engine"]

    def test_external_and_self_requirements_are_ignored(self, compliant_workspace: Path) -> None:
        _write_member(
            compliant_workspace,
            "apps",
            "tifem",
            deps=["ticonstit>=0.0.0,<0.1"],
            extras={"viz": ["pyvista"], "full": ["tifem[viz]"]},
        )
        assert cdg.check_workspace(compliant_workspace).ok


class TestR6BundlesCarryNoCode:
    def test_python_file_in_a_bundle_is_a_violation(self, compliant_workspace: Path) -> None:
        bundle = compliant_workspace / "bundles" / "numerixweave-engine"
        (bundle / "src" / "numerixweave_fem").mkdir(parents=True)
        (bundle / "src" / "numerixweave_fem" / "__init__.py").write_text('__version__ = "0"\n')
        (bundle / "README.md").write_text("# fem\n")
        (bundle / "LICENSE").write_text("MIT\n")
        result = cdg.check_workspace(compliant_workspace)
        assert [v.bundle for v in result.bundle_violations] == ["bundles/numerixweave-engine"]
        assert "src/numerixweave_fem/__init__.py" in result.bundle_violations[0].reason
        assert cdg.main(["--root", str(compliant_workspace)]) == 1

    def test_bundle_without_empty_module_name_is_a_violation(
        self, compliant_workspace: Path
    ) -> None:
        pp = compliant_workspace / "bundles" / "numerixweave-engine" / "pyproject.toml"
        pp.write_text(pp.read_text().replace("module-name = []", 'module-name = "fem"'))
        result = cdg.check_workspace(compliant_workspace)
        assert [v.reason for v in result.bundle_violations] == [
            "[tool.uv.build-backend] must set module-name = []"
        ]

    def test_cache_litter_is_ignored(self, compliant_workspace: Path) -> None:
        bundle = compliant_workspace / "bundles" / "numerixweave-engine"
        (bundle / "__pycache__").mkdir()
        (bundle / "__pycache__" / "x.cpython-313.pyc").write_bytes(b"")
        (bundle / ".DS_Store").write_bytes(b"")
        assert cdg.check_workspace(compliant_workspace).ok


class TestR7TaichiBackend:
    @pytest.mark.parametrize("backend", ["taichi", "nw-engine"])
    @pytest.mark.parametrize("extra", [None, "full", "taichi"])
    def test_backend_in_member(self, compliant_workspace, backend, extra):
        deps = [] if extra else [backend]
        _write_member(
            compliant_workspace, "libs", "tisolvers", deps, {extra: [backend]} if extra else {}
        )
        assert cdg.check_workspace(compliant_workspace).backend_violations

    def test_obsolete_extra_requested_by_another_member(self, compliant_workspace):
        _write_member(compliant_workspace, "apps", "tifem", ["ticonstit[viz,taichi]>=0.0.0,<0.1"])
        assert cdg.check_workspace(compliant_workspace).backend_violations

    def test_second_bundle_is_rejected(self, compliant_workspace):
        _write_member(compliant_workspace, "bundles", "another-bundle", ["nw-engine"])
        assert cdg.check_workspace(compliant_workspace).backend_violations

    @pytest.mark.parametrize("deps", [[], ["taichi"], ["taichi", "nw-engine"]])
    def test_bundle_requires_engine(self, compliant_workspace, deps):
        _write_member(compliant_workspace, "bundles", "numerixweave-engine", deps)
        assert cdg.check_workspace(compliant_workspace).backend_violations

    def test_bundle_backend_extra(self, compliant_workspace):
        _write_member(
            compliant_workspace,
            "bundles",
            "numerixweave-engine",
            ["nw-engine"],
            {"full": ["nw-engine"]},
        )
        assert cdg.check_workspace(compliant_workspace).backend_violations

    @pytest.mark.parametrize("deps", [[], ["taichi", "nw-engine"], ["nw-engine"]])
    def test_development_backend(self, compliant_workspace, deps):
        (compliant_workspace / "pyproject.toml").write_text(f"[project]\ndependencies={deps!r}\n")
        assert cdg.check_workspace(compliant_workspace).ok == (len(deps) == 1)


# ---------------------------------------------------------------------------
# Unit tests — CLI exit codes (pre-commit / CI hook contract)
# ---------------------------------------------------------------------------


class TestExitCodes:
    def test_main_returns_one_on_violation(
        self, compliant_workspace: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _write_member(
            compliant_workspace,
            "libs",
            "ticonstit",
            deps=["taichi", "tisolvers"],  # ← R1 violation
        )
        exit_code = cdg.main(["--root", str(compliant_workspace)])
        assert exit_code == 1
        captured = capsys.readouterr()
        assert "violation" in captured.err.lower()

    def test_main_returns_two_on_parse_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (tmp_path / "pyproject.toml").write_text("[project]\nname='ws'\n")
        (tmp_path / "libs" / "broken").mkdir(parents=True)
        (tmp_path / "libs" / "broken" / "pyproject.toml").write_text("not valid toml at all [[[\n")
        exit_code = cdg.main(["--root", str(tmp_path)])
        assert exit_code == 2

    def test_main_returns_two_on_missing_workspace(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exit_code = cdg.main(["--root", str(tmp_path)])
        assert exit_code == 2

    def test_json_output_shape(
        self, compliant_workspace: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exit_code = cdg.main(["--root", str(compliant_workspace), "--json"])
        assert exit_code == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is True
        assert len(payload["members"]) == 5
        assert payload["violations"] == []
        assert payload["bound_violations"] == []
        assert payload["bundle_violations"] == []
        assert payload["backend_violations"] == []


# ---------------------------------------------------------------------------
# Unit tests — R4 constitutive-algorithm source scan (INV-IMP-4)
# ---------------------------------------------------------------------------


class TestR4ConstitutiveAlgorithmScan:
    def test_banned_identifier_in_app_code_is_a_violation(
        self, compliant_workspace: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        src = compliant_workspace / "apps" / "tifem" / "src" / "tifem" / "integrator.py"
        src.parent.mkdir(parents=True)
        src.write_text(
            '"""Assembly only; the spd_log helper lives in ticonstit."""\n'
            "\n"
            "\n"
            "def _coupled_return(stress):\n"
            "    return stress\n"
        )
        result = cdg.check_workspace(compliant_workspace)
        assert result.violations == []
        assert [(v.path, v.line, v.identifier) for v in result.imp4_violations] == [
            ("apps/tifem/src/tifem/integrator.py", 4, "_coupled_return")
        ]
        assert cdg.main(["--root", str(compliant_workspace)]) == 1
        assert "INV-IMP-4" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Smoke test — real NumerixWeave workspace
# ---------------------------------------------------------------------------


def test_real_workspace_is_compliant() -> None:
    root = TOOLS_DIR.parent
    if not (root / "libs").is_dir() or not (root / "apps").is_dir():
        pytest.skip(f"{root} is not a NumerixWeave checkout")
    result = cdg.check_workspace(root)
    if result.violations or result.imp4_violations:
        pytest.fail(
            "real workspace has dependency-graph violations:\n"
            + "\n".join(v.format_human() for v in [*result.violations, *result.imp4_violations])
        )
    tiers = {m.name: m.tier for m in result.members}
    for lib in ("nw-ticonstit", "nw-tisolvers", "nw-tiprpo", "nw-tidist"):
        assert tiers.get(lib) == "libs", tiers
    for app in ("nw-tifem", "nw-tifft", "nw-tipf"):
        assert tiers.get(app) == "apps", tiers
    assert tiers.get("numerixweave-engine") == "bundles", tiers
    assert result.backend_violations == [], [v.format_human() for v in result.backend_violations]
