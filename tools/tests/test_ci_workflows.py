"""Structure of `.github/workflows/`: triggers, member matrix, gates, docs deploy, PyPI publication."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import tomllib
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_YML = REPO_ROOT / ".github" / "workflows" / "ci.yml"
PR_MEMBER_TESTS = REPO_ROOT / "tools" / "ci" / "pr_member_tests.sh"
RUFF_YML = REPO_ROOT / ".github" / "workflows" / "ruff.yml"
RUFF_HISTORY_BASELINE = REPO_ROOT / ".github" / "ruff-history-baseline.tsv"
STUDIO_PROTOCOL_RELEASE_YML = REPO_ROOT / ".github" / "workflows" / "studio-protocol-release.yml"
GATE_CI_WORKFLOWS = (
    CI_YML,
    REPO_ROOT / ".github" / "workflows" / "dep-graph.yml",
    RUFF_YML,
)
DOCS_YML = REPO_ROOT / ".github" / "workflows" / "docs.yml"
PUBLISH_PYPI_YML = REPO_ROOT / ".github" / "workflows" / "publish-pypi.yml"
PUBLIC_REPOSITORY_GUARD = "github.repository == 'NumerixWeave/NumerixWeave'"
MANUAL_ONLY_CI_WORKFLOWS = (
    STUDIO_PROTOCOL_RELEASE_YML,
    REPO_ROOT / ".github" / "workflows" / "thermodynamics.yml",
)


def _load_yaml(path: Path) -> dict:
    """Parse a workflow file, failing loudly with the offending path."""
    assert path.is_file(), f"workflow file missing: {path}"
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


class TestCIWorkflows:
    """Structural contracts of the CI workflows."""

    @pytest.mark.integration
    def test_ci_yml_member_matrix_is_complete(self) -> None:
        """The required matrix carries the bounded members; ticonstit is a manual opt-in."""
        doc = _load_yaml(CI_YML)  # raises on malformed YAML

        # PyYAML (YAML 1.1) coerces the bare `on:` key to the boolean True.
        triggers = doc.get("on", doc.get(True))
        assert isinstance(triggers, dict) and set(triggers) == {
            "pull_request",
            "push",
            "workflow_dispatch",
        }, "ci.yml must run on PRs, on pushes to main and on manual dispatch"

        members = doc["jobs"]["test"]["strategy"]["matrix"]["member"]
        for expected in (
            "libs/tiprpo",
            "libs/tidist",
            "libs/nw-flowtrace",
            "libs/tisolvers",
            "apps/tifem",
            "apps/tifft",
            "apps/tipf",
        ):
            assert expected in members, f"expected {expected} in the member matrix; got {members}"
        assert "libs/ticonstit" not in members

        dispatch_inputs = triggers["workflow_dispatch"]["inputs"]
        assert dispatch_inputs["run_ticonstit"]["default"] is False
        ticonstit_job = doc["jobs"]["ticonstit-manual"]
        assert "workflow_dispatch" in ticonstit_job["if"]
        assert "inputs.run_ticonstit" in ticonstit_job["if"]
        required_needs = doc["jobs"]["required"]["needs"]
        assert "ticonstit-manual" not in required_needs

        fast_step = next(
            step for step in doc["jobs"]["test"]["steps"] if step.get("name") == "Run fast PR tests"
        )
        assert fast_step["run"] == 'bash tools/ci/pr_member_tests.sh "${{ matrix.member }}"'
        fast_command = PR_MEMBER_TESTS.read_text(encoding="utf-8")
        assert 'find "$MEMBER/tests/unit"' in fast_command
        assert "-name 'test_*.py'" in fast_command
        assert "! -path '*/gui/*'" in fast_command
        assert "test -f apps/tifem/src/tifem/__init__.py" in fast_command
        assert "test ! -d apps/tifem/src/tifem/Solvers" in fast_command
        assert "test ! -d apps/tifem/src/tifem/Constit" in fast_command
        assert '-m "unit and not gpu' in fast_command

    @pytest.mark.integration
    def test_ci_yml_tipf_pr_path_runs_unit_integration_regression(self) -> None:
        """tipf runs unit+integration+regression in one invocation, ahead of the generic branch."""
        doc = _load_yaml(CI_YML)
        steps = doc["jobs"]["test"]["steps"]
        fast_command = PR_MEMBER_TESTS.read_text(encoding="utf-8")

        tipf_guard = '[[ "$MEMBER" == "apps/tipf" ]]'
        generic_unit_guard = 'find "$MEMBER/tests/unit"'
        assert tipf_guard in fast_command
        assert fast_command.index(tipf_guard) < fast_command.index(generic_unit_guard), (
            "the tipf branch must come before the generic tests/unit branch"
        )

        tipf_branch = fast_command.split(tipf_guard, 1)[1].split("elif", 1)[0]
        assert tipf_branch.count("pytest") == 1, "one pytest invocation per member"
        for tier in ("unit", "integration", "regression"):
            assert f"apps/tipf/tests/{tier}" in tipf_branch, tipf_branch
        assert "apps/tipf/tests/e2e" not in fast_command
        assert '-m "not slow and not gpu' in tipf_branch, tipf_branch

        full_step = next(step for step in steps if step.get("name") == "Run full member suite")
        assert full_step["if"] == (
            "github.event_name == 'workflow_dispatch' && matrix.member != 'apps/tifft'"
        )
        assert "${{ matrix.member }}/tests" in full_step["run"]

    @pytest.mark.integration
    def test_member_matrix_runs_on_linux_and_macos(self) -> None:
        """Both hosted platforms run the member matrix, with gmsh required."""
        job = _load_yaml(CI_YML)["jobs"]["test"]
        assert job["strategy"]["matrix"]["os"] == ["ubuntu-latest", "macos-latest"]
        assert job["env"]["NW_REQUIRE_GMSH"] == "1"

    @pytest.mark.integration
    def test_gate_workflows_run_on_prs_into_dev_and_main_and_pushes_to_main(self) -> None:
        """CI, ruff and dep-graph trigger on PRs into dev and main, pushes to main, dispatch."""
        for workflow in GATE_CI_WORKFLOWS:
            triggers = _load_yaml(workflow).get("on", _load_yaml(workflow).get(True))
            assert isinstance(triggers, dict), workflow
            assert set(triggers) == {"pull_request", "push", "workflow_dispatch"}, workflow
            assert triggers["pull_request"] == {"branches": ["dev", "main"]}, workflow
            assert triggers["push"] == {"branches": ["main"]}, workflow

    @pytest.mark.integration
    def test_ci_workflows_are_manual_dispatch_only(self) -> None:
        for workflow in MANUAL_ONLY_CI_WORKFLOWS:
            doc = _load_yaml(workflow)
            triggers = doc.get("on", doc.get(True))
            assert isinstance(triggers, dict), workflow
            assert set(triggers) == {"workflow_dispatch"}, workflow

    @pytest.mark.integration
    def test_docs_build_everywhere_and_deploy_only_from_public_main(self) -> None:
        """PRs build the strict site; only main of the public repository deploys to Pages."""
        doc = _load_yaml(DOCS_YML)
        triggers = doc.get("on", doc.get(True))
        assert set(triggers) == {"pull_request", "push", "workflow_dispatch"}
        assert triggers["push"] == {"branches": ["main"]}
        assert doc["permissions"] == {"contents": "read"}

        build_steps = doc["jobs"]["build"]["steps"]
        assert any("mkdocs build --strict" in s.get("run", "") for s in build_steps)
        upload = next(s for s in build_steps if "upload-pages-artifact" in s.get("uses", ""))
        deploy = doc["jobs"]["deploy"]
        for condition in (upload["if"], deploy["if"]):
            assert PUBLIC_REPOSITORY_GUARD in condition
            assert "github.event_name != 'pull_request'" in condition
            assert "github.ref == 'refs/heads/main'" in condition
        assert deploy["permissions"] == {"pages": "write", "id-token": "write"}
        assert deploy["environment"]["name"] == "github-pages"
        assert any("deploy-pages" in s.get("uses", "") for s in deploy["steps"])

    @pytest.mark.integration
    def test_publish_pypi_tags_cover_exactly_the_published_distributions(self) -> None:
        """One tag pattern per published distribution."""
        doc = _load_yaml(PUBLISH_PYPI_YML)
        triggers = doc.get("on", doc.get(True))
        assert set(triggers) == {"push", "workflow_dispatch"}
        published = doc["env"]["PUBLISHED"].split()
        assert triggers["push"]["tags"] == [f"{dist}-v[0-9]*" for dist in published]
        assert triggers["workflow_dispatch"]["inputs"]["distribution"]["options"] == published

        names = set()
        for pyproject in REPO_ROOT.glob("*/*/pyproject.toml"):
            if pyproject.parts[-3] in ("libs", "apps", "bundles"):
                names.add(tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["name"])
        assert set(published) == names - {"nw-flowtrace"}

    @pytest.mark.integration
    def test_publish_pypi_uses_oidc_only_in_the_upload_jobs(self) -> None:
        """The build job cannot mint a token; uploads run from per-distribution environments.

        PyPI refuses a second pending trusted publisher with the same repository,
        workflow and environment, so each distribution has its own environment.
        """
        doc = _load_yaml(PUBLISH_PYPI_YML)
        assert doc["permissions"] == {"contents": "read"}
        assert doc["concurrency"]["cancel-in-progress"] is False
        jobs = doc["jobs"]
        assert "permissions" not in jobs["build"]
        assert PUBLIC_REPOSITORY_GUARD in jobs["build"]["if"]
        build_runs = " ".join(s.get("run", "") for s in jobs["build"]["steps"])
        assert 'uv build "$MEMBER"' in build_runs
        assert "tools/smoke_test_wheels.py" in build_runs
        assert "git merge-base --is-ancestor" in build_runs
        for name, event, environment in (
            ("pypi", "push", "pypi-${{ needs.build.outputs.distribution }}"),
            ("testpypi", "workflow_dispatch", "testpypi-${{ needs.build.outputs.distribution }}"),
        ):
            job = jobs[name]
            assert job["needs"] == "build"
            assert PUBLIC_REPOSITORY_GUARD in job["if"]
            assert f"github.event_name == '{event}'" in job["if"]
            assert job["permissions"] == {"id-token": "write"}
            assert job["environment"]["name"] == environment
            publish = next(s for s in job["steps"] if "gh-action-pypi-publish" in s.get("uses", ""))
            if name == "testpypi":
                assert publish["with"]["repository-url"] == "https://test.pypi.org/legacy/"
            else:
                assert "with" not in publish

    @pytest.mark.integration
    def test_checker_workflows_run_their_checkers(self) -> None:
        workflows = REPO_ROOT / ".github" / "workflows"
        for workflow, checker in (
            ("dep-graph.yml", "tools/check_dependency_graph.py"),
            ("thermodynamics.yml", "tools/check_thermodynamics_generated.py"),
        ):
            assert f"python {checker}" in (workflows / workflow).read_text(encoding="utf-8"), (
                workflow
            )

    @pytest.mark.integration
    def test_studio_protocol_release_gate_is_producer_owned_and_ref_pinned(self) -> None:
        """The release check requires an explicit Studio consumer ref, not a moving branch."""
        workflow = _load_yaml(STUDIO_PROTOCOL_RELEASE_YML)
        triggers = workflow.get("on", workflow.get(True))
        studio_ref = triggers["workflow_dispatch"]["inputs"]["studio_ref"]
        assert studio_ref["required"] is True

        steps = workflow["jobs"]["protocol-release"]["steps"]
        consumer = next(
            step
            for step in steps
            if step.get("name") == "Check out the public Studio consumer revision"
        )
        assert consumer["with"]["repository"] == "NumerixWeave/NW_Studio"
        assert consumer["with"]["ref"] == "${{ inputs.studio_ref }}"
        assert consumer["with"]["persist-credentials"] is False

        gate = next(
            step
            for step in steps
            if step.get("name")
            == "Verify repository separation and byte-identical protocol artifacts"
        )
        assert "tools/check_studio_separation.py" in gate["run"]
        assert "--numerixweave-ref" in gate["run"]
        assert "--studio-ref" in gate["run"]

    @pytest.mark.integration
    def test_cross_package_job_runs_after_member_jobs(self) -> None:
        """cross-package runs after (and despite) member jobs."""
        ci = _load_yaml(CI_YML)
        cross_job = ci["jobs"]["cross-package"]
        steps = cross_job["steps"]
        run_cmds = [s.get("run", "") for s in steps]
        assert any("pytest" in cmd and "tests/cross_package" in cmd for cmd in run_cmds), (
            f"cross-package job must run pytest against tests/cross_package; got {run_cmds}"
        )
        fast_step = next(s for s in steps if s.get("name") == "Run fast PR cross-package tests")
        assert fast_step["if"] == "github.event_name != 'workflow_dispatch'"
        assert "not slow" in fast_step["run"]
        full_step = next(s for s in steps if s.get("name") == "Run full cross-package suite")
        assert full_step["if"] == "github.event_name == 'workflow_dispatch'"

        needs = cross_job["needs"]
        needs = [needs] if isinstance(needs, str) else needs
        assert "test" in needs, (
            f"cross-package job must declare `needs: test` to run after member jobs; got {needs}"
        )
        assert cross_job.get("if") == "${{ !cancelled() }}", (
            "cross-package job must declare `if: ${{ !cancelled() }}` so it still runs when "
            f"an unrelated member leg is red; got {cross_job.get('if')!r}"
        )

    @pytest.mark.integration
    def test_ruff_history_baseline_is_blob_pinned(self) -> None:
        """Ruff exemptions bind to exact Git blob IDs, so the next edit re-enters the gate."""
        ruff = _load_yaml(RUFF_YML)
        steps = ruff["jobs"]["lint"]["steps"]
        changed_step = next(
            step for step in steps if step.get("name") == "Ruff changed Python files"
        )
        command = changed_step["run"]
        assert ".github/ruff-history-baseline.tsv" in command
        assert 'git cat-file -e "$BASE_SHA:$baseline_file"' in command
        assert 'git show "$BASE_SHA:$baseline_file"' in command
        assert 'git rev-parse "$HEAD_SHA:$file"' in command
        assert 'accepted_blobs["$path"]="$blob"' in command
        assert 'uvx ruff@0.15.10 format --check "${check_files[@]}"' in command
        assert 'uvx ruff@0.15.10 check "${check_files[@]}"' in command

        # The baseline may be empty (header only); every row it has must still pin a blob.
        rows = [
            line.split("\t", 1)
            for line in RUFF_HISTORY_BASELINE.read_text(encoding="utf-8").splitlines()
            if line and not line.startswith("#")
        ]
        paths = [path for _, path in rows]
        assert paths == sorted(paths)
        assert len(paths) == len(set(paths))
        for recorded_blob, relative_path in rows:
            path = REPO_ROOT / relative_path
            assert path.is_file(), relative_path
            payload = path.read_bytes()
            actual_blob = hashlib.sha1(
                f"blob {len(payload)}\0".encode() + payload, usedforsecurity=False
            ).hexdigest()
            assert recorded_blob == actual_blob, relative_path
