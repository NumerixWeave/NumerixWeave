"""tools/run_all_demos.py discovers the maintained PF demo slots and never the archive scripts."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = TOOLS_DIR.parent
RUNNER_PATH = TOOLS_DIR / "run_all_demos.py"


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("run_all_demos", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_discovery_covers_pf_demo_slots(runner) -> None:
    demos = {demo.demo_id: demo for demo in runner.discover_demos(include_variants=False)}

    expected_ids = {
        "pf/01a_three_phase_liquid_layer_gb_2d",
        "pf/01a_three_phase_liquid_layer_gb_2d_binary_ac",
        "pf/01b_three_phase_liquid_layer_gb_3d",
        "pf/02a_three_phase_grooving_dihedral_2d",
        "pf/02b_three_phase_grooving_dihedral_3d",
        "pf/03_three_phase_three_species_solidification_3d",
        "pf/04_grain_structure_to_fft_elasticity",
    }
    assert expected_ids <= demos.keys()

    binary_ac = demos["pf/01a_three_phase_liquid_layer_gb_2d_binary_ac"]
    assert binary_ac.args == ("config_binary_ac.yaml",)

    scaffold = demos["pf/03_three_phase_three_species_solidification_3d"]
    assert scaffold.expected_returncodes == (1,)
    assert scaffold.expected_output is not None
    assert "Physics parameters for demo 03" in scaffold.expected_output

    handoff = demos["pf/04_grain_structure_to_fft_elasticity"]
    assert handoff.run_py == (
        REPO_ROOT / "examples" / "pf" / "04_grain_structure_to_fft_elasticity" / "run.py"
    )


def test_discovery_never_executes_legacy_analysis_scripts(runner) -> None:
    for include_variants in (False, True):
        demos = runner.discover_demos(include_variants=include_variants)
        assert not [d for d in demos if "legacy_analysis" in str(d.run_py)]


def test_list_mode_enumerates_pf_demos(runner, capsys: pytest.CaptureFixture[str]) -> None:
    assert runner.main(["--list", "--filter", "pf/", "--include-retired"]) == 0
    listed = capsys.readouterr().out
    for demo in runner.discover_demos(include_variants=False):
        if demo.demo_id.startswith("pf/"):
            assert demo.demo_id in listed


def test_retired_manifest_names_discovered_demos(runner) -> None:
    """Every retired id is a real demo, with an issue and a reason, so a rename cannot hide a stale entry."""
    retired = runner.retired_demos()
    discovered = {demo.demo_id for demo in runner.discover_demos(include_variants=False)}
    assert set(retired) <= discovered, sorted(set(retired) - discovered)
    for demo_id, entry in retired.items():
        assert isinstance(entry.get("issue"), int), demo_id
        assert entry.get("reason"), demo_id


def test_retired_demos_skipped_unless_requested(runner, capsys) -> None:
    retired = runner.retired_demos()
    if not retired:
        pytest.skip("no demo is retired from the current release")
    demo_id = next(iter(retired))
    assert runner.main(["--list", "--filter", demo_id]) == 1
    assert "Skipping" in capsys.readouterr().err
    assert runner.main(["--list", "--filter", demo_id, "--include-retired"]) == 0
    assert f"[retired: issue #{retired[demo_id]['issue']}]" in capsys.readouterr().out
