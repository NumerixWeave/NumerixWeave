"""No-PF baseline regression for demo 12 explicit plastic mechanics."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_HELPER_PATH = Path(__file__).with_name("test_demos_10_13_step1.py")
_HELPER_SPEC = importlib.util.spec_from_file_location("demo_step1_helpers", _HELPER_PATH)
assert _HELPER_SPEC is not None and _HELPER_SPEC.loader is not None
_HELPERS = importlib.util.module_from_spec(_HELPER_SPEC)
sys.modules[_HELPER_SPEC.name] = _HELPERS
_HELPER_SPEC.loader.exec_module(_HELPERS)

create_mock_hex8_mesh = _HELPERS.create_mock_hex8_mesh
run_demo_one_step = _HELPERS.run_demo_one_step


def _disable_damage_config(source: Path, dest: Path) -> Path:
    import yaml

    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    raw["physics"]["damage"]["enabled"] = False
    # Element erosion and F-bar are wired into the explicit phase-field route only, so the
    # schema refuses both without phase field; the baseline runs the standard volumetric part.
    raw["physics"]["damage"].pop("erosion", None)
    raw["mesh"].pop("volumetric", None)
    raw["mesh"].pop("fbar_jbar", None)
    raw["name"] = f"{raw.get('name', 'sim')}_no_pf_baseline"
    dest.write_text(yaml.safe_dump(raw, sort_keys=False))
    return dest


@pytest.mark.integration
def test_demo12_no_pf_mechanics_reaches_one_step(tmp_path):
    """Disabling PF should leave a runnable explicit mechanics baseline."""
    import taichi as ti

    _HELPERS.reset_taichi(ti.f32)  # collects the previous test's objects first (#961)

    repo_root = Path(__file__).resolve().parents[3]
    config_path = (
        repo_root / "examples" / "fem" / "demos" / "12_expdyn_tl_jc_coupled_pff" / "config.yaml"
    )
    no_pf_config = _disable_damage_config(config_path, tmp_path / "demo12_no_pf.yaml")
    mesh_path = create_mock_hex8_mesh(tmp_path)

    result = run_demo_one_step(
        "12_expdyn_tl_jc_coupled_pff_no_pf",
        no_pf_config,
        mesh_path,
    )

    assert result.step_ok, (
        "\n--- demo 12 no-PF baseline ---"
        f"\n  phase reached: {result.phase}"
        f"\n  strategy: {result.strategy}"
        f"\n  nelm/nnodes: {result.nelm}/{result.nnodes}"
        f"\n  error: {result.error}"
    )
