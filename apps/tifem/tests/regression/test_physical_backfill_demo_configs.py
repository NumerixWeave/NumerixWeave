"""Back-filling ``Physical`` from the legacy mirrors leaves every demo config unchanged.

Each demo config is loaded and its mirror values (Elastic.rho, EOS.rho0,
Thermal.specific_heat, Thermal.QT_factor) are compared with
``fixtures/physical_backfill_baseline.json`` (regenerate with
``fixtures/_gen_physical_backfill_baseline.py`` when a demo YAML changes).
"""

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from tifem.capabilities.authoring_data.demo_harvest import META_KEYS_TO_STRIP
from tifem.capabilities.authoring_data.source_inventory import discover_demos, find_repo_root
from tifem.Sim_managers.config.schema import SimConfig

BASELINE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "physical_backfill_baseline.json"

#: ``(config path, material id)`` of every demo material with no density in any
#: block, listed one by one so a new density-free material fails the test.
DENSITY_FREE_MATERIALS = {
    ("examples/fem/demos/24_cohesive_interface/config.yaml", 1),
    *(
        (f"examples/fem/demos/{demo}/{name}.yaml", 1)
        for demo in ("29_ilss_short_beam", "30_curved_beam_four_point")
        for name in ("config", "config_indirect", "config_precrack")
    ),
}


def _load(config_path: Path) -> SimConfig | ValidationError:
    """Validate one demo config, returning the error rather than raising."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for key in META_KEYS_TO_STRIP:
        raw.pop(key, None)
    try:
        return SimConfig.model_validate(raw)
    except ValidationError as exc:
        return exc


def _mirrors(mat) -> dict[str, object]:
    """The four mirror values of one material, in baseline-record shape."""
    return {
        "id": mat.id,
        "elastic_present": mat.Elastic is not None,
        "elastic_rho": None if mat.Elastic is None else mat.Elastic.rho,
        "eos_present": mat.EOS is not None,
        "eos_rho0": None if mat.EOS is None else mat.EOS.rho0,
        "thermal_present": mat.Thermal is not None,
        "thermal_specific_heat": (None if mat.Thermal is None else mat.Thermal.specific_heat),
        "thermal_qt_factor": (None if mat.Thermal is None else mat.Thermal.QT_factor),
    }


@pytest.fixture(scope="module")
def baseline() -> dict[str, dict]:
    return json.loads(BASELINE_PATH.read_text())


@pytest.fixture(scope="module")
def demo_configs() -> list[tuple[str, Path]]:
    repo_root = find_repo_root()
    return [
        (path.relative_to(repo_root).as_posix(), path)
        for demo in discover_demos(repo_root)
        for path in demo.config_paths
    ]


class TestDemoConfigBackFill:
    def test_baseline_covers_exactly_the_demo_tree(self, baseline, demo_configs):
        """A demo added or removed must update the recording, not slip past it."""
        assert {rel for rel, _ in demo_configs} == set(baseline)

    def test_no_config_changes_load_status(self, baseline, demo_configs):
        """No config is newly rejected or newly accepted."""
        actual = {}
        for rel, path in demo_configs:
            result = _load(path)
            actual[rel] = (
                "invalid" if isinstance(result, ValidationError) else "ok",
                sorted({".".join(str(p) for p in e["loc"]) for e in result.errors()})
                if isinstance(result, ValidationError)
                else None,
            )
        for rel, record in baseline.items():
            status, locs = actual[rel]
            assert status == record["status"], f"{rel}: load status changed to {status}"
            if status == "invalid":
                assert locs == record["error_locs"], f"{rel}: rejection reason changed"

    def test_every_mirror_is_identical_to_the_pre_change_baseline(self, baseline, demo_configs):
        for rel, path in demo_configs:
            record = baseline[rel]
            if record["status"] != "ok":
                continue
            cfg = _load(path)
            assert not isinstance(cfg, ValidationError), f"{rel} no longer loads"
            assert [_mirrors(m) for m in cfg.materials] == record["materials"], rel

    def test_every_material_resolves_a_density_except_the_named_ones(self, baseline, demo_configs):
        without = set()
        for rel, path in demo_configs:
            if baseline[rel]["status"] != "ok":
                continue
            cfg = _load(path)
            for mat in cfg.materials:
                if mat.Physical is None or mat.Physical.rho is None:
                    without.add((rel, mat.id))
        assert without == DENSITY_FREE_MATERIALS

    def test_specific_heat_is_back_filled_wherever_a_thermal_block_declares_it(
        self, baseline, demo_configs
    ):
        checked = 0
        for rel, path in demo_configs:
            if baseline[rel]["status"] != "ok":
                continue
            cfg = _load(path)
            for mat in cfg.materials:
                if mat.Thermal is None or mat.Thermal.specific_heat is None:
                    continue
                checked += 1
                assert mat.Physical is not None, f"{rel} material {mat.id}"
                assert mat.Physical.cp == mat.Thermal.specific_heat, f"{rel} material {mat.id}"
        assert checked > 0, "no demo carries a Thermal block — the assertion proved nothing"
