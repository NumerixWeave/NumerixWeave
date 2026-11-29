"""Regenerate the pre-change mirror baseline for the demo-config back-fill test.

Walks every ``examples/fem/demos/**/config*.yaml``, validates it through
:class:`~tifem.Sim_managers.config.schema.SimConfig`, and records the four
density / heat mirror values per material:
``Elastic.rho``, ``EOS.rho0``, ``Thermal.specific_heat`` and
``Thermal.QT_factor``.

The companion test asserts that the values a *current* load produces are
byte-identical to this recording. That is the whole back-compatibility
argument for the ``Physical`` block: back-fill must be a no-op for every
downstream consumer, which all read the mirrors.

Regenerating this file is therefore only legitimate when a demo YAML itself
changes. Regenerating it to make a red test green would erase the evidence.

Usage::

    uv run python apps/tifem/tests/fixtures/_gen_physical_backfill_baseline.py
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import ValidationError

from tifem.capabilities.authoring_data.demo_harvest import META_KEYS_TO_STRIP
from tifem.capabilities.authoring_data.source_inventory import discover_demos, find_repo_root
from tifem.Sim_managers.config.schema import SimConfig

BASELINE_PATH = Path(__file__).with_name("physical_backfill_baseline.json")


def collect(repo_root: Path) -> dict[str, dict[str, object]]:
    """Return ``{config path relative to repo root: load status + mirrors}``.

    Configs that already fail to validate are recorded as ``status="invalid"``
    with the sorted dotted error locations, so a change in *load status* is a
    detectable regression rather than a silently-skipped file.
    """
    out: dict[str, dict[str, object]] = {}
    for demo in discover_demos(repo_root):
        for config_path in demo.config_paths:
            rel = config_path.relative_to(repo_root).as_posix()
            raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            for key in META_KEYS_TO_STRIP:
                raw.pop(key, None)
            try:
                cfg = SimConfig.model_validate(raw)
            except ValidationError as exc:
                out[rel] = {
                    "status": "invalid",
                    "error_locs": sorted(
                        {".".join(str(part) for part in err["loc"]) for err in exc.errors()}
                    ),
                }
                continue
            mirrors = [
                {
                    "id": mat.id,
                    "elastic_present": mat.Elastic is not None,
                    "elastic_rho": None if mat.Elastic is None else mat.Elastic.rho,
                    "eos_present": mat.EOS is not None,
                    "eos_rho0": None if mat.EOS is None else mat.EOS.rho0,
                    "thermal_present": mat.Thermal is not None,
                    "thermal_specific_heat": (
                        None if mat.Thermal is None else mat.Thermal.specific_heat
                    ),
                    "thermal_qt_factor": (None if mat.Thermal is None else mat.Thermal.QT_factor),
                }
                for mat in cfg.materials
            ]
            out[rel] = {"status": "ok", "materials": mirrors}
    return out


def main() -> None:
    repo_root = find_repo_root()
    BASELINE_PATH.write_text(json.dumps(collect(repo_root), indent=2, sort_keys=True) + "\n")
    print(f"wrote {BASELINE_PATH}")


if __name__ == "__main__":
    main()
