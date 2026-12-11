"""Composite-boxel deck builders over the tiprpo ``composite_boxel`` fixture bundles."""

from __future__ import annotations

from pathlib import Path

import yaml

from tifft.Sim_managers.config.schema import MaterialConfig, SimConfig

FIXTURE_ROOT = (
    Path(__file__).resolve().parents[4]
    / "libs"
    / "tiprpo"
    / "tests"
    / "_fixtures"
    / "composite_boxel"
)

_ZERO_STRAIN = [
    {"field": name, "value": 0.0}
    for name in ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")
]


def elastic_material(material_id: int) -> MaterialConfig:
    return MaterialConfig.model_validate(
        {"id": material_id, "type": "Elastic", "Elastic": {"E": 200e9, "nu": 0.3, "rho": 7800.0}}
    )


def four_elastic() -> list[MaterialConfig]:
    return [elastic_material(i) for i in range(4)]


def fixture_meta(name: str) -> dict:
    return yaml.safe_load((FIXTURE_ROOT / name / "meta.yaml").read_text(encoding="utf-8"))


def combo_params_payload(name: str) -> dict:
    """``composite_boxel_bundle`` microstructure block for fixture bundle ``name``."""
    directory = FIXTURE_ROOT / name
    manifest = yaml.safe_load((directory / "manifest.yaml").read_text(encoding="utf-8"))
    return {
        "type": "composite_boxel_bundle",
        "params": {
            "phase_ids": [0, 1, 2, 3],
            "fine_phase_labels": {
                "path": str(directory / "labels.npz"),
                "dataset": "phases",
                "axis_order": "xyz",
            },
            "block_shape": list(fixture_meta(name)["block_shape_xyz"]),
            "pair_results": [
                {
                    "plus_phase": entry["plus_phase"],
                    "minus_phase": entry["minus_phase"],
                    "path": str(directory / entry["path"]),
                }
                for entry in manifest["pairs"]
            ],
        },
    }


def min_sim_config(
    microstructure: dict,
    *,
    materials: list[dict] | None = None,
    formulation: str = "small_strain",
    dims: tuple[int, int, int] = (4, 4, 4),
    damage: dict | None = None,
    composite_boxel: dict | None = None,
) -> SimConfig:
    """Smallest strain-controlled SimConfig around ``microstructure``."""
    payload: dict = {
        "name": "composite_boxel_deck",
        "grid": {"dims": list(dims), "spacing": 1.0},
        "physics": {
            "mechanics": {"formulation": formulation},
            "damage": damage if damage is not None else {"enabled": False, "model": "none"},
        },
        "materials": materials or [{"id": 0, "type": "Elastic", "Elastic": {"K": 1.0, "G": 0.5}}],
        "microstructure": microstructure,
        "loading": {"control": "strain", "components": _ZERO_STRAIN},
        "solver": {
            "time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
            "fft": {"backend": "pytorch"},
            "mechanical": {"linear_solver": "cg"},
        },
    }
    if damage is not None and damage.get("enabled") and damage.get("model") == "phase_field":
        # Enabled phase-field damage must name its solver settings.
        payload["solver"]["damage"] = {"phi_solver": {"type": "fista"}}
        # the canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
        payload["allow_pfczm_nonconvex_onset"] = True
    if composite_boxel is not None:
        payload["composite_boxel"] = composite_boxel
    return SimConfig.model_validate(payload)
