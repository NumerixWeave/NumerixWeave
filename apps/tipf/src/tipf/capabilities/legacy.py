"""Adapter migrating archived flat TiPF case dictionaries to schema v2.

Mirrors the fail-closed mapping of ``tools/migrate_tipf_case.py`` so an installed wheel
can migrate without repository-local ``tools/`` modules.
"""

from __future__ import annotations

import ast
import re
from typing import Any

_PAIR_KEY = re.compile(
    r"^(?:(interface_energy|mobility)_(\d+)|"
    r"Antitrapping_correction_phases_(\d+)|"
    r"Mobility_correction_phases_(\d+))$"
)
_DIFFUSION_KEY = re.compile(r"^diffusion_phase_(\d+)_species_(\d+)$")
_SLOPE_KEY = re.compile(r"^slope_phase_(\d+)_specie_(\d+)$")
_DROPPED_KEYS = frozenset(
    {"time_factor", "length_factor", "energy_factor", "load_simulation", "showFrameFrequency"}
)
_SCALAR_KEYS = frozenset(
    {
        "time_step",
        "number_of_steps",
        "space_step",
        "physical_domain",
        "number_of_cells_in_the_interface",
        "dimensions",
        "stencil",
        "number_of_phases",
        "number_of_species",
        "gas_constant",
        "molar_volume",
        "solvent_melting_temp",
        "Newton_solve_iterations",
        "Newton_norm_tolarence",
        "Newton_res_tolarence",
        "Boundary_conditions",
        "folder_path",
        "Initialization_case",
    }
)
_FACES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")


class LegacyMigrationError(ValueError):
    """Legacy content cannot be mapped without inventing semantics."""


def _physical_domain(value: Any) -> tuple[float, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(float(item) for item in value)
    text = str(value).strip()
    parsed = ast.literal_eval(text if text.startswith("(") else f"({text},)")
    if isinstance(parsed, (int, float)):
        return (float(parsed),)
    return tuple(float(item) for item in parsed)


def _face_policy(kind: str, dims: int) -> dict[str, dict[str, str]]:
    return {name: {"kind": kind} for name in _FACES[: 2 * dims]}


def _phase_species_key(phase: str, encoded_species: str) -> str:
    species = int(encoded_species) % 10 if len(encoded_species) >= 2 else int(encoded_species)
    return f"{int(phase)}_{species}"


def migrate_legacy_document(legacy: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Return schema-v2 data plus reviewable loss/incompleteness warnings."""
    dims = int(legacy["dimensions"])
    physical_domain = _physical_domain(legacy["physical_domain"])
    space_step = float(legacy["space_step"])
    stencil_value = legacy["stencil"]
    if str(stencil_value).strip() != "3":
        raise LegacyMigrationError(
            f"Legacy stencil={stencil_value!r} has no schema-v2 mapping: grid.stencil_scheme "
            "accepts only 3 because every registered model requires a 3-point neighbor map."
        )
    stencil = 3
    n_phases = int(legacy["number_of_phases"])
    n_species = int(legacy["number_of_species"])

    if (n_phases, n_species) == (1, 0):
        model_name = "binary_allen_cahn"
        boundary_fields = ("phis",)
    elif (n_phases, n_species) == (3, 1):
        model_name = "multiphase_kks"
        boundary_fields = ("phis", "c")
    else:
        raise LegacyMigrationError(
            "Cannot infer a supported physics model from legacy arity "
            f"(number_of_phases={n_phases}, number_of_species={n_species}); "
            "choose a model and update the material data manually."
        )

    boundary = str(legacy.get("Boundary_conditions", "periodic")).strip().lower()
    boundary = {"drichlet": "dirichlet"}.get(boundary, boundary)
    if boundary not in {"periodic", "neumann", "dirichlet"}:
        raise LegacyMigrationError(f"Unknown legacy boundary policy {boundary!r}.")
    if boundary == "dirichlet":
        raise LegacyMigrationError(
            "Legacy Dirichlet boundary conditions ('dirichlet' or 'drichlet') cannot be "
            "migrated automatically: the scalar legacy policy does not provide the per-field "
            "component vectors required by schema version 2. Add explicit vectors for every "
            "Dirichlet face under bc.fields.<field>."
        )

    interactions: dict[str, dict[str, Any]] = {}
    phase_species: dict[str, dict[str, Any]] = {}
    warnings = [
        f"Dropped legacy key {key!r}; it has no SimConfig analogue."
        for key in sorted(_DROPPED_KEYS.intersection(legacy))
    ]

    for key, value in legacy.items():
        if key in _DROPPED_KEYS or key in _SCALAR_KEYS:
            continue
        pair_match = _PAIR_KEY.fullmatch(key)
        if pair_match is not None:
            pair = pair_match.group(2) or pair_match.group(3) or pair_match.group(4)
            record = interactions.setdefault(
                str(pair),
                {
                    "interface_energy": None,
                    "mobility": None,
                    "antitrapping_correction": False,
                    "mobility_correction": False,
                },
            )
            if pair_match.group(1) == "interface_energy":
                record["interface_energy"] = float(value)
            elif pair_match.group(1) == "mobility":
                record["mobility"] = float(value)
            elif pair_match.group(3) is not None:
                record["antitrapping_correction"] = bool(int(value))
            else:
                record["mobility_correction"] = bool(int(value))
            continue
        diffusion_match = _DIFFUSION_KEY.fullmatch(key)
        if diffusion_match is not None:
            item_key = _phase_species_key(*diffusion_match.groups())
            phase_species.setdefault(item_key, {"diffusion": None, "slope": None})["diffusion"] = (
                float(value)
            )
            continue
        slope_match = _SLOPE_KEY.fullmatch(key)
        if slope_match is not None:
            item_key = f"{int(slope_match.group(1))}_{int(slope_match.group(2))}"
            phase_species.setdefault(item_key, {"diffusion": None, "slope": None})["slope"] = float(
                value
            )
            continue
        raise LegacyMigrationError(f"Unknown legacy key {key!r}; no migration mapping exists.")

    for pair, values in interactions.items():
        if values["interface_energy"] is None or values["mobility"] is None:
            raise LegacyMigrationError(
                f"Phase pair {pair!r} must provide both interface_energy and mobility."
            )
    for item_key, values in phase_species.items():
        if values["diffusion"] is None or values["slope"] is None:
            raise LegacyMigrationError(
                f"Phase-species {item_key!r} must provide both diffusion and slope."
            )

    # ``Initialization_case`` (KKS ``CASE_1``..``CASE_9``) maps to ``physics.initial_condition``;
    # binary_allen_cahn has no selectable name, so the value is dropped with a warning.
    physics: dict[str, Any] = {"model": model_name}
    legacy_case = legacy.get("Initialization_case")
    if legacy_case is not None:
        if model_name == "multiphase_kks":
            physics["initial_condition"] = str(legacy_case)
        else:
            warnings.append(
                f"Dropped legacy key 'Initialization_case' ({legacy_case!r}); "
                f"{model_name} seeds its single analytic initial condition and "
                "physics.initial_condition offers no alternative for it."
            )

    migrated = {
        "version": "2.0",
        "name": str(legacy.get("folder_path", "case_migrated")),
        "grid": {
            "dims": dims,
            "physical_domain": list(physical_domain),
            "space_step": space_step,
            "stencil_scheme": stencil,
            "n_cells_interface": int(legacy["number_of_cells_in_the_interface"]),
        },
        "bc": {"fields": {field: _face_policy(boundary, dims) for field in boundary_fields}},
        "materials": {
            "n_phases": n_phases,
            "n_species": n_species,
            "gas_constant": float(legacy.get("gas_constant", 8.31446)),
            "molar_volume": float(legacy["molar_volume"]),
            "solvent_melting_temp": float(legacy["solvent_melting_temp"]),
            "interactions": interactions,
            "phase_species": phase_species,
        },
        "time": {
            "dt": float(legacy["time_step"]),
            "n_steps": int(legacy["number_of_steps"]),
        },
        "physics": physics,
        "solver": {
            "kind": "explicit_fd",
            "newton_max_iter": (
                int(legacy["Newton_solve_iterations"])
                if "Newton_solve_iterations" in legacy
                else None
            ),
            "newton_norm_tol": (
                float(legacy["Newton_norm_tolarence"])
                if "Newton_norm_tolarence" in legacy
                else None
            ),
            "newton_res_tol": (
                float(legacy["Newton_res_tolarence"]) if "Newton_res_tolarence" in legacy else None
            ),
        },
    }
    return migrated, tuple(warnings)


__all__ = ["LegacyMigrationError", "migrate_legacy_document"]
