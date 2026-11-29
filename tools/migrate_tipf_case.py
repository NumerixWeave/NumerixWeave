"""One-shot converter from legacy flat-key ``Case_*.yaml`` to new SimConfig YAML.

CLI usage
---------
::

    python tools/migrate_tipf_case.py examples/pf/legacy_analysis/cases/Case_1.yaml /tmp/case_1_new.yaml
    python tools/migrate_tipf_case.py --input examples/pf/legacy_analysis/cases/Case_1.yaml --output /tmp/case_1_new.yaml
    python tools/migrate_tipf_case.py -i examples/pf/legacy_analysis/cases/Case_1.yaml -o /tmp/case_1_new.yaml

This is a human-supervised migration aid, NOT a CI gate. Do not
wire this script into automated test suites or pre-commit hooks.

Key-mapping summary
-------------------
Legacy flat key                          → New nested location
---------------------------------------   ----------------------------------
``time_step``                            → ``time.dt``
``number_of_steps``                      → ``time.n_steps``
``space_step``                           → ``grid.space_step``
``physical_domain``                      → ``grid.physical_domain`` (parsed)
``number_of_cells_in_the_interface``     → ``grid.n_cells_interface``
``dimensions``                           → ``grid.dims``
``stencil``                              → ``grid.stencil_scheme`` (must be 3)
``number_of_phases``                     → ``materials.n_phases``
``number_of_species``                    → ``materials.n_species``
``gas_constant``                         → ``materials.gas_constant``
``molar_volume``                         → ``materials.molar_volume``
``solvent_melting_temp``                 → ``materials.solvent_melting_temp``
``interface_energy_<ij>``               → ``materials.interactions[<ij>].interface_energy``
``mobility_<ij>``                        → ``materials.interactions[<ij>].mobility``
``Antitrapping_correction_phases_<ij>`` → ``materials.interactions[<ij>].antitrapping_correction``
``Mobility_correction_phases_<ij>``     → ``materials.interactions[<ij>].mobility_correction``
``diffusion_phase_<p>_species_<ps>``    → ``materials.phase_species[<p>_<s>].diffusion``
``slope_phase_<p>_specie_<s>``          → ``materials.phase_species[<p>_<s>].slope``
``Initialization_case``                  → ``physics.initial_condition`` (KKS only)
``Newton_solve_iterations``             → ``solver.newton_max_iter``
``Newton_norm_tolarence``               → ``solver.newton_norm_tol``
``Newton_res_tolarence``                → ``solver.newton_res_tol``
``Boundary_conditions``                 → ``bc.fields.*`` (active faces)
``folder_path``                         → ``name``

Dropped keys (warned, not migrated)
------------------------------------
``time_factor``       — dimensional scaling, not part of SimConfig.
``length_factor``     — dimensional scaling, not part of SimConfig.
``energy_factor``     — dimensional scaling, not part of SimConfig.
``showFrameFrequency`` — legacy ``Execute()`` frame stride; the strategies
                         dump through ``output.frequency`` instead.
``load_simulation``   — legacy checkpoint-resume flag; no SimConfig analog.

``Initialization_case`` names a ``KKSModel`` initial condition (``CASE_1`` ..
``CASE_9``); for a Binary case (arity ``1/0``) it is dropped with a warning
because ``binary_allen_cahn`` has a single analytic initial condition.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------------------------
# Key-pattern matchers
# ---------------------------------------------------------------------------

# interface_energy_12, mobility_12, Antitrapping_correction_phases_12 …
_PAIR_KEY_RE = re.compile(
    r"""^
    (?:
        (?P<itype>interface_energy|mobility)_(?P<pair_ie>\d+)
        |
        Antitrapping_correction_phases_(?P<pair_at>\d+)
        |
        Mobility_correction_phases_(?P<pair_mc>\d+)
    )
    $""",
    re.VERBOSE,
)

# diffusion_phase_1_species_11  (species suffix encodes phase*10 + species_idx)
_DIFFUSION_RE = re.compile(r"^diffusion_phase_(\d+)_species_(\d+)$")

# slope_phase_1_specie_1  (note typo: "specie" not "species")
_SLOPE_RE = re.compile(r"^slope_phase_(\d+)_specie_(\d+)$")

# -----------------------------------------------------------------------
# BC value normaliser
# -----------------------------------------------------------------------

# Legacy spells "neumann", "periodic", and — note the typo — "drichlet".
_BC_NORMALISE: dict[str, str] = {
    "neumann": "neumann",
    "periodic": "periodic",
    "dirichlet": "dirichlet",
    "drichlet": "dirichlet",  # legacy typo present in Cases 25-30
}

_FACES_ALL = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")


def _field_bc_all_faces(kind: str, dims: int) -> dict[str, dict[str, str]]:
    """Return one schema-v2 field policy on every face active in ``dims``."""
    active_faces = _FACES_ALL[: 2 * dims]
    return {face: {"kind": kind} for face in active_faces}


def _parse_physical_domain(raw: Any) -> tuple[float, ...]:
    """Parse the legacy ``physical_domain`` value.

    In legacy YAML the value is the *string* ``"(1.0e-06, 1.0e-07)"`` because
    YAML treats a bare parenthesised expression as a string. We strip the
    outer parens and parse with :func:`ast.literal_eval`, which is safe for
    numeric literals.

    Parameters
    ----------
    raw:
        The value from ``yaml.safe_load``; may be a string, list, or tuple.

    Returns
    -------
    tuple[float, ...]
        Parsed physical domain extents.

    Raises
    ------
    ValueError
        If the string cannot be parsed as a tuple of floats.
    """
    if isinstance(raw, (list, tuple)):
        return tuple(float(v) for v in raw)
    # String form: "(1.0e-06, 1.0e-07)"
    text = str(raw).strip()
    # Wrap in a list bracket so ast.literal_eval sees a valid expression even
    # without the outer parens.
    if text.startswith("(") and text.endswith(")"):
        # ast.literal_eval handles "(...)" tuples directly.
        parsed = ast.literal_eval(text)
    else:
        # Bare comma-separated: "1.0e-06, 1.0e-07"
        parsed = ast.literal_eval(f"({text},)")
    if isinstance(parsed, (int, float)):
        return (float(parsed),)
    return tuple(float(v) for v in parsed)


def _diffusion_key_to_phase_species(phase_str: str, species_str: str) -> str:
    """Convert ``diffusion_phase_<p>_species_<ps>`` indices to ``"<p>_<s>"``.

    The legacy naming encodes ``species_<ps>`` where ``<ps>`` is a two-digit
    string whose **tens** digit is the phase index and **units** digit is the
    species index (e.g. ``11`` → phase 1, species 1; ``21`` → phase 2,
    species 1).  When the suffix is a single digit it is treated as the
    species index within the given phase.
    """
    phase = int(phase_str)
    species_raw = int(species_str)
    # two-digit: tens = phase (redundant), units = species
    species = species_raw % 10 if len(species_str) >= 2 else species_raw
    return f"{phase}_{species}"


# ---------------------------------------------------------------------------
# Dropped-key registry and MigrationError
# ---------------------------------------------------------------------------

# Legacy keys that exist in the flat-key 'Case_*.yaml' files but have no analog in SimConfig.
# These are silently dropped (with a stderr warning); any OTHER unknown key raises.
_INTENTIONALLY_DROPPED: frozenset[str] = frozenset(
    {
        "time_factor",  # dimensional scaling — no SimConfig analog
        "length_factor",  # dimensional scaling — no SimConfig analog
        "energy_factor",  # dimensional scaling — no SimConfig analog
        "showFrameFrequency",  # legacy Execute() frame stride — output.frequency replaces it
        "load_simulation",  # legacy checkpoint-resume flag — no SimConfig analog
    }
)

# Keep the old name as an alias so existing callers are unaffected.
_DROPPED_KEYS = _INTENTIONALLY_DROPPED


class MigrationError(ValueError):
    """Raised when a legacy YAML contains a key with no defined mapping."""


# ---------------------------------------------------------------------------
# Core migration function
# ---------------------------------------------------------------------------


def migrate(legacy: dict[str, Any], *, verbose: bool = False) -> dict[str, Any]:
    """Convert a legacy flat-dict YAML payload to a nested SimConfig dict.

    This is a pure function (no I/O). Warnings about dropped/unmapped keys
    are written to *stderr* when ``verbose=True`` or always when a key is
    unknown to the migrator.

    Parameters
    ----------
    legacy:
        Dict loaded from a legacy flat-key ``Case_*.yaml`` file.
    verbose:
        When True, emit a line to stderr for each key that is mapped.

    Returns
    -------
    dict
        Nested dict that validates against
        :class:`tipf.Sim_managers.config.schema.SimConfig`.

    Raises
    ------
    KeyError
        If a required legacy key is absent.
    MigrationError
        If a legacy key has no defined mapping and is not in
        :data:`_INTENTIONALLY_DROPPED`.
    ValueError
        If a value cannot be parsed or normalised.
    """

    def _log(msg: str) -> None:
        print(msg, file=sys.stderr)

    def _vlog(msg: str) -> None:
        if verbose:
            _log(msg)

    # ------------------------------------------------------------------
    # Grid
    # ------------------------------------------------------------------
    dims = int(legacy["dimensions"])
    physical_domain = _parse_physical_domain(legacy["physical_domain"])
    space_step = float(legacy["space_step"])
    stencil_raw = legacy["stencil"]
    # grid.stencil_scheme is Literal[3]: both registered models require a
    # 3-point neighbor map (every archived case uses 3).
    if str(stencil_raw).strip() != "3":
        raise MigrationError(
            f"Legacy stencil={stencil_raw!r} has no schema-v2 mapping: grid.stencil_scheme "
            "accepts only 3 because every registered model requires a 3-point neighbor map."
        )
    stencil_scheme = 3

    n_cells_interface = int(legacy["number_of_cells_in_the_interface"])

    _vlog(f"  mapped: dimensions        → grid.dims = {dims}")
    _vlog(f"  mapped: physical_domain   → grid.physical_domain = {physical_domain}")
    _vlog(f"  mapped: space_step        → grid.space_step = {space_step}")
    _vlog(f"  mapped: stencil           → grid.stencil_scheme = {stencil_scheme}")
    _vlog(
        f"  mapped: number_of_cells_in_the_interface → grid.n_cells_interface = {n_cells_interface}"
    )

    # ------------------------------------------------------------------
    # Time
    # ------------------------------------------------------------------
    dt = float(legacy["time_step"])
    n_steps = int(legacy["number_of_steps"])

    _vlog(f"  mapped: time_step           → time.dt = {dt}")
    _vlog(f"  mapped: number_of_steps     → time.n_steps = {n_steps}")

    # ------------------------------------------------------------------
    # Materials — scalars
    # ------------------------------------------------------------------
    n_phases = int(legacy["number_of_phases"])
    n_species = int(legacy["number_of_species"])
    gas_constant = float(legacy.get("gas_constant", 8.31446))
    molar_volume = float(legacy["molar_volume"])
    solvent_melting_temp = float(legacy["solvent_melting_temp"])

    _vlog(f"  mapped: number_of_phases     → materials.n_phases = {n_phases}")
    _vlog(f"  mapped: number_of_species    → materials.n_species = {n_species}")
    _vlog(f"  mapped: gas_constant         → materials.gas_constant = {gas_constant}")
    _vlog(f"  mapped: molar_volume         → materials.molar_volume = {molar_volume}")
    _vlog(
        f"  mapped: solvent_melting_temp → materials.solvent_melting_temp = {solvent_melting_temp}"
    )

    # ------------------------------------------------------------------
    # Materials — phase-pair interactions (interface_energy_*, mobility_*,
    #                                      Antitrapping_*, Mobility_*)
    # Collect per-pair so we build one dict entry per pair tag.
    # ------------------------------------------------------------------
    interactions: dict[str, dict[str, Any]] = {}

    def _ensure_pair(tag: str) -> dict[str, Any]:
        if tag not in interactions:
            interactions[tag] = {
                "interface_energy": None,
                "mobility": None,
                "antitrapping_correction": False,
                "mobility_correction": False,
            }
        return interactions[tag]

    # ------------------------------------------------------------------
    # Materials — per-phase-species diffusion and slope
    # ------------------------------------------------------------------
    phase_species: dict[str, dict[str, Any]] = {}

    def _ensure_ps(key: str) -> dict[str, Any]:
        if key not in phase_species:
            phase_species[key] = {"diffusion": None, "slope": None}
        return phase_species[key]

    # ------------------------------------------------------------------
    # Collect solver (Newton) fields
    # ------------------------------------------------------------------
    newton_max_iter: int | None = None
    newton_norm_tol: float | None = None
    newton_res_tol: float | None = None

    # ------------------------------------------------------------------
    # BC
    # ------------------------------------------------------------------
    bc_kind_raw: str | None = None

    # ------------------------------------------------------------------
    # Name
    # ------------------------------------------------------------------
    name = str(legacy.get("folder_path", "case_migrated"))

    # ------------------------------------------------------------------
    # Walk all legacy keys
    # ------------------------------------------------------------------
    known_scalar_keys = {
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

    for key, value in legacy.items():
        if key in _DROPPED_KEYS:
            _log(f"  WARNING: dropped '{key}' — no SimConfig analog (see module docstring).")
            continue

        if key in known_scalar_keys:
            # Already handled above or handled below.
            continue

        # Phase-pair keys
        m = _PAIR_KEY_RE.match(key)
        if m:
            if m.group("itype") == "interface_energy":
                pair = m.group("pair_ie")
                _ensure_pair(pair)["interface_energy"] = float(value)
                _vlog(f"  mapped: {key} → materials.interactions['{pair}'].interface_energy")
                continue
            if m.group("itype") == "mobility":
                pair = m.group("pair_ie")
                _ensure_pair(pair)["mobility"] = float(value)
                _vlog(f"  mapped: {key} → materials.interactions['{pair}'].mobility")
                continue
            if m.group("pair_at") is not None:
                pair = m.group("pair_at")
                _ensure_pair(pair)["antitrapping_correction"] = bool(int(value))
                _vlog(f"  mapped: {key} → materials.interactions['{pair}'].antitrapping_correction")
                continue
            if m.group("pair_mc") is not None:
                pair = m.group("pair_mc")
                _ensure_pair(pair)["mobility_correction"] = bool(int(value))
                _vlog(f"  mapped: {key} → materials.interactions['{pair}'].mobility_correction")
                continue

        # Diffusion keys
        m = _DIFFUSION_RE.match(key)
        if m:
            ps_key = _diffusion_key_to_phase_species(m.group(1), m.group(2))
            _ensure_ps(ps_key)["diffusion"] = float(value)
            _vlog(f"  mapped: {key} → materials.phase_species['{ps_key}'].diffusion")
            continue

        # Slope keys
        m = _SLOPE_RE.match(key)
        if m:
            ps_key = f"{m.group(1)}_{m.group(2)}"
            _ensure_ps(ps_key)["slope"] = float(value)
            _vlog(f"  mapped: {key} → materials.phase_species['{ps_key}'].slope")
            continue

        # Unknown key — raise rather than silently drop.
        raise MigrationError(
            f"Unknown legacy key {key!r}: no mapping defined and not in _INTENTIONALLY_DROPPED. "
            "Either add it to the migrator or add the key to _INTENTIONALLY_DROPPED with a "
            "code comment justifying it."
        )

    # ------------------------------------------------------------------
    # Handle scalar keys that feed into sub-blocks
    # ------------------------------------------------------------------

    # Solver (Newton)
    if "Newton_solve_iterations" in legacy:
        newton_max_iter = int(legacy["Newton_solve_iterations"])
        _vlog(f"  mapped: Newton_solve_iterations → solver.newton_max_iter = {newton_max_iter}")
    if "Newton_norm_tolarence" in legacy:
        newton_norm_tol = float(legacy["Newton_norm_tolarence"])
        _vlog(f"  mapped: Newton_norm_tolarence → solver.newton_norm_tol = {newton_norm_tol}")
    if "Newton_res_tolarence" in legacy:
        newton_res_tol = float(legacy["Newton_res_tolarence"])
        _vlog(f"  mapped: Newton_res_tolarence → solver.newton_res_tol = {newton_res_tol}")

    # BC
    if "Boundary_conditions" in legacy:
        bc_kind_raw = str(legacy["Boundary_conditions"]).strip().lower()
        _vlog(f"  mapped: Boundary_conditions → bc.* = {bc_kind_raw!r} (all faces)")

    # name
    _vlog(f"  mapped: folder_path → name = {name!r}")

    # ------------------------------------------------------------------
    # Validate interactions: all pairs must have interface_energy and mobility
    # ------------------------------------------------------------------
    for pair_tag, pair_data in interactions.items():
        if pair_data["interface_energy"] is None:
            raise ValueError(
                f"Phase pair '{pair_tag}': found mobility/correction keys but "
                "no interface_energy key in legacy YAML."
            )
        if pair_data["mobility"] is None:
            raise ValueError(
                f"Phase pair '{pair_tag}': found interface_energy/correction keys but "
                "no mobility key in legacy YAML."
            )

    # ------------------------------------------------------------------
    # Validate phase_species: both diffusion and slope must be present
    # ------------------------------------------------------------------
    for ps_key, ps_data in phase_species.items():
        if ps_data["diffusion"] is None:
            raise ValueError(
                f"Phase-species '{ps_key}': slope found but no diffusion key in legacy YAML."
            )
        if ps_data["slope"] is None:
            raise ValueError(
                f"Phase-species '{ps_key}': diffusion found but no slope key in legacy YAML."
            )

    # ------------------------------------------------------------------
    # Build the schema-v2, model-aware BCConfig dict. Archived flat cases do
    # not name a model, so accept only the exact registered Binary and KKS
    # capability signatures; every other arity requires a manual model choice.
    # ------------------------------------------------------------------
    if bc_kind_raw is not None:
        normalised_bc = _BC_NORMALISE.get(bc_kind_raw)
        if normalised_bc is None:
            raise ValueError(
                f"Unknown Boundary_conditions value '{bc_kind_raw}'. "
                f"Expected one of: {sorted(_BC_NORMALISE.keys())}."
            )
        if normalised_bc == "dirichlet":
            raise MigrationError(
                "Legacy Dirichlet boundary conditions ('dirichlet' or "
                "'drichlet') cannot be migrated automatically: the scalar "
                "legacy policy does not provide the per-field component "
                "vectors required by schema version 2. Add explicit vectors "
                "for every Dirichlet face under bc.fields.<field>."
            )
    else:
        normalised_bc = "periodic"

    if (n_phases, n_species) == (1, 0):
        model_name = "binary_allen_cahn"
    elif (n_phases, n_species) == (3, 1):
        model_name = "multiphase_kks"
    else:
        raise MigrationError(
            "Cannot infer a supported physics model from legacy arity "
            f"(number_of_phases={n_phases}, number_of_species={n_species}). "
            "Schema version 2 supports Binary (1, 0) and KKS (3, 1); "
            "choose a model and update the material data manually."
        )
    boundary_fields = ("phis",) if model_name == "binary_allen_cahn" else ("phis", "c")
    bc_dict = {
        "fields": {
            field_name: _field_bc_all_faces(normalised_bc, dims) for field_name in boundary_fields
        }
    }

    # ------------------------------------------------------------------
    # Initial condition. ``Initialization_case`` names a KKSModel initial
    # condition (CASE_1 .. CASE_9) -> physics.initial_condition. Binary has a
    # single analytic initial condition and no selectable name.
    # ------------------------------------------------------------------
    physics_dict: dict[str, Any] = {"model": model_name}
    legacy_case = legacy.get("Initialization_case")
    if legacy_case is not None:
        if model_name == "multiphase_kks":
            physics_dict["initial_condition"] = str(legacy_case)
            _vlog(f"  mapped: Initialization_case → physics.initial_condition = {legacy_case!r}")
        else:
            _log(
                f"  WARNING: dropped 'Initialization_case' ({legacy_case!r}) — {model_name} "
                "seeds its single analytic initial condition."
            )

    # ------------------------------------------------------------------
    # Assemble final nested dict
    # ------------------------------------------------------------------
    result: dict[str, Any] = {
        "version": "2.0",
        "name": name,
        "grid": {
            "dims": dims,
            "physical_domain": list(physical_domain),
            "space_step": space_step,
            "stencil_scheme": stencil_scheme,
            "n_cells_interface": n_cells_interface,
        },
        "bc": bc_dict,
        "materials": {
            "n_phases": n_phases,
            "n_species": n_species,
            "gas_constant": gas_constant,
            "molar_volume": molar_volume,
            "solvent_melting_temp": solvent_melting_temp,
            "interactions": interactions,
            "phase_species": phase_species,
        },
        "time": {
            "dt": dt,
            "n_steps": n_steps,
        },
        "physics": physics_dict,
        "solver": {
            "kind": "explicit_fd",
            "newton_max_iter": newton_max_iter,
            "newton_norm_tol": newton_norm_tol,
            "newton_res_tol": newton_res_tol,
        },
    }

    return result


# ---------------------------------------------------------------------------
# YAML serialisation helper
# ---------------------------------------------------------------------------


def _represent_tuple(dumper: yaml.Dumper, data: tuple) -> yaml.Node:  # type: ignore[type-arg]
    """Represent Python tuples as YAML sequences (not the !!python/tuple tag)."""
    return dumper.represent_sequence("tag:yaml.org,2002:seq", list(data))


def _make_dumper() -> type[yaml.Dumper]:
    """Return a Dumper subclass that serialises tuples as YAML sequences."""

    class _TupleSafeDumper(yaml.Dumper):
        pass

    _TupleSafeDumper.add_representer(tuple, _represent_tuple)
    return _TupleSafeDumper


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="migrate_tipf_case",
        description=(
            "Convert a legacy flat-key tipf Case_*.yaml file to the new SimConfig YAML format. "
            "Human-supervised migration aid — NOT a CI gate."
        ),
    )
    parser.add_argument(
        "input",
        nargs="?",
        metavar="INPUT",
        help="Path to the legacy Case_*.yaml file (positional).",
    )
    parser.add_argument(
        "--input",
        "-i",
        dest="input_flag",
        metavar="INPUT",
        help="Path to the legacy Case_*.yaml file (flag form).",
    )
    parser.add_argument(
        "output",
        nargs="?",
        metavar="OUTPUT",
        help="Destination path for the migrated YAML (positional).",
    )
    parser.add_argument(
        "--output",
        "-o",
        dest="output_flag",
        metavar="OUTPUT",
        help="Destination path for the migrated YAML (flag form).",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Emit per-key mapping info to stderr.",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip SimConfig validation after migration (not recommended).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the CLI.

    Returns 0 on success, 1 on error.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    # Resolve input / output — prefer flag form, fall back to positional.
    input_path_str = args.input_flag or args.input
    output_path_str = args.output_flag or args.output

    if not input_path_str:
        parser.error("Input path is required (positional or --input/-i).")
    if not output_path_str:
        parser.error("Output path is required (positional or --output/-o).")

    input_path = Path(input_path_str)
    output_path = Path(output_path_str)

    if not input_path.exists():
        print(f"ERROR: input file not found: {input_path}", file=sys.stderr)
        return 1
    if input_path.resolve() == output_path.resolve() or (
        output_path.exists() and input_path.samefile(output_path)
    ):
        print(
            "ERROR: INPUT and OUTPUT must be different paths; in-place migration is not supported.",
            file=sys.stderr,
        )
        return 1

    # Load legacy YAML
    print(f"Loading legacy YAML: {input_path}", file=sys.stderr)
    with open(input_path, encoding="utf-8") as f:
        legacy = yaml.safe_load(f)

    if not isinstance(legacy, dict):
        print(
            f"ERROR: expected top-level mapping in {input_path}, got {type(legacy).__name__}.",
            file=sys.stderr,
        )
        return 1

    # Migrate
    print("Migrating …", file=sys.stderr)
    try:
        migrated = migrate(legacy, verbose=args.verbose)
    except (KeyError, ValueError) as exc:
        print(f"ERROR during migration: {exc}", file=sys.stderr)
        return 1

    # Validate via SimConfig (unless --no-validate)
    if not args.no_validate:
        # Import here so the module is usable without the tipf package when
        # --no-validate is given (e.g. in a bare Python environment).
        import tempfile

        _tipf_src = str(Path(__file__).resolve().parents[1] / "apps" / "tipf" / "src")
        sys.path.insert(0, _tipf_src)
        tmp_path: str | None = None
        try:
            from tipf.Sim_managers.config.loader import load_sim_config

            with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
                yaml.dump(migrated, tmp, Dumper=_make_dumper(), default_flow_style=False)
                tmp_path = tmp.name

            cfg = load_sim_config(tmp_path)
            print(
                f"Validation OK — SimConfig name={cfg.name!r}, grid.dims={cfg.grid.dims}.",
                file=sys.stderr,
            )
        except Exception as exc:
            print(f"ERROR: SimConfig validation failed: {exc}", file=sys.stderr)
            return 1
        finally:
            # Always clean up the temp file and restore sys.path.
            if tmp_path is not None:
                Path(tmp_path).unlink(missing_ok=True)
            if sys.path and sys.path[0] == _tipf_src:
                sys.path.pop(0)

    # Write output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.dump(migrated, f, Dumper=_make_dumper(), default_flow_style=False, sort_keys=False)

    print(f"Written: {output_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
