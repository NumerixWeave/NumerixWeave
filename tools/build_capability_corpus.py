#!/usr/bin/env python3
"""Build the capability configuration corpus in ``tests/_fixtures/capability_corpus``.

Discovery-driven inventory of every FEM / FFT / PF demo configuration under
``examples/{fem,fft,pf}/demos/**``. Each document is validated through the
current app loaders (``tifem``, ``tifft``, ``tipf``; no separate validators).
Writes four JSON files:

  - manifest.json            full inventory, one entry per configuration
  - golden.json              small fast subset (smokes and authoring examples)
  - recognition_oracle.json  expected provider per document, from its shape
  - relative_paths.json      path-like resource references and how they resolve

Run from the repository root::

    uv run python tools/build_capability_corpus.py            # rewrite the fixture
    uv run python tools/build_capability_corpus.py --check    # exit 1 if it is stale

Discovery is deterministic (sorted walk, stable ids) and skips files that git
ignores, so generated configurations left in a demo folder do not enter the
corpus. A YAML file that carries none of any app's configuration keys is
listed under ``discovery.excluded_non_configuration_documents`` in the manifest
instead of becoming an entry.

Every path written is repository-relative: an absolute path found in a
configuration is recorded relative to the repository when it points inside it,
and as ``<absolute-outside-repo>/<name>`` otherwise.

The capability tests under ``apps/*/tests/capabilities`` and
``libs/nw-capabilities/tests/conformance`` read the manifest and pin its
per-app entry counts, so adding or removing a demo configuration means
regenerating the corpus and updating those counts.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = REPO_ROOT / "tests" / "_fixtures" / "capability_corpus"
SCRIPT_REL = "tools/build_capability_corpus.py"
DISCOVERY_CMD = f"uv run python {SCRIPT_REL}"
DEMO_ROOTS = {
    "tifem": REPO_ROOT / "examples" / "fem" / "demos",
    "tifft": REPO_ROOT / "examples" / "fft" / "demos",
    "tipf": REPO_ROOT / "examples" / "pf" / "demos",
}
CONFIG_SUFFIXES = {".yaml", ".yml"}
# Underscore-prefixed YAML next to demos are still primary configs when they
# are full SimConfig documents (sweep / refined variants). Include them all.

PRIMARY_CLASSIFICATIONS = frozenset(
    {
        "valid_authoring",
        "runnable_smoke",
        "valid_not_smoke",
        "scaffold",
        "invalid",
        "deprecated",
    }
)

# Curated small smokes (must remain schema-valid and cheap). Relative to repo.
SMOKE_PATHS = frozenset(
    {
        "examples/fem/demos/00_elastic_smoke/config.yaml",
        "examples/fft/demos/03_linear_elasticity_homogenization/config.yaml",
        "examples/pf/demos/05_binary_allen_cahn_mixed_bc_3d/config.yaml",
    }
)

# Prefer these as valid_authoring golden companions (one per app).
AUTHORING_GOLDEN_PATHS = frozenset(
    {
        "examples/fem/demos/02_plate_with_hole/config.yaml",
        "examples/fft/demos/04_linear_elasticity_spheres/config.yaml",
        "examples/pf/demos/01a_three_phase_liquid_layer_gb_2d/config.yaml",
    }
)

# Heuristic: treat as non-smoke when any of these hold (schema may still pass).
_NOT_SMOKE_NAME_HINTS = re.compile(
    r"(refined|_sweep|_asb_only|_spall_only|reproduction|"
    r"thermal_60us|config_thermal_mcv|config_implicit|"
    r"full_integration|1b_|02b_|03_three_phase)",
    re.I,
)


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def _git_ignored(paths: list[Path]) -> set[Path]:
    """Return the subset of ``paths`` that git ignores.

    Outside a git checkout, or without a ``git`` executable, nothing is
    treated as ignored and every file found is kept.
    """
    if not paths:
        return set()
    payload = "\0".join(rel(p) for p in paths) + "\0"
    try:
        proc = subprocess.run(
            ["git", "check-ignore", "-z", "--stdin"],
            cwd=REPO_ROOT,
            input=payload,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return set()
    # Exit status 1 means "none ignored"; anything above 1 is an error.
    if proc.returncode not in (0, 1):
        return set()
    return {REPO_ROOT / item for item in proc.stdout.split("\0") if item}


def discover_config_paths() -> list[tuple[str, Path]]:
    """Return sorted list of (app, absolute_path) for every config YAML."""
    found: list[tuple[str, Path]] = []
    for app, root in DEMO_ROOTS.items():
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in CONFIG_SUFFIXES:
                continue
            found.append((app, path))
    ignored = _git_ignored([p for _, p in found])
    found = [(app, p) for app, p in found if p not in ignored]
    found.sort(key=lambda t: (t[0], rel(t[1])))
    return found


def rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT)).replace("\\", "/")


def make_id(app: str, path: Path) -> str:
    r = rel(path)
    # Stable, human-readable id: app + path without extension, slashes -> __
    body = r.removeprefix("examples/").removesuffix(path.suffix)
    body = body.replace("/", "__")
    return f"{app}__{body}"


# ---------------------------------------------------------------------------
# Resource extraction
# ---------------------------------------------------------------------------

_PATHISH_KEYS = frozenset(
    {
        "file",
        "path",
        "mesh",
        "mesh_file",
        "voxel_file",
        "vti",
        "npz",
        "restart_file",
        "input",
        "directory",
        "output_directory",
    }
)
_PATHISH_SUFFIXES = (
    ".inp",
    ".msh",
    ".vtk",
    ".vtu",
    ".vti",
    ".npz",
    ".yaml",
    ".yml",
    ".json",
    ".csv",
    ".h5",
    ".hdf5",
    ".xdmf",
    ".stl",
    ".obj",
)


def _looks_like_path(value: str) -> bool:
    if not value or len(value) > 512:
        return False
    if value.startswith(("http://", "https://", "s3://")):
        return False
    # skip pure numbers / scientific
    if re.fullmatch(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", value):
        return False
    if any(value.lower().endswith(s) for s in _PATHISH_SUFFIXES):
        return True
    if "/" in value or value.startswith((".", "~")):
        # relative resource-ish, not pure identifiers
        return not (" " in value and not value.endswith((".inp", ".msh", ".npz", ".vti")))
    return False


def extract_resource_refs(data: Any, prefix: str = "") -> list[dict[str, Any]]:
    """Walk YAML tree for path-like resource references."""
    refs: list[dict[str, Any]] = []
    if isinstance(data, dict):
        for k, v in data.items():
            key = str(k)
            loc = f"{prefix}.{key}" if prefix else key
            if isinstance(v, str) and (
                key in _PATHISH_KEYS or key.endswith("_file") or key.endswith("_path")
            ):
                if _looks_like_path(v) or key in {"file", "path", "mesh_file"}:
                    refs.append({"pointer": loc, "value": v, "key": key})
            elif isinstance(v, str) and _looks_like_path(v):
                refs.append({"pointer": loc, "value": v, "key": key})
            else:
                refs.extend(extract_resource_refs(v, loc))
    elif isinstance(data, list):
        for i, item in enumerate(data):
            refs.extend(extract_resource_refs(item, f"{prefix}[{i}]"))
    return refs


def _repo_rel_or_str(path: Path) -> str:
    """Portable path string: repo-relative when possible, else annotated."""
    try:
        resolved = path.expanduser().resolve()
    except Exception:
        return f"<unresolvable>/{path.name}"
    try:
        return rel(resolved)
    except ValueError:
        # Outside the repo (e.g. broken ../../ candidates). Avoid home abs paths.
        return f"<outside-repo>/{resolved.name}"


def _portable_value(value: str) -> str:
    """Return ``value`` with any absolute or home-relative path made portable.

    Relative values are returned unchanged. Absolute values become
    repository-relative when they point inside the repository and
    ``<absolute-outside-repo>/<name>`` otherwise, so no machine-specific
    prefix (user name, checkout location) reaches the fixture.
    """
    raw = value[7:] if value.startswith("file://") else value
    p = Path(raw)
    if not (p.is_absolute() or raw.startswith("~")):
        return value
    resolved = p.expanduser().resolve()
    try:
        return rel(resolved)
    except ValueError:
        return f"<absolute-outside-repo>/{resolved.name}"


def _scrub_message(msg: str) -> str:
    """Strip the repository and home-directory prefixes from a message."""
    msg = msg.replace(str(REPO_ROOT) + "/", "").replace(str(REPO_ROOT), ".")
    home = str(Path.home())
    if home and home != "/":
        msg = msg.replace(home, "~")
    return msg


def resolve_resource(config_path: Path, value: str) -> dict[str, Any]:
    """Resolve a resource path against config directory and repo root."""
    raw = value
    # strip file://
    if raw.startswith("file://"):
        raw = raw[7:]
    candidates: list[Path] = []
    p = Path(raw)
    is_abs = p.is_absolute()
    if is_abs:
        candidates.append(p)
    else:
        candidates.append(config_path.parent / raw)
        candidates.append(REPO_ROOT / raw)
        # also try cwd-style relative to demo root
        candidates.append(config_path.parent.parent / raw)
    existing = None
    generated = False
    for c in candidates:
        rel_c = _repo_rel_or_none(c)
        if rel_c is None:
            continue
        if rel_c in _generated_mesh_paths():
            existing, generated = c, True
            break
        if _present_in_checkout(rel_c):
            existing = c
            break
    # Any absolute filesystem path embedded in YAML is a portability hazard;
    # the recorded value is made portable, the flags keep the fact.
    return {
        "value": _portable_value(value),
        "value_is_absolute": is_abs,
        "machine_specific_absolute": is_abs,
        "resolved": _repo_rel_or_str(existing) if existing else None,
        "exists": existing is not None,
        "generated_by_mesh_registry": generated,
        "relative_to_config_dir": not is_abs,
        "tried": [_repo_rel_or_str(c) for c in candidates[:3]],
    }


def _repo_rel_or_none(path: Path) -> str | None:
    try:
        return rel(path.expanduser().resolve())
    except (OSError, ValueError):
        return None


@functools.cache
def _generated_mesh_paths() -> frozenset[str]:
    """Repository-relative paths that ``tools/gen_all_meshes.py`` can build.

    Demo meshes are not committed; ``examples/meshes.json`` lists them. A
    reference to one of them counts as existing whether or not it has been
    generated in this checkout, so the corpus does not depend on local state.
    """
    registry = REPO_ROOT / "examples" / "meshes.json"
    if not registry.is_file():
        return frozenset()
    data = json.loads(registry.read_text(encoding="utf-8"))
    return frozenset(str(m["path"]) for m in data.get("meshes", []) if m.get("path"))


@functools.cache
def _present_in_checkout(rel_path: str) -> bool:
    """True when ``rel_path`` exists and git does not ignore it.

    Ignored paths (demo results, generated meshes, caches) are local state;
    counting them would make the corpus differ between checkouts.
    """
    path = REPO_ROOT / rel_path
    if not path.exists():
        return False
    return path not in _git_ignored([path])


# ---------------------------------------------------------------------------
# Scaffold / deprecation markers
# ---------------------------------------------------------------------------


def detect_scaffold(path: Path, raw: dict[str, Any] | None, text: str) -> dict[str, Any] | None:
    """Detect deliberate incomplete demos.

    Do **not** treat ordinary comments like "harmless placeholders" as scaffolds.
    Only structural sentinels / explicit SCAFFOLD status count.
    """
    reasons: list[str] = []
    if isinstance(raw, dict) and raw.get("physics_complete") is False:
        reasons.append("physics_complete: false sentinel")
    if re.search(r"\bSCAFFOLD\b", text):
        reasons.append("SCAFFOLD marker in config text")
    # Explicit incomplete-document phrasing only (not "harmless placeholders").
    if re.search(
        r"This config is a PLACEHOLDER|PLACEHOLDER for a .*demo|status:\s*scaffold",
        text,
        re.I,
    ):
        reasons.append("explicit incomplete PLACEHOLDER / scaffold phrasing")
    readme = path.parent / "README.md"
    if readme.is_file():
        rtxt = readme.read_text(encoding="utf-8", errors="replace")
        readme_says_scaffold = re.search(
            r"Status:\s*SCAFFOLD|SCAFFOLD\s*[—-]|physics not yet supplied",
            rtxt,
            re.I,
        )
        # Only attribute README scaffold to configs that share the demo when
        # the config itself is the primary incomplete document, or when the
        # YAML also carries physics_complete/SCAFFOLD. Avoid marking sibling
        # valid configs in multi-yaml demos solely via a demo-wide README
        # unless the README is clearly about this file.
        config_is_the_subject = (
            path.name == "config.yaml"
            or (isinstance(raw, dict) and raw.get("physics_complete") is False)
            or re.search(r"\bSCAFFOLD\b", text)
        )
        if readme_says_scaffold and config_is_the_subject:
            reasons.append(f"README scaffold status: {readme.name}")
    if reasons:
        return {"is_scaffold": True, "reasons": reasons}
    return None


def detect_deprecated(path: Path, text: str) -> dict[str, Any] | None:
    if re.search(r"\bDEPRECATED\b|\bdeprecated\b.*do not use", text):
        return {"is_deprecated": True, "reason": "deprecated marker in config text"}
    readme = path.parent / "README.md"
    if readme.is_file():
        rtxt = readme.read_text(encoding="utf-8", errors="replace")
        if re.search(r"^\s*#.*\bDEPRECATED\b|Status:\s*deprecated", rtxt, re.I | re.M):
            return {"is_deprecated": True, "reason": "README deprecated status"}
    return None


# ---------------------------------------------------------------------------
# Validation via current app loaders
# ---------------------------------------------------------------------------


def validate_with_app(app: str, path: Path) -> dict[str, Any]:
    """Validate through the current application loader / SimConfig model."""
    result: dict[str, Any] = {
        "app_authority": app,
        "loader": None,
        "ok": False,
        "error_type": None,
        "error_message": None,
        "declared_version": None,
        "validated_name": None,
    }
    try:
        if app == "tifem":
            from tifem.Sim_managers.config.loader import ConfigLoader

            result["loader"] = "tifem.Sim_managers.config.loader.ConfigLoader.load"
            cfg = ConfigLoader.load(path)
            result["ok"] = True
            result["declared_version"] = str(getattr(cfg, "version", "1.0"))
            result["validated_name"] = cfg.name
        elif app == "tifft":
            from tifft.Sim_managers.config.loader import load_config

            result["loader"] = "tifft.Sim_managers.config.loader.load_config"
            cfg = load_config(path)
            result["ok"] = True
            result["declared_version"] = str(cfg.version)
            result["validated_name"] = cfg.name
        elif app == "tipf":
            from tipf.Sim_managers.config.loader import load_sim_config

            result["loader"] = "tipf.Sim_managers.config.loader.load_sim_config"
            cfg = load_sim_config(path)
            result["ok"] = True
            result["declared_version"] = str(cfg.version)
            result["validated_name"] = cfg.name
        else:
            result["error_type"] = "UnknownApp"
            result["error_message"] = f"unknown app {app!r}"
    except Exception as exc:
        result["ok"] = False
        result["error_type"] = type(exc).__name__
        # Repo-relative paths keep the corpus portable across machines.
        msg = _scrub_message(str(exc))
        # keep message bounded
        if len(msg) > 1200:
            msg = msg[:1200] + "…"
        result["error_message"] = msg
    return result


# ---------------------------------------------------------------------------
# Recognition oracle (document-shape + schema authority; no gui/ TS)
# ---------------------------------------------------------------------------

# Schema-required / strongly distinctive top-level keys per app (current SimConfig).
_TIFEM_REQUIRED = frozenset({"mesh", "physics", "materials", "boundary_conditions", "solver"})
_TIFF_REQUIRED = frozenset({"grid", "materials", "microstructure", "loading", "solver"})
_TIPF_REQUIRED = frozenset({"grid", "materials", "microstructure", "time"})


def score_recognition(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Score which provider should win from document shape alone.

    Independent of package path and of frontend code. Uses current
    SimConfig required keys and type discriminators as the authority signal.
    """
    scores = {"tifem": 0.0, "tifft": 0.0, "tipf": 0.0}
    signals: dict[str, list[str]] = {"tifem": [], "tifft": [], "tipf": []}
    if not isinstance(raw, dict):
        return {
            "winner": "none",
            "scores": scores,
            "margin": 0.0,
            "signals": signals,
            "reason": "document is not a mapping",
        }

    keys = set(raw.keys())

    # --- hard exclusive keys ---
    if "mesh" in keys:
        scores["tifem"] += 5.0
        signals["tifem"].append("top-level mesh (tifem-required)")
    if "boundary_conditions" in keys:
        scores["tifem"] += 5.0
        signals["tifem"].append("top-level boundary_conditions (tifem-required)")
    if "loading" in keys:
        scores["tifft"] += 5.0
        signals["tifft"].append("top-level loading (tifft-required)")
    if "bc" in keys:
        scores["tipf"] += 4.0
        signals["tipf"].append("top-level bc (tipf field BC map)")
    if "time" in keys and isinstance(raw.get("time"), dict):
        scores["tipf"] += 4.0
        signals["tipf"].append("top-level time block (tipf-required)")

    # materials shape: list → tifem/tifft; mapping with n_phases → tipf
    mats = raw.get("materials")
    if isinstance(mats, list):
        scores["tifem"] += 1.5
        scores["tifft"] += 1.5
        signals["tifem"].append("materials is list")
        signals["tifft"].append("materials is list")
    elif isinstance(mats, dict) and "n_phases" in mats:
        scores["tipf"] += 5.0
        signals["tipf"].append("materials.n_phases object (tipf MaterialsConfig)")

    # version
    ver = raw.get("version")
    if ver is not None:
        ver_s = str(ver)
        if ver_s == "2.0":
            scores["tipf"] += 3.0
            signals["tipf"].append("version == 2.0 (tipf Literal)")
        elif ver_s == "1.0":
            scores["tifem"] += 0.5
            scores["tifft"] += 0.5
            signals["tifem"].append("version == 1.0")
            signals["tifft"].append("version == 1.0")

    # grid present: both tifft and tipf; mesh absent soft-boosts both
    if "grid" in keys and "mesh" not in keys:
        scores["tifft"] += 1.0
        scores["tipf"] += 1.0
        signals["tifft"].append("grid without mesh")
        signals["tipf"].append("grid without mesh")

    # microstructure + loading → tifft; microstructure + time → tipf
    if "microstructure" in keys and "loading" in keys:
        scores["tifft"] += 2.0
        signals["tifft"].append("microstructure + loading")
    if "microstructure" in keys and "time" in keys:
        scores["tipf"] += 2.0
        signals["tipf"].append("microstructure + time")

    # required-key coverage
    for _label, required, app in (
        ("tifem", _TIFEM_REQUIRED, "tifem"),
        ("tifft", _TIFF_REQUIRED, "tifft"),
        ("tipf", _TIPF_REQUIRED, "tipf"),
    ):
        hit = len(required & keys)
        if hit:
            scores[app] += 0.4 * hit
            signals[app].append(f"required-key coverage {hit}/{len(required)}")

    # physics_complete is tipf scaffold sentinel (extra key; still a tipf doc shape)
    if "physics_complete" in keys:
        scores["tipf"] += 2.0
        signals["tipf"].append("physics_complete sentinel (tipf scaffold)")

    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    best_app, best = ordered[0]
    second = ordered[1][1]
    margin = best - second

    if best <= 0:
        winner = "none"
        reason = "no distinctive schema keys"
    elif margin < 1.0 and best > 0:
        winner = "ambiguous"
        reason = (
            f"top scores too close: {ordered[0][0]}={best:.2f}, "
            f"{ordered[1][0]}={second:.2f} (margin {margin:.2f} < 1.0)"
        )
    else:
        winner = best_app
        reason = f"highest schema-shape score {best:.2f} (margin {margin:.2f})"

    return {
        "winner": winner,
        "scores": scores,
        "margin": round(margin, 3),
        "signals": signals,
        "reason": reason,
        "authority": (
            "current SimConfig required keys and type discriminators "
            "(tifem mesh/boundary_conditions; tifft loading+grid; "
            "tipf version=2.0 + materials.n_phases + time/bc); "
            "not package path; not gui/ TypeScript"
        ),
    }


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def estimate_cost_flags(app: str, path: Path, raw: dict[str, Any] | None) -> dict[str, Any]:
    """Heuristic cost/runtime flags for smoke eligibility (no GPU run)."""
    flags = {
        "likely_gpu_only": False,
        "likely_large": False,
        "likely_slow": False,
        "notes": [],
    }
    r = rel(path)
    name = path.name
    if _NOT_SMOKE_NAME_HINTS.search(r) or _NOT_SMOKE_NAME_HINTS.search(name):
        flags["likely_slow"] = True
        flags["notes"].append("path/name hint: refined/sweep/long-run variant")

    if not isinstance(raw, dict):
        return flags

    # FFT backend
    solver = raw.get("solver") if isinstance(raw.get("solver"), dict) else {}
    fft = solver.get("fft") if isinstance(solver, dict) else None
    if isinstance(fft, dict):
        backend = str(fft.get("backend", "")).lower()
        if backend in {"cuda", "gpu"}:
            flags["likely_gpu_only"] = True
            flags["notes"].append(f"solver.fft.backend={backend}")
        # pytorch can run CPU; not GPU-only, but not tiny if grid large

    grid = raw.get("grid") if isinstance(raw.get("grid"), dict) else None
    if isinstance(grid, dict):
        dims = grid.get("dims")
        if isinstance(dims, list) and all(isinstance(x, int) for x in dims):
            n = 1
            for d in dims:
                n *= max(int(d), 1)
            if n >= 64**3:
                flags["likely_large"] = True
                flags["notes"].append(f"grid.dims product {n} >= 64^3")
            elif n >= 48**3:
                flags["likely_slow"] = True
                flags["notes"].append(f"grid.dims product {n} moderately large")
        # tipf dims may be int dimensionality; check physical domain / space_step
        # 3d multi-phase demos tend to be slower
        if (
            isinstance(grid.get("physical_domain"), list)
            and len(grid["physical_domain"]) >= 3
            and app == "tipf"
            and ("1b_" in r or "02b_" in r or "03_" in r)
        ):
            flags["likely_slow"] = True
            flags["notes"].append("3D PF multi-phase demo")

    physics = raw.get("physics") if isinstance(raw.get("physics"), dict) else {}
    mechanics = physics.get("mechanics") if isinstance(physics, dict) else None
    if isinstance(mechanics, dict):
        at = str(mechanics.get("analysis_type", ""))
        if at in {"explicit_dynamic", "implicit_dynamic"}:
            flags["likely_slow"] = True
            flags["notes"].append(f"analysis_type={at}")

    return flags


def classify(
    app: str,
    path: Path,
    raw: dict[str, Any] | None,
    text: str,
    validation: dict[str, Any],
    scaffold: dict[str, Any] | None,
    deprecated: dict[str, Any] | None,
    cost: dict[str, Any],
) -> dict[str, Any]:
    r = rel(path)
    flags = {
        "authoring": False,
        "runnable_smoke": False,
        "intended_valid": True,
    }

    if deprecated:
        primary = "deprecated"
        flags["intended_valid"] = False
        return {
            "primary_classification": primary,
            "flags": flags,
            "classification_reason": deprecated["reason"],
        }

    if scaffold:
        primary = "scaffold"
        flags["intended_valid"] = False
        flags["authoring"] = False
        return {
            "primary_classification": primary,
            "flags": flags,
            "classification_reason": "; ".join(scaffold["reasons"]),
        }

    if not validation["ok"]:
        primary = "invalid"
        # Direct SimConfig/loader authority rejects the document as stored.
        # Some demos are still runnable only after run.py pre-processing
        # (e.g. demo_RMT pops a side-car key) — that is *not* current GUI
        # schema validity; the GUI must reject or transform explicitly.
        flags["intended_valid"] = False
        flags["authoring"] = False
        err = (validation.get("error_message") or "")[:300]
        reason = f"loader failed: {validation['error_type']}: {err}"
        if isinstance(raw, dict) and "demo_RMT" in raw:
            reason += (
                " (run.py pops top-level demo_RMT before SimConfig; "
                "as-stored document is not schema-valid)"
            )
        return {
            "primary_classification": primary,
            "flags": flags,
            "classification_reason": reason,
        }

    # Valid document
    flags["authoring"] = True
    flags["intended_valid"] = True

    if r in SMOKE_PATHS:
        primary = "runnable_smoke"
        flags["runnable_smoke"] = True
        return {
            "primary_classification": primary,
            "flags": flags,
            "classification_reason": (
                "curated small local smoke: schema-valid, small mesh/grid, "
                "not GPU-only; suitable for routine GUI smoke"
            ),
        }

    if cost["likely_gpu_only"] or cost["likely_large"] or cost["likely_slow"]:
        primary = "valid_not_smoke"
        return {
            "primary_classification": primary,
            "flags": flags,
            "classification_reason": (
                "schema-valid but too large/slow/GPU for routine GUI smoke: "
                + "; ".join(cost["notes"])
            ),
        }

    # Default valid authoring fixture
    primary = "valid_authoring"
    return {
        "primary_classification": primary,
        "flags": flags,
        "classification_reason": (
            "schema-valid for current app model; suitable as GUI authoring fixture"
        ),
    }


# ---------------------------------------------------------------------------
# Build entries
# ---------------------------------------------------------------------------


@dataclass
class CorpusEntry:
    id: str
    path: str
    app: str
    format: str
    declared_schema_version: str | None
    primary_classification: str
    flags: dict[str, Any]
    classification_reason: str
    validation: dict[str, Any]
    resource_references: list[dict[str, Any]]
    recognition: dict[str, Any]
    cost_flags: dict[str, Any]
    scaffold: dict[str, Any] | None = None
    deprecated: dict[str, Any] | None = None
    demo_dir: str | None = None
    has_run_py: bool = False
    sha256: str | None = None
    notes: list[str] = field(default_factory=list)


def build_entry(app: str, path: Path) -> CorpusEntry:
    text = path.read_text(encoding="utf-8", errors="replace")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    raw: dict[str, Any] | None
    try:
        loaded = yaml.safe_load(text)
        raw = loaded if isinstance(loaded, dict) else None
        if loaded is not None and not isinstance(loaded, dict):
            parse_note = f"top-level YAML type is {type(loaded).__name__}, not mapping"
        else:
            parse_note = None
    except yaml.YAMLError as e:
        raw = None
        parse_note = f"YAML parse error: {e}"

    declared_version = None
    if isinstance(raw, dict) and "version" in raw:
        declared_version = str(raw["version"])
    elif isinstance(raw, dict) and app in {"tifem", "tifft"}:
        # tifem often omits version → default 1.0 in schema
        declared_version = "1.0 (default; key omitted)"

    scaffold = detect_scaffold(path, raw, text)
    deprecated = detect_deprecated(path, text)
    validation = validate_with_app(app, path)
    cost = estimate_cost_flags(app, path, raw)
    classification = classify(app, path, raw, text, validation, scaffold, deprecated, cost)

    refs_raw = extract_resource_refs(raw) if raw else []
    resource_references = []
    for ref in refs_raw:
        # skip pure output directories named "directory" under output — still useful
        resolved = resolve_resource(path, ref["value"])
        resource_references.append({**ref, **resolved})

    recognition = score_recognition(raw)
    # package path is recorded separately as a *secondary* authority signal
    recognition["package_path_app"] = app
    recognition["path_agrees_with_winner"] = recognition["winner"] in {app, "ambiguous"}

    demo_dir = path.parent
    # walk up to nearest demo folder under demos/
    has_run = (path.parent / "run.py").is_file()

    notes: list[str] = []
    if parse_note:
        notes.append(parse_note)
    if scaffold and validation["ok"]:
        notes.append("scaffold marker present but loader still accepted document")
    if not scaffold and not validation["ok"]:
        notes.append(
            "as-stored document fails current SimConfig/loader; "
            "not suitable as a GUI authoring template without transform"
        )

    fmt = "yaml" if path.suffix.lower() in {".yaml", ".yml"} else path.suffix.lstrip(".")

    entry = CorpusEntry(
        id=make_id(app, path),
        path=rel(path),
        app=app,
        format=fmt,
        declared_schema_version=declared_version,
        primary_classification=classification["primary_classification"],
        flags=classification["flags"],
        classification_reason=classification["classification_reason"],
        validation=validation,
        resource_references=resource_references,
        recognition=recognition,
        cost_flags=cost,
        scaffold=scaffold,
        deprecated=deprecated,
        demo_dir=rel(demo_dir),
        has_run_py=has_run,
        sha256=sha,
        notes=notes,
    )
    assert entry.primary_classification in PRIMARY_CLASSIFICATIONS
    return entry


# ---------------------------------------------------------------------------
# Golden / relative paths / report helpers
# ---------------------------------------------------------------------------


def select_golden(entries: list[CorpusEntry]) -> dict[str, Any]:
    by_path = {e.path: e for e in entries}
    selected: list[dict[str, Any]] = []

    def add(path: str, role: str) -> None:
        e = by_path.get(path)
        if e is None:
            raise SystemExit(f"golden path missing from corpus: {path}")
        if e.primary_classification in {"scaffold", "invalid", "deprecated"}:
            raise SystemExit(f"golden path {path} has disallowed class {e.primary_classification}")
        selected.append(
            {
                "id": e.id,
                "path": e.path,
                "app": e.app,
                "role": role,
                "primary_classification": e.primary_classification,
                "flags": e.flags,
                "why": (
                    "tiny existing demo; schema-valid; not GPU-only; "
                    f"primary={e.primary_classification}"
                ),
            }
        )

    for p in sorted(SMOKE_PATHS):
        add(p, "runnable_smoke")
    for p in sorted(AUTHORING_GOLDEN_PATHS):
        add(p, "valid_authoring")

    # ensure coverage
    apps = {s["app"] for s in selected}
    roles_by_app: dict[str, set[str]] = {}
    for s in selected:
        roles_by_app.setdefault(s["app"], set()).add(s["role"])
    for app in ("tifem", "tifft", "tipf"):
        if app not in apps:
            raise SystemExit(f"golden missing app {app}")
        if "runnable_smoke" not in roles_by_app[app]:
            raise SystemExit(f"golden missing runnable_smoke for {app}")
        if "valid_authoring" not in roles_by_app[app]:
            raise SystemExit(f"golden missing valid_authoring for {app}")

    return {
        "schema_version": "numerixweave.configuration-corpus.golden/v1",
        "description": (
            "Fast golden subset for cross-language and frontend tests. "
            "No scaffold/invalid/deprecated templates. Full corpus remains "
            "the release-gate inventory."
        ),
        "selection_policy": {
            "smoke": sorted(SMOKE_PATHS),
            "authoring": sorted(AUTHORING_GOLDEN_PATHS),
            "exclusions": [
                "scaffold",
                "invalid",
                "deprecated",
                "GPU-only demos",
                "refined/sweep long-run variants",
            ],
        },
        "entries": selected,
    }


def build_relative_paths(entries: list[CorpusEntry]) -> dict[str, Any]:
    inventory = []
    missing = []
    machine_abs = []
    for e in entries:
        for ref in e.resource_references:
            item = {
                "config_id": e.id,
                "config_path": e.path,
                "app": e.app,
                "pointer": ref["pointer"],
                "value": ref["value"],
                "value_is_absolute": ref.get("value_is_absolute", False),
                "machine_specific_absolute": ref.get("machine_specific_absolute", False),
                "exists": ref["exists"],
                "generated_by_mesh_registry": ref["generated_by_mesh_registry"],
                "relative_to_config_dir": ref["relative_to_config_dir"],
                "resolved": ref.get("resolved"),
            }
            inventory.append(item)
            if ref.get("machine_specific_absolute"):
                machine_abs.append(item)
            if not ref["exists"] and ref["relative_to_config_dir"]:
                # output directories often do not exist yet — filter obvious outputs
                ptr = ref["pointer"]
                if any(
                    x in ptr
                    for x in (
                        "output.directory",
                        "output.path",
                        "restart",
                        "debug.",
                    )
                ):
                    item["missing_kind"] = "output_or_generated_may_be_absent"
                else:
                    item["missing_kind"] = "missing_input_resource"
                    missing.append(item)

    return {
        "schema_version": "numerixweave.configuration-corpus.relative_paths/v1",
        "description": (
            "Relative resource paths a client must resolve against the "
            "demo/config working directory. Missing input resources and "
            "machine-specific absolute paths are called out; absolute values "
            "are recorded repo-relative or as <absolute-outside-repo>/<name>."
        ),
        "resolution_rule": (
            "Primary: path relative to the configuration file's directory. "
            "Fallback: path relative to the NumerixWeave repo root. "
            "Do not hard-code absolute user paths. Resolved locations in this "
            "inventory are repo-relative when under the workspace. A path counts "
            "as existing when it is in the checkout and not git-ignored, or when "
            "examples/meshes.json lists it as a generated mesh."
        ),
        "counts": {
            "total_references": len(inventory),
            "missing_input_resources": len(missing),
            "existing": sum(1 for i in inventory if i["exists"]),
            "machine_specific_absolute": len(machine_abs),
        },
        "missing_input_resources": missing,
        "machine_specific_absolute_paths": machine_abs,
        "references": inventory,
    }


def build_oracle(entries: list[CorpusEntry]) -> dict[str, Any]:
    return {
        "schema_version": "numerixweave.configuration-corpus.recognition_oracle/v1",
        "description": (
            "Expected provider-recognition winner for every corpus document. "
            "Independent of frontend code and of the libs/nw-capabilities "
            "providers. Oracle is defined from current schema/loader "
            "authority and document shape."
        ),
        "scoring_method": (
            "Weighted top-level key and type discriminators from current "
            "SimConfig models: tifem requires mesh+boundary_conditions; "
            "tifft requires grid+loading+microstructure; tipf requires "
            "version=2.0 materials.n_phases object + time (+ bc). "
            "Winner = highest score; ambiguous if margin < 1.0; none if all zero."
        ),
        "entries": [
            {
                "id": e.id,
                "path": e.path,
                "package_path_app": e.app,
                "expected_winner": e.recognition["winner"],
                "ambiguity_margin": e.recognition["margin"],
                "scores": e.recognition["scores"],
                "reason": e.recognition["reason"],
                "authority_signals": e.recognition["signals"],
                "authority": e.recognition["authority"],
                "path_agrees_with_winner": e.recognition["path_agrees_with_winner"],
            }
            for e in entries
        ],
    }


# ---------------------------------------------------------------------------
# Integrity checks
# ---------------------------------------------------------------------------


def run_checks(
    entries: list[CorpusEntry], golden: dict[str, Any], discovered_ids: list[str]
) -> dict[str, Any]:
    results: dict[str, Any] = {}

    # determinism: second discovery membership (before excluding non-configs)
    first_ids = discovered_ids
    second = discover_config_paths()
    second_ids = [make_id(app, p) for app, p in second]
    results["discovery_determinism"] = (
        "pass" if first_ids == second_ids else f"FAIL {len(first_ids)} vs {len(second_ids)}"
    )

    # unique ids
    ids = [e.id for e in entries]
    results["duplicate_ids"] = (
        "pass" if len(ids) == len(set(ids)) else f"FAIL duplicates={len(ids) - len(set(ids))}"
    )

    # paths exist
    missing_files = [e.path for e in entries if not (REPO_ROOT / e.path).is_file()]
    results["missing_files"] = "pass" if not missing_files else f"FAIL {missing_files}"

    # primary classification closed set
    bad_class = [e.path for e in entries if e.primary_classification not in PRIMARY_CLASSIFICATIONS]
    results["classification_closed_set"] = "pass" if not bad_class else f"FAIL {bad_class}"

    # intended valid pass
    unexpected = [
        e.path
        for e in entries
        if e.primary_classification in {"valid_authoring", "runnable_smoke", "valid_not_smoke"}
        and not e.validation["ok"]
    ]
    results["loader_validation_sweep"] = (
        "pass" if not unexpected else f"FAIL valid-class without loader ok: {unexpected}"
    )

    # scaffolds retain failure or explicit scaffold reason
    scaf_ok = all(
        e.scaffold or "scaffold" in e.classification_reason.lower()
        for e in entries
        if e.primary_classification == "scaffold"
    )
    results["scaffold_reasons_present"] = "pass" if scaf_ok else "FAIL"

    # invalid retain failure reason
    inv_ok = all(
        e.validation.get("error_type") and not e.validation.get("ok")
        for e in entries
        if e.primary_classification == "invalid"
    )
    results["invalid_failure_reasons_present"] = "pass" if inv_ok else "FAIL"

    # golden constraints
    g_apps_smoke = set()
    g_apps_auth = set()
    g_bad = []
    for g in golden["entries"]:
        if g["primary_classification"] in {"scaffold", "invalid", "deprecated"}:
            g_bad.append(g["path"])
        if g["role"] == "runnable_smoke":
            g_apps_smoke.add(g["app"])
        if g["role"] == "valid_authoring":
            g_apps_auth.add(g["app"])
    results["golden_no_scaffold_invalid"] = "pass" if not g_bad else f"FAIL {g_bad}"
    results["golden_per_app_coverage"] = (
        "pass"
        if g_apps_smoke == {"tifem", "tifft", "tipf"} and g_apps_auth == {"tifem", "tifft", "tipf"}
        else f"FAIL smoke={g_apps_smoke} authoring={g_apps_auth}"
    )

    # relative path structure
    results["relative_path_inventory"] = (
        "pass" if any(e.resource_references for e in entries) else "WARN no resource refs found"
    )

    return results


def build_outputs() -> tuple[dict[str, dict[str, Any]], dict[str, Any], list[CorpusEntry]]:
    """Discover, validate and classify; return the four documents by file name."""
    discovered = discover_config_paths()
    built = [build_entry(app, path) for app, path in discovered]
    # A YAML file with none of any app's configuration keys (for example a
    # probe-card manifest read by a demo's run.py) is not a configuration
    # document; it is listed as excluded instead of becoming a corpus entry.
    entries = [e for e in built if e.recognition["winner"] != "none"]
    excluded = [
        {"path": e.path, "app_tree": e.app, "reason": e.recognition["reason"]}
        for e in built
        if e.recognition["winner"] == "none"
    ]

    manifest = {
        "schema_version": "numerixweave.configuration-corpus.manifest/v1",
        "generated_by": SCRIPT_REL,
        "discovery": {
            "command": DISCOVERY_CMD,
            "roots": {k: rel(v) for k, v in DEMO_ROOTS.items()},
            "glob": "examples/{fem,fft,pf}/demos/**/*.{yaml,yml}",
            "method": (
                "filesystem rglob of YAML under the three demo trees, minus "
                "git-ignored files; no curated allowlist of numeric demo ids"
            ),
            "count": len(entries),
            "excluded_non_configuration_documents": excluded,
        },
        "classifications": sorted(PRIMARY_CLASSIFICATIONS),
        "entries": [asdict(e) for e in entries],
    }

    golden = select_golden(entries)
    outputs = {
        "manifest.json": manifest,
        "golden.json": golden,
        "recognition_oracle.json": build_oracle(entries),
        "relative_paths.json": build_relative_paths(entries),
    }
    checks = run_checks(entries, golden, [e.id for e in built])
    return outputs, checks, entries


def _serialize(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate the capability configuration corpus fixture.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; exit 1 when the committed fixture differs from a fresh build",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=CORPUS_DIR,
        help="directory for the four JSON files (default: tests/_fixtures/capability_corpus)",
    )
    args = parser.parse_args(argv)

    if not (REPO_ROOT / "examples").is_dir():
        print(f"ERROR: repository root not detected at {REPO_ROOT}", file=sys.stderr)
        return 2

    outputs, checks, entries = build_outputs()
    print(f"Discovered {len(entries)} config files")

    out_dir: Path = args.output_dir
    if args.check:
        stale = [
            name
            for name, obj in outputs.items()
            if not (out_dir / name).is_file()
            or (out_dir / name).read_text(encoding="utf-8") != _serialize(obj)
        ]
        for name in stale:
            print(f"stale: {name}")
        if not stale:
            print("corpus is up to date")
    else:
        stale = []
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, obj in outputs.items():
            (out_dir / name).write_text(_serialize(obj), encoding="utf-8")
            print(f"wrote {name}")

    print("\nChecks:")
    all_pass = True
    for k, v in checks.items():
        print(f"  {k}: {v}")
        if not str(v).startswith("pass") and not str(v).startswith("WARN"):
            all_pass = False

    print("\nCounts by app:", dict(Counter(e.app for e in entries)))
    print("Counts by class:", dict(Counter(e.primary_classification for e in entries)))

    return 0 if all_pass and not stale else 1


if __name__ == "__main__":
    raise SystemExit(main())
