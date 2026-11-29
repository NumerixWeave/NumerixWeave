"""Repo-root discovery helper for tests and example shims.

Uses a sentinel-driven walk to the top-level ``pyproject.toml`` carrying
``[tool.uv.workspace]``; see lesson L015.

Typical use::

    from tools.repo_paths import repo_root
    config_yaml = repo_root() / "examples" / "fem" / "demos" / "10_qs_tl_powerlaw_plastic" / "config.yaml"

The caller is responsible for putting ``tools/`` on ``sys.path`` (or
running under a harness that does so).  The :func:`repo_root` walk is
pure-stdlib and has no taichi / pytest dependency, so it can also be
imported from ``tools/`` scripts that run outside the workspace venv.
"""

from __future__ import annotations

from pathlib import Path

_WORKSPACE_MARKER = "[tool.uv.workspace]"


def repo_root(start: Path | None = None) -> Path:
    """Return the NumerixWeave workspace root.

    Walks up from ``start`` (default: this file's directory) looking for
    a ``pyproject.toml`` that contains the ``[tool.uv.workspace]`` table.
    The first match is returned.

    Raises:
        FileNotFoundError: if no workspace-root ``pyproject.toml`` is
            found between ``start`` and the filesystem root.  Callers
            should treat this as a project misconfiguration rather than
            a transient failure.
    """
    here = (start if start is not None else Path(__file__)).resolve()
    candidate = here if here.is_dir() else here.parent
    for parent in (candidate, *candidate.parents):
        pyproject = parent / "pyproject.toml"
        if pyproject.is_file() and _WORKSPACE_MARKER in pyproject.read_text(encoding="utf-8"):
            return parent
    raise FileNotFoundError(
        "Could not locate NumerixWeave workspace root: no pyproject.toml "
        f"with '{_WORKSPACE_MARKER}' found above {here}."
    )
