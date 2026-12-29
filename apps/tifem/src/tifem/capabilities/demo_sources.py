"""Where TiFEM demonstration cases are read from.

A source checkout keeps the live tree under ``examples/fem/demos``. An installed
wheel ships the same cases as package data in ``demo_templates``. Template
listing uses the checkout when it is present and the packaged copies otherwise,
so a wheel works outside a git clone.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEMOS_REL = Path("examples") / "fem" / "demos"
PACKAGED_DEMOS = Path(__file__).resolve().parent / "demo_templates"


@dataclass(frozen=True)
class DemoTree:
    """The demonstration cases on disk, and the root used for portable paths."""

    demos_dir: Path
    checkout: Path | None
    packaged: bool

    def logical_path(self, file: Path) -> str:
        """Repo-style path ``examples/fem/demos/...`` for evidence and case tools."""
        return (DEMOS_REL / file.resolve().relative_to(self.demos_dir.resolve())).as_posix()


def _checkout_from(start: Path) -> Path | None:
    here = start if start.is_dir() else start.parent
    for parent in (here, *here.parents):
        if (parent / DEMOS_REL).is_dir() and (
            (parent / "apps").is_dir() or (parent / "MONOREPO_LAYOUT.md").is_file()
        ):
            return parent
    return None


def checkout_root(explicit: str | Path | None = None) -> Path | None:
    """The NumerixWeave checkout that holds the live demonstration cases, if any."""
    if explicit is not None:
        root = Path(explicit).expanduser().resolve()
        if (root / DEMOS_REL).is_dir():
            return root
    for start in (Path.cwd(), Path(__file__).resolve()):
        found = _checkout_from(start)
        if found is not None:
            return found
    return None


def demo_tree(explicit: str | Path | None = None) -> DemoTree:
    """Live checkout demos when they exist, otherwise the copies shipped in the wheel."""
    checkout = checkout_root(explicit)
    if checkout is not None:
        return DemoTree(checkout / DEMOS_REL, checkout, packaged=False)
    if PACKAGED_DEMOS.is_dir():
        return DemoTree(PACKAGED_DEMOS, None, packaged=True)
    raise FileNotFoundError(
        "TiFEM demonstration cases were not found in a checkout or in the installed package."
    )


__all__ = ["DEMOS_REL", "PACKAGED_DEMOS", "DemoTree", "checkout_root", "demo_tree"]
