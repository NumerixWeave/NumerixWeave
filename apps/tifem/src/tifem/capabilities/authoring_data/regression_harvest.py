"""Cross-reference ``apps/tifem/tests/regression/test_*.py`` files to demos and combo tokens.

Entry point: :func:`harvest_regressions`. Emits per-file evidence records
(``regression_backed``); the demo-to-combo join is the classifier's job.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tifem.capabilities.authoring_data.evidence import EvidenceLevel
from tifem.capabilities.authoring_data.source_inventory import (
    REGRESSION_DIR_REL,
    REGRESSION_FILES_NAMING_A_DEMO,
    crossref_regression_files,
    discover_demos,
    source_root,
)
from tifem.capabilities.demo_sources import PACKAGED_DEMOS

#: Combo/physics tokens matched case-insensitively as substrings; a discovery aid, not exhaustive.
_PHYSICS_TOKENS: tuple[str, ...] = (
    "coupled",
    "spall",
    "explicit",
    "gtn",
    "pff",
    "phase_field",
    "plasticity",
    "plastic",
    "voigt",
    "yield_scatter",
    "block_jacobi",
    "jacobi",
)


@dataclass(frozen=True)
class RegressionEvidenceRecord:
    """One regression test file cross-referenced to demos and combo/physics tokens."""

    path: Path
    name: str
    demos: tuple[str, ...]
    demo_tokens: tuple[str, ...]
    physics_tokens: tuple[str, ...]
    evidence: EvidenceLevel = EvidenceLevel.regression_backed


@dataclass(frozen=True)
class RegressionHarvest:
    """All regression evidence records, in filename order."""

    records: tuple[RegressionEvidenceRecord, ...]

    def for_demo(self, demo_name: str) -> tuple[RegressionEvidenceRecord, ...]:
        """Records whose cross-ref matched ``demo_name``."""
        return tuple(r for r in self.records if demo_name in r.demos)

    def with_token(self, token: str) -> tuple[RegressionEvidenceRecord, ...]:
        """Records carrying combo/physics ``token``."""
        return tuple(r for r in self.records if token in r.physics_tokens)


def harvest_regressions(repo_root: Path | None = None) -> RegressionHarvest:
    """Harvest regression evidence for ``repo_root`` (default: :func:`source_root`).

    Without the tests of a checkout, the records hold only the names of the files.
    """
    root = repo_root if repo_root is not None else source_root()
    if root == PACKAGED_DEMOS:
        return RegressionHarvest(
            records=tuple(
                RegressionEvidenceRecord(Path(REGRESSION_DIR_REL) / name, name, (), (), ())
                for name in REGRESSION_FILES_NAMING_A_DEMO
            )
        )
    demos = discover_demos(root)

    demo_xref = {cr.path: cr for cr in crossref_regression_files(root, demos)}

    regression_dir = root / REGRESSION_DIR_REL
    records: list[RegressionEvidenceRecord] = []
    if regression_dir.is_dir():
        for path in sorted(regression_dir.glob("test_*.py")):
            # errors="replace": a stray non-UTF-8 byte must not crash the harvest.
            body = path.read_text(encoding="utf-8", errors="replace")
            haystack = f"{path.name}\n{body}".lower()
            physics_tokens = tuple(t for t in _PHYSICS_TOKENS if t in haystack)
            xref = demo_xref.get(path)
            records.append(
                RegressionEvidenceRecord(
                    path=path,
                    name=path.name,
                    demos=xref.matched_demos if xref is not None else (),
                    demo_tokens=xref.tokens if xref is not None else (),
                    physics_tokens=physics_tokens,
                )
            )
    return RegressionHarvest(records=tuple(records))


__all__ = [
    "RegressionEvidenceRecord",
    "RegressionHarvest",
    "harvest_regressions",
]
