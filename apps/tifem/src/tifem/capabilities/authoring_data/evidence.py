"""The 9-level evidence ladder for capability workflow classification.

One :class:`EvidenceLevel` ``IntEnum`` orders the runnable spine
``blocked_source < schema_valid < strategy_supported < factory_constructible
< demo_backed < regression_backed < smoke_runnable`` above two hint-only
markers (``docs_only``, ``legacy_hint_only``) that are not runnability evidence.
"""

from __future__ import annotations

from enum import IntEnum


class EvidenceLevel(IntEnum):
    """Ordered evidence ladder: spine levels are ``0..6``, hint-only markers are negative."""

    legacy_hint_only = -2
    docs_only = -1

    blocked_source = 0
    schema_valid = 1
    strategy_supported = 2
    factory_constructible = 3
    demo_backed = 4
    regression_backed = 5
    smoke_runnable = 6

    @property
    def slug(self) -> str:
        """Canonical lowercase identifier (as used in the generated artifacts)."""
        return self.name

    @property
    def is_hint_only(self) -> bool:
        """True iff this is an off-spine "insufficient evidence" marker."""
        return self in (EvidenceLevel.docs_only, EvidenceLevel.legacy_hint_only)

    @property
    def is_on_spine(self) -> bool:
        """True iff this level sits on the spine (``blocked_source`` included); complement of :attr:`is_hint_only`."""
        return not self.is_hint_only

    @classmethod
    def runnable_spine(cls) -> tuple[EvidenceLevel, ...]:
        """The seven runnable levels, ordered weakest→strongest."""
        return (
            cls.blocked_source,
            cls.schema_valid,
            cls.strategy_supported,
            cls.factory_constructible,
            cls.demo_backed,
            cls.regression_backed,
            cls.smoke_runnable,
        )

    @classmethod
    def hint_levels(cls) -> tuple[EvidenceLevel, ...]:
        """The two off-spine "insufficient evidence" markers."""
        return (cls.legacy_hint_only, cls.docs_only)

    @classmethod
    def from_slug(cls, slug: str) -> EvidenceLevel:
        """Look up a level by its canonical lowercase slug (inverse of :attr:`slug`)."""
        return cls[slug]
