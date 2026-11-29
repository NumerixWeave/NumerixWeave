"""Host-side access to a per-(element, GP) elastic stiffness field (``Elastic.model: field``).

``elastic_field_law(manager)`` returns the bound ``ticonstit.ElasticField``; refill it with
``set_C_voigt`` / ``set_C_mandel`` (Pa) and re-solve without a rebuild. The element axis is
the row order of ``manager.ICON`` (not the mesh file); the GP axis is ``manager.element.nGP``.
"""

from __future__ import annotations

from typing import Any


def elastic_field_law(sim: Any):
    """Return the ``ElasticField`` law bound to ``sim``; ``TypeError`` unless ``Elastic.model: field``."""
    constit = getattr(sim, "Constit", None)
    law = getattr(getattr(constit, "StressModel", None), "elastic", None)
    if law is None or not getattr(law, "requires_gp_index", False):
        raise TypeError(
            "the simulation's material is not an Elastic.model='field' law "
            f"(bound elastic law: {type(law).__name__ if law is not None else None})"
        )
    if not getattr(law, "is_allocated", False):
        raise RuntimeError("the ElasticField law has not been allocated by the simulation build")
    return law
