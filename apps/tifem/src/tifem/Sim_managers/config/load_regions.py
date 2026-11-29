"""Region names a boundary load may use.

Dirichlet conditions and initial velocities accept the whole-body aliases ``all``,
``all_nodes`` and ``*``. Loads do not: a traction or body force applies its value once per
listed node of a named node set, and pressure, heat flux and radiation act on the complete
faces of a named node set, so a whole-body load has no supported meaning. The schema refuses
the aliases on every load, and every load builder resolves its region through
``tifem.Sim_managers.factories.bc_factory.resolve_load_nodes``, which refuses them with the
same message and also refuses an empty or missing node set.
"""

from __future__ import annotations

WHOLE_BODY_REGIONS: frozenset[str] = frozenset({"all", "all_nodes", "*"})


def whole_body_load_message(load_type: str, region: str) -> str:
    """Error text for a load authored on a whole-body region alias."""
    return (
        f"{load_type} load on region {region!r}: whole-body loads are not supported yet; "
        "name a nonempty node set of the mesh instead"
    )
