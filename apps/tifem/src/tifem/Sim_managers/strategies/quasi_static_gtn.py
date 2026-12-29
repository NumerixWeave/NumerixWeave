"""Quasi-static + GTN damage strategy: the base Newton loop plus GTN output fields.

GTN configs never register a ``"phase_field"`` operator, so there is no PF
stagger; solver and constitutive logic stay in the libs (INV-IMP-4).
"""

from __future__ import annotations

import numpy as np

from tifem.Sim_managers.strategies._gtn_output import (
    add_gtn_output_fields,
    add_gtn_strength,
    gtn_history_output_names,
)
from tifem.Sim_managers.strategies.quasi_static import QuasiStaticStrategy


class QuasiStaticGTNStrategy(QuasiStaticStrategy):
    """Quasi-static Newton-Raphson with GTN ductile-damage output fields."""

    def initialize(self) -> None:
        """Run the base initialization and reject a registered phase-field operator."""
        super().initialize()
        if self._pf_op is not None:
            raise RuntimeError(
                "QuasiStaticGTNStrategy: phase-field operator present "
                "(_pf_op is not None).  GTN configs must not register a "
                "'phase_field' operator — no PF stagger is allowed on the "
                "quasi-static GTN path."
            )

    def _get_output_fields(self) -> dict[str, np.ndarray]:
        """Add ``volfrc``, ``hydro``, ``fstar``, ``triaxiality`` and ``gtn_strength``."""
        fields = super()._get_output_fields()
        add_gtn_output_fields(
            self._sim, fields, gtn_history_output_names(self.config, ("VolFrc", "Hydro", "Fstar"))
        )
        add_gtn_strength(self._sim, self.config, fields)
        return fields
