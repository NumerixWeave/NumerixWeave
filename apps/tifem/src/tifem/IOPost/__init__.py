"""Re-exports of the tiprpo I/O classes under their ``tifem.IOPost`` names, plus ``element_dump``."""

from __future__ import annotations

# TODO remove after release 0.7.0 (tifem); callers should import from tiprpo directly.
# Re-exports are identity-preserving, so `is` checks against tiprpo classes hold.
# `Output` comes through the `Output.py` submodule: importing that submodule would
# otherwise rebind `tifem.IOPost.Output` from the class to the module.
from tiprpo.post import FastDumpManager, SPRMethod, SPRRecovery, VTUAssembler, VTUWriter
from tiprpo.pre import MeshTopology, QuadratureTable

from .element_dump import (
    ElementDumpManager,
    iter_dumps,
    load_element_dump,
    step_metadata,
    to_C_PK1,
    to_PK1,
)
from .Output import Output

__all__ = [
    "ElementDumpManager",
    "FastDumpManager",
    "MeshTopology",
    "Output",
    "QuadratureTable",
    "SPRMethod",
    "SPRRecovery",
    "VTUAssembler",
    "VTUWriter",
    "iter_dumps",
    "load_element_dump",
    "step_metadata",
    "to_C_PK1",
    "to_PK1",
]
