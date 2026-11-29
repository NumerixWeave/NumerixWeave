"""CALPHAD database adapter for the KKS generators (stub, not implemented yet).

Must stay taichi-free: it feeds data to the generators; only generated files import taichi.
"""


def load_database(tdb_path: str) -> None:
    """Load a CALPHAD TDB/JSON database; always raises ``NotImplementedError``."""
    raise NotImplementedError(
        "pycalphad_bridge is not yet implemented; CALPHAD databases cannot be loaded."
    )
