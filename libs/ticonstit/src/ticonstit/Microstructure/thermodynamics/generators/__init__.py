"""SymPy-based generators of Taichi thermodynamics source.

Each module exposes ``generate(n_phases, n_species) -> dict[filename, source]``;
output is committed under ``thermodynamics/generated/``. Generators must not import taichi.
"""

from ticonstit.Microstructure.thermodynamics.generators.dilute import (
    generate as generate_dilute,
)

__all__ = ["generate_dilute"]
