"""Two unit HEX8 blocks bonded by one quad4 cohesive face, as an in-memory deck.

Shared by the roller/cohesive manager tests: the mesh text, the node groups, the cohesive card
and a raw config on top of :func:`_helpers.roller_decks.deck`.
"""

from __future__ import annotations

import numpy as np

from _helpers.roller_decks import deck, fixed

# Nodes 5-8 (lower) and 9-12 (upper) are coincident at z = 0; 0-based below.
MESH = """*HEADING
Two unit HEX8 blocks bonded by one quad4 cohesive face.
*NODE
1, 0.0, 0.0, -1.0
2, 1.0, 0.0, -1.0
3, 1.0, 1.0, -1.0
4, 0.0, 1.0, -1.0
5, 0.0, 0.0, 0.0
6, 1.0, 0.0, 0.0
7, 1.0, 1.0, 0.0
8, 0.0, 1.0, 0.0
9, 0.0, 0.0, 0.0
10, 1.0, 0.0, 0.0
11, 1.0, 1.0, 0.0
12, 0.0, 1.0, 0.0
13, 0.0, 0.0, 1.0
14, 1.0, 0.0, 1.0
15, 1.0, 1.0, 1.0
16, 0.0, 1.0, 1.0
*ELEMENT, TYPE=C3D8
1, 1, 2, 3, 4, 5, 6, 7, 8
2, 9, 10, 11, 12, 13, 14, 15, 16
*ELEMENT, TYPE=S4
3, 5, 6, 7, 8
4, 9, 10, 11, 12
*ELSET, ELSET=REGION_1
1
*ELSET, ELSET=REGION_2
2
*ELSET, ELSET=COHESIVE_QUAD4
3
*ELSET, ELSET=COHESIVE_QUAD4_TOP
4
*NSET, NSET=bottom
1, 2, 3, 4
*NSET, NSET=top
13, 14, 15, 16
*NSET, NSET=iface_lower
5, 6, 7, 8
*NSET, NSET=iface_upper
9, 10, 11, 12
*NSET, NSET=corner_lower
5
*NSET, NSET=corner_upper
9
"""
LOWER = np.arange(4, 8)
UPPER = np.arange(8, 12)
TOP = np.arange(12, 16)
TOP_BLOCK = np.arange(8, 16)

E = 200.0e9
SIGMA_N = 30.0e6
G_IC = 280.0
K_N = 1.0e14


def cohesive_card(card_id=1):
    return {
        "id": card_id,
        "regions": [9],
        "type": "Cohesive",
        "Cohesive": {
            "law": "bilinear",
            "sigma_n": SIGMA_N,
            "sigma_s": 60.0e6,
            "G_Ic": G_IC,
            "G_IIc": 800.0,
            "K_n": K_N,
            "K_s": K_N,
        },
    }


def two_block_raw(tmp_path, *, materials, rollers=None, dirichlet=None, **solver):
    mesh_file = tmp_path / "two_blocks.inp"
    mesh_file.write_text(MESH, encoding="utf-8")
    raw = deck(
        tmp_path,
        rollers=rollers,
        dirichlet=dirichlet if dirichlet is not None else [fixed("bottom")],
        materials=materials,
        **solver,
    )
    raw["mesh"] = {
        "file": str(mesh_file),
        "element_type": "hex8",
        "dim": 3,
        "integration": "full",
        "cohesive_block": "COHESIVE_QUAD4",
        "cohesive_quadrature": "newton_cotes",
    }
    return raw


def build_two_block_manager(raw):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**raw))
