"""Regenerate the explicit-relaxation parity golden baseline.

Writes ``_golden/explicit_relaxation_parity.npz``. Run from the repo root::

    uv run python libs/tiprpo/tests/unit/_capture_explicit_relaxation_golden.py

The baseline is an f64-tolerance (rtol=1e-10) reference for
``test_damage_seeding_explicit_relaxation.py``'s parity test; regenerate it
only on a deliberate, reviewed change to the relaxation numerics.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_damage_seeding_explicit_relaxation import (
    PARITY_GOLDEN,
    compute_relaxation_parity_fields,
)


def main() -> None:
    fields = compute_relaxation_parity_fields()
    PARITY_GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PARITY_GOLDEN, **fields)
    print(f"wrote {PARITY_GOLDEN} with keys {sorted(fields)}")


if __name__ == "__main__":
    main()
