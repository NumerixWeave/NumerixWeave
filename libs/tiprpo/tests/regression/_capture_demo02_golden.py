"""Regenerate the demo-02 golden seed baseline (``_golden/demo02_seeds.npz``).

Run from the repo root::

    uv run python libs/tiprpo/tests/regression/_capture_demo02_golden.py

The baseline is an f64-tolerance (rtol=1e-10) reference for
``test_damage_seeding_demo02_golden_hash.py``; regenerate it only on a
deliberate, reviewed change to the seed/relaxation numerics.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_damage_seeding_demo02_golden_hash import (
    GOLDEN,
    compute_demo02_seeds,
    summarize_field,
)


def main() -> None:
    fields = compute_demo02_seeds()
    payload = {}
    for name in ("penny", "curved"):
        summary = summarize_field(fields[name])
        payload[f"{name}_stats"] = summary["stats"]
        payload[f"{name}_sample"] = summary["sample"]
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(GOLDEN, **payload)
    print(f"wrote {GOLDEN} with keys {sorted(payload)}")


if __name__ == "__main__":
    main()
