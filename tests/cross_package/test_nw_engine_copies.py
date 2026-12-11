"""Every library copy of ``_nw_engine.py`` is identical (libraries may not import each other)."""

from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
COPIES = [
    WORKSPACE / "libs/ticonstit/src/ticonstit/_nw_engine.py",
    WORKSPACE / "libs/tisolvers/src/tisolvers/_nw_engine.py",
    WORKSPACE / "libs/tiprpo/src/tiprpo/_nw_engine.py",
]


def test_copies_are_identical():
    contents = {path.read_bytes() for path in COPIES}
    assert len(contents) == 1
