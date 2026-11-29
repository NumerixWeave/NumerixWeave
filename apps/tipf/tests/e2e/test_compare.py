"""``python -m tipf.compare`` on the 01a periodic Binary config: explicit_fd vs imex_fd.

The y-uniform tanh front makes the two Laplacians coincide, so the reported
delta is the O(dt) forward- vs backward-Euler difference.
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

_HERE = Path(__file__).resolve()
_TIPF_SRC = _HERE.parents[2] / "src"
_REPO_ROOT = _HERE.parents[4]
_CONFIG_PERIODIC = (
    _REPO_ROOT
    / "examples"
    / "pf"
    / "demos"
    / "01a_three_phase_liquid_layer_gb_2d"
    / "config_binary_ac_periodic.yaml"
)


def _subprocess_env() -> dict[str, str]:
    """Environment with the workspace src dirs on PYTHONPATH so that
    ``python -m tipf.compare`` resolves both in CI (installed workspace) and
    under a PYTHONPATH-driven runner the subprocess must inherit + extend."""
    env = os.environ.copy()
    src_dirs = [
        str(_TIPF_SRC),
        str(_REPO_ROOT / "libs" / "tisolvers" / "src"),
        str(_REPO_ROOT / "libs" / "ticonstit" / "src"),
        str(_REPO_ROOT / "libs" / "tiprpo" / "src"),
    ]
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(src_dirs + ([existing] if existing else []))
    return env


@pytest.mark.slow
def test_two_strategy_comparison_smoke_32sq(tmp_path: Any) -> None:
    """The CLI exits 0, prints the console table, and writes the documented CSV."""
    assert _CONFIG_PERIODIC.is_file(), f"missing smoke config: {_CONFIG_PERIODIC}"
    csv_out = tmp_path / "report.csv"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tipf.compare",
            str(_CONFIG_PERIODIC),
            "--strategies",
            "explicit_fd,imex_fd",
            "--csv",
            str(csv_out),
        ],
        capture_output=True,
        text=True,
        env=_subprocess_env(),
        timeout=600,
    )
    assert result.returncode == 0, f"CLI failed:\nSTDOUT\n{result.stdout}\nSTDERR\n{result.stderr}"

    # Console table shows wall time + iteration counts.
    out = result.stdout
    assert "strategy comparison" in out
    assert "wall[s]" in out and "lin-it/step" in out
    assert "explicit_fd" in out and "imex_fd" in out

    # CSV: documented schema + parity numbers.
    from tipf.compare import CSV_COLUMNS

    with csv_out.open() as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == CSV_COLUMNS, reader.fieldnames
        rows = {r["strategy"]: r for r in reader}

    assert set(rows) == {"explicit_fd", "imex_fd"}

    # Reference strategy (explicit_fd, the first listed) has zero self-delta.
    assert float(rows["explicit_fd"]["dphi_inf_vs_ref"]) == 0.0

    # Pure time-integration difference: nonzero, below 1e-4 at the config's dt.
    dphi = float(rows["imex_fd"]["dphi_inf_vs_ref"])
    assert 0.0 < dphi <= 1.0e-4, f"imex_fd time-integration parity out of band: {dphi:.3e}"

    # Energy decreases monotonically (False on any NaN/Inf).
    assert rows["explicit_fd"]["energy_monotone"] == "true"
    assert rows["imex_fd"]["energy_monotone"] == "true"

    # imex_fd does a real implicit solve; explicit_fd leaves the cell blank.
    assert float(rows["imex_fd"]["lin_iters_per_step"]) >= 2.0
    assert rows["explicit_fd"]["lin_iters_per_step"] == ""

    # Both ran the full requested step count.
    assert int(rows["explicit_fd"]["steps"]) == int(rows["imex_fd"]["steps"]) > 0
