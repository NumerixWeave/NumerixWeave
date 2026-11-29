"""tools/attribute_dot_calls.py: CSV/Markdown attribution output and the trace-off default."""

from __future__ import annotations

import csv
import importlib.util
import io
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent.parent
ATTRIB_TOOL = REPO_ROOT / "tools" / "attribute_dot_calls.py"


@pytest.fixture(scope="module")
def attrib():
    spec = importlib.util.spec_from_file_location("attribute_dot_calls", ATTRIB_TOOL)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


@pytest.fixture
def result(attrib):
    rows = [
        attrib.CallSiteRow(
            solver="CG/PCG", label="cg:(p.Ap)", calls=200, total_ms=2000.0, pct_of_run=20.0
        ),
        attrib.CallSiteRow(
            solver="FISTASolver",
            label="fista:estimate_lipschitz",
            calls=50,
            total_ms=800.0,
            pct_of_run=8.0,
        ),
        attrib.CallSiteRow(
            solver="FISTASolver",
            label="projected_grad_norm",
            calls=20,
            total_ms=200.0,
            pct_of_run=2.0,
        ),
    ]
    return attrib.AttributionResult(demo_id="99", n_steps=2, total_run_s=10.0, rows=rows)


def test_csv_has_one_row_per_call_site(attrib, result):
    rows = list(csv.DictReader(io.StringIO(attrib.emit_csv(result))))

    assert set(rows[0]) == {"solver", "call_site", "calls", "total_ms", "pct_of_run"}
    assert [r["call_site"] for r in rows] == [
        "cg:(p.Ap)",
        "fista:estimate_lipschitz",
        "projected_grad_norm",
    ]
    assert rows[0]["solver"] == "CG/PCG"
    assert int(rows[0]["calls"]) == 200
    assert float(rows[0]["total_ms"]) == pytest.approx(2000.0)


def test_markdown_names_demo_sites_dominant_site_and_total(attrib, result):
    md = attrib.emit_markdown(result, note="reduced to 1 step")

    assert "demo 99" in md
    for label in ("cg:(p.Ap)", "fista:estimate_lipschitz", "projected_grad_norm"):
        assert label in md
    assert "Dominant call-site" in md
    assert "20.0%" in md
    assert "3000.0" in md  # 2000 + 800 + 200 ms
    assert "reduced to 1 step" in md


def test_dot_trace_off_allocates_no_counters():
    """With TISOLVERS_DOT_TRACE unset, neither solver base allocates a dot log."""
    from tisolvers import get_dot_log
    from tisolvers.damage import base as damage_base
    from tisolvers.linear import base as linear_base

    if linear_base._DOT_TRACE or damage_base._DOT_TRACE:
        pytest.skip("TISOLVERS_DOT_TRACE was set when tisolvers was imported")

    for module in (linear_base, damage_base):
        assert module._dot_call_log is None
        assert module._dot_time_log is None
        assert module.get_dot_log() == {}
    assert get_dot_log() == {}


def test_cli_help():
    completed = subprocess.run(
        [sys.executable, str(ATTRIB_TOOL), "--help"], capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stderr
    assert "attribution" in completed.stdout.lower() or "demo" in completed.stdout.lower()
