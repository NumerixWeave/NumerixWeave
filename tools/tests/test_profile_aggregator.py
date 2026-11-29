"""tools/aggregate_taichi_profile.py (and the profile_taichi_demo.py CLI) on a fixture trace."""

from __future__ import annotations

import csv
import importlib.util
import io
import subprocess
import sys
from pathlib import Path

import pytest

FIXTURE_3K = Path(__file__).parent / "fixtures" / "profiler_trace_3kernel.txt"
REPO_ROOT = Path(__file__).parent.parent.parent
AGGREGATOR = REPO_ROOT / "tools" / "aggregate_taichi_profile.py"
PROFILE_RUNNER = REPO_ROOT / "tools" / "profile_taichi_demo.py"


@pytest.fixture(scope="module")
def agg():
    spec = importlib.util.spec_from_file_location("aggregate_taichi_profile", AGGREGATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def trace() -> str:
    return FIXTURE_3K.read_text(encoding="utf-8")


def _cli(*args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run([sys.executable, str(AGGREGATOR), *args], capture_output=True, timeout=10)


def test_parse_trace_rows_totals_and_shares(agg, trace):
    rows = agg.parse_trace(trace)

    assert len(rows) == 3
    assert rows[0].kernel == "_dot_pairwise"
    dp = rows[0]
    assert (dp.variants, dp.calls) == (11, 1000)
    assert dp.total_ms == pytest.approx(5000.0)
    assert dp.per_call_us == pytest.approx(5000.0, abs=1.0)
    assert sum(r.total_ms for r in rows) == pytest.approx(8500.0)
    assert sum(r.pct_of_run for r in rows) == pytest.approx(100.0, abs=0.1)


@pytest.mark.parametrize("text", ["", "no kernel table here\n_dot_pairwise 11 1000 5000.00"])
def test_parse_trace_without_kernel_table_is_empty(agg, text):
    assert agg.parse_trace(text) == []


def test_aggregate_sums_repeated_traces(agg, trace):
    single = {r.kernel: r.total_ms for r in agg.aggregate([trace])}
    assert single == pytest.approx({r.kernel: r.total_ms for r in agg.parse_trace(trace)})

    dp = next(r for r in agg.aggregate([trace, trace]) if r.kernel == "_dot_pairwise")
    assert dp.calls == 2000
    assert dp.total_ms == pytest.approx(10000.0)
    assert agg.aggregate([]) == []


def test_variant_signatures_prefer_the_raw_trace(agg, trace):
    """The fixture's SUMMARY claims 11 variants; its RAW TRACE has two, and wins."""
    sigs = agg.variant_signatures(trace, "_dot_pairwise")
    assert len(sigs) == 2
    assert sigs[0].variants == 2
    assert agg.variant_signatures(trace, "_nonexistent_kernel") == []


def test_variant_signatures_fall_back_with_a_warning_on_legacy_traces(agg, capsys):
    text = (
        "\n--- Aggregated by logical kernel (base name) ---\n"
        "_dot_pairwise                                                        11     1000      5000.00\n"
        "\n--- Kernels with the MOST recompile variants (potential type-signature thrash) ---\n"
        "Profiler total accounted time: 5000.00 ms across 1000 kernel calls (1 distinct logical kernels, 11 total variants)\n"
    )
    assert len(agg.variant_signatures(text, "_dot_pairwise")) >= 1
    err = capsys.readouterr().err
    assert "WARNING" in err
    assert "RAW TRACE" in err


def test_raw_trace_units_normalize_to_milliseconds(agg):
    assert agg._to_ms("1.5", "ms") == pytest.approx(1.5)
    assert agg._to_ms("0.5", "s") == pytest.approx(500.0)
    assert agg._to_ms("750", "us") == pytest.approx(0.75)

    trace = (
        "=== RAW TRACE ===\n"
        "[ 0.500 s | 0.500 s ] _mixed_kernel_c0_0_kernel_0_range_for\n"
        "[ 500.000 ms | 500.000 ms ] _mixed_kernel_c0_0_kernel_0_range_for\n"
        "[ 750.000 us | 750.000 us ] _mixed_kernel_c0_0_kernel_0_range_for\n"
        "=== SUMMARY ===\n"
        "base kernel                                                   "
        "#variants   #calls     total ms\n"
        "_mixed_kernel                                                          "
        "1        3       1000.750\n"
    )
    sigs = agg.variant_signatures(trace, "_mixed_kernel")
    assert len(sigs) == 1
    assert sigs[0].calls == 3
    assert sigs[0].total_ms == pytest.approx(1000.75, rel=1e-6)


def test_csv_and_markdown_tables(agg, trace):
    rows = agg.parse_trace(trace)

    reader = csv.DictReader(io.StringIO(agg.rows_to_csv(rows)))
    csv_rows = list(reader)
    assert set(reader.fieldnames) == {
        "kernel",
        "variants",
        "calls",
        "total_ms",
        "per_call_us",
        "pct_of_run",
    }
    assert sum(float(r["total_ms"]) for r in csv_rows) == pytest.approx(8500.0)

    md = agg.rows_to_markdown(rows)
    assert "| kernel |" in md
    assert "|---|" in md
    assert len([line for line in md.splitlines() if line.startswith("|")]) == 5


def test_cli_writes_csv(tmp_path):
    csv_out = tmp_path / "out.csv"
    result = _cli(str(FIXTURE_3K), "--csv", str(csv_out))
    assert result.returncode == 0, result.stderr.decode()
    assert len(list(csv.DictReader(csv_out.open()))) == 3


def test_cli_variant_detail():
    known = _cli(str(FIXTURE_3K), "--variant-detail", "_dot_pairwise")
    assert known.returncode == 0, known.stderr.decode()
    assert "_dot_pairwise" in known.stdout.decode()
    assert _cli(str(FIXTURE_3K), "--variant-detail", "_nonexistent_kernel_xyz").returncode != 0


def test_cli_missing_trace_exits_nonzero():
    assert _cli("/nonexistent/path/trace.stdout").returncode != 0


@pytest.mark.parametrize("tool", [AGGREGATOR, PROFILE_RUNNER], ids=lambda p: p.stem)
def test_cli_help(tool):
    result = subprocess.run([sys.executable, str(tool), "--help"], capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr.decode()
