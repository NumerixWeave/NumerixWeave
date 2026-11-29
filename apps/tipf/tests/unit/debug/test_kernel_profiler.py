"""Kernel profiler: memory tracing by dtype/purpose/module, profiler-text parsing, JIT counting."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest


class TestTraceMemory:
    @pytest.mark.unit
    def test_trace_memory_matches_numpy_reference(self, taichi_initialized: Any) -> None:
        if taichi_initialized is None:
            pytest.skip("taichi not installed")

        import taichi as ti

        from tipf.debug.kernel_profiler import trace_memory

        prefix = "tipf.Sim_managers.unified_manager.UnifiedSimManager"
        f_phi = ti.field(ti.f64, shape=(8, 4, 3))
        f_c = ti.field(ti.f64, shape=(8, 4))
        f_T = ti.field(ti.f32, shape=(8, 4))

        fake_manager = SimpleNamespace(
            _allocated_fields={
                f"{prefix}.phis": f_phi,
                f"{prefix}.c": f_c,
                f"{prefix}.T": f_T,
            }
        )

        ref_phis = np.dtype(np.float64).itemsize * 8 * 4 * 3
        ref_c = np.dtype(np.float64).itemsize * 8 * 4
        ref_T = np.dtype(np.float32).itemsize * 8 * 4
        ref_total = ref_phis + ref_c + ref_T

        report = trace_memory(fake_manager)

        assert report.total_bytes == ref_total

        by_name = {a.name: a for a in report.allocations}
        assert by_name[f"{prefix}.phis"].bytes == ref_phis
        assert by_name[f"{prefix}.c"].bytes == ref_c
        assert by_name[f"{prefix}.T"].bytes == ref_T

        # Each partition sums to total_bytes.
        assert sum(report.per_module.values()) == report.total_bytes
        assert sum(report.per_purpose.values()) == report.total_bytes
        assert sum(report.per_dtype.values()) == report.total_bytes

        # Per-dtype: f64 = phis + c; f32 = T.
        assert report.per_dtype["f64"] == ref_phis + ref_c
        assert report.per_dtype["f32"] == ref_T

        # Per-purpose: trailing attribute names.
        assert report.per_purpose["phis"] == ref_phis
        assert report.per_purpose["c"] == ref_c
        assert report.per_purpose["T"] == ref_T


class TestParseProfilerText:
    #: Verbatim Taichi 1.7.4 CPU/ARM64 ``count``-mode dump (compact
    #: ``[ % total countx | min avg max ms] name`` rows); the header and the
    #: ``Total execution time`` summary row must be ignored.
    _ARM64_COUNT_DUMP = (
        "=========================================================================\n"
        "Kernel Profiler(count, default) @ ARM64 \n"
        "=========================================================================\n"
        "[      %     total   count |      min       avg       max   ] Kernel name\n"
        "-------------------------------------------------------------------------\n"
        "[  7.18%   0.017 s    248x |    0.020     0.068     0.187 ms] "
        "_combine_c110_1_kernel_0_range_for\n"
        "[  2.38%   0.003 s     60x |    0.014     0.052     0.102 ms] "
        "_combine_c88_0_kernel_0_range_for\n"
        "[  0.03%   0.000 s    432x |    0.000     0.000     0.001 ms] "
        "snode_reader_19_kernel_0_serial\n"
        "-------------------------------------------------------------------------\n"
        "[100.00%] Total execution time:   0.132 s   number of results: 3\n"
        "=========================================================================\n"
    )

    @pytest.mark.unit
    def test_parses_cpu_arm64_count_layout(self) -> None:
        from tipf.debug.kernel_profiler import _parse_profiler_text

        per_kernel, _total_time, total_calls = _parse_profiler_text(self._ARM64_COUNT_DUMP)

        assert set(per_kernel) == {
            "_combine_c110_1_kernel_0_range_for",
            "_combine_c88_0_kernel_0_range_for",
            "snode_reader_19_kernel_0_serial",
        }
        assert total_calls == 248 + 60 + 432

        row = per_kernel["_combine_c110_1_kernel_0_range_for"]
        assert row.n_calls == 248
        assert row.min_time == pytest.approx(0.020)
        assert row.mean_time == pytest.approx(0.068)
        assert row.max_time == pytest.approx(0.187)
        # ``total`` prints in seconds; normalised to ms.
        assert row.total_time == pytest.approx(17.0)

    @pytest.mark.unit
    def test_labelled_layout_still_parses(self) -> None:
        from tipf.debug.kernel_profiler import _parse_profiler_text

        text = (
            "[    23.45%]    advance_phi      min     1.234 ms  avg     1.345 ms  "
            "max     1.567 ms  count    100   total     0.134 s\n"
        )
        per_kernel, _total_time, total_calls = _parse_profiler_text(text)
        assert set(per_kernel) == {"advance_phi"}
        assert per_kernel["advance_phi"].n_calls == 100
        assert total_calls == 100
        assert per_kernel["advance_phi"].total_time == pytest.approx(134.0)


class TestCompilationCounter:
    @pytest.mark.taichi
    def test_compilation_counter_counts_known_recompiles(self, taichi_initialized: Any) -> None:
        """+1 per new kernel, 0 for cache hits, nothing counted after ``__exit__``."""
        if taichi_initialized is None:
            pytest.skip("taichi not installed")

        import taichi as ti

        from tipf.debug.kernel_profiler import CompilationCounter

        sink = ti.field(ti.f64, shape=())

        @ti.kernel
        def synthetic_kernel_a():
            sink[None] = 1.0

        @ti.kernel
        def synthetic_kernel_b():
            sink[None] = 2.0

        # Warm-up so any unrelated kernels are cached before measurement.
        synthetic_kernel_a()
        synthetic_kernel_b()

        with CompilationCounter() as cc:
            # Cache hits → counter stays 0.
            synthetic_kernel_a()
            synthetic_kernel_b()
            assert cc.n_compilations == 0

            # New kernel in scope → +1.
            @ti.kernel
            def synthetic_kernel_c():
                sink[None] = 3.0

            synthetic_kernel_c()
            assert cc.n_compilations == 1

            # Re-call same kernel → still 1.
            synthetic_kernel_c()
            assert cc.n_compilations == 1

            # Second new kernel → +1.
            @ti.kernel
            def synthetic_kernel_d():
                sink[None] = 4.0

            synthetic_kernel_d()
            assert cc.n_compilations == 2

        n_at_exit = cc.n_compilations

        # New kernel after __exit__ must not advance the counter.
        @ti.kernel
        def synthetic_kernel_e():
            sink[None] = 5.0

        synthetic_kernel_e()
        assert cc.n_compilations == n_at_exit

        assert len(cc.compiled_kernels) == cc.n_compilations
        md = cc.report_markdown()
        assert "JIT compilations" in md
        assert f"**{cc.n_compilations}**" in md
