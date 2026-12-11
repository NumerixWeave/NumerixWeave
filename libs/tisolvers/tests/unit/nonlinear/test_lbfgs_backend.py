import math

import pytest
import taichi as ti
from _helpers.lbfgs import require_device_history

from tisolvers.nonlinear._lbfgs_backend import fold_lane_compensated, resolve_lbfgs_backend


def test_backend_selection(monkeypatch):
    assert resolve_lbfgs_backend("host", ti.f64) == "host"
    assert resolve_lbfgs_backend("auto", ti.f64, is_taichi_vector=False) == "host"
    with pytest.raises(ValueError):
        resolve_lbfgs_backend("device", ti.f64, is_taichi_vector=False)
    with pytest.raises(ValueError):
        resolve_lbfgs_backend("typo", ti.f64)
    monkeypatch.delattr(ti, "nw", raising=False)
    assert resolve_lbfgs_backend("auto", ti.f64) == "host"
    with pytest.raises(ValueError):
        resolve_lbfgs_backend("device", ti.f64)


def test_compensated_fold(taichi_suite_init):
    taichi_suite_init(default_fp=ti.f64, fast_math=True)
    require_device_history()
    assert resolve_lbfgs_backend("auto", ti.f64) == "device"
    bank = ti.field(ti.f64, shape=(1, 4))
    values = [1e16, 1.0, 1.0, -1e16]
    for i, value in enumerate(values):
        bank[0, i] = value

    @ti.kernel
    def fold() -> ti.f64:
        return fold_lane_compensated(bank, 0, 4, 1, ti.f64)

    assert fold() == math.fsum(values)


def test_unsupported_arch(monkeypatch):
    from types import SimpleNamespace

    calls = []

    def supports(name, *, dtype, arch):
        calls.append((name, dtype, arch))
        return False

    monkeypatch.setattr(
        ti,
        "nw",
        SimpleNamespace(capabilities=lambda: {"version": 6}, supports=supports),
        raising=False,
    )
    assert resolve_lbfgs_backend("auto", ti.f64) == "host"
    with pytest.raises(ValueError):
        resolve_lbfgs_backend("device", ti.f64)
    assert calls == [("_compensated.kahan_step", ti.f64, ti.lang.impl.current_cfg().arch)] * 2
