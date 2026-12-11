"""Engine capability required by the device L-BFGS tests."""

import pytest
import taichi as ti


def require_device_history():
    nw = getattr(ti, "nw", None)
    if (
        nw is None
        or nw.capabilities().get("version", 0) < 2
        or not nw.supports(
            "_compensated.kahan_step", dtype=ti.f64, arch=ti.lang.impl.current_cfg().arch
        )
    ):
        pytest.skip("requires compensated reduction")
