"""Shared Taichi runtime initialisation for the fused Hencky finite-strain tests."""

import gc

import taichi as ti


def init_cpu_f64_cfg_off(**init_kwargs):
    """Initialise the CPU-f64 runtime with Taichi's CFG optimizer disabled.

    The fused Hencky PK1/PK2 + tangent kernels need ``cfg_optimization=False``;
    the live config is asserted so a refactor cannot silently drop it.
    see lesson L126
    """

    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu, cfg_optimization=False, **init_kwargs)
    assert ti.lang.impl.current_cfg().cfg_optimization is False, (
        "cfg_optimization=False did not take effect on the live Taichi config"
    )
