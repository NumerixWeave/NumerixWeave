"""``SimManager._apply_macro_strain`` compiles and is exact in the non-default optimizer lanes.

Taichi 1.7.4 aborted the process (LLVM ``Instruction does not dominate all uses!``) on the
old element-wise ``strain[I][i, j] += eps`` body whenever CFG or advanced optimization was
off, which the registered finite-strain route requires (lesson L502).
An abort kills the interpreter, so each lane runs in a child process.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[3] / "src"

# Child: tifft's own SimManager on a bare instance (no solver, no SimData), 3-D 4^3 and 2-D 4^2.
_CHILD = r"""
import types
import numpy as np
import taichi as ti

# Cache off: the test must see this kernel compile, not load it from disk.
ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False, log_level=ti.WARN)
from tifft.SimManager.SimManager import SimManager

rng = np.random.default_rng(7)
for ndim, axes in ((3, ti.ijk), (2, ti.ij)):
    shape = (4,) * ndim
    strain = ti.Matrix.field(ndim, ndim, ti.f64)
    fb = ti.FieldsBuilder()
    fb.dense(axes, shape).place(strain)
    tree = fb.finalize()
    init = rng.standard_normal(shape + (ndim, ndim))
    strain.from_numpy(init)
    eps = rng.standard_normal((ndim, ndim))
    mgr = SimManager.__new__(SimManager)
    mgr.ndim = ndim
    mgr.sim_data = types.SimpleNamespace(strain=strain, default_fp=ti.f64)
    mgr._apply_macro_strain(eps)
    ti.sync()
    assert np.array_equal(strain.to_numpy(), init + eps), ndim
    tree.destroy()
print("MACRO_STRAIN_OK")
"""

_LANES = {
    "cfg0_adv0": {"TI_CFG_OPTIMIZATION": "0", "TI_ADVANCED_OPTIMIZATION": "0"},
    "cfg0": {"TI_CFG_OPTIMIZATION": "0"},
    "adv0": {"TI_ADVANCED_OPTIMIZATION": "0"},
}


@pytest.mark.parametrize("lane", sorted(_LANES))
def test_apply_macro_strain_compiles_and_is_exact_without_cfg_or_advanced_optimization(lane):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("TI_CFG_OPTIMIZATION", "TI_ADVANCED_OPTIMIZATION", "TI_OPT_LEVEL")
    }
    env.update(_LANES[lane])
    env["TI_OFFLINE_CACHE"] = "0"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_SRC), env.get("PYTHONPATH", "")]))
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    output = proc.stdout + proc.stderr
    assert "does not dominate" not in output, output[-4000:]
    assert proc.returncode == 0, output[-4000:]
    assert "MACRO_STRAIN_OK" in proc.stdout, output[-4000:]
