"""Every local store in the compiled ``GTN_Uni`` kernels writes a value of the slot's own type.

Taichi accepts reassigning a scalar local with a vector (``a, _ = ...`` after ``b, _ = ...``)
and emits ``local store`` of a ``Tensor(6) f64`` into an ``f64`` slot. The witness kernel
below aborts the process (SIGABRT at ``launch_kernel``) on the Linux Taichi 1.7.4 wheel on
CUDA; macOS arm64 compiles it. Only the bounded compile lane (``cfg_optimization`` or
``advanced_optimization`` off) keeps the dead store, so the check runs there, on the CHI IR.

macOS only: on Linux the witness aborts the whole pytest process and the ``print_ir`` stage
titles were not captured, so the module is skipped there.
see lesson L494
"""

import gc
import os
import re
import sys

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_uni_material_point import LinearHardening, build_gtn_uni

from ticonstit.GTN.nucleation_models import NucleationBundle, ZeroNucleation
from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin",
    reason="the witness kernel aborts the Linux Taichi 1.7.4 compile and the print_ir "
    "capture is empty there; see lesson L494",
)

# ``print_ir`` logs each stage title on stderr and the IR body on stdout.
_HEAD = re.compile(r"\[ir_printer\.cpp:operator\(\)@\d+\] \[([^\].]+)")
_BODY = re.compile(r"^kernel \{$", re.MULTILINE)
_DEF = re.compile(r"^\s*<([^>]*)> \$(\d+) = ")
# Local AND global stores: the #909 witnesses (L496) were a ``global store`` of a Tensor(6)
# into an f64 field element and a ``local store`` of a Tensor(1) into an f64 slot.
_STORE = re.compile(r"^\s*(?:<[^>]*> )?\$\d+ : (?:local|global) store \[\$(\d+) <- \$(\d+)\]")

# Trial von Mises stress about 280 against the 270 yield: plastic, and inside the range the
# Rate_Tangent Picard corrector converges (twice this step it stops above tol_res and the
# update reports converged = 0; see test_newton_sbar_converges_a_step_the_picard_cannot).
_DEPS = np.array([0.0015, -0.0003, 0.0002, 0.0004, -0.00025, 0.00015])


def _store_report(lines):
    """``(number of local stores, mismatched ones)`` for one kernel's IR."""
    types = {m.group(2): m.group(1) for m in map(_DEF.match, lines) if m}
    stores, bad = 0, []
    for line in lines:
        m = _STORE.match(line)
        if m:
            stores += 1
            dest, val = types.get(m.group(1), "?"), types.get(m.group(2), "?")
            if dest.startswith("*") and dest[1:] != val:
                bad.append(f"{line.strip()}  (slot {dest}, value {val})")
    return stores, bad


@pytest.fixture(scope="module", autouse=True)
def _ir_lane_runtime():
    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        **_TI_CACHE,
        cfg_optimization=False,
        advanced_optimization=False,
        print_ir=True,
    )
    yield
    gc.collect()
    ti.reset()


def _model(flag):
    elastic = ElasticIsotropic({"E": 200000.0, "nu": 0.3, "rho": 7800.0}, ti_type=ti.f64)
    zero = ZeroNucleation(ti_type=ti.f64)
    return build_gtn_uni(
        elastic,
        LinearHardening(270.0, 500.0),
        NucleationBundle(zero, zero, ti_type=ti.f64),
        q1=1.5,
        q2=1.0,
        fc=0.15,
        ff=0.25,
        flag=flag,
    )


@ti.func
def _input(model: ti.template(), data: ti.template()):
    stress = ti.Vector([data[i] for i in range(6)])
    rate = ti.Vector([data[6 + i] for i in range(6)])
    inp = model._make_input(rate, stress, data[12], data[13], 293.0, 1.0)
    inp.theta = 0.5
    return inp


@ti.kernel
def _stress_kernel(
    model: ti.template(),
    data: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    o = model.Stress_Update(_input(model, data))
    out[0] = o.VM
    out[1] = o.converged


@ti.kernel
def _substep_kernel(
    model: ti.template(),
    data: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    o, _n_used = model.Stress_Update_substepped_elem(_input(model, data), 0, 8, 2)
    out[0] = o.VM
    out[1] = o.converged


@ti.kernel
def _implicit_tangent_kernel(
    model: ti.template(),
    data: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    stress = ti.Vector([data[i] for i in range(6)])
    rate = ti.Vector([data[6 + i] for i in range(6)])
    cep = model.get_Cep_implicit(rate, stress, data[12], data[13], 293.0, 1.0)
    out[0] = cep[0, 0]
    out[1] = 1.0


@ti.kernel
def _rate_tangent_kernel(
    model: ti.template(),
    data: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    stress = ti.Vector([data[i] for i in range(6)])
    rate = ti.Vector([data[6 + i] for i in range(6)])
    cep = model.get_Cep_rate_tangent(rate, stress, data[12], data[13], 293.0, 1.0, theta=0.5)
    out[0] = cep[0, 0]
    out[1] = 1.0


@ti.func
def _scalar_pair():
    return 1.0, 2.0


@ti.func
def _vector_pair():
    return 3.0, ti.Vector([4.0, 5.0, 6.0])


@ti.kernel
def _reused_name_witness(out: ti.types.ndarray(dtype=ti.f64, ndim=1)):
    a, _ = _scalar_pair()
    b, _ = _vector_pair()  # the GTN_Uni defect: a vector stored into the scalar ``_``
    out[0] = a + b


def _compile_and_report(capfd, kernel, *args):
    """Compile and run ``kernel`` alone; report on the last IR stage printed before codegen."""
    capfd.readouterr()
    kernel(*args)
    ti.sync()
    log = capfd.readouterr()
    compiled = set(_HEAD.findall(log.err))
    assert len(compiled) == 1 and compiled.pop().startswith(kernel.__name__), compiled
    return _store_report(_BODY.split(log.out)[-1].splitlines())


def test_reused_throwaway_name_is_reported(capfd):
    stores, bad = _compile_and_report(capfd, _reused_name_witness, np.zeros(1))
    assert stores > 0
    assert len(bad) == 1 and "Tensor (3) f64" in bad[0]


@pytest.mark.parametrize(
    "flag,kernel",
    [
        ("Implicit", _stress_kernel),
        ("Implicit", _substep_kernel),
        ("Implicit", _implicit_tangent_kernel),
        ("Rate_Tangent", _stress_kernel),
        ("Rate_Tangent", _rate_tangent_kernel),
    ],
)
def test_gtn_uni_local_stores_match_slot_type(capfd, flag, kernel):
    model = _model(flag)
    data = np.r_[np.zeros(6), _DEPS, 0.0, 0.04]
    out = np.zeros(2)
    stores, bad = _compile_and_report(capfd, kernel, model, data, out)
    assert stores > 100  # the whole return map was captured, not an empty block
    assert bad == []
    # The step is plastic and the result is usable.
    assert np.isfinite(out[0]) and out[1] == 1.0
