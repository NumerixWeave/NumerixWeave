"""Natural-map kernels: a non-finite input is counted wherever the clip would hide it.

``ti.max`` and ``ti.min`` return the finite operand when the other is NaN, so with a NaN
residual ``phi - clip(phi - r / a0, lb, ub)`` is 0 at an active bound and finite elsewhere.
Six kernels compute this map: four of the phase sub-solver, one of the composite bulk
route and one of the fiber rupture channel.

This file needs no torch: the kernels are read from their source files, not imported from
``tifft``. ``TI_ARCH=cuda`` runs it on the GPU.
"""

# No ``from __future__ import annotations``: Taichi kernels below.

import gc
import os
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from kernel_source import load_kernels

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

DIMS = (4, 4, 4)
N = 64
BAD = 21
INV_A0 = 0.5
MU = 0.25
UB = 1.0

PHASE = ["scalar_ub", "field_ub", "both", "both_unregularised", "prox"]
KINDS = [*PHASE, "composite", "fiber"]
BAD_VALUES = {"nan": np.nan, "inf": np.inf, "-inf": -np.inf}


@pytest.fixture(scope="module")
def modules(tmp_path_factory):
    out = tmp_path_factory.mktemp("natural_map")
    return SimpleNamespace(
        phase=load_kernels(
            "Sim_managers/strategies/sub_solvers/phase_field.py",
            [
                "_finite_at",
                "_natural_map_kernel",
                "_natural_map_field_ub_kernel",
                "_natural_map_both_kernel",
                "_natural_map_prox_kernel",
            ],
            out,
        ),
        composite=load_kernels(
            "domains/composite_bulk_pf_drive.py", ["_natural_map"], out, cls="DeviceBulkResidual"
        ),
        fiber=load_kernels(
            "domains/fiber_modal_channel.py", ["_natural_map_k"], out, cls="FiberModalChannel"
        ),
    )


@pytest.fixture(params=[True, False], ids=["fast_math", "strict_math"], autouse=True)
def _runtime(request):
    # One CPU thread: the order of the sum over the nodes is then fixed.
    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        fast_math=request.param,
        cpu_max_num_threads=1,
        log_level=ti.WARN,
        **_TI_CACHE,
    )
    yield
    gc.collect()
    ti.reset()


def _field(values, shape=(N,)):
    f = ti.field(ti.f64, shape=shape)
    f.from_numpy(np.asarray(values, dtype=np.float64).reshape(shape))
    return f


def _state(**changes):
    """A converged interior state: zero residual, ``phi`` strictly inside its bounds."""
    state = {
        "phi": np.full(N, 0.5),
        "lb": np.full(N, 0.25),
        "ub": np.full(N, UB),
        "Ad": np.zeros(N),
        "rhs": np.zeros(N),
        "anchor": np.full(N, 0.5),
    }
    state.update(changes)
    return state


def _run(modules, kind, state):
    """``(max |N|, sum N^2, n_bad)`` of one kernel; the sum is None where it is not formed."""
    if kind == "composite":
        h = modules.composite.Holder()
        h.field = _field(state["Ad"] - state["rhs"], DIMS)
        h._red = ti.field(ti.f64, shape=3)
        d, lower, upper = (_field(state[k], DIMS) for k in ("phi", "lb", "ub"))
        h._natural_map(d, lower, upper, INV_A0)
        return tuple(float(v) for v in h._red.to_numpy())
    if kind == "fiber":
        h = modules.fiber.Holder()
        h.ndof = N
        h._red = ti.field(ti.f64, shape=3)
        R = _field(state["Ad"] - state["rhs"])
        h._natural_map_k(_field(state["phi"]), R, _field(state["lb"]), _field(state["ub"]), INV_A0)
        return tuple(float(v) for v in h._red.to_numpy())
    p = modules.phase
    out = _field(np.full(5, 7.0), (5,))
    head = [_field(state[k]) for k in ("phi", "lb", "Ad", "rhs")]
    if kind == "scalar_ub":
        p._natural_map_kernel(*head, INV_A0, UB, out)
    elif kind == "field_ub":
        p._natural_map_field_ub_kernel(*head, INV_A0, _field(state["ub"]), out)
    elif kind == "prox":
        p._natural_map_prox_kernel(*head, _field(state["anchor"]), MU, INV_A0, UB, out)
    else:
        p._natural_map_both_kernel(*head, _field(state["anchor"]), MU, INV_A0, UB, out)
    values = [float(v) for v in out.to_numpy()]
    if kind == "both_unregularised":
        return values[3], None, values[4]
    return tuple(values[:3])


def _at(values, value):
    out = np.array(values, dtype=np.float64)
    out[BAD] = value
    return out


@pytest.mark.parametrize("value", BAD_VALUES.values(), ids=BAD_VALUES.keys())
@pytest.mark.parametrize("where", ["at_lower_bound", "at_upper_bound", "interior"])
@pytest.mark.parametrize("kind", KINDS)
def test_one_nonfinite_residual_is_counted(modules, kind, where, value):
    phi = {"at_lower_bound": 0.25, "at_upper_bound": UB, "interior": 0.5}[where]
    state = _state(Ad=_at(np.zeros(N), value))
    state["phi"] = _at(state["phi"], phi)
    state["anchor"] = state["phi"].copy()
    assert _run(modules, kind, state)[2] == 1.0


OTHER_INPUTS = [
    *((kind, name) for kind in KINDS for name in ("phi", "lb", "rhs")),
    *((kind, "ub") for kind in ("field_ub", "composite", "fiber")),
    *((kind, "anchor") for kind in ("both_unregularised", "prox")),
]


@pytest.mark.parametrize("value", BAD_VALUES.values(), ids=BAD_VALUES.keys())
@pytest.mark.parametrize(("kind", "name"), OTHER_INPUTS)
def test_every_other_input_is_counted_as_well(modules, kind, name, value):
    state = _state()
    state[name] = _at(state[name], value)
    assert _run(modules, kind, state)[2] == 1.0


@pytest.mark.parametrize("kind", KINDS)
def test_large_finite_residuals_are_finite(modules, kind):
    """The sum of these residuals overflows; every one of them is a finite number."""
    peak, _, n_bad = _run(modules, kind, _state(Ad=np.full(N, 1.7e308)))
    assert n_bad == 0.0
    assert peak == 0.25  # pushed onto the lower bound, 0.5 -> 0.25


@pytest.mark.parametrize("kind", PHASE)
def test_an_overflowing_difference_of_finite_values_is_not_counted(modules, kind):
    state = _state(Ad=np.full(N, 1.7e308), rhs=np.full(N, -1.7e308))
    assert _run(modules, kind, state)[2] == 0.0


@ti.kernel
def _former_map(
    phi: ti.template(),
    lb: ti.template(),
    ub: ti.template(),
    Ad: ti.template(),
    rhs: ti.template(),
    anchor: ti.template(),
    mu: float,
    prox: ti.template(),
    out: ti.template(),
):
    """The map with the clip written in one expression and the signed sum as the guard."""
    out[0] = 0.0
    out[1] = 0.0
    out[2] = 0.0
    for I in ti.grouped(phi):
        r = Ad[I] - rhs[I]
        if ti.static(prox):
            r = Ad[I] - rhs[I] - mu * (phi[I] - anchor[I])
        target = ti.min(ti.max(phi[I] - r * INV_A0, lb[I]), ub[I])
        n = phi[I] - target
        ti.atomic_max(out[0], ti.abs(n))
        ti.atomic_add(out[1], n * n)
        ti.atomic_add(out[2], n)


def _former(kind, state):
    out = ti.field(ti.f64, shape=3)
    if kind in ("composite", "fiber"):
        state = {**state, "Ad": state["Ad"] - state["rhs"], "rhs": np.zeros(N)}
    fields = [_field(state[k]) for k in ("phi", "lb", "ub", "Ad", "rhs", "anchor")]
    _former_map(*fields, MU, kind in ("prox", "both_unregularised"), out)
    return tuple(float(v) for v in out.to_numpy())


def _ordinary(rng, draw):
    phi = draw(rng, 0.0, 1.0)
    return {
        "phi": phi,
        "lb": np.minimum(phi, draw(rng, 0.0, 1.0)),
        "ub": np.full(N, UB),
        "Ad": draw(rng, -2.0, 2.0),
        "rhs": draw(rng, -2.0, 2.0),
        "anchor": draw(rng, 0.0, 1.0),
    }


@pytest.mark.parametrize("kind", KINDS)
def test_ordinary_results_are_bitwise_unchanged(modules, kind):
    rng = np.random.default_rng(20261223)
    # Multiples of 2^-10: every product and partial sum is exact, so the sum has the same
    # bits in any order of the nodes, on the GPU as well.
    exact = _ordinary(rng, lambda g, a, b: g.integers(int(a * 1024), int(b * 1024), N) / 1024.0)
    peak, sumsq, n_bad = _run(modules, kind, exact)
    want = _former(kind, exact)
    assert peak == want[0] and n_bad == 0.0
    assert sumsq is None or sumsq == want[1]

    general = _ordinary(rng, lambda g, a, b: g.uniform(a, b, N))
    peak, sumsq, n_bad = _run(modules, kind, general)
    want = _former(kind, general)
    assert peak == want[0] and n_bad == 0.0
    cfg = ti.lang.impl.current_cfg()
    if sumsq is not None and cfg.arch != ti.cuda and not cfg.fast_math:
        assert sumsq == want[1]
    elif sumsq is not None:
        # The order of a GPU sum, and of a vectorised fast-math sum, is not fixed.
        assert sumsq == pytest.approx(want[1], rel=1e-14, abs=0.0)
