"""Krylov solvers whose sums over the ranks stay on the device: the bits, and the host traffic.

Every rank runs the same solves twice. The first time the provider is that of the loopback context,
which sums over the host. The second time it is that of ``TorchTensorTransport(device="cpu")``, the
code path of the ``nccl`` transport with CPU tensors and gloo, on which the sums stay in fields.

* The results must be equal bit for bit: ``info``, iterations, residual norm and ``x``, also for a
  breakdown, a NaN, ``maxiter`` and residual replacement, and so must the norms of the space.
* An iteration on the device route must not use the host for data. Two solves that differ only in
  ``maxiter`` give the traffic of one iteration without that of the start: no host collective, and
  for CG and PCG one read by the host.

Each rank owns a dense block of the operator, of another size than its peers, so the ranks are
coupled by the sums alone. The rank function runs in spawned processes and is unpickled by module
name. This module holds Taichi kernels, so it has no ``from __future__ import annotations``.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

_PUBLIC_ROOT = Path(__file__).resolve().parents[2]
for _src in (
    _PUBLIC_ROOT / "libs" / "tidist" / "src",
    _PUBLIC_ROOT / "libs" / "tisolvers" / "src",
    _PUBLIC_ROOT,
):
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

from tisolvers.linear.base import PreconditionerBase

pytestmark = pytest.mark.integration

SIZES = (9, 5, 12)
"""Unknowns of each rank."""
RUN = {"timeout": 1800, "ti_init_kwargs": {"default_fp": ti.f64}}
READS = ("field_read", "to_numpy", "kernel_return")

# name: (iterations of the short and the long solve, reads and device collectives per iteration)
TRAFFIC = {
    "cg": ((2, 6), 1, 2),
    "pcg-pointwise": ((2, 6), 1, 2),
    "pcg-collective": ((2, 6), 1, 3),
    "minres": ((2, 6), 2, 2),
    "gmres": ((4, 8), None, None),
    "gmres-dgks": ((4, 8), None, None),
    "gmres-always": ((4, 8), None, None),
    "fgmres": ((4, 8), None, None),
}


@ti.data_oriented
class _Dense:
    """``y = A x`` with the dense block of this rank; no value reaches the host."""

    def __init__(self, matrix):
        self.n = matrix.shape[0]
        self.matrix = ti.field(ti.f64, shape=matrix.shape)
        self.matrix.from_numpy(matrix)

    @ti.kernel
    def apply(self, y: ti.template(), x: ti.template()):
        for i in range(self.n):
            total = ti.cast(0.0, ti.f64)
            for j in range(self.n):
                total += self.matrix[i, j] * x[j]
            y[i] = total


@ti.data_oriented
class _Weights(PreconditionerBase):
    def __init__(self, weights):
        self.weights = ti.field(ti.f64, shape=weights.shape)
        self.weights.from_numpy(weights)

    @ti.kernel
    def _scale(self, z: ti.template(), r: ti.template()):
        for i in r:
            z[i] = self.weights[i] * r[i]

    def apply(self, z, r):
        self._scale(z, r)


@ti.data_oriented
class PointwiseWeights(_Weights):
    POINTWISE_APPLY = True


@ti.data_oriented
class CollectiveWeights(_Weights):
    """The same operator, declared as the solvers see a spectral inverse."""

    COLLECTIVE_APPLY = True


def _matrices(rank):
    """An SPD, a symmetric indefinite and a nonsymmetric block of this rank."""
    n = SIZES[rank]
    rng = np.random.default_rng(40 + rank)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    values = np.linspace(1.0, 20.0 + rank, n)
    spd = (q * values) @ q.T
    indefinite = (q * np.where(np.arange(n) % 2, -values, values)) @ q.T
    skew = rng.standard_normal((n, n))
    return {
        "spd": (spd + spd.T) / 2,
        "indefinite": (indefinite + indefinite.T) / 2,
        "nonsymmetric": spd + skew - skew.T,
    }


def _gmres_backends():
    """The small solves this Taichi has."""
    from tisolvers.linear.gmres import _gmres_small_solve_backend

    try:
        return ("host", _gmres_small_solve_backend("device", ti.f64))
    except ValueError:
        return ("host",)


def _solvers(layout, space):
    """``name: (solver, operator, preconditioner)``."""
    from tisolvers.linear import CGPCGSolver, FGMRESSolver, GMRESSolver, MINRESSolver

    def cg(period=50):
        return CGPCGSolver(layout, space=space, residual_replace_period=period)

    found = {
        "cg": (cg(), "spd", None),
        "cg-replace": (cg(3), "spd", None),
        "cg-indefinite": (cg(), "indefinite", None),
        "minres": (MINRESSolver(layout, space=space), "indefinite", None),
        "fgmres": (FGMRESSolver(layout, space=space, restart=4), "nonsymmetric", None),
    }
    for kind in ("pointwise", "collective"):
        found[f"pcg-{kind}"] = (cg(), "spd", kind)
        found[f"pcg-{kind}-replace"] = (cg(3), "spd", kind)
        found[f"pcg-{kind}-indefinite"] = (cg(), "spd", f"{kind}-indefinite")
    policies = {
        "gmres": {},
        "gmres-dgks": {"reorth": True},
        "gmres-always": {"reorth": True, "reorth_policy": "always"},
    }
    for backend in _gmres_backends():
        for name, options in policies.items():
            solver = GMRESSolver(
                layout, space=space, restart=4, small_solve_backend=backend, **options
            )
            suffix = "" if backend == "host" else "-device"
            found[name + suffix] = (solver, "nonsymmetric", None)
    return found


def _attempt(call):
    """The text of the result or of the error; ``repr`` of a float tells every value apart."""
    try:
        return repr(call())
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def _space_results(space, reductions, rank, size):
    """Norms, flags and Gram products of the space; the values and the host collectives."""
    n = SIZES[rank]
    last = rank == size - 1
    rng = np.random.default_rng(7 + rank)
    x, y, bad = (ti.field(ti.f64, shape=n) for _ in range(3))
    x.from_numpy(rng.standard_normal(n))
    y.from_numpy(rng.standard_normal(n))
    values = rng.standard_normal(n)
    values[0] = np.nan if last else values[0]
    bad.from_numpy(values)
    clear, mine, theirs = (ti.field(ti.i32, shape=()) for _ in range(3))
    mine[None], theirs[None] = int(rank == 0), int(last)
    products = ti.field(ti.f64, shape=4)
    scalars = tuple(ti.field(ti.f64, shape=()) for _ in range(2))
    space.dot(x, y)  # the first call of a space also compares the ranks, over the host
    before = dict(reductions.collectives)
    out = {
        "dot": _attempt(lambda: space.dot(x, y)),
        "inf": _attempt(lambda: space.norm(x, "inf")),
        "inf nan": _attempt(lambda: space.norm(bad, "inf")),
        "checked": _attempt(lambda: space.norm_checked(x, (clear, None))),
        "checked nan": _attempt(lambda: space.norm_checked(bad, (clear, clear))),
        "second flag": _attempt(lambda: space.norm_checked(x, (clear, theirs))),
        "both flags": _attempt(lambda: space.norm_checked(x, (mine, theirs))),
        "wrong length": _attempt(lambda: space.norm_checked(x, (clear,) * (1 if last else 2))),
    }
    space.gram((x, y), (y, x), products)
    out["gram"] = products.to_numpy().tobytes()
    space.dots_into(scalars, ((x, y), (y, y)))
    out["dots_into"] = tuple(repr(s[None]) for s in scalars)
    return out, reductions.collectives["host"] - before["host"]


def _route(context):
    """Every solve and every norm with the provider of ``context``."""
    from tisolvers.linear import LayoutSpec
    from tisolvers.utils.collective import CollectiveSpace
    from tisolvers.utils.transfer_guard import TransferGuard

    rank, reductions = context.rank, context.reductions
    n = SIZES[rank]
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    space = CollectiveSpace(layout, None, reductions, dtype=ti.f64, flags=2, lanes=4)
    matrices = _matrices(rank)
    operators = {name: _Dense(matrix) for name, matrix in matrices.items()}
    weights = 1.0 / np.diag(matrices["spd"])
    flipped = np.where(np.arange(n) % 2, -weights, weights)
    preconditioners = {
        None: None,
        "pointwise": PointwiseWeights(weights),
        "collective": CollectiveWeights(weights),
        "pointwise-indefinite": PointwiseWeights(flipped),
        "collective-indefinite": CollectiveWeights(flipped),
    }
    rng = np.random.default_rng(rank)
    # Small where the indefinite weights are negative, so that the first r.z is positive.
    rhs = rng.uniform(0.5, 1.5, n) * np.where(np.arange(n) % 2, 0.1, 1.0)
    b, x = ti.field(ti.f64, shape=n), ti.field(ti.f64, shape=n)

    def solve(solver, precond, values=rhs, **controls):
        b.from_numpy(values)
        x.fill(0.0)
        before = dict(reductions.collectives)
        with TransferGuard() as guard:
            info, iterations, rnorm = solver.solve(
                b, x, precond=preconditioners[precond], **controls
            )
        return {
            "result": (int(info), int(iterations), repr(float(rnorm)), x.to_numpy().tobytes()),
            "reads": guard.total(*READS),
            "host": reductions.collectives["host"] - before["host"],
            "device": reductions.collectives["device"] - before["device"],
        }

    solves, traffic = {}, {}
    for name, (solver, operator, precond) in _solvers(layout, space).items():
        solver.set_operator(operators[operator].apply)

        def result(maxiter, values=rhs, solver=solver, precond=precond):
            found = solve(solver, precond, values, rtol=1e-10, atol=0.0, maxiter=maxiter)
            return found["result"]

        solves[name] = result(60)
        solves[name, "maxiter"] = result(2)
        if name.startswith("pcg") and name.endswith("indefinite"):
            # The breakdown falls on the last iteration that maxiter allows.
            solves[name, "last"] = result(solves[name][1])
        if name in ("cg", "pcg-pointwise", "pcg-collective"):
            broken = rhs.copy()
            broken[-1] = np.nan if rank == 0 else broken[-1]
            solves[name, "nan"] = result(60, broken)
        limits = TRAFFIC.get(name.removesuffix("-device"), (None,))[0]
        if limits is not None:
            short, long = (
                solve(solver, precond, rtol=0.0, atol=0.0, maxiter=limit) for limit in limits
            )
            steps = limits[1] - limits[0]
            traffic[name] = {
                "iterations": (short["result"][1], long["result"][1]),
                **{key: (long[key] - short[key]) / steps for key in ("reads", "host", "device")},
            }
    norms, host = _space_results(space, reductions, rank, context.size)
    return {
        "route": context.reduction_route,
        "on_device": space.on_device,
        "solves": solves,
        "traffic": traffic,
        "norms": norms,
        "host collectives of the norms": host,
    }


def rank_both_routes(ctx, store):
    import tidist

    out = {"host": _route(ctx)}
    if ctx.size == 1:
        out["device"] = _route(tidist.serial_context())
        return out
    from tidist.transport import TorchTensorTransport

    transport = TorchTensorTransport(
        ctx.rank,
        ctx.size,
        device="cpu",
        fence="stream",
        init_method="file://" + store,
        timeout=600,
    )
    try:
        out["device"] = _route(tidist.init(transport))
    finally:
        transport.close()
    return out


@pytest.fixture(scope="module", params=[1, 2, 3])
def ranks(request, tmp_path_factory):
    from tidist.testing import run_ranks

    if request.param > 1:
        pytest.importorskip("torch.distributed")
    store = str(tmp_path_factory.mktemp("store") / "store")
    return run_ranks(request.param, rank_both_routes, store, **RUN)


def test_the_second_run_reduces_on_the_device(ranks):
    several = len(ranks) > 1
    for result in ranks:
        assert result["host"]["route"] == "host" and not result["host"]["on_device"]
        assert result["device"]["route"] == ("device" if several else "host")
        assert result["device"]["on_device"] is several


def test_solves_on_the_device_have_the_bits_of_the_host_route(ranks):
    for result in ranks:
        host, device = result["host"]["solves"], result["device"]["solves"]
        assert device.keys() == host.keys()
        for name, want in host.items():
            assert device[name] == want, name
        # The cases are what their names say.
        for name in ("cg", "cg-replace", "pcg-pointwise", "pcg-collective-replace", "minres"):
            assert host[name][0] == 0, (name, host[name][:3])
        for name in ("cg-indefinite", "pcg-pointwise-indefinite", "pcg-collective-indefinite"):
            assert host[name][0] == 2, (name, host[name][:3])
        for kind in ("pointwise", "collective"):
            name = f"pcg-{kind}-indefinite"
            assert host[name][1] >= 1 and host[name, "last"][:2] == host[name][:2]
        assert host["cg", "nan"][:3] == (2, 0, "nan")
    # Every rank ends each solve alike.
    for route in ("host", "device"):
        for name, want in ranks[0][route]["solves"].items():
            assert all(r[route]["solves"][name][:3] == want[:3] for r in ranks), name


def test_norms_on_the_device_have_the_bits_and_the_errors_of_the_host_route(ranks):
    several = len(ranks) > 1
    for result in ranks:
        host, device = result["host"]["norms"], result["device"]["norms"]
        for name, want in host.items():
            assert device[name] == want, name
        assert host["inf nan"] == host["checked nan"] == "nan"
        assert host["second flag"].startswith("InvalidResidual") and "flag 1" in host["second flag"]
        assert host["both flags"].startswith("InvalidResidual") and "flag 0" in host["both flags"]
        assert "takes 2 flags" in host["wrong length"]
        assert result["device"]["host collectives of the norms"] == 0
        if several:
            assert result["host"]["host collectives of the norms"] > 0


def test_an_iteration_on_the_device_route_keeps_its_data_off_the_host(ranks):
    several = len(ranks) > 1
    for result in ranks:
        for name, found in result["device"]["traffic"].items():
            limits, reads, collectives = TRAFFIC[name.removesuffix("-device")]
            assert found["iterations"] == limits, name  # both solves ran to the end
            assert found["host"] == 0, name
            if not several:
                assert found["device"] == 0, name
            elif reads is not None:
                assert (found["reads"], found["device"]) == (reads, collectives), name
        if several:  # the counter sees the host route
            assert result["host"]["traffic"]["cg"]["host"] == 2
            assert result["host"]["traffic"]["cg"]["reads"] == 2
