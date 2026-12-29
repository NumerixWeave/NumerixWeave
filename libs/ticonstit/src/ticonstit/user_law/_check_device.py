"""Device checks of one ``hardening/1`` or ``local_residual/1`` item, run in a process of
their own.

``python -m ticonstit.user_law._check_device JOB.json`` is started by
:mod:`ticonstit.user_law.check`, once with ``default_fp`` f64 and once with f32. It ends when
its standard input closes, so it does not outlive the check. The f64 run
makes every check; both write the arrays that the parent compares between the two. A crash
of the compiler or an endless loop therefore ends the child, not the check.

Every input is drawn from a fixed seed and from the reference file, never from a device
result, so both processes evaluate the same points.
"""

import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import taichi as ti

from . import packages
from .contract import STATUS_CONVERGED, STATUS_NAMES
from .device import LawInput, vec6
from .target_package import in_range

_ARRAY1 = ti.types.ndarray(dtype=ti.f64, ndim=1)
_ARRAY2 = ti.types.ndarray(dtype=ti.f64, ndim=2)

# Limits. Values are compared as |a - b| <= rtol (scale + max(|a|, |b|)).
RTOL_VALUE = 1e-10  # reference values hold 1e-12; the rest is room for pow and exp
RTOL_DERIVATIVE = 1e-6  # what central differences in f64 resolve
RTOL_ROTATION = 1e-10  # the return map stops at 1e-12 of the stress, over a few steps
RTOL_PRECISION = 1e-12  # the same f64 operations; a constant rounded to f32 is off by 1e-8

SEED = 20261224
N_RANDOM = 10_000  # random inputs, and the size of every batch of points
MIN_RESOLVED = 0.8  # share of difference points that must be usable; fewer proves little
MIN_COUNTED = 0.2  # share of the points that round-off must leave for that count
N_SLOPE_POINTS = 400  # points per reference case where dR is compared with differences
N_SLOPE_ROWS = 300  # random parameter sets for the same comparison, with this many points each
N_ROW_POINTS = 40
N_HALVINGS = 14  # step sizes of one difference
N_NOISE = 16  # samples of the round-off of R at one point, in each range of the step
N_GRID = 10_000  # points of the grid on which R must rise
N_GRID_ROWS = 60  # random parameter sets on that grid, besides the reference cases
N_REFINE = 4096  # divisions of an interval in which R does not rise as dR says
MAX_SUSPECTS = 20  # such intervals per parameter set; the worst are divided
G_OVER_YIELD = 400.0  # shear modulus over yield radius, as in structural steel
NU = 0.3
RHO = 1000.0  # enters no result of these checks
PATH_STEPS = 6
N_TANGENT = N_RANDOM // 25  # each needs 25 evaluations: the point, and +-h, +-h/2 in 6 components
# Step of the tangent differences over the yield strain: the truncation error falls with its
# square, and the solver tolerance of 1e-12 of the stress is divided by it.
TANGENT_STEP = 1e-3
# Backstresses of the full update: C over the yield radius, and gamma. One saturates within
# the paths, one hardly bends.
BACKSTRESSES = ((60.0, 200.0), (2.0, 10.0))


def relative_error(a, b, scale):
    """The smallest rtol for which ``|a - b| <= rtol (scale + max(|a|, |b|))``, per entry;
    infinite where a value is not finite."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(invalid="ignore", over="ignore"):
        error = np.abs(a - b) / (scale + np.maximum(np.abs(a), np.abs(b)))
    return np.where(np.isfinite(error), error, np.inf)


@ti.data_oriented
class _RadiusPoints:
    """Evaluates the item's ``radius`` alone."""

    def __init__(self, radius, n_radius):
        self.radius = radius
        self.n_radius = n_radius

    @ti.kernel
    def _evaluate(
        self,
        p: ti.types.ndarray(dtype=ti.f64, ndim=1),
        rows: ti.types.ndarray(dtype=ti.f64, ndim=2),
        out: ti.types.ndarray(dtype=ti.f64, ndim=2),
    ):
        for i in range(p.shape[0]):
            row = ti.Vector.zero(ti.f64, self.n_radius)
            for j in ti.static(range(self.n_radius)):
                row[j] = rows[i, j]
            R, dR = self.radius.radius(p[i], row)
            out[i, 0] = R
            out[i, 1] = dR

    def __call__(self, p, rows):
        p = np.ascontiguousarray(p, dtype=np.float64).ravel()
        rows = np.ascontiguousarray(np.broadcast_to(rows, (p.size, self.n_radius)), np.float64)
        out = np.zeros((p.size, 2))
        self._evaluate(p, rows, out)
        return out[:, 0], out[:, 1]


class Report:
    def __init__(self):
        self.rows = []

    def limit(self, check, value, limit, detail=""):
        """A measured error that must not exceed ``limit``."""
        value = float(value)
        self.rows.append(
            {"check": check, "value": f"{value:.1e}", "limit": f"{limit:.0e}",
             "ok": value <= limit, "detail": "" if value <= limit else detail}
        )  # fmt: skip

    def state(self, check, value, ok, limit="", detail=""):
        self.rows.append(
            {"check": check, "value": value, "limit": limit, "ok": bool(ok), "detail": detail}
        )


class Inputs:
    """The seeded inputs of one item."""

    def __init__(self, item, reference):
        self.item = item
        self.names = [p["name"] for p in item["parameters"]]
        self.p_max = float(item["p_max"])
        self.cases = reference["cases"]
        self.rows = np.array([[c["parameters"][n] for n in self.names] for c in self.cases], float)
        self.rng = np.random.default_rng(SEED)

    def reference_radius(self, case, p):
        """``R`` interpolated in the reference table; sets the scale of the inputs."""
        return np.interp(p, self.cases[case]["p"], self.cases[case]["R"])

    def slope_points(self, case):
        """Random points between the reference points, more of them where those are denser."""
        p = np.asarray(self.cases[case]["p"], float)
        k = np.arange(N_SLOPE_POINTS) % (p.size - 1)
        return p[k] + self.rng.uniform(0.05, 0.95, k.size) * (p[k + 1] - p[k])

    def _parameter(self, parameter, column):
        """Random values of one parameter: over a closed range evenly, otherwise around the
        reference values by up to two decades; some on the ends that belong to the range."""
        rng, n = self.rng, N_RANDOM
        lo, hi = parameter.get("min"), parameter.get("max")
        base = rng.choice(self.rows[:, column], n)
        factor = 10.0 ** rng.uniform(-2.0, 2.0, n)
        if lo is not None:
            distances = self.rows[:, column] - lo
            distance = distances[distances > 0.0]
            fallback = distance.max() if distance.size else 1.0 + abs(lo)
            values = lo + np.where(base > lo, base - lo, fallback) * factor
        elif hi is not None:
            values = hi - np.where(base < hi, hi - base, 1.0 + abs(hi)) * factor
        else:
            values = base * factor
        if lo is not None and hi is not None:
            even = rng.uniform(lo, hi, n)
            values = np.where((rng.random(n) < 0.5) | (values > hi), even, values)
        for end in (lo, hi):
            if end is not None and in_range(parameter, end):
                values[rng.random(n) < 0.02] = end
        inside = np.array([in_range(parameter, v) for v in values])
        return np.where(inside, values, base)

    def random_rows(self):
        columns = [self._parameter(p, j) for j, p in enumerate(self.item["parameters"])]
        rows = np.stack(columns, axis=1)
        broken = np.zeros(N_RANDOM, dtype=bool)
        for a, b in self.item["less_than"]:
            broken |= ~(rows[:, self.names.index(a)] < rows[:, self.names.index(b)])
        rows[broken] = self.rows[self.rng.integers(len(self.rows), size=int(broken.sum()))]
        return rows

    def random_strains(self):
        """``p`` over the whole range, both ends included."""
        n = N_RANDOM
        u = self.rng.random(n)
        p = np.where(u < 0.5, self.rng.uniform(0.0, 1.0, n), 10.0 ** self.rng.uniform(-10, 0, n))
        p[u < 0.02] = 0.0
        p[u > 0.98] = 1.0
        return p * self.p_max


def _shear_modulus(radius, p_max):
    """``G`` for a yield radius, raised when needed so that the steps of a path, a few yield
    strains each, stay far below ``p_max``."""
    return radius * max(G_OVER_YIELD, 100.0 / p_max)


def _directions(rng, shape):
    """Random symmetric tensors of unit norm, tensorial shear."""
    v = rng.normal(size=(*shape, 6))
    return v / np.sqrt(np.sum(v * v * [1, 1, 1, 2, 2, 2], axis=-1, keepdims=True))


class _Points:
    """A batch of ``N_RANDOM`` points of the item with ``n_back`` backstresses, whose rows
    are set directly from arrays."""

    def __init__(self, spec, row, n_back):
        from .driver import MaterialPoints

        params = dict(zip([p["name"] for p in spec.item["parameters"]], row, strict=True))
        params["backstress"] = [{"C": c, "gamma": g} for c, g in BACKSTRESSES[:n_back]]
        resolved = spec.resolve({"E": 1.0, "nu": NU}, {"rho": RHO}, params)
        self.n_back = n_back
        self.points = MaterialPoints([resolved] * N_RANDOM, spec)

    def start(self, rows, G, unit, p, sigma=None, back=None):
        """Material rows, elastic moduli and committed values of every point. ``unit`` is the
        yield radius that scales the backstress moduli."""
        K = 2.0 * G * (1.0 + NU) / (3.0 * (1.0 - 2.0 * NU))
        law_rows = [rows]
        for c, g in BACKSTRESSES[: self.n_back]:
            law_rows.append(np.stack([c * unit, np.full(N_RANDOM, g)], axis=1))
        self.points.elastic_rows.from_numpy(np.ascontiguousarray(np.stack([K, G], axis=1)))
        self.points.law_rows.from_numpy(np.ascontiguousarray(np.hstack(law_rows)))
        state = np.zeros((N_RANDOM, 1 + 6 * self.n_back))
        state[:, 0] = p
        if back is not None:
            state[:, 1:] = back
        self.points.set_state(np.zeros((N_RANDOM, 6)) if sigma is None else sigma, state)


def _failures(result) -> str:
    """Statuses other than converged, with their number."""
    codes, counts = np.unique(result.status[result.status != STATUS_CONVERGED], return_counts=True)
    return ", ".join(f"{n} {STATUS_NAMES[int(c)]}" for c, n in zip(codes, counts, strict=True))


def check_reference(inputs, evaluate, report):
    worst = {"R": (0.0, ""), "dR": (0.0, "")}
    for c, case in enumerate(inputs.cases):
        values = dict(zip(("R", "dR"), evaluate(case["p"], inputs.rows[c]), strict=True))
        for name, got in values.items():
            error = relative_error(got, case[name], case["R"][0])
            i = int(np.argmax(error))
            if error[i] >= worst[name][0]:
                detail = f"cases[{c}], p[{i}]: file {case[name][i]!r}, device {float(got[i])!r}"
                worst[name] = (error[i], detail)
    for name, (error, detail) in worst.items():
        report.limit(f"{name} against the reference file", error, RTOL_VALUE, detail)


def _differences(evaluate, p, rows, p_max, scale, dR):
    """Fourth-order central differences of ``R`` at every point: slope, whether it can be
    used, and whether round-off alone rules the point out.

    At each point the step is halved several times. The error at one step is estimated from
    the change since the step before and from all smaller steps, which must agree apart from
    round-off: beside a kink a few large steps can agree by chance, smaller ones then differ.
    The step with the smallest estimate counts, and a point where even that is not small is
    not used. Beside a small kink all steps can agree on a mean of two slopes; there the
    slopes of the two sides differ at every step, which rules the point out too.

    The round-off of ``R`` is measured, since a radius formed from large cancelling terms
    carries far more than a few ulps of itself. It shows in fourth differences over small
    steps, of which single ones are often 0 by chance. The largest of ``N_NOISE`` is taken in
    each of several ranges of the step, and the smallest of these: round-off is the same in
    all ranges, the part of a kink grows with the step. A point so close to 0 or
    ``p_max`` that round-off exceeds the limit at the largest step that fits says nothing
    about the law."""
    largest = np.minimum(p, p_max - p) / 8.0  # p +- 2h stays well inside the range
    middle, sides = evaluate(p, rows)[0], np.full(p.size, np.inf)
    ranges = np.zeros((4, p.size))
    for i, k in enumerate(np.linspace(0.5 * N_HALVINGS, N_HALVINGS, 4 * N_NOISE)):
        h = largest * 2.0**-k
        r = [evaluate(p + s * h, rows)[0] for s in (-2, -1, 1, 2)]
        fourth = np.abs(r[0] - 4.0 * (r[1] + r[2]) + 6.0 * middle + r[3])
        ranges[i // N_NOISE] = np.fmax(ranges[i // N_NOISE], fourth)
    round_off = np.maximum(ranges.min(axis=0), 4.0 * np.finfo(float).eps * np.abs(middle))
    slopes, noise = [], []
    for k in range(N_HALVINGS):
        h = largest * 2.0**-k
        r = [evaluate(p + s * h, rows)[0] for s in (-2, -1, 1, 2)]
        slopes.append((8.0 * (r[2] - r[1]) - (r[3] - r[0])) / (12.0 * h))
        noise.append(round_off / h)
        right = (4.0 * r[2] - r[3] - 3.0 * middle) / (2.0 * h)
        left = (3.0 * middle - 4.0 * r[1] + r[0]) / (2.0 * h)
        sides = np.fmin(sides, np.abs(right - left))
    best, estimate = np.zeros(p.size), np.full(p.size, np.inf)
    for k in range(1, N_HALVINGS - 1):
        error = np.abs(slopes[k] - slopes[k - 1])
        for j in range(k + 1, N_HALVINGS):
            error = np.maximum(error, np.abs(slopes[j] - slopes[k]) - 2.0 * noise[j])
        error = error + noise[k]
        better = error < estimate
        best, estimate = np.where(better, slopes[k], best), np.where(better, error, estimate)
    limit = 0.2 * RTOL_DERIVATIVE * (scale + np.abs(best))
    kink = (relative_error(dR, best, scale) > RTOL_DERIVATIVE) & (sides > limit)
    usable = (estimate <= limit) & ~kink
    hopeless = ~usable & (noise[0] > 0.2 * RTOL_DERIVATIVE * (scale + np.abs(dR)))
    return best, usable, hopeless


def _slope_errors(evaluate, p, rows, p_max, scale):
    """``dR``, the differences, the error between them (0 where the point cannot be used),
    and the masks of :func:`_differences`."""
    _, dR = evaluate(p, rows)
    with np.errstate(all="ignore"):
        best, usable, hopeless = _differences(evaluate, p, rows, p_max, scale, dR)
        error = np.where(usable, relative_error(dR, best, scale), 0.0)
    return dR, best, error, usable, hopeless


def _slope_row(check, advice, evaluate, p, rows, p_max, scale, where, report):
    dR, best, error, usable, hopeless = _slope_errors(evaluate, p, rows, p_max, scale)
    # A step in the last digits of a mathematics function, or a kink very close by, can still
    # spoil a single point. A wrong dR is wrong beside it too.
    bad = np.flatnonzero(error > RTOL_DERIVATIVE)
    confirmed = np.zeros(bad.size, dtype=int)
    for shift in (-3e-3, -1e-3, 1e-3, 3e-3):
        beside = p[bad] + shift * np.minimum(p[bad], p_max - p[bad])
        found = _slope_errors(evaluate, beside, rows[bad], p_max, scale[bad])[2]
        confirmed += found > RTOL_DERIVATIVE
    single = bad[confirmed < 2]
    error[single], usable[single] = 0.0, False
    i = int(np.argmax(error))
    detail = f"{where(i)}, p = {p[i]:.6g}: dR = {dR[i]:.9g}, differences {best[i]:.9g}"
    report.limit(check, error[i], RTOL_DERIVATIVE, detail)
    total, resolved = int((~hopeless).sum()), int(usable.sum())
    if resolved < MIN_RESOLVED * total or total < MIN_COUNTED * p.size:
        left = np.flatnonzero(~usable)
        detail = (
            f"{hopeless.sum()} of {p.size} points are too close to 0 or p_max for a difference "
            f"in f64, {total - resolved} more are at kinks or noise of R; the first is "
            f"{where(left[0])}, p = {p[left[0]]:.6g}. {advice}"
        )
        report.state("  points that differences resolve", f"{resolved} of {total}", False,
                     f"{MIN_RESOLVED:.0%}", detail)  # fmt: skip


def check_slope(inputs, evaluate, report):
    """``dR`` against differences of ``R``: for the reference parameters at points between
    the reference points, and for random parameters at points over the whole range."""
    cases = range(len(inputs.cases))
    p = np.concatenate([inputs.slope_points(c) for c in cases])
    case = np.repeat(cases, N_SLOPE_POINTS)
    scale = np.array([c["R"][0] for c in inputs.cases])[case]
    _slope_row(
        "dR against differences of R",
        "Choose the reference points p so that most lie where R changes, not far below that.",
        evaluate, p, inputs.rows[case], inputs.p_max, scale, lambda i: f"cases[{case[i]}]", report,
    )  # fmt: skip
    rng = np.random.default_rng(SEED + 6)
    chosen = np.repeat(inputs.random_rows()[:N_SLOPE_ROWS], N_ROW_POINTS, axis=0)
    u = rng.random(len(chosen))
    p = np.where(u < 0.5, rng.uniform(0.0, 1.0, u.size), 10.0 ** rng.uniform(-8.0, 0.0, u.size))
    scale = np.abs(evaluate(np.zeros(len(chosen)), chosen)[0])

    def where(i):
        return ", ".join(f"{n} = {v:.6g}" for n, v in zip(inputs.names, chosen[i], strict=True))

    _slope_row(
        f"dR against differences, {N_SLOPE_ROWS} random parameters",
        "Narrow the ranges of the parameters to those the law is meant for.",
        evaluate, p * inputs.p_max, chosen, inputs.p_max, scale, where, report,
    )  # fmt: skip


def _grid(p_max):
    """Sorted points from 0 to ``p_max``: even ones, and ones that crowd towards both ends."""
    n = N_GRID // 5
    towards = p_max * np.geomspace(1e-12, 1.0, 2 * n)
    even = np.linspace(0.0, p_max, N_GRID - 3 * n)
    p = np.unique(np.concatenate([even, towards, p_max - towards[::2]]))
    return p[(p >= 0.0) & (p <= p_max)]


def _rise_faults(p, R, dR, low, high):
    """Where ``R`` falls, and where its rise lies outside ``[low, high]``, the bounds that
    ``dR`` gives; both beyond the round-off of ``R``."""
    rise, noise = np.diff(R), RTOL_VALUE * np.maximum(np.abs(R[:-1]), np.abs(R[1:]))
    slack = noise + RTOL_DERIVATIVE * high
    return rise < -noise, np.maximum(low - slack - rise, rise - high - slack)


def check_rise(inputs, evaluate, report):
    """``R`` on a dense grid must never fall, and must rise by the integral of ``dR``.

    Between two neighbours the integral lies between the smaller and the larger ``dR`` times
    the distance, unless ``dR`` peaks between them. Intervals outside these bounds are
    therefore divided ``N_REFINE`` times and judged by the sums of the bounds, which a jump
    of ``R`` or a wrong ``dR`` still violates."""
    grid = _grid(inputs.p_max)
    rows = np.concatenate([inputs.rows, inputs.random_rows()[-N_GRID_ROWS:]])
    falls, jumps, first = 0, 0, ""
    for index, row in enumerate(rows):
        R, dR = evaluate(grid, row)
        if not (np.isfinite(R).all() and np.isfinite(dR).all()):
            continue  # reported with the random inputs
        step = np.diff(grid)
        low, high = np.minimum(dR[:-1], dR[1:]) * step, np.maximum(dR[:-1], dR[1:]) * step
        fall, excess = _rise_faults(grid, R, dR, low, high)
        found = [(int(i), "falls") for i in np.flatnonzero(fall)[:1]]
        falls += int(fall.any())
        suspects = np.flatnonzero((excess > 0.0) & ~fall)
        suspects = suspects[np.argsort(-excess[suspects])][:MAX_SUSPECTS]
        for i in suspects:
            q = np.linspace(grid[i], grid[i + 1], N_REFINE + 1)
            r, d = evaluate(q, row)
            lower = (np.minimum(d[:-1], d[1:]) * np.diff(q)).sum()
            upper = (np.maximum(d[:-1], d[1:]) * np.diff(q)).sum()
            _, left = _rise_faults(q[[0, -1]], r[[0, -1]], d[[0, -1]],
                                   np.array([lower]), np.array([upper]))  # fmt: skip
            if left[0] > 0.0:
                jumps += 1
                found.append((int(i), "does not rise as dR says"))
                break
        if found and not first:
            i, what = found[0]
            source = f"cases[{index}]" if index < len(inputs.rows) else "random parameters"
            values = ", ".join(f"{n} = {v:.6g}" for n, v in zip(inputs.names, row, strict=True))
            first = (
                f"{source} {values}: R {what} between p = {grid[i]:.9g} and {grid[i + 1]:.9g}: "
                f"R = {R[i]:.9g} and {R[i + 1]:.9g}, dR = {dR[i]:.6g} and {dR[i + 1]:.6g}"
            )
    report.state(
        f"R never falls and rises as dR, {len(grid)} points",
        f"{falls + jumps} bad",
        falls + jumps == 0,
        "0",
        first,
    )


def check_random_radius(inputs, p, rows, R, dR, report):
    good = np.isfinite(R) & np.isfinite(dR) & (R > 0.0) & (dR >= 0.0)
    detail = ""
    if not good.all():
        i = int(np.argmin(good))
        values = ", ".join(f"{n} = {v:.6g}" for n, v in zip(inputs.names, rows[i], strict=True))
        detail = f"p = {p[i]:.6g}, {values}: R = {R[i]:.6g}, dR = {dR[i]:.6g}"
    report.state(f"R > 0, dR >= 0, finite, {N_RANDOM} random inputs",
                 f"{int((~good).sum())} bad", good.all(), "0", detail)  # fmt: skip


def check_random_update(inputs, batch, p, rows, R, report):
    """One step from random plastic states with random strain increments."""
    rng = np.random.default_rng(SEED + 1)
    usable = np.isfinite(R) & (R > 0.0)
    R = np.where(usable, R, 1.0)
    G = _shear_modulus(R, inputs.p_max)
    yield_strain = R / (3.0 * G)
    back = []
    for c, g in BACKSTRESSES:
        v = _directions(rng, (N_RANDOM,))
        v[:, :3] -= v[:, :3].mean(axis=1, keepdims=True)
        back.append(v * (0.6 * c / g * rng.random(N_RANDOM) * R)[:, None])
    sigma = _directions(rng, (N_RANDOM,)) * (0.5 * R * rng.random(N_RANDOM))[:, None]
    sigma += back[0] + back[1]
    size = yield_strain * 10.0 ** rng.uniform(-2.0, 0.7, N_RANDOM)
    d_eps = _directions(rng, (N_RANDOM,)) * size[:, None]
    # A step reaches at most a few yield strains, 1/300 of p_max each, beyond p.
    p = np.minimum(p, 0.9 * inputs.p_max)
    batch.start(rows, G, R, p, sigma, np.hstack(back))
    for tangent in (False, True):
        result = batch.points.evaluate(d_eps, tangent=tangent)
        finite = np.isfinite(result.sigma).all() and np.isfinite(result.state).all()
        if tangent:
            finite = finite and np.isfinite(result.tangent).all()
        bad = int(((result.status != STATUS_CONVERGED) & usable).sum())
        name = "tangent" if tangent else "update"
        report.state(f"{name} from {N_RANDOM} random states", f"{bad} bad", bad == 0 and finite,
                     "0", _failures(result) or ("" if finite else "nonfinite"))  # fmt: skip


def _path(inputs, seed, n_points):
    """Start values and increments of ``n_points`` independent turning paths: the reference
    parameters in turn, a start ``p`` anywhere below half of ``p_max``."""
    rng = np.random.default_rng(seed)
    case = np.arange(n_points) % len(inputs.cases)
    p = 0.5 * inputs.p_max * 10.0 ** rng.uniform(-8.0, 0.0, n_points)
    p[: len(inputs.cases)] = 0.0
    unit = np.array([inputs.reference_radius(c, v) for c, v in zip(case, p, strict=True)])
    G = _shear_modulus(unit, inputs.p_max)
    turn = _directions(rng, (PATH_STEPS, n_points))
    for k in range(1, PATH_STEPS):
        turn[k] = 0.6 * turn[k - 1] + 0.8 * turn[k]
    d_eps = turn * (unit / (3.0 * G) * rng.uniform(0.5, 3.0, (PATH_STEPS, n_points)))[..., None]
    return inputs.rows[case], G, unit, p, d_eps


def check_tangent(inputs, batch, report, label):
    """The tangent of the last step of a path against central differences of its stress,
    with Richardson extrapolation from two steps, whose difference estimates the error."""
    rows, G, unit, p, d_eps = _path(inputs, SEED + 2, N_TANGENT)
    copies = N_RANDOM // N_TANGENT
    batch.start(*(np.repeat(v, copies, axis=0) for v in (rows, G, unit, p)))
    for step in d_eps[:-1]:  # the same kernel throughout, so that only one is compiled
        result = batch.points.step(np.repeat(step, copies, axis=0), tangent=True)
        if not result.accepted:
            report.state(label, "path failed", False, "", _failures(result))
            return
    h = TANGENT_STEP * unit / (3.0 * G)
    d = np.repeat(d_eps[-1][:, None], copies, axis=1)
    for j in range(6):
        for k, factor in enumerate((1.0, -1.0, 0.5, -0.5)):
            d[:, 1 + 4 * j + k, j] += factor * h
    result = batch.points.evaluate(d.reshape(-1, 6), tangent=True)
    if not result.accepted:
        report.state(label, "step failed", False, "", _failures(result))
        return
    sigma = result.sigma.reshape(N_TANGENT, copies, 6)
    C = result.tangent.reshape(N_TANGENT, copies, 6, 6)[:, 0]
    plastic = result.delta_p.reshape(N_TANGENT, copies) > 0.0
    full, half = (
        np.stack(
            [(sigma[:, i + 4 * j] - sigma[:, i + 1 + 4 * j]) / (2.0 * s * h)[:, None]
             for j in range(6)], axis=2)
        for i, s in ((1, 1.0), (3, 0.5))
    )  # fmt: skip
    slope = (4.0 * half - full) / 3.0
    scale = G[:, None, None]
    estimate = relative_error(slope, half, scale).max(axis=(1, 2))
    usable = plastic.all(axis=1) & (estimate <= 0.5 * RTOL_DERIVATIVE)
    error = np.where(usable, relative_error(C, slope, scale).max(axis=(1, 2)), 0.0)
    i = int(np.argmax(error))
    report.limit(label, error[i], RTOL_DERIVATIVE, f"path {i}, start p = {p[i]:.6g}")
    # Steps that stay elastic or cross the switch say nothing about the law.
    n_plastic = int(plastic.all(axis=1).sum())
    if usable.sum() < MIN_RESOLVED * n_plastic or n_plastic < N_TANGENT // 4:
        report.state("  points that differences resolve", f"{int(usable.sum())} of {n_plastic} "
                     f"plastic, {N_TANGENT} paths", False, f"{MIN_RESOLVED:.0%}")  # fmt: skip


def _to_matrix(v):
    return v[..., [0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(*v.shape[:-1], 3, 3)


def _rotate(v, Q):
    m = np.einsum("...ij,...jk,...lk->...il", Q, _to_matrix(v), Q)
    return m[..., [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]


def check_rotation(inputs, batch, report):
    """The second half of the batch follows the paths of the first half, rotated."""
    half = N_RANDOM // 2
    rows, G, unit, p, d_eps = _path(inputs, SEED + 3, half)
    rng = np.random.default_rng(SEED + 4)
    Q, _ = np.linalg.qr(rng.normal(size=(half, 3, 3)))
    Q *= np.sign(np.linalg.det(Q))[:, None, None]
    batch.start(*(np.concatenate([v, v]) for v in (rows, G, unit, p)))
    for step in d_eps:
        result = batch.points.step(np.concatenate([step, _rotate(step, Q)]))
        if not result.accepted:
            report.state("rotated input", "path failed", False, "", _failures(result))
            return
    error = relative_error(result.state[half:, :1], result.state[:half, :1], 1.0).max()
    tensors = [result.sigma, *np.split(result.state[:, 1:], batch.n_back, axis=1)]
    for v in tensors:
        turned = _rotate(v[:half], Q)
        error = max(error, relative_error(v[half:], turned, unit[:, None]).max())
    report.limit("rotated input gives rotated stress and state", error, RTOL_ROTATION)


def compared_path(inputs, batch):
    """Stress, ``p`` and tangent at the end of a path without backstresses, for the
    comparison of the precisions."""
    rows, G, unit, p, d_eps = _path(inputs, SEED + 5, N_RANDOM)
    batch.start(rows, G, unit, p)
    for step in d_eps:
        result = batch.points.step(step, tangent=True)
    return {
        "sigma": result.sigma / unit[:, None],
        "p": result.state,
        "C": result.tangent.reshape(N_RANDOM, 36) / G[:, None],
    }


# local_residual/1


@ti.data_oriented
class _ResidualPoints:
    """Kernels on batches of points of one ``local_residual/1`` law, every input an array."""

    def __init__(self, law):
        self.law = law
        self.n = law.n
        self.S = law.state_size
        self.L = law.law_row_size

    @ti.func
    def _inputs(
        self,
        i,
        sn: ti.template(),
        de: ti.template(),
        s: ti.template(),
        el: ti.template(),
        row: ti.template(),
    ):
        a = vec6(ti.f64(0.0))
        b = vec6(ti.f64(0.0))
        for k in ti.static(range(6)):
            a[k] = sn[i, k]
            b[k] = de[i, k]
        state = ti.Vector.zero(ti.f64, self.S)
        for k in ti.static(range(self.S)):
            state[k] = s[i, k]
        elastic = ti.Vector([el[i, 0], el[i, 1]])
        law_row = ti.Vector.zero(ti.f64, self.L)
        for k in ti.static(range(self.L)):
            law_row[k] = row[i, k]
        return a, b, state, elastic, law_row

    @ti.kernel
    def _update(self, sn: _ARRAY2, de: _ARRAY2, dt: _ARRAY1, s: _ARRAY2, el: _ARRAY2,
                row: _ARRAY2, out: _ARRAY2):  # fmt: skip
        for i in range(sn.shape[0]):
            a, b, state, elastic, law_row = self._inputs(i, sn, de, s, el, row)
            _sigma, active = self.law.device.trial(a, b, dt[i], state, elastic, law_row)
            inp = LawInput(sigma_n=a, d_eps=b, dt=dt[i])
            res, state_out, C = self.law.update_with_tangent(inp, state, elastic, law_row)
            S = ti.static(self.S)
            for k in ti.static(range(6)):
                out[i, k] = res.sigma[k]
            for k in ti.static(range(S)):
                out[i, 6 + k] = state_out[k]
            out[i, 6 + S] = ti.cast(res.status, ti.f64)
            out[i, 7 + S] = ti.cast(active, ti.f64)
            for r in ti.static(range(6)):
                for c in ti.static(range(6)):
                    out[i, 8 + S + 6 * r + c] = C[r, c]

    @ti.kernel
    def _solve(self, sn: _ARRAY2, de: _ARRAY2, dt: _ARRAY1, s: _ARRAY2, el: _ARRAY2,
               row: _ARRAY2, out: _ARRAY2):  # fmt: skip
        for i in range(sn.shape[0]):
            a, b, state, elastic, law_row = self._inputs(i, sn, de, s, el, row)
            n = ti.static(self.n)
            guess = self.law.device.guess(a, b, dt[i], state, elastic, law_row)
            lo, hi = self.law.device.bounds(a, b, dt[i], state, elastic, law_row)
            x, status, active = self.law.solve_point(a, b, dt[i], state, elastic, law_row)
            for k in ti.static(range(n)):
                out[i, k] = x[k]
                out[i, n + k] = guess[k]
                out[i, 2 * n + k] = lo[k]
                out[i, 3 * n + k] = hi[k]
            out[i, 4 * n] = ti.cast(status, ti.f64)
            out[i, 4 * n + 1] = ti.cast(active, ti.f64)

    @ti.kernel
    def _parts(self, x: _ARRAY2, sn: _ARRAY2, de: _ARRAY2, dt: _ARRAY1, s: _ARRAY2,
               el: _ARRAY2, row: _ARRAY2, out: _ARRAY2):  # fmt: skip
        for i in range(sn.shape[0]):
            a, b, state, elastic, law_row = self._inputs(i, sn, de, s, el, row)
            n = ti.static(self.n)
            xi = ti.Vector.zero(ti.f64, n)
            for k in ti.static(range(n)):
                xi[k] = x[i, k]
            r = self.law.device.residual(xi, a, b, dt[i], state, elastic, law_row)
            J = self.law.device.jacobian(xi, a, b, dt[i], state, elastic, law_row)
            sigma, _s, _dp, _dep, _st = self.law.device.finish(
                xi, a, b, dt[i], state, elastic, law_row
            )
            r_eps, s_x, s_eps = self.law.device.tangent_parts(
                xi, a, b, dt[i], state, elastic, law_row
            )
            for k in ti.static(range(n)):
                out[i, k] = r[k]
                for j in ti.static(range(n)):
                    out[i, n + n * k + j] = J[k, j]
                for c in ti.static(range(6)):
                    out[i, n + n * n + 6 * k + c] = r_eps[k, c]
            base = ti.static(n + n * n + 6 * n)
            for k in ti.static(range(6)):
                out[i, base + k] = sigma[k]
                for j in ti.static(range(n)):
                    out[i, base + 6 + n * k + j] = s_x[k, j]
                for c in ti.static(range(6)):
                    out[i, base + 6 + 6 * n + 6 * k + c] = s_eps[k, c]

    def _columns(self, *arrays):
        return [np.ascontiguousarray(a, dtype=np.float64) for a in arrays]

    def update(self, sn, de, dt, s, el, row):
        """``(sigma, state, status, active, C)`` per point."""
        args = self._columns(sn, de, dt, s, el, row)
        out = np.zeros((len(sn), 44 + self.S))
        self._update(*args, out)
        S = self.S
        return (out[:, :6], out[:, 6 : 6 + S], out[:, 6 + S].astype(int),
                out[:, 7 + S].astype(int), out[:, 8 + S :].reshape(-1, 6, 6))  # fmt: skip

    def solve(self, sn, de, dt, s, el, row):
        """``(x, guess, lo, hi, status, active)`` per point."""
        n = self.n
        out = np.zeros((len(sn), 4 * n + 2))
        self._solve(*self._columns(sn, de, dt, s, el, row), out)
        x, guess, lo, hi = (out[:, k * n : (k + 1) * n] for k in range(4))
        return x, guess, lo, hi, out[:, 4 * n].astype(int), out[:, 4 * n + 1].astype(int)

    def parts(self, x, sn, de, dt, s, el, row):
        """``r, J, r_eps, sigma, s_x, s_eps`` of the device class at ``x`` per point."""
        n = self.n
        out = np.zeros((len(sn), n + n * n + 6 * n + 6 + 6 * n + 36))
        self._parts(*self._columns(x, sn, de, dt, s, el, row), out)
        sizes = [n, n * n, 6 * n, 6, 6 * n, 36]
        shapes = [(n,), (n, n), (n, 6), (6,), (6, n), (6, 6)]
        values, start = [], 0
        for size, shape in zip(sizes, shapes, strict=True):
            values.append(out[:, start : start + size].reshape(-1, *shape))
            start += size
        return values


class ResidualCases:
    """Inputs of a ``local_residual/1`` item from its reference file: per case the rows, the
    path, and the start of every step as the file gives it."""

    def __init__(self, item, reference):
        self.item = item
        self.names = [p["name"] for p in item["parameters"]]
        self.cases = reference["cases"]
        units = [
            v["units"] for v in item["state"] for _ in range(1 if v["kind"] == "scalar" else 6)
        ]
        self.stress_state = np.array([u == "Pa" for u in units])
        initial = [np.atleast_1d(np.asarray(v["initial"], float)) for v in item["state"]]
        self.initial = np.concatenate(initial)
        self.rows = []
        for case in self.cases:
            E, nu = float(case["E"]), float(case["nu"])
            K, G = E / (3.0 * (1.0 - 2.0 * nu)), E / (2.0 * (1.0 + nu))
            self.rows.append(((K, G), [float(case["parameters"][n]) for n in self.names]))

    def scale(self, c):
        """Stress scale of case ``c``: the largest reference stress."""
        return float(np.abs(np.asarray(self.cases[c]["sigma"], float)).max())

    def steps(self):
        """Every step of every case: case, step, start stress and state, increment, dt."""
        rows = []
        for c, case in enumerate(self.cases):
            sigma = np.asarray(case["sigma"], float)
            state = np.asarray(case["state"], float)
            for k, d_eps in enumerate(case["d_eps"]):
                sn = np.zeros(6) if k == 0 else sigma[k - 1]
                s = self.initial if k == 0 else state[k - 1]
                rows.append((c, k, sn, s, np.asarray(d_eps, float), float(case["dt"][k])))
        return rows

    def arrays(self, steps):
        """``sn, de, dt, s, el, row`` arrays for a list from :meth:`steps`."""
        sn = np.array([r[2] for r in steps])
        s = np.array([r[3] for r in steps])
        de = np.array([r[4] for r in steps])
        dt = np.array([r[5] for r in steps])
        el = np.array([self.rows[r[0]][0] for r in steps])
        row = np.array([self.rows[r[0]][1] for r in steps])
        return sn, de, dt, s, el, row


def _status_text(status) -> str:
    codes, counts = np.unique(status[status != STATUS_CONVERGED], return_counts=True)
    return ", ".join(
        f"{n} {STATUS_NAMES.get(int(c), c)}" for c, n in zip(codes, counts, strict=True)
    )


def check_residual_reference(cases, points, report):
    """The paths of the reference file from their start, every case at once: stress, state
    and tangent against the file. Returns the compared values, scaled, for the comparison of
    the precisions."""
    n_cases = len(cases.cases)
    length = max(len(c["d_eps"]) for c in cases.cases)
    sigma = np.zeros((n_cases, 6))
    state = np.tile(cases.initial, (n_cases, 1))
    el = np.array([r[0] for r in cases.rows])
    row = np.array([r[1] for r in cases.rows])
    worst = {"stress": (0.0, ""), "state": (0.0, ""), "tangent": (0.0, "")}
    failed, compared = [], []
    for k in range(length):
        de = np.array([c["d_eps"][k] if k < len(c["d_eps"]) else [0.0] * 6 for c in cases.cases])
        dt = np.array([c["dt"][k] if k < len(c["dt"]) else 1.0 for c in cases.cases])
        sigma_new, state_new, status, _active, C = points.update(sigma, de, dt, state, el, row)
        for c, case in enumerate(cases.cases):
            if k >= len(case["d_eps"]):
                continue
            if status[c] != STATUS_CONVERGED:
                failed.append(f"cases[{c}] step {k}: {STATUS_NAMES.get(int(status[c]))}")
            scale = cases.scale(c)
            G = cases.rows[c][0][1]
            state_scale = np.where(cases.stress_state, scale, 1.0)
            ref_sigma = np.asarray(case["sigma"][k], float)
            ref_state = np.asarray(case["state"][k], float)
            errors = {
                "stress": relative_error(sigma_new[c], ref_sigma, scale).max(),
                "state": relative_error(state_new[c], ref_state, state_scale).max(),
            }
            compared.append(np.concatenate([sigma_new[c] / scale, state_new[c] / state_scale]))
            for entry in case["tangent"]:
                if int(entry["step"]) == k:
                    errors["tangent"] = relative_error(C[c], np.asarray(entry["C"], float), G).max()
                    compared.append(C[c].ravel() / G)
            for name, error in errors.items():
                if error >= worst[name][0]:
                    worst[name] = (error, f"cases[{c}] step {k}")
        sigma, state = sigma_new, state_new
    report.state("solve on the reference paths", f"{len(failed)} failed", not failed, "0",
                 "; ".join(failed[:5]))  # fmt: skip
    for name, (error, where) in worst.items():
        report.limit(f"{name} against the reference file", error, RTOL_VALUE, where)
    return np.concatenate(compared)


def _step_sizes(x):
    """Difference steps for the unknowns: relative to each value, or to the largest one."""
    size = np.abs(x)
    largest = size.max(axis=1, keepdims=True)
    return 1e-4 * np.where(size > 0.0, size, np.where(largest > 0.0, largest, 1.0))


def _richardson(evaluate, base_args, index, h):
    """Central differences of ``evaluate`` in argument ``index`` (``x`` or ``de``) per
    component, with steps ``h`` and ``h / 2``: the extrapolated slope and the change, which
    estimates its error. ``evaluate`` returns an array per point; the result has the
    component last."""
    slopes = []
    for factor in (1.0, 0.5):
        columns = []
        for j in range(h.shape[1]):
            values = []
            for sign in (1.0, -1.0):
                args = [a.copy() for a in base_args]
                args[index][:, j] += sign * factor * h[:, j]
                values.append(evaluate(*args))
            columns.append((values[0] - values[1]) / (2.0 * factor * h[:, j]).reshape(
                -1, *([1] * (values[0].ndim - 1))))  # fmt: skip
        slopes.append(np.stack(columns, axis=-1))
    full, half = slopes
    return (4.0 * half - full) / 3.0, np.abs(half - full)


def _compare(check, analytic, slope, change, scale, report, where):
    """``analytic`` against differences where their error estimate is small. An entry that
    is zero in all three (a row of zeros has no scale) counts as resolved and equal."""
    with np.errstate(invalid="ignore", divide="ignore"):
        estimate = np.where(change == 0.0, 0.0, change / (scale + np.abs(slope)))
    usable = estimate.reshape(len(slope), -1).max(axis=1) <= 0.5 * RTOL_DERIVATIVE
    error = np.where(analytic == slope, 0.0, relative_error(analytic, slope, scale))
    error = error.reshape(len(slope), -1).max(axis=1)
    error = np.where(usable, error, 0.0)
    i = int(np.argmax(error))
    report.limit(check, error[i], RTOL_DERIVATIVE, where(i))
    if usable.sum() < MIN_RESOLVED * len(slope):
        report.state("  points that differences resolve", f"{int(usable.sum())} of {len(slope)}",
                     False, f"{MIN_RESOLVED:.0%}")  # fmt: skip


def check_residual_derivatives(cases, points, report):
    """At the start of every active step of the reference file: the guess inside the bounds,
    the solve, and ``jacobian``, ``tangent_parts`` and the condensed tangent against central
    differences."""
    steps = cases.steps()
    arrays = cases.arrays(steps)
    x, guess, lo, hi, status, active = points.solve(*arrays)
    plastic = active != 0
    inside = np.all((lo < guess) & (guess < hi), axis=1) | ~plastic
    bad = np.flatnonzero(~inside)
    detail = ""
    if bad.size:
        c, k = steps[bad[0]][:2]
        detail = f"cases[{c}] step {k}: guess {guess[bad[0]]}, bounds {lo[bad[0]]}, {hi[bad[0]]}"
    report.state("guess strictly inside the bounds", f"{bad.size} outside", not bad.size, "0",
                 detail)  # fmt: skip
    chosen = np.flatnonzero(plastic & (status == STATUS_CONVERGED))
    if chosen.size < MIN_COUNTED * plastic.sum() or not chosen.size:
        report.state("derivatives against differences", "not run", False, "",
                     f"{chosen.size} of {int(plastic.sum())} active steps were solved")  # fmt: skip
        return
    picked = [steps[i] for i in chosen]
    args = [a[chosen] for a in arrays]
    G = args[4][:, 1]

    def where(i):
        return f"cases[{picked[i][0]}] step {picked[i][1]}"

    # The solution and a point beside it, within the bounds.
    rng = np.random.default_rng(SEED + 7)
    x0 = x[chosen]
    beside = x0 * (1.0 + 0.05 * rng.uniform(-1.0, 1.0, x0.shape))
    lo_c, hi_c = lo[chosen], hi[chosen]
    for label, point in (("at the solution", x0), ("beside the solution", beside)):
        h = _step_sizes(point)
        room = np.all((point - 2.0 * h > lo_c) & (point + 2.0 * h < hi_c), axis=1)
        keep = np.flatnonzero(room)
        if not keep.size:
            continue
        sub = [a[keep] for a in args]
        p = point[keep]
        _r, J, r_eps, _sigma, s_x, s_eps = points.parts(p, *sub)
        scale_rows = np.abs(J).max(axis=2, keepdims=True)

        def residual_of(xv, *rest):
            return points.parts(xv, *rest)[0]

        slope, change = _richardson(residual_of, [p, *sub], 0, h[keep])
        _compare(f"jacobian against differences, {label}", J, slope, change, scale_rows, report,
                 lambda i, keep=keep: where(keep[i]))  # fmt: skip
        if label != "at the solution":
            continue
        h_de = np.tile(1e-4 * np.abs(sub[1]).max(axis=1, keepdims=True), (1, 6))
        slope, change = _richardson(residual_of, [p, *sub], 2, h_de)
        _compare("r_eps against differences", r_eps, slope, change,
                 np.abs(r_eps).max(axis=2, keepdims=True), report,
                 lambda i, keep=keep: where(keep[i]))  # fmt: skip

        def stress_of(xv, *rest):
            return points.parts(xv, *rest)[3]

        slope, change = _richardson(stress_of, [p, *sub], 0, h[keep])
        _compare("s_x against differences", s_x, slope, change,
                 np.abs(s_x).max(axis=(1, 2), keepdims=True), report,
                 lambda i, keep=keep: where(keep[i]))  # fmt: skip
        slope, change = _richardson(stress_of, [p, *sub], 2, h_de)
        _compare("s_eps against differences", s_eps, slope, change, G[keep, None, None], report,
                 lambda i, keep=keep: where(keep[i]))  # fmt: skip

    # The condensed tangent against differences of the whole update. Only steps whose
    # perturbed increments all stay active count: elsewhere the update has a kink.
    h_de = np.tile(TANGENT_STEP * np.abs(args[1]).max(axis=1, keepdims=True), (1, 6))
    _sigma, _state, st0, _act, C = points.update(*args)
    flags = []

    def stress(sn, de, dt, s, el, row):
        sigma, _s, st, act, _C = points.update(sn, de, dt, s, el, row)
        flags.append((st == STATUS_CONVERGED) & (act != 0))
        return sigma

    slope, change = _richardson(stress, args, 1, h_de)
    smooth = np.all(flags, axis=0) & (st0 == STATUS_CONVERGED)
    keep = np.flatnonzero(smooth)
    if keep.size < MIN_COUNTED * len(smooth):
        report.state("tangent against differences of the update", "not run", False, "",
                     f"{keep.size} of {len(smooth)} active steps stay active around the step")  # fmt: skip
        return
    _compare("tangent against differences of the update", C[keep], slope[keep], change[keep],
             G[keep, None, None], report, lambda i: where(keep[i]))  # fmt: skip


def run_residual(spec, reference, f64) -> tuple[list, dict]:
    """The device checks of one ``local_residual/1`` item."""
    cases, report = ResidualCases(spec.item, reference), Report()
    resolved = spec.resolve({"E": 1.0, "nu": NU}, {"rho": RHO},
                            dict(zip(cases.names, cases.rows[0][1], strict=True)))  # fmt: skip
    points = _ResidualPoints(spec.build(resolved, ti.f64))
    began = time.perf_counter()
    compared = check_residual_reference(cases, points, report)
    seconds = time.perf_counter() - began
    arrays = {"reference paths": compared}
    if not f64:
        return report.rows, arrays
    # No recompile row: the parameters reach these kernels as ndarray arguments, so the
    # count could not change whatever the law does.
    check_residual_derivatives(cases, points, report)
    report.state("compile time of the update with tangent", f"{seconds:.1f} s", True, "reported")
    return report.rows, arrays


def run(job) -> tuple[list, dict]:
    f64 = job["default_fp"] == "f64"
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64 if f64 else ti.f32,
        offline_cache=False,  # compile times are measured, and nothing is left on the disk
        log_level=ti.ERROR,
    )
    root = Path(job["package"])
    package = packages.LawPackage(job["distribution"], job["version"], root.name, None, root)
    files = {name: text.encode("utf-8") for name, text in job["files"].items()}
    spec = packages.PackageLawSpec(package, job["item"], files)
    reference = json.loads(files[spec.item["reference"]])
    if spec.kind == "local_residual/1":
        return run_residual(spec, reference, f64)
    inputs, report = Inputs(spec.item, reference), Report()
    evaluate = _RadiusPoints(spec.radius(), len(inputs.names))

    p, rows = inputs.random_strains(), inputs.random_rows()
    R, dR = evaluate(p, rows)
    arrays = {"R": R, "dR": dR}
    # The backstresses are NumerixWeave's own code. The comparison of the precisions leaves
    # them out, which saves the second process most of its compile time.
    plain = _Points(spec, inputs.rows[0], n_back=0)
    if not f64:
        return report.rows, arrays | compared_path(inputs, plain)

    from .driver import MaterialPoints

    check_reference(inputs, evaluate, report)
    check_slope(inputs, evaluate, report)
    check_rise(inputs, evaluate, report)
    check_random_radius(inputs, p, rows, R, dR, report)

    # The first evaluations compile, everything after them must not.
    batch = _Points(spec, inputs.rows[0], n_back=2)
    batch.start(inputs.rows[np.zeros(N_RANDOM, int)], np.ones(N_RANDOM), np.ones(N_RANDOM), 0.0)
    seconds = []
    for tangent in (False, True):
        began = time.perf_counter()
        batch.points.evaluate(np.zeros(6), tangent=tangent)
        seconds.append(time.perf_counter() - began)
    kernels = [
        getattr(MaterialPoints, name)._primal for name in ("_trial_kernel", "_tangent_kernel")
    ]
    compiled = [len(k.compiled_kernels) for k in kernels]
    check_random_update(inputs, batch, p, rows, R, report)
    check_tangent(inputs, batch, report, "tangent against differences, 2 backstresses")
    check_rotation(inputs, batch, report)
    extra = sum(len(k.compiled_kernels) for k in kernels) - sum(compiled)
    report.state("kernels compiled for new parameter values", str(extra), extra == 0, "0")
    check_tangent(inputs, plain, report, "tangent against differences, 0 backstresses")
    arrays |= compared_path(inputs, plain)
    report.state(
        "compile time, 2 backstresses",
        f"{seconds[0]:.1f} s update, {seconds[1]:.1f} s with tangent",
        True,
        "reported",
    )
    return report.rows, arrays


def _end_with_parent() -> None:
    """Leave as soon as the pipe on standard input closes."""
    while os.read(0, 1024):
        pass
    os._exit(1)


def main(path) -> None:
    threading.Thread(target=_end_with_parent, daemon=True).start()
    job = json.loads(Path(path).read_text("utf-8"))
    rows, arrays = run(job)
    np.savez(job["arrays"], **arrays)
    Path(job["rows"]).write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
