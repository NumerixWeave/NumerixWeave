"""Initial nodal velocity and the start rates of time-dependent boundary values.

``initial_velocity_field`` evaluates ``boundary_conditions.initial_velocity`` and
``write_initial_velocity`` puts it on the state; every dynamic route (the explicit strategies, the
implicit-dynamic strategy and the staggered strategy with explicit or implicit mechanics) seeds
its start velocity through them, and every dynamic route puts the prescribed velocity Dirichlet
values on the start state through ``apply_start_velocity_constraints``. ``bc_start_rates`` gives
the velocity and acceleration of a ``TimeDependentBC`` at ``t = 0``; implicit dynamics uses the
acceleration on displacement-prescribed DOFs, the velocity rate on velocity-prescribed DOFs, and
``warn_inconsistent_implicit_start`` uses the velocity.

Why the start matters for implicit dynamics: with ``gamma = 1/2`` the Newmark velocity update
on a prescribed DOF is ``v_{n+1} = 2 (u_{n+1} - u_n) / dt - v_n``. A boundary that moves at
``v`` from ``t = 0`` while its nodes start with ``v_0 = 0`` therefore gets ``0, 2v, 0, 2v, ...``
and an acceleration that alternates in sign and grows like ``4 v n / dt``. Nothing damps it, and
the interior answers every step, which shows up as Newton failures much later in a run. Starting
the boundary from rest (a ramp whose velocity is zero at ``t = 0``), giving the body the matching
initial velocity, or choosing ``gamma > 1/2`` removes it.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterable
from itertools import pairwise
from typing import Any

import numpy as np

_COMPONENT_INDEX = {"x": 0, "y": 1, "z": 2}

# Relative size below which a tabular start velocity counts as zero. A table that samples a
# smooth start from rest lands at round-off, far below this.
_TABULAR_ZERO_RTOL = 1.0e-6


class InconsistentImplicitStartWarning(UserWarning):
    """An undamped implicit-dynamic run starts at rest under a boundary already moving."""


class PrescribedVelocityKinkWarning(UserWarning):
    """A prescribed velocity or displacement history has a jump in its rate inside an undamped
    implicit run (a jump in the prescribed acceleration or velocity)."""


def initial_velocity_field(
    entries: Iterable[Any],
    velocity: np.ndarray,
    resolve_nodes: Callable[[str], Any],
    coords: np.ndarray | None = None,
) -> np.ndarray:
    """Write the configured initial velocities into ``velocity`` (``(nnodes, 3)``) and return it.

    ``coords`` are the reference nodal coordinates [m]; they are needed only by entries with a
    ``gradient``.

    Raises:
        ValueError: an entry has a ``gradient`` but no coordinates were given.
    """
    for entry in entries:
        nodes = np.asarray(resolve_nodes(getattr(entry, "region", "all")), dtype=np.int64)
        comps = [
            _COMPONENT_INDEX[c] for c in (getattr(entry, "components", None) or ("x", "y", "z"))
        ]
        value = float(getattr(entry, "value", 0.0))
        gradient = getattr(entry, "gradient", None)
        if gradient is None:
            velocity[nodes[:, np.newaxis], comps] = value
            continue
        if coords is None:
            raise ValueError(
                "initial_velocity with a gradient needs the reference nodal coordinates"
            )
        xyz = np.asarray(coords, dtype=np.float64)[nodes, :3]
        nodal = value + xyz @ np.asarray(gradient, dtype=np.float64)
        velocity[nodes[:, np.newaxis], comps] = nodal[:, np.newaxis]
    return velocity


def configured_initial_velocity(config: Any, sim: Any, mesh: Any) -> np.ndarray | None:
    """The ``(nnodes, 3)`` initial velocity of ``config``, or ``None`` when none is given.

    Node sets come from ``mesh``; gradients use the reference positions in ``sim.position``.
    """
    entries = list(getattr(getattr(config, "boundary_conditions", None), "initial_velocity", ()))
    if not entries:
        return None
    from tifem.Sim_managers.factories.bc_factory import _resolve_nodes

    velocity = np.zeros(sim.Velocity.to_numpy().shape, dtype=np.float64)
    nnodes = velocity.shape[0]

    def resolve(region: str) -> np.ndarray:
        nodes = _resolve_nodes(mesh, nnodes, region)
        if nodes is None:
            raise ValueError(f"Initial velocity region '{region}' not found in mesh")
        return nodes

    needs_coords = any(getattr(e, "gradient", None) is not None for e in entries)
    coords = sim.position.to_numpy() if needs_coords else None
    return initial_velocity_field(entries, velocity, resolve, coords)


def write_initial_velocity(sim: Any, velocity: np.ndarray) -> None:
    """Write ``velocity`` (``(nnodes, 3)``) to ``Velocity`` and its archived pair ``Velocity0``.

    Both central difference (velocity Verlet: ``u_1 = u_0 + dt v_0 + dt^2 a_0 / 2``) and Newmark
    read the whole-step velocity ``v_0`` at ``t = 0``, so the same value goes to both fields.
    A field the state does not carry is skipped.
    """
    if not hasattr(sim, "Velocity"):
        return
    dtype = sim.Velocity.to_numpy().dtype
    for name in ("Velocity", "Velocity0"):
        field = getattr(sim, name, None)
        if field is not None:
            field.from_numpy(np.asarray(velocity, dtype=dtype))


def apply_start_velocity_constraints(constraints: Any, sim: Any) -> None:
    """Write the prescribed velocity Dirichlet values onto the start state of a dynamic run.

    ``constraints`` is the ``velocity`` constraint policy (``None``: nothing to do). Its current
    values ``xD`` (the ``t = 0`` values until the first BC update) go to ``Velocity`` and to the
    archived ``Velocity0`` the predictor and corrector read, and the start acceleration on the
    prescribed DOFs is zero (implicit dynamics then writes the boundary's own start
    acceleration, see ``prescribed_start_acceleration``). A boundary that moves at ``v`` from
    ``t = 0`` then carries ``v`` into the first step instead of starting from rest.
    """
    if constraints is None or not hasattr(sim, "Velocity"):
        return
    constraints.apply_state(sim.Velocity, sim)
    if hasattr(sim, "Velocity0"):
        constraints.apply_state(sim.Velocity0, sim)
    acceleration = getattr(sim, "Acceleration", None)
    mask = getattr(constraints, "mask", None)
    if acceleration is None or mask is None or not hasattr(acceleration, "to_numpy"):
        return
    values = acceleration.to_numpy()
    values[mask.to_numpy() != 0] = 0.0
    acceleration.from_numpy(values)


def prescribed_start_acceleration(
    acceleration: np.ndarray, constraints: Any, time_bcs: Iterable[Any], *, velocity: bool = False
) -> None:
    """Put the boundary start acceleration on the prescribed DOFs of ``acceleration``.

    ``acceleration`` is the ``(nnodes, 3)`` start acceleration, changed in place; ``constraints``
    the ``displacement`` constraint policy, or with ``velocity`` the ``velocity`` one (``None``:
    nothing to do). A prescribed DOF gets the time derivative at ``t = 0`` (``bc_start_rates``)
    that is its acceleration: the second derivative of a displacement history, the first of a
    velocity history. That is zero for constant values (and for linear displacement ramps), and
    zero on a prescribed DOF no updater drives.
    """
    mask = getattr(constraints, "mask", None)
    if mask is None:
        return
    prescribed = mask.to_numpy() != 0
    boundary = np.zeros_like(acceleration)
    for tbc in time_bcs:
        if getattr(tbc, "constraint", None) is not constraints or not hasattr(tbc, "tbc"):
            continue
        a0 = bc_start_rates(tbc.tbc)[0 if velocity else 1]
        boundary[np.ix_(np.asarray(tbc.nodes, dtype=np.int64), list(tbc.comps))] = a0
    acceleration[prescribed] = boundary[prescribed]


def _is_taichi_field(obj: Any) -> bool:
    from taichi.lang.field import Field

    return isinstance(obj, Field)


def reachable_taichi_fields(roots: Iterable[Any], *, depth: int = 6) -> list[Any]:
    """Every Taichi field held by ``roots`` or by the ``tifem`` objects they hold, each once.

    Attributes of the roots themselves are always followed; below them only objects defined in
    ``tifem`` modules, and lists, tuples and dicts of them, are searched (``depth`` levels), so
    library parameter objects and the Taichi runtime are not walked. A ``FieldSet`` is a
    ``tifem`` object, so its fields are found through any root that holds it.
    """
    found: dict[int, Any] = {}
    seen: set[int] = set()

    def visit(obj: Any, level: int, root: bool) -> None:
        if obj is None or isinstance(obj, (str, bytes, int, float, bool, np.ndarray)):
            return
        if _is_taichi_field(obj):
            found.setdefault(id(obj), obj)
            return
        if level < 0 or id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, dict):
            children = list(obj.values())
        elif isinstance(obj, (list, tuple)):
            children = list(obj)
        else:
            module = getattr(type(obj), "__module__", "") or ""
            if not root and not module.startswith("tifem"):
                return
            children = list(getattr(obj, "__dict__", {}).values())
        for child in children:
            visit(child, level - 1, False)

    for root in roots:
        visit(root, depth, True)
    return list(found.values())


class StartStateGuard:
    """Host copies of Taichi fields, written back where an evaluation changed them.

    ``take`` copies every field to the host; ``restore`` compares each with its copy and
    writes back, bitwise, the fields whose values changed, except those in ``keep``. Only the
    changed fields are written, so a guard over fields the evaluation never touches costs one
    read each. ``restore`` returns the number of fields it wrote back.
    """

    def __init__(self, fields: Iterable[Any], *, keep: Iterable[Any] = ()) -> None:
        kept = {id(field) for field in keep if field is not None}
        self._fields = [field for field in fields if id(field) not in kept]
        self._copies: list[np.ndarray] = []

    def take(self) -> None:
        self._copies = [np.array(field.to_numpy(), copy=True) for field in self._fields]

    def restore(self) -> int:
        written = 0
        for field, copy in zip(self._fields, self._copies, strict=True):
            current = field.to_numpy()
            # Bytes, not values: -0.0, NaN payloads and integer flags are restored exactly.
            if current.tobytes() != copy.tobytes():
                field.from_numpy(copy)
                written += 1
        return written


def bc_start_rates(tbc: Any) -> tuple[float, float]:
    """Right-sided velocity and acceleration of a ``TimeDependentBC`` at ``t = 0``.

    Analytic types are differentiated exactly. A ``tabular`` value whose first row is at
    ``t = 0`` is read as samples of a smooth history: the rates come from the parabola through
    its first three rows, so a table that samples ``u = a t^2 / 2`` starts at velocity 0 and
    acceleration ``a``. A two-row table, or ``t = 0`` inside a segment, gives that segment's
    slope and no acceleration. Before the first or after the last row the value is constant.
    """
    kind = tbc.bc_type
    if kind == "constant":
        return 0.0, 0.0
    if kind in {"ramp", "cosine_ramp"}:
        span = tbc.t_end - tbc.t_start
        if span <= 0.0 or not (tbc.t_start <= 0.0 < tbc.t_end):
            return 0.0, 0.0
        rise = tbc.end - tbc.start
        if kind == "ramp":
            return rise / span, 0.0
        phase = math.pi * (0.0 - tbc.t_start) / span
        rate = math.pi / span
        return 0.5 * rise * rate * math.sin(phase), 0.5 * rise * rate * rate * math.cos(phase)
    if kind == "sine":
        return 2.0 * math.pi * tbc.frequency * tbc.amplitude, 0.0
    if kind == "tabular":
        return _tabular_start_rates(tbc.table)
    raise ValueError(f"Unknown BC type '{kind}'")


def _tabular_start_rates(table: list[list[float]]) -> tuple[float, float]:
    rows = [(float(t), float(v)) for t, v in table]
    if len(rows) < 2 or rows[0][0] > 0.0 or rows[-1][0] <= 0.0:
        return 0.0, 0.0
    k = max(i for i, (t, _v) in enumerate(rows) if t <= 0.0)
    (t0, v0), (t1, v1) = rows[k], rows[k + 1]
    s0 = (v1 - v0) / (t1 - t0)
    if t0 < 0.0 or k + 2 >= len(rows):
        return s0, 0.0
    t2, v2 = rows[k + 2]
    s1 = (v2 - v1) / (t2 - t1)
    h0, h1 = t1 - t0, t2 - t1
    return s0 - h0 * (s1 - s0) / (h0 + h1), 2.0 * (s1 - s0) / (h0 + h1)


def _start_velocity_nonzero(tbc: Any) -> bool:
    v0, _a0 = bc_start_rates(tbc)
    if tbc.bc_type != "tabular":
        return v0 != 0.0
    rows = [(float(t), float(v)) for t, v in tbc.table]
    slopes = [abs((b[1] - a[1]) / (b[0] - a[0])) for a, b in pairwise(rows) if b[0] > a[0]]
    return abs(v0) > _TABULAR_ZERO_RTOL * max(slopes, default=0.0)


def warn_inconsistent_implicit_start(config: Any) -> bool:
    """Warn when undamped implicit dynamics starts at rest under a boundary already moving.

    Fires when ``analysis_type`` is ``implicit_dynamic``, ``solver.newmark.gamma`` is 1/2, no
    ``boundary_conditions.initial_velocity`` is given, and a displacement Dirichlet value has a
    nonzero velocity at ``t = 0`` (see ``bc_start_rates``). Returns whether it warned.
    """
    if config.physics.mechanics.analysis_type != "implicit_dynamic":
        return False
    newmark = getattr(getattr(config, "solver", None), "newmark", None)
    bc = getattr(config, "boundary_conditions", None)
    if newmark is None or bc is None:
        return False
    if abs(float(newmark.gamma) - 0.5) > 1.0e-12:
        return False
    if bc.initial_velocity:
        return False

    from tifem.Sim_managers.factories.bc_factory import TimeDependentBC

    moving = sorted(
        {
            dbc.region
            for dbc in bc.dirichlet
            if dbc.field == "displacement"
            and _start_velocity_nonzero(TimeDependentBC.from_config(dbc.value))
        }
    )
    if not moving:
        return False
    warnings.warn(
        "Implicit dynamics with gamma = 1/2 (no numerical dissipation) starts the body at rest "
        f"while the displacement prescribed on {', '.join(repr(r) for r in moving)} already "
        "moves at t = 0. The boundary velocity then alternates between 0 and twice the "
        "prescribed value and the acceleration grows every step. Start the boundary from rest "
        "(e.g. a tabular or cosine ramp), give boundary_conditions.initial_velocity, or use "
        "solver.newmark.gamma > 0.5.",
        InconsistentImplicitStartWarning,
        stacklevel=2,
    )
    return True


def _velocity_rate_kinks(tbc: Any, t_end: float) -> list[float]:
    """Times in ``(0, t_end)`` where the rate of a ``TimeDependentBC`` value jumps.

    A linear ramp has one at each end of its window (unless it starts at ``t = 0``, where the
    start state takes its rate) and a tabular value at every row where the slope of the
    piecewise-linear history changes; before the first and after the last row the value is
    constant. Constant, sine and cosine-ramp values have a continuous rate.
    """
    kind = tbc.bc_type
    times: list[tuple[float, float, float]] = []  # (time, rate before, rate after)
    if kind == "ramp":
        span = tbc.t_end - tbc.t_start
        if span > 0.0 and tbc.end != tbc.start:
            rate = (tbc.end - tbc.start) / span
            times = [(tbc.t_start, 0.0, rate), (tbc.t_end, rate, 0.0)]
    elif kind == "tabular":
        rows = [(float(t), float(v)) for t, v in tbc.table]
        slopes = [(b[1] - a[1]) / (b[0] - a[0]) if b[0] > a[0] else 0.0 for a, b in pairwise(rows)]
        rates = [0.0, *slopes, 0.0]
        scale = max((abs(r) for r in slopes), default=0.0)
        times = [
            (t, rates[k], rates[k + 1])
            for k, (t, _v) in enumerate(rows)
            if abs(rates[k + 1] - rates[k]) > _TABULAR_ZERO_RTOL * scale
        ]
    return [t for t, before, after in times if 0.0 < t < t_end and before != after]


def warn_velocity_kinks_implicit(config: Any) -> bool:
    """Warn when undamped implicit dynamics prescribes a motion whose rate jumps during the run.

    Fires once per run when ``analysis_type`` is ``implicit_dynamic``, ``solver.newmark.gamma``
    is 1/2 and a velocity or displacement Dirichlet value has a jump in its rate between
    ``t = 0`` and ``solver.time.total`` (see ``_velocity_rate_kinks``): a linear ramp that then
    holds, for instance. A displacement history that already moves at ``t = 0`` is the
    business of ``warn_inconsistent_implicit_start``. Returns whether it warned.

    The average-acceleration rule cannot follow a jump in the prescribed rate. On a
    velocity-prescribed DOF the velocity is held exactly and the acceleration
    ``a_{n+1} = 2 (v_{n+1} - v_n) / dt - a_n`` swings to either side of the new rate by about the
    jump, changing side every step. On a displacement-prescribed DOF the displacement is held
    and the velocity ``v_{n+1} = 2 (u_{n+1} - u_n) / dt - v_n`` swings the same way, while the
    acceleration grows every step. Nothing damps either.
    """
    if config.physics.mechanics.analysis_type != "implicit_dynamic":
        return False
    newmark = getattr(getattr(config, "solver", None), "newmark", None)
    bc = getattr(config, "boundary_conditions", None)
    if newmark is None or bc is None:
        return False
    if abs(float(newmark.gamma) - 0.5) > 1.0e-12:
        return False

    from tifem.Sim_managers.factories.bc_factory import TimeDependentBC

    t_end = float(config.solver.time.total)
    kinked = {
        field: sorted(
            {
                dbc.region
                for dbc in bc.dirichlet
                if dbc.field == field
                and _velocity_rate_kinks(TimeDependentBC.from_config(dbc.value), t_end)
            }
        )
        for field in ("velocity", "displacement")
    }
    if not any(kinked.values()):
        return False
    parts = []
    if kinked["velocity"]:
        parts.append(
            f"a velocity on {', '.join(repr(r) for r in kinked['velocity'])} whose rate jumps "
            "during the run: from the kink on, the acceleration of those nodes swings to either "
            "side of the new rate by about the jump, changing side every step"
        )
    if kinked["displacement"]:
        parts.append(
            f"a displacement on {', '.join(repr(r) for r in kinked['displacement'])} whose "
            "rate jumps during the run: from the kink on, the velocity of those nodes swings to "
            "either side of the new rate by about the jump, changing side every step, and the "
            "acceleration grows every step"
        )
    warnings.warn(
        "Implicit dynamics with gamma = 1/2 (no numerical dissipation) prescribes "
        + "; and ".join(parts)
        + ". A kink is a jump of the prescribed rate, e.g. a linear ramp that then holds; the "
        "prescribed quantity itself stays exact. Smooth the history (e.g. a cosine ramp) or use "
        "solver.newmark.gamma > 0.5.",
        PrescribedVelocityKinkWarning,
        stacklevel=2,
    )
    return True
