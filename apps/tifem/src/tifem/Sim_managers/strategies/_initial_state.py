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


# Free device memory the guard leaves untouched when it clones on CUDA: the larger of this
# fraction of the device and DEVICE_MARGIN_MIN_BYTES. The guarded evaluation still allocates
# (Taichi's memory pool grows, solvers build workspaces), and other processes on the GPU can
# take memory between the query and the allocation; the margin covers both.
DEVICE_MARGIN_FRACTION = 0.10
DEVICE_MARGIN_MIN_BYTES = 1 << 30


def clone_margin_bytes(total_bytes: int) -> int:
    """Free bytes a device of ``total_bytes`` must keep after the guard's clones are placed."""
    return max(int(DEVICE_MARGIN_FRACTION * int(total_bytes)), DEVICE_MARGIN_MIN_BYTES)


class StartStateGuard:
    """Copies of Taichi fields, written back where an evaluation changed them.

    ``take`` clones every Taichi field on the device into one ``FieldsBuilder`` tree.
    ``restore`` compares each field with its clone on the device, bit for bit, copies back the
    fields whose bytes changed (except those in ``keep``), then destroys the tree, so the
    clones are transient and their SNode tree slot is free again. ``restore`` returns the
    number of fields it wrote back. On this path no field passes through host memory or a
    full-size device temporary; the host reads one int per field (the change flags). The
    device holds the guarded fields twice until ``restore``.

    Destroying the tree clears every compiled kernel of the program (Taichi holds SNode
    pointers in them); kernels recompile on their next launch, from the offline cache when it
    is enabled.

    ``take`` keeps host copies instead (``mode == "host"``; the same result bit for bit, with
    a device cost of one field-size staging buffer at a time), when:

    - the program has no SNode tree slot left
      (``tisolvers.utils.snode_trees.SNODE_TREE_LIMIT``);
    - on CUDA, the free device memory minus :attr:`clone_bytes` would fall below
      :func:`clone_margin_bytes`, or the free memory cannot be read
      (``tifem.utils._cuda_memory.cuda_memory_info``; ``None`` also when no CUDA context is
      current on the calling thread);
    - the arch is neither the CPU nor CUDA, whose free memory cannot be checked.

    On the CPU the clones take host memory, like the copies would, and no check is made.
    Objects that are not Taichi fields (test doubles) always get host copies. Zero-size fields
    hold no bytes and are not guarded. :meth:`record` describes the path the last ``take``
    chose, for the run records.
    """

    def __init__(self, fields: Iterable[Any], *, keep: Iterable[Any] = ()) -> None:
        kept = {id(field) for field in keep if field is not None}
        self._fields = [field for field in fields if id(field) not in kept]
        # Per guarded field: its device clone, a host array, or None (zero-size).
        self._copies: list[Any] = []
        self._owned: Any = None
        self._flags: Any = None
        self.mode: str | None = None
        self._reason: str | None = None
        self._memory: tuple[int, int] | None = None

    @property
    def clone_bytes(self) -> int:
        """Device bytes of the clone tree: one clone per guarded field plus an i32 flag each.

        This is what the device path needs, whichever path ``take`` chooses; 0 when no guarded
        object is a Taichi field.
        """
        clonable = [f for f in self._fields if _is_device_clonable(f)]
        if not clonable:
            return 0
        return sum(_payload_bytes(f) for f in clonable) + 4 * len(self._fields)

    @property
    def transient_device_bytes(self) -> int:
        """Device bytes the last ``take`` allocated, or, before any ``take``, would allocate now.

        This is the start guard's term in the per-rank capacity accounting: :attr:`clone_bytes`
        on the device path, 0 on the host path.
        """
        mode = self.mode if self.mode is not None else self._plan()[0]
        return self.clone_bytes if mode == "device" else 0

    def record(self) -> dict[str, Any]:
        """JSON-ready facts of the last ``take`` (``mode`` is ``None`` before the first).

        Keys: ``mode`` (``"device"`` or ``"host"``), ``fields`` (guarded objects),
        ``clone_bytes``, ``transient_device_bytes``, ``free_device_bytes`` and
        ``total_device_bytes`` (as read before the clones were placed; ``None`` unless the
        guard asked CUDA) and ``reason`` (why the host path was taken, else ``None``).
        """
        free, total = self._memory if self._memory is not None else (None, None)
        return {
            "mode": self.mode,
            "fields": len(self._fields),
            "clone_bytes": self.clone_bytes,
            "transient_device_bytes": self.transient_device_bytes if self.mode else 0,
            "free_device_bytes": free,
            "total_device_bytes": total,
            "reason": self._reason,
        }

    def take(self) -> None:
        self.release()
        self.mode, self._reason, self._memory = self._plan()
        if self.mode != "device":
            self._copies = [_host_copy(field) for field in self._fields]
            return
        from tisolvers.utils.snode_trees import OwnedFields

        owned = OwnedFields()
        finalized = False
        try:
            # The flag field goes first, so the builder is never empty when a clone fails.
            flags = owned.scalar(_i32(), (max(len(self._fields), 1),))
            clones = [
                _place_clone(owned, field) if _is_device_clonable(field) else None
                for field in self._fields
            ]
            owned.finalize()
            finalized = True
            # Every clone is placed before the first copy launches a kernel. See lesson
            # L20261111-b6tj.
            for field, clone in zip(self._fields, clones, strict=True):
                if clone is not None:
                    clone.copy_from(field)
        except BaseException:
            _discard_clone_tree(owned, finalized=finalized)
            self.mode = None
            raise
        self._owned, self._flags = owned, flags
        self._copies = [
            clone if clone is not None or _is_taichi_field(field) else _host_copy(field)
            for field, clone in zip(self._fields, clones, strict=True)
        ]

    def restore(self) -> int:
        try:
            if self._owned is None:
                return self._restore_from_host()
            from tifem.Sim_managers.strategies._state_compare_kernels import (
                mark_differences,
            )

            device = [
                (k, field, copy)
                for k, (field, copy) in enumerate(zip(self._fields, self._copies, strict=True))
                if copy is not None and not isinstance(copy, np.ndarray)
            ]
            for k, field, copy in device:
                mark_differences(field, copy, self._flags, k)
            changed = self._flags.to_numpy() if device else ()
            written = 0
            for k, field, copy in device:
                if changed[k] != 0:
                    field.copy_from(copy)
                    written += 1
            for field, copy in zip(self._fields, self._copies, strict=True):
                if isinstance(copy, np.ndarray):
                    written += _restore_host_copy(field, copy)
            return written
        finally:
            self.release()

    def release(self) -> None:
        """Destroy the clone tree and drop every copy (idempotent); :meth:`record` stays."""
        owned, self._owned, self._flags = self._owned, None, None
        self._copies = []
        if owned is not None:
            owned.release()

    def _plan(self) -> tuple[str, str | None, tuple[int, int] | None]:
        """``(mode, reason for the host path, (free, total) device bytes or None)``."""
        if not any(_is_device_clonable(field) for field in self._fields):
            return "host", "no Taichi field to clone", None
        from tisolvers.utils.snode_trees import SNODE_TREE_LIMIT, snode_trees_in_use

        if snode_trees_in_use() >= SNODE_TREE_LIMIT:
            return "host", "no free SNode tree slot", None
        arch = _runtime_arch()
        if arch == "cpu":
            return "device", None, None
        if arch != "cuda":
            return "host", f"the free memory of arch {arch!r} cannot be checked", None
        memory = _cuda_memory_info()
        if memory is None:
            return "host", "the free CUDA memory could not be read", None
        free, total = memory
        needed = self.clone_bytes
        margin = clone_margin_bytes(total)
        if free - needed < margin:
            return (
                "host",
                f"{free} B free of {total} B: the {needed} B of clones would leave less than "
                f"the {margin} B margin",
                memory,
            )
        return "device", None, memory

    def _restore_from_host(self) -> int:
        return sum(
            _restore_host_copy(field, copy)
            for field, copy in zip(self._fields, self._copies, strict=True)
            if copy is not None
        )


def _runtime_arch() -> str:
    """``"cpu"``, ``"cuda"`` or the Taichi name of another arch of the live program."""
    import taichi as ti

    arch = ti.lang.impl.current_cfg().arch
    if arch == ti.cuda:
        return "cuda"
    if arch in (ti.x64, ti.arm64):
        return "cpu"
    return str(getattr(arch, "name", arch))


def _cuda_memory_info() -> tuple[int, int] | None:
    from tifem.utils._cuda_memory import cuda_memory_info

    return cuda_memory_info()


def _discard_clone_tree(owned: Any, *, finalized: bool) -> None:
    """Free the clone tree of a ``take`` that failed, finalized or not.

    Taichi refuses every kernel launch while a ``FieldsBuilder`` is unfinalized, and
    ``OwnedFields.release`` frees only a finalized tree, so a builder abandoned during
    placement is finalized first (its partial tree is never used) and then destroyed.
    """
    if not finalized:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                owned.finalize()
        except Exception:
            return  # nothing to release; the original error is raised by the caller
    owned.release()


def _i32() -> Any:
    import taichi as ti

    return ti.i32


def _is_device_clonable(field: Any) -> bool:
    return _is_taichi_field(field) and all(int(n) > 0 for n in field.shape)


def _payload_bytes(field: Any) -> int:
    from tifem.Sim_managers.allocation.field_allocator import field_payload_bytes

    return field_payload_bytes(field)


def _host_copy(field: Any) -> np.ndarray | None:
    if _is_taichi_field(field) and not _is_device_clonable(field):
        return None
    return np.array(field.to_numpy(), copy=True)


def _restore_host_copy(field: Any, copy: np.ndarray) -> int:
    # Bytes, not values: -0.0, NaN payloads and integer flags are restored exactly.
    if field.to_numpy().tobytes() == copy.tobytes():
        return 0
    field.from_numpy(copy)
    return 1


def _place_clone(owned: Any, field: Any) -> Any:
    """Place a field with ``field``'s dtype, shape and element layout in ``owned``'s tree."""
    from taichi.lang.matrix import MatrixField

    shape = tuple(int(n) for n in field.shape) or None
    if isinstance(field, MatrixField):
        if getattr(field, "ndim", 2) == 1:
            return owned.vector(field.n, field.dtype, shape)
        return owned.matrix(field.n, field.m, field.dtype, shape)
    return owned.scalar(field.dtype, shape)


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
