"""Rank program of the distributed element erosion tests.

The decks are those of ``_helpers/parallel_coupled`` with erosion on. In the box, element
``2 i + j`` sits in column ``i`` along x and row ``j`` along y; two ranks hold the columns
``0, 1`` and ``2, 3`` and share the six nodes of the plane between them, whose bottom edge
(:data:`CUT_EDGE`) belongs to elements 2 and 4 alone and whose top edge (:data:`CUT_TOP`), on the
pressure face, to elements 3 and 5.

Which elements erode, and when, is set by :data:`SCRIPTS` through the latch a host criterion
uses (``erosion_latch``), so the cases do not depend on where the damage grows. ``"tear"``
instead erodes by its own spall damage.

The scripts of :data:`KEPT` run in ``mode: compression_only``. There a step names what happens to
its elements: ``"pressure"`` leaves them their mass and pressure (latch 1), ``"guard"`` deletes
them as the inversion guard does, from either state, and ``"collapse"`` as the collapse trigger
does (latch 2). ``"kept_tear"`` erodes by its damage and ``"crush"`` by the real criterion on
``det F`` and the real guard.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from _helpers.parallel_coupled import BOXES, FAST_STEPS, NODAL, SPEED, raw_config, start_box
from _helpers.parallel_coupled import ELEMENT as STATE

STEPS = 30
LOG_INTERVAL = 5
CUT_EDGE, CUT_TOP = (12, 13), (16, 17)
"""Global ids of the two cut nodes at ``y = 0`` and of the two on the pressure face."""
DRIVE = 50.0
"""Prescribed ``y`` velocity [m/s] of :data:`CUT_TOP` in ``"driven"``."""
SQUEEZE = SPEED * np.array([-1.2, -1.0, 0.0, 1.0, -4.0])
"""Start velocity on the x planes in ``"collapse"``: the cells of rank 0 stretch, the outer cells
of rank 1 (elements 6 and 7) are compressed, by about 7 % at their turning point near step 4."""
SLOW_DAMAGE = 20.0
"""Factor on both damage viscosities in ``"collapse"``. The diffusion limit, which does not follow
the deformed length, is then above the P-wave limit, which does."""
TEAR_THRESHOLD = 2.0e-3
"""Element-mean spall damage that erodes ``"tear"``. The coupled box reaches five times that at
every node of the cut by step 24 (``test_parallel_explicit_coupled.py``), so an element there
passes it with half its nodes undamaged."""

SCRIPTS: dict[str, dict[int, Any]] = {
    "off": {},  # erosion disabled
    "quiet": {},  # enabled, nothing erodes
    "tear": {},
    # Rank 0 alone: first away from the cut, then at it.
    "one_rank": {6: [0], 10: [2]},
    # The two elements of CUT_EDGE, rank 0's first.
    "staggered": {6: [2], 10: [4]},
    # On rank 0, while the shortest live element is on rank 1.
    "collapse": {4: [3]},
    "lost_piece": {8: [0, 1, 2, 3]},
    # One element of CUT_TOP, on rank 0; the other one keeps its face of the pressure region.
    "loaded": {6: [3]},
    # The two elements of CUT_TOP, whose nodes move at DRIVE.
    "driven": {6: [3], 10: [5]},
    # In the first step, whose damage sweep is split, and in the last one.
    "split": {1: [4], FAST_STEPS: [2]},
    "shell": {10: slice(0, None, 31), 20: slice(5, None, 31)},
}
"""Per case the global elements latched in a step (counted from 1)."""

CLOSING = SPEED * np.array([1.2, 1.0, 0.0, -1.0, -1.2])
"""Start velocity on the x planes that presses the two halves of the box together."""
CRUSH_JACOBIANS = {"min_jacobian": 0.99, "delete_jacobian": 0.97}
"""Thresholds of ``"crush"``, whose halves close at twice :data:`CLOSING`: the cells next to the
cut lose about 0.6 % of their volume per step until a wave has crossed them, about eight steps."""

KEPT: dict[str, dict[int, dict[str, Any]]] = {
    "kept_quiet": {},
    "kept_tear": {},
    "crush": {},
    # One element on each side of the cut, pressed on after it eroded. No node loses its last
    # live element.
    "reload": {4: {"pressure": [2]}, 8: {"pressure": [5]}},
    # The two elements of CUT_EDGE lose their phase field together, then their mass, rank 0's
    # first: each deletion is on one rank only.
    "guard": {4: {"pressure": [2, 4]}, 6: {"guard": [2]}, 10: {"guard": [4]}},
    # CUT_EDGE loses its last phase field on rank 1 while the pressure-only element of rank 0
    # still holds it.
    "handover": {6: {"pressure": [2]}, 10: {"guard": [4]}},
    "kept_collapse": {2: {"pressure": [0]}, 4: {"collapse": [3]}},
    # All three in one step, on three ranks of four; rank 0 never has an event.
    "mixed": {
        3: {"pressure": [7]},
        6: {"pressure": [2], "guard": [7], "collapse": [5]},
        12: {"guard": [2]},
    },
    "kept_shell": {
        10: {"pressure": slice(0, None, 31)},
        20: {"guard": slice(0, None, 62), "collapse": slice(5, None, 31)},
    },
}
"""Per ``compression_only`` case what happens to which global elements in a step."""

LATCHES = {"pressure": (1, 1), "guard": (2, 3)}
"""The latch and the reason code of the two entries a :data:`KEPT` script adds to the criterion."""

ELEMENT = (*STATE, "eroded", "W_e")
EXACT = ("eroded", "frozen")


def last_step(script: str) -> int:
    """The steps of a box script: fewer for the two that start fast."""
    return FAST_STEPS if script in ("split", "collapse", "kept_collapse") else STEPS


def latch_after(script: str, step: int, count: int = 8) -> np.ndarray:
    """The latch of the ``count`` elements after ``step`` of a scripted :data:`KEPT` case."""
    latch = np.zeros(count, dtype=np.int8)
    for when, entry in KEPT[script].items():
        for kind, elements in entry.items():
            if when <= step:
                latch[elements] = 1 if kind == "pressure" else 2
    return latch


def erosion_program(ctx, directory: Path, script: str, fault: str | None = None, steps=None):
    """Run ``script`` serially (one rank) or distributed, for ``steps`` or all of its steps.

    ``fault``: ``"ghosts_counted"`` lets every rank book the shared nodes in the ledger;
    ``"no_count"`` and ``"no_mass"`` skip the sum over the ranks of the live-element counts and of
    the rebuilt masses, ``"no_phase_count"`` that of the elements with a phase field alone,
    ``"no_min"`` the minimum of their element lengths; ``"fail_in_check"`` and
    ``"fail_in_event"`` make rank 1 raise in the criterion and between two exchanges of the event,
    and return the failure's text and the steps finished. ``"one_sided"`` changes no result: rank 0 finds a mass that moved on a node no eroded
    element touches, in step 6, and the event buffers of rank 1 hold nothing.

    Returns a dict: ``nodes`` and ``elements`` (global ids, ``None`` on the serial run),
    ``history`` (fields by ``"<step>/<name>"``; the shell keeps its last step only), ``dt``,
    ``dt_base`` (after each step), ``sweeps`` (sub-sweeps of every damage update), ``rows`` and
    ``events`` of the ledger, ``checks`` (status checks per step), ``assemblies`` (per field, after
    each step), ``full`` (per event, whether this rank asked to restate every node and whether it
    did), ``reads`` (full reads of the erosion reasons), ``lengths`` (per collapse, this rank's
    smallest live element length and the one it used), ``ulp`` and ``output``.
    """
    from unittest.mock import patch

    from tifem.parallel.runtime import ParallelFailure
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    distributed = ctx.size > 1
    deck = "shell" if script in ("shell", "kept_shell") else "box"
    collapse = script in ("collapse", "kept_collapse")
    raw = raw_config(directory, deck, distributed)
    output = directory / f"{script}-{ctx.size}-{fault}"
    raw["output"].update(directory=str(output), format="npz", frequency=1)
    erosion = raw["physics"]["damage"]["erosion"]
    erosion.update(enabled=script != "off", log_interval=LOG_INTERVAL)
    if script in KEPT:
        # The threshold on det F is out of reach; the mode needs one without a damage threshold.
        erosion.update(mode="compression_only", min_jacobian=0.2)
    if script == "crush":
        erosion.update(CRUSH_JACOBIANS)
    if script in ("tear", "kept_tear"):
        erosion.update(phi_threshold=TEAR_THRESHOLD, field="spall", require="element_mean")
    if collapse:
        for name in ("pf_viscosity", "pf_viscosity_asb"):
            raw["physics"]["damage"][name] *= SLOW_DAMAGE
    if deck == "box":
        raw["solver"]["time"]["n_steps"] = steps or last_step(script)
    if script == "driven":
        raw["boundary_conditions"]["dirichlet"].append(
            {"field": "velocity", "region": "cut_top", "components": ["y"], "value": DRIVE}
        )
    manager = UnifiedSimManager(config=SimConfig(**raw), context=ctx if distributed else None)
    strategy, run = manager.strategy, manager.parallel_run
    sim = manager.components.fe_operators["mechanical"].sim
    if deck == "box":
        speeds = {
            "split": BOXES["fast_box"][0], "collapse": SQUEEZE, "kept_collapse": SQUEEZE,
            "reload": CLOSING, "crush": 2.0 * CLOSING,
        }  # fmt: skip
        start_box(manager, sim, speeds.get(script, BOXES[deck][0]))
    start = strategy._start_erosion

    def start_scripted():
        start()
        if strategy._erosion is not None:
            _install(strategy, _entries(script))
            _break(strategy._erosion, fault, ctx.rank)
            if run is not None:
                _watch(strategy._erosion, out)

    strategy._start_erosion = start_scripted
    substeps = strategy._damage_substeps

    def counted_substeps(field_tag):
        out["sweeps"].append(substeps(field_tag))
        return out["sweeps"][-1]

    strategy._damage_substeps = counted_substeps
    checks = {"n": 0}
    if run is not None:
        check = run.status.check

        def counted(*args, **kwargs):
            checks["n"] += 1
            return check(*args, **kwargs)

        run.status.check = counted
    out: dict[str, Any] = {
        "nodes": None if run is None else run.local.node_ids,
        "elements": None if run is None else run.local.element_ids,
        "history": {}, "dt": [], "dt_base": [], "checks": [], "assemblies": [],
        "sweeps": [], "full": [], "reads": [], "lengths": [],
    }  # fmt: skip
    last = raw["solver"]["time"]["n_steps"]
    advance = strategy._advance_execution_step

    def observe(step):
        before = checks["n"]
        if collapse and step == 0:
            strategy._dt_base *= 0.5  # as a deformed-mesh check would have cut it
        result = advance(step)
        out["dt"].append(result.dt)
        out["dt_base"].append(strategy._dt_base)
        out["checks"].append(checks["n"] - before)
        if run is not None:
            out["assemblies"].append(
                {name: f.counters()["calls"]["assemble"] for name, f in run.fields.items()}
            )
        if strategy._erosion is not None and (deck == "box" or step + 1 == last):
            out["history"].update(
                {f"{step + 1}/{name}": value for name, value in _state(strategy, sim).items()}
            )
        return result

    try:
        with patch.object(strategy, "_advance_execution_step", side_effect=observe):
            manager.run()
    except ParallelFailure as exc:
        if fault in ("fail_in_check", "fail_in_event"):
            return str(exc), len(out["dt"])
        raise
    driver = strategy._erosion
    out.update(
        dt=np.array(out["dt"]),
        dt_base=np.array(out["dt_base"]),
        rows=[] if driver is None else driver.rows,
        events=[] if driver is None else driver.events,
        ulp=0 if run is None else run.max_ghost_ulp,
        output=output,
    )
    return out


def _state(strategy, sim) -> dict[str, np.ndarray]:
    mech = strategy._erosion.mech
    fields = {name: getattr(sim, name) for name in (*NODAL, *STATE)}
    fields.update(
        Mass=sim.Mass,
        Mass_phi=sim.Mass_phi,
        Mass_phi_shear=sim.Mass_phi_shear,
        frozen=strategy._frozen_dev,
        eroded=mech.eroded,
        W_e=mech._ero_w,
    )
    return {name: field.to_numpy() for name, field in fields.items()}


def _entries(script: str) -> dict[int, dict[str, Any]]:
    """The script by step and kind; ``"erode"`` is the deletion of ``mode: delete``."""
    if script in KEPT:
        return KEPT[script]
    kind = "collapse" if script == "collapse" else "erode"
    return {step: {kind: elements} for step, elements in SCRIPTS[script].items()}


def _install(strategy, script: dict[int, dict[str, Any]]) -> None:
    """Latch the scripted elements after the criterion, the collapsed ones after its trigger."""
    driver, run = strategy._erosion, strategy.parallel_run
    mech = driver.mech
    count = len(driver.conn) if run is None else run.global_elements
    criterion, trigger = mech.erosion_check, driver._latch_collapsed

    def chosen(kind):
        """This rank's elements of ``kind`` in the step under way, counted from 1, or ``None``."""
        elements = script.get(strategy._step_count, {}).get(kind)
        if elements is None:
            return None
        mask = np.zeros(count, dtype=bool)
        mask[elements] = True
        return mask if run is None else mask[run.local.element_ids]

    def check():
        n = criterion()
        mask = chosen("erode")
        if mask is not None:
            n += mech.erosion_latch(mask, 1)
        for kind, (latch, reason) in LATCHES.items():
            mask = chosen(kind)
            if mask is not None:
                n += _set_latch(mech, mask, latch, reason)
        return n

    def collapsed():
        n, mask = trigger(), chosen("collapse")
        return n if mask is None else n + mech.erosion_latch(mask, 4)

    mech.erosion_check, driver._latch_collapsed = check, collapsed


def _set_latch(mech, mask: np.ndarray, latch: int, reason: int) -> int:
    """Raise the elements of ``mask`` below ``latch`` to it, as the criterion kernel would."""
    state, reasons = mech.eroded.to_numpy(), mech._ero_new.to_numpy()
    new = mask & (state < latch)
    state[new], reasons[new] = latch, reason
    mech.eroded.from_numpy(state)
    mech._ero_new.from_numpy(reasons)
    return int(np.count_nonzero(new))


def _watch(driver, out: dict[str, Any]) -> None:
    """Record what the rank finds alone in an event (``full``, ``reads`` and ``lengths``)."""
    agree, reasons = driver._agree_full, driver.mech.erosion_new_reasons
    reduce = driver.run.reduce

    def agree_full(full):
        out["full"].append((bool(full), agree(full)))
        return out["full"][-1][1]

    def new_reasons():
        out["reads"].append(driver.strategy._step_count)
        return reasons()

    def reduced(op, value):
        result = reduce(op, value)
        if op == "min":
            out["lengths"].append((value, result))
        return result

    driver._agree_full, driver.mech.erosion_new_reasons = agree_full, new_reasons
    driver.run.reduce = reduced


def _break(driver, fault: str | None, rank: int) -> None:
    from tifem.Sim_managers.strategies._erosion_kernels import live_elements_kernel

    def count_alone(live, gone_state):
        live_elements_kernel(driver.sim.ICON, driver.mech.eroded, gone_state, live)

    if fault == "ghosts_counted":
        driver._owned_dev.fill(1)
    elif fault == "no_count":
        driver._count_live = count_alone
    elif fault == "no_phase_count":
        count = driver._count_live
        driver._count_live = lambda live, gone_state: (
            count_alone if live is driver._live_phase else count
        )(live, gone_state)
    elif fault == "no_mass":
        driver._complete_lump = lambda mass_field: None
    elif fault == "no_min":
        reduce = driver.run.reduce
        driver.run.reduce = lambda op, value: value if op == "min" else reduce(op, value)
    elif fault == "one_sided" and rank == 1:
        driver._new_capacity = driver._node_capacity = 0
    elif fault == "one_sided":
        check = driver.mech.erosion_check

        def drift():
            if driver.strategy._step_count == 6:
                mass = driver.sim.Mass.to_numpy()
                mass[driver.run.local.node_ids == 0] *= 1.0 + 1.0e-6
                driver.sim.Mass.from_numpy(mass)
            return check()

        driver.mech.erosion_check = drift
    elif fault == "fail_in_check" and rank == 1:
        criterion = driver.mech.erosion_check

        def fail():
            if driver.strategy._step_count > 1:
                raise RuntimeError("local criterion failure")
            return criterion()

        driver.mech.erosion_check = fail
    elif fault == "fail_in_event" and rank == 1:

        def fail_in_event():
            raise RuntimeError("local failure inside the event")

        driver._mark_touched = fail_in_event
