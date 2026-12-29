"""Decks and rank program of the coupled spall and shear centroid-slab tests.

Both decks are the 3-D expanding-shell demo (``examples/fem/demos/26_zhang2023_expanding_shell``,
``config_3d.yaml``: Johnson-Cook, Gruneisen EOS, coupled forward-Euler damage, uniform yield
scatter) with erosion off:

- ``"box"``: 4 x 2 x 1 cubes of 10 um between fixed end faces, torn apart at ``x = 20 um`` by its
  start velocity, with a follower pressure on the ``y`` face. Two ranks cut it on the plane that
  tears; three ranks also cut it inside a column of cells, so an interface turns a corner.
- ``"fast_box"``: the same box with one half at rest and the other torn off ten times as fast, for
  :data:`FAST_STEPS` steps. The spall drive jumps in the first step, in the cells of one rank
  only, and the sweep of every rank is split.
- ``"shell"``: the demo's own geometry, sets, loads and time settings on a coarse mesh of its
  generator, a few steps long.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

DEMO = (
    Path(__file__).resolve().parents[4]
    / "examples"
    / "fem"
    / "demos"
    / "26_zhang2023_expanding_shell"
)

EDGE = 10.0e-6
CELLS = (4, 2, 1)
CUT = 2.0 * EDGE
"""The plane two ranks share and the box's fastest stretch."""
SPEED = 150.0
"""Start velocity [m/s] of the box halves, away from :data:`CUT`."""
PRESSURE = 5.0e8
BOX_STEPS = 24
"""Past two deformed-mesh CFL refreshes, which come every ten steps."""
FAST_STEPS = 10
"""Steps of ``"fast_box"``. Its first step, sized without a drive, stretches the cells next to
:data:`CUT` by about 0.03, more than twice the volumetric strain at which spall starts. A smooth
growth does not split a sweep, however fast: the step then follows the tangent down."""
BOXES = {
    "box": (SPEED * np.array([-1.2, -1.0, 0.0, 1.0, 1.2]), BOX_STEPS),
    "fast_box": (10.0 * SPEED * np.array([0.0, 0.0, 0.0, 1.0, 1.2]), FAST_STEPS),
}
"""Start velocity on the planes ``x = 0, 10, ... 40 um`` and step count of the box decks."""
BOX_GC_SHEAR = 760.0
"""Shear fracture energy of the box, a tenth of the demo's, so the shear field also grows within
:data:`BOX_STEPS`."""
SHELL_EDGE = 125.0e-6
SHELL_STEPS = 40

NODAL = ("Force", "Displacement", "Velocity", "Acceleration", "Phi", "Phi_shear")
ELEMENT = ("Stress", "Strain", "PEEQ", "E_int_eos", "psi_vol_eos_full", "W_p_dev")


def demo_raw(distributed: bool, axis: str = "auto") -> dict[str, Any]:
    """The 3-D demo config with erosion off, as a mapping; ``distributed`` adds the slab block."""
    import yaml

    raw = yaml.safe_load((DEMO / "config_3d.yaml").read_text(encoding="utf-8"))
    raw["physics"]["damage"]["erosion"]["enabled"] = False
    if distributed:
        raw["parallel"] = {"decomposition": "centroid_slab", "axis": axis, "check_ghosts": 1}
        raw["allow_experimental"] = True
    return raw


def _write_box(path: Path) -> None:
    import meshio

    from _helpers.parallel_programs import box_mesh

    points, conn = box_mesh(*CELLS, spacing=(EDGE,) * 3)
    x, y, z = points.T
    sets = {
        "cut_top": np.isclose(x, CUT) & (y == y.max()),
        "y_min": y == 0.0,
        "y_max": y == y.max(),
        "z_min": z == 0.0,
        "z_max": z == z.max(),
    }
    mesh = meshio.Mesh(
        points,
        [("hexahedron", conn)],
        cell_sets={"0": [np.arange(len(conn), dtype=np.int64)]},
        point_sets={name: np.flatnonzero(mask) for name, mask in sets.items()},
    )
    meshio.write(str(path), mesh, file_format="abaqus")


def _write_shell(path: Path) -> None:
    spec = importlib.util.spec_from_file_location("gen_mesh_26", DEMO / "gen_mesh.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.write(path, SHELL_EDGE, None, 1.0e-3)


def write_mesh(directory: Path, deck: str) -> None:
    """Write the deck's mesh, once, before the ranks start."""
    (_write_box if deck in BOXES else _write_shell)(directory / f"{deck}.inp")


def config(directory: Path, deck: str, distributed: bool):
    from tifem.Sim_managers.config.schema import SimConfig

    return SimConfig(**raw_config(directory, deck, distributed))


def raw_config(directory: Path, deck: str, distributed: bool) -> dict[str, Any]:
    """The deck's config as a mapping."""
    raw = demo_raw(distributed, "x" if deck in BOXES else "auto")
    raw["mesh"]["file"] = str(directory / f"{deck}.inp")
    raw["output"] = {
        "directory": str(directory / ("out" if distributed else "serial")),
        "frequency": 1000,
        "fields": [],
    }
    if deck == "shell":
        raw["solver"]["time"]["n_steps"] = SHELL_STEPS
        return raw
    raw["materials"][0]["PF_model"]["params"]["asb"]["Gc"] = BOX_GC_SHEAR
    raw["solver"]["time"].update(total=1.0, n_steps=BOXES[deck][1])
    raw["boundary_conditions"] = {
        "dirichlet": [
            {"field": "displacement", "region": region, "components": [axis], "value": 0.0}
            for region, axis in (("y_min", "y"), ("z_min", "z"), ("z_max", "z"))
        ],
        "loads": [{"type": "pressure", "region": "y_max", "value": PRESSURE}],
    }
    return raw


def start_box(manager, sim, speeds: np.ndarray) -> None:
    """The start velocity, and on a piece wrong values in every ghost row.

    The start refresh must replace them before the first force evaluation reads them.
    """
    points = sim.position.to_numpy()
    velocity = np.zeros_like(points)
    velocity[:, 0] = np.interp(points[:, 0], EDGE * np.arange(5), speeds)
    run = manager.parallel_run
    if run is not None:
        ghosts = ~run.local.owned_mask
        velocity[ghosts] = 1.0e3
        displacement = np.zeros_like(points)
        displacement[ghosts] = EDGE
        sim.Displacement.from_numpy(displacement)
        sim.Displacement0.from_numpy(displacement)
        for name, value in (("Phi", 0.5), ("Phi_shear", 0.25)):
            damage = np.zeros(len(points))
            damage[ghosts] = value
            getattr(sim, name).from_numpy(damage)
    sim.Velocity.from_numpy(velocity)
    sim.Velocity0.from_numpy(velocity)


def _skip_shear_publication(run, sim) -> None:
    """Sum the shear residual into the owners without publishing the sums."""
    expect, assemble = run.expect_assembly, run.assemble
    shear = sim.Force_phi_shear

    def expect_assembly(storage, schedule=None):
        if storage is not shear:
            return expect(storage, schedule)
        run.pending = run.field(storage).prepare_assembly(publish=False)

    def assemble_field(storage, schedule=None):
        if storage is not shear:
            return assemble(storage, schedule)
        field, pending = run.field(storage), run.pending
        if pending is None or pending.field is not field:
            pending = field.prepare_assembly(publish=False)
        run.pending = None
        field.assemble(publish=False, pending=pending)

    run.expect_assembly = expect_assembly
    run.assemble = assemble_field


def coupled_program(ctx, directory: Path, deck: str, fault: str | None = None):
    """Run ``deck`` serially (one rank) or distributed and return its history.

    ``fault``: ``"unpublished"`` leaves the ghosts of the shear residual at their partial sums;
    ``"shear_abort"`` makes rank 1 raise inside its shear sweep once a step has been taken, after
    the ranks promised the shear assembly; ``"shear_rejected"`` makes it raise between its spall
    and shear sweeps, so the promise itself is refused; ``"nan_drive"`` puts a NaN into the spall
    drive of rank 1's last element, away from the cut. These three return the failure's text, the
    shear sweeps finished before it and the number of shear assemblies this rank entered.

    Returns ``(node_ids, element_ids, history, controls, max_ghost_ulp)``; the ids are ``None``
    on the serial run. The box records every step, the shell the last one.
    """
    from unittest.mock import patch

    from tifem.parallel.runtime import ParallelFailure
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    distributed = ctx.size > 1
    manager = UnifiedSimManager(
        config=config(directory, deck, distributed), context=ctx if distributed else None
    )
    strategy, run = manager.strategy, manager.parallel_run
    operators = manager.components.fe_operators
    sim = operators["mechanical"].sim
    if deck in BOXES:
        start_box(manager, sim, BOXES[deck][0])
    if fault == "unpublished":
        _skip_shear_publication(run, sim)
    if fault == "shear_abort" and ctx.rank == 1:
        operator = operators["phase_field_shear"]
        assemble = operator.assemble_residual

        def fail(**kwargs):
            if strategy._step_count > 1:  # the step under way, counted from 1
                raise RuntimeError("local shear residual failure")
            return assemble(**kwargs)

        operator.assemble_residual = fail
    if fault == "shear_rejected" and ctx.rank == 1:
        from tifem.Sim_managers.strategies._pf_helper import SPALL

        enforce = strategy._enforce_irreversibility

        def fail_between_sweeps(field_tag):
            enforce(field_tag)
            if field_tag is SPALL and strategy._step_count > 1:
                raise RuntimeError("local failure before the shear promise")

        strategy._enforce_irreversibility = fail_between_sweeps
    if fault == "nan_drive" and ctx.rank == 1:
        update_bcs = strategy._update_bcs
        centres = run.local.points[run.local.connectivity].mean(axis=1)
        last_element = int(np.argmax(centres[:, 0]))

        def poison(t):
            update_bcs(t)
            if strategy._step_count > 1:
                sim.psi_vol_eos_full[last_element, 0] = np.nan

        strategy._update_bcs = poison
    history: dict[str, np.ndarray] = {}
    times, sweeps, tangents = [], [], []
    substeps = strategy._damage_substeps

    def counted(field_tag):
        sweeps.append(substeps(field_tag))
        return sweeps[-1]

    strategy._damage_substeps = counted
    advance = strategy._advance_execution_step
    last = BOXES[deck][1] if deck in BOXES else SHELL_STEPS

    def observe(step):
        result = advance(step)
        times.append(result.dt)
        tangents.append([driver.last_k2() for driver in strategy._reaction_drivers])
        if deck in BOXES or step + 1 == last:
            for name in (*NODAL, *ELEMENT):
                history[f"{step + 1}/{name}"] = getattr(sim, name).to_numpy()
        return result

    finish = strategy._finish_execution_step

    def finished():
        finish()
        tangents.append([driver.last_k2() for driver in strategy._reaction_drivers])

    try:
        with (
            patch.object(strategy, "_advance_execution_step", side_effect=observe),
            patch.object(strategy, "_finish_execution_step", side_effect=finished),
        ):
            manager.run()
    except ParallelFailure as exc:
        if fault in ("shear_abort", "shear_rejected", "nan_drive"):
            calls = run.field(sim.Force_phi_shear).counters()["calls"]
            return str(exc), sum(sweeps[1::2]), calls["assemble"]
        raise
    controls = {
        "steps": strategy._step_count,
        "dt": np.array(times),
        # Spall and shear alternate, one entry per damage update.
        "sweeps": np.array(sweeps, dtype=np.int64),
        # Per step the drivers' tangents after the damage update, then those the next step
        # is sized with.
        "tangents": np.array(tangents).reshape(-1, 2, len(strategy._reaction_drivers)),
        "h0": strategy._cfl_h0,
        "courant": strategy._stable_courant,
        "products": strategy._stable_courant_products,
        "dt_diff": tuple(driver.dt_diff for driver in strategy._reaction_drivers),
        "yield_scale": sim.yield_scale_by_elem.to_numpy(),
        "mass_phi": sim.Mass_phi.to_numpy(),
        "mass_phi_shear": sim.Mass_phi_shear.to_numpy(),
    }
    if not distributed:
        return None, None, history, controls, 0
    return run.local.node_ids, run.local.element_ids, history, controls, run.max_ghost_ulp
