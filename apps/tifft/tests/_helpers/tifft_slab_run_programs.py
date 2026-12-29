"""Rank programs of the x-slab manager tests; run by ``tidist.testing.run_ranks``.

A serial reference runs in a process of its own, as one rank without a context. The file itself is
the program of the launcher's failure test: the launcher's ``main`` with a manager whose rank 1
fails while rank 0 is blocked.
"""

from __future__ import annotations

import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

VOIGT = ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")
PATH = {
    "eps_xx": [[0.0, 0.0], [1.0, 1e-3], [2.0, 2e-3], [3.0, 5e-4]],
    "eps_xy": [[0.0, 0.0], [1.0, 0.0], [2.0, 6e-4], [3.0, 9e-4]],
    "eps_zz": [[0.0, 0.0], [1.0, -4e-4], [3.0, -4e-4]],
}
"""A load path that turns, so that every increment has another direction."""
PHASE_KEYS = (
    "stagger_iterations",
    "stagger_converged",
    "iterations",
    "residual_norm",
    "final_delta",
    "phi_max_abs_delta",
    "phi_relative_l2",
    "strain_relative_l2",
)
"""What the staggered loop decides on, from the diagnostics of a step."""
BLOCKED_S = 3600.0
"""How long rank 0 would stay blocked if nothing ended it."""


FRACTURE = {
    "het": ({"Gc": 0.1, "ell": 0.5}, {"Gc": 0.4, "ell": 0.4}),
    "hom": ({"Gc": 0.1, "ell": 0.5}, {"Gc": 0.1, "ell": 0.5}),
    "inclusion": (None, {"Gc": 2e-3, "ell": 0.5}),
}
"""Fracture parameters of the two materials of a damaged deck. ``inclusion``: only material 1 breaks,
and it fills only a part of the first two x planes, so the later slabs have no phase-field voxel."""


NEWTON = {
    "type": "newton_krylov",
    "linear_solver": "gmres",
    "krylov_restart": 100,
    "newton_maxiter": 30,
}
J2_SMALL = {
    "type": "PowerLawSimp",
    "Elastic": {"K": 10_000.0, "G": 5_000.0},
    "Plastic": {"sigma0": 100.0, "K": 200.0, "n": 0.2, "p0": 0.001},
}
ELASTIC_SMALL = {"type": "Elastic", "Elastic": {"K": 8_000.0, "G": 3_000.0}}


def _j2_finite(tauy0: float) -> dict:
    return {
        "type": "J2FiniteStrain",
        "Plastic": {"K": 0.833, "mu": 0.386, "H": 0.1, "tauy0": tauy0},
    }


def _stvk(K: float, G: float) -> dict:
    return {"type": "Elastic", "Elastic": {"K": K, "G": G}}


SMALL_LOAD = {
    "eps_xx": [0.0, 0.01, 0.02, 0.017],
    "eps_yy": [0.0, -0.002, -0.004, -0.0034],
    "eps_xy": [0.0, 0.0, 0.006, 0.005],
}
SHEAR = {"F_xy": [0.0, 0.1, 0.2, 0.1]}
STRETCH = {"F_xx": [1.0, 1.02, 1.04, 1.03]}
LAWS: dict[str, dict[str, Any]] = {
    "j2": {"materials": (J2_SMALL, ELASTIC_SMALL), "load": SMALL_LOAD},
    "j2-inclusion": {
        "materials": (ELASTIC_SMALL, J2_SMALL),
        "load": SMALL_LOAD,
        "phases": "inclusion",
    },
    "stvk": {
        "materials": (_stvk(0.833, 0.386), _stvk(8.33, 3.86)),
        "load": SHEAR,
        "mechanical": {"rtol": 1e-8, "atol": 1e-10},
    },
    "finite-j2": {
        "materials": (_j2_finite(0.01), _j2_finite(0.02)),
        "load": STRETCH,
        "schedule": "multiplicative_pure_shear",
        "mechanical": {"rtol": 1e-6, "atol": 1e-8},
        "phases": "spheres",
        "spacing": [1.0 / 3.0] * 3,
    },
    "finite-j2-inclusion": {
        "materials": (_stvk(0.833, 0.386), _j2_finite(0.01)),
        "load": STRETCH,
        "schedule": "multiplicative_pure_shear",
        "mechanical": {"rtol": 1e-6, "atol": 1e-8},
        "phases": "inclusion",
    },
}
"""Decks that need Newton steps. The last load of each path unloads.

The laws, moduli and tolerances are those of serial decks that converge:

- ``j2``: ``tests/integration/aniso/test_plastic_pff_load_step_transaction.py``, which reaches the
  strain of the second step in one increment. The moduli of the elastic law are those of the second
  material of ``examples/fft/demos/07_anisotropic_plasticity``: with equal moduli an elastic
  unloading would start in equilibrium;
- ``stvk``: ``examples/fft/demos/05_hyperelasticity_homogenization``, one step of ten times this
  shear;
- ``finite-j2``: ``tests/integration/finite_strain/test_j2_finite_strain_load_steps.py``, with its
  microstructure and increments.

The ``inclusion`` decks put the plastic material into the first two x planes and an elastic one
elsewhere, so the later slabs have no plastic voxel.
"""


def add_law(raw: dict, name: str) -> None:
    """Turn ``raw`` into the deck ``LAWS[name]``."""
    law = LAWS[name]
    raw["materials"] = [{"id": k, **material} for k, material in enumerate(law["materials"])]
    load = {**dict.fromkeys(VOIGT, 0.0)} if "eps_xx" in law["load"] else {
        f"F_{a}{b}": float(a == b) for a in "xyz" for b in "xyz"
    }  # fmt: skip
    for key, values in law["load"].items():
        load[key] = {"type": "tabular", "table": [[float(t), v] for t, v in enumerate(values)]}
    raw["loading"] = {
        "control": "strain",
        "components": [{"field": key, "value": value} for key, value in load.items()],
    }
    raw["grid"]["spacing"] = law.get("spacing", raw["grid"]["spacing"])
    raw["solver"]["mechanical"].update(law.get("mechanical", {}))
    if "eps_xx" not in law["load"]:
        raw["physics"] = {"mechanics": {"formulation": "finite_strain"}}
        raw["loading"]["control"] = "deformation_gradient"
        raw["loading"]["schedule"] = law.get("schedule", "component")
        raw["output"]["fields"] = ["F", "P", "phase_indicator"]


def write_phases(path: Path, dims) -> None:
    """Two materials mixed in every plane, with more of material 1 at one end."""
    rng = np.random.default_rng(5)
    share = np.linspace(0.2, 0.7, dims[0])[:, None, None]
    np.savez(path, phase=(rng.random(dims) < share).astype(np.int32))


def write_inclusion(path: Path, dims) -> None:
    """Material 1 in the first two x planes only, away from the origin."""
    phase = np.zeros(dims, dtype=np.int32)
    phase[:2, 1:3, 1:3] = 1
    np.savez(path, phase=phase)


def deck(folder: Path, name: str, dims, *, ranks: bool = True, steps: int = 3, **changes) -> dict:
    """A config of two elastic materials. ``changes`` replace keys of ``solver.mechanical``,
    ``solver.fft``, ``output``, ``debug`` and ``parallel``; ``spheres`` takes generated inclusions
    in place of the voxel file. ``damage`` names an entry of ``FRACTURE`` and turns on staggered
    fracture; ``stagger`` and ``phi_solver`` then replace keys of ``solver.damage`` and its
    ``phi_solver``. ``law`` names an entry of ``LAWS``, solved by Newton steps with GMRES."""
    damage = changes.get("damage")
    law = changes.get("law")
    kind = LAWS[law].get("phases") if law else damage
    write = write_inclusion if kind == "inclusion" else write_phases
    phases = folder / f"{write.__name__}_{'x'.join(map(str, dims))}.npz"
    if not phases.exists():
        write(phases, dims)
    microstructure = {"type": "voxel_file", "params": {"path": str(phases)}}
    if changes.get("spheres"):
        params = {"nphases": 2, "volume_fraction": 0.2, "r_min": 1.0, "r_max": 2.0, "seed": 4}
        microstructure = {"type": "random_spheres", "params": params}
    if kind == "spheres":
        params = {"nphases": 2, "volume_fraction": 0.25, "r_min": 1.0, "r_max": 1.0, "seed": 7}
        microstructure = {"type": "random_spheres", "params": params}
    components = [
        {"field": f, "value": {"type": "tabular", "table": PATH[f]} if f in PATH else 0.0}
        for f in VOIGT
    ]
    raw: dict[str, Any] = {
        "name": "cell",
        "grid": {"dims": list(dims), "spacing": [0.5, 0.4, 0.3]},
        "materials": [
            {"id": 0, "type": "Elastic", "Elastic": {"K": 10.0, "G": 4.0}},
            {"id": 1, "type": "Elastic", "Elastic": {"E": 120.0, "nu": 0.2, "rho": 1.0}},
        ],
        "microstructure": microstructure,
        "loading": {"control": "strain", "components": components},
        "solver": {
            "time": {"total": float(steps), "n_steps": steps, "dt": 1.0},
            "fft": changes.get("fft", {}),
            "mechanical": {
                "linear_solver": "cg",
                "rtol": 1e-10,
                "krylov_maxiter": 400,
            },
        },
        "output": {
            "directory": str(folder / name),
            "format": "npz",
            "fields": ["stress", "strain", "damage", "phase_indicator"],
        },
        "debug": changes.get("debug", {}),
    }
    if damage:
        _add_damage(raw, FRACTURE[damage], changes)
    if law:
        raw["solver"]["mechanical"].update(NEWTON)
        add_law(raw, law)
    raw["solver"]["mechanical"].update(changes.get("mechanical", {}))
    raw["output"].update(changes.get("output", {}))
    if ranks:
        raw["allow_experimental"] = True
        raw["parallel"] = {"decomposition": "x_slab", **changes.get("parallel", {})}
    return raw


def _add_damage(raw, fracture, changes) -> None:
    # Moduli of 1e4 put the drive far above the absolute tolerance of the phase solver.
    elastic = ({"K": 10.0e3, "G": 4.0e3}, {"E": 120.0e3, "nu": 0.2, "rho": 1.0})
    for material, block, params in zip(raw["materials"], elastic, fracture, strict=True):
        material["Elastic"] = block
        if params is not None:
            law = {"model": "at2_miehe", **params}
            material["PF_model"] = {"pf_type": "spall", "params": law}
    raw["physics"] = {"damage": {"enabled": True, "model": "phase_field"}}
    raw["solver"]["damage"] = {
        "stagger_phi_tol": 1e-8,
        "stagger_strain_tol": 1e-8,
        "max_stagger": 80,
        "phi_solver": {"type": "cg", "rtol": 1e-10, **changes.get("phi_solver", {})},
        **changes.get("stagger", {}),
    }
    # Of the serial deck too: the spectral inverse is an experimental preconditioner.
    raw["allow_experimental"] = True


HILL_DEMO = Path(__file__).parents[4] / "examples/fft/demos/07_anisotropic_plasticity/config.yaml"
HILL_DIMS = (3, 3, 3)


def hill_deck(folder: Path, name: str, *, ranks: bool = True) -> dict:
    """The laws of the Hill48 demo, whose second material has a rotated frame, and its load in two
    steps, then a part of it taken back. The grid is not that of the demo: its x planes are alike,
    so an exchange of two slabs would go unseen, and on two voxels per axis the standard scheme has
    no mode but the mean, so the strain would stay uniform."""
    import yaml

    raw = yaml.safe_load(HILL_DEMO.read_text(encoding="utf-8"))
    raw["grid"]["dims"] = list(HILL_DIMS)
    phases = folder / "hill.npz"
    if not phases.exists():
        write_phases(phases, HILL_DIMS)
    raw["microstructure"]["params"]["path"] = str(phases)
    for component in raw["loading"]["components"]:
        value = component["value"]
        table = [[0.0, 0.0], [0.25, 0.5 * value], [0.5, value], [0.75, 0.85 * value]]
        component["value"] = {"type": "tabular", "table": table}
    raw["solver"]["time"].update(total=0.75, n_steps=3)
    raw["solver"]["fft"]["backend"] = "auto"
    raw["solver"]["mechanical"].update(linear_solver="gmres", krylov_restart=100)
    raw["optimization"]["torch_device"] = "auto"
    raw["output"]["directory"] = str(folder / name)
    if ranks:
        raw["allow_experimental"] = True
        raw["parallel"] = {"decomposition": "x_slab"}
    return raw


def manager_of(ctx, raw):
    """The manager of this process: on slabs with a context, serial without one."""
    from tifft.Sim_managers.config.loader import ConfigLoader
    from tifft.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(ConfigLoader.from_dict(raw), context=ctx)


def layer_warnings(ctx, raw):
    """What this rank logs about layers that the grid cannot resolve, over a whole run."""
    import logging

    messages = []
    handler = logging.Handler(logging.WARNING)
    handler.emit = lambda record: messages.append(record.getMessage())
    logger = logging.getLogger("tifft.Sim_managers.unified_manager")
    logger.addHandler(handler)
    try:
        manager_of(ctx, raw).run()
    finally:
        logger.removeHandler(handler)
    return [message for message in messages if "nyquist" in message]


def _after_each_step(manager, action) -> None:
    """Call ``action()`` when a step has converged, while the projection is still open."""
    strategy = manager.strategy
    if not hasattr(strategy, "damage_enabled"):  # finite strain commits inside its step
        step = strategy.mech_step

        def stepped(*args):
            diagnostics = step(*args)
            if diagnostics["converged"]:
                action()
            return diagnostics

        strategy.mech_step = stepped
        return
    name = "commit_load_step_fn" if strategy.damage_enabled else "commit_accepted_step_fn"
    commit = getattr(strategy, name)

    def hook():
        commit()
        action()

    setattr(strategy, name, hook)


def _x_planes(sd) -> slice:
    """The x planes of the whole grid that this process holds."""
    return slice(None) if sd.slab is None else slice(*sd.slab.geometry.x_range)


def plastic_history(sd) -> dict[str, np.ndarray]:
    """The committed plastic history of this process, one value per voxel; zero without one."""
    if sd.has_plastic_finite_strain:
        return {"peeq": sd.ep_t.to_numpy(), "elastic strain": sd.be_t.to_numpy()}
    if not sd.has_plastic_small_strain:
        return {}
    dofs = sd.domain_manager.plastic_dof_map.voxel_to_dof.to_numpy()
    peeq = np.zeros(dofs.shape)
    peeq[dofs >= 0] = sd.peeq_t.to_numpy()[dofs[dofs >= 0]]
    return {"peeq": peeq}


def tangent_probe(sd):
    """A function that applies the projected tangent of the last iterate to one random field of the
    whole grid."""
    import taichi as ti

    values = np.random.default_rng(7).random((*sd.global_dims, 3, 3))[_x_planes(sd)]
    vector, out = (ti.Matrix.field(3, 3, ti.f64) for _ in range(2))
    builder = ti.FieldsBuilder()
    builder.dense(ti.ijk, sd.dims).place(vector, out)
    builder.finalize()
    vector.from_numpy(values)

    def apply() -> np.ndarray:
        sd.Mech_LHS(out, vector)
        return out.to_numpy()

    return apply


def _when_newton_is_built(stepper, action) -> None:
    """Call ``action(newton)`` once with the ``NewtonKrylov`` that the first step builds."""
    build = stepper._ensure_nk

    def built():
        new = stepper._nk is None
        build()
        if new:
            action(stepper._nk)

    stepper._ensure_nk = built


def simulate(ctx, raw, stall_ratio=None):
    """Run ``raw`` and return, per step, the fields of this process and the global numbers. At finite
    strain ``strain`` is the deformation gradient and ``stress`` the first Piola stress.
    ``stall_ratio`` replaces the share of the residual above which a capped linear solve counts as
    stalled, which no config sets."""
    manager = manager_of(ctx if "parallel" in raw else None, raw)
    bridge = manager._bridge
    sd, stepper = bridge.sim_data, bridge.sim_manager
    newton = stepper.mechanical_mode == "newton"
    tangent = tangent_probe(sd) if newton else None
    if stall_ratio is not None:
        _when_newton_is_built(stepper, lambda nk: setattr(nk, "krylov_stall_ratio", stall_ratio))
    stress = bridge.piola_stress if sd.finite_strain else sd.stress
    history = []

    def record():
        if sd.finite_strain:
            average = [bridge.homogenize_F(), bridge.homogenize_P()]
        elif sd.slab is None:
            average = [f.to_numpy().mean(axis=(0, 1, 2)) for f in (sd.strain, sd.stress)]
        else:
            average = [sd.Output.homogenize_tensor(f) for f in (sd.strain, sd.stress)]
        certificate = manager._bridge.mechanical_certificate()
        preconditioner = getattr(stepper, "mechanical_preconditioner", None)
        history.append(
            {
                "strain": sd.strain.to_numpy(),
                "stress": stress.to_numpy(),
                "damage": manager._bridge.damage_full.to_numpy(),
                "average": average,
                "residual": float(stepper._last_final_true_residual),
                "threshold": float(stepper._last_residual_threshold),
                "scale": float(stepper._last_residual_reference_scale),
                "iterations": stepper._last_krylov_iters,
                "newton": stepper._last_newton_iters,
                "linear work": stepper._last_gmres_work,
                "history": plastic_history(sd),
                "tangent": tangent() if newton else None,
                "certificate": certificate,
                "reference": None if preconditioner is None else preconditioner.lame,
                "applications": 0 if preconditioner is None else preconditioner.apply_calls,
            }
        )

    _after_each_step(manager, record)
    results = manager.run()
    for entry, result in zip(history, results, strict=True):
        phase = result.diagnostics.get("pff")
        entry["phase"] = None if phase is None else {key: phase[key] for key in PHASE_KEYS}
    modes = {r.diagnostics["mech"]["mechanical_mode"] for r in results}
    return history, modes


@contextmanager
def count_phase_solves(context):
    """A list that gets, per phase solve, the number of its bounded or linear solves and of the
    reductions of ``context`` that went over the host."""
    from tifft.Sim_managers.strategies.sub_solvers.phase_field import PFFSubSolver

    solve, counts = PFFSubSolver.solve, []

    def counted_solve(self, **state):
        before = context.reductions.collectives["host"]
        result = solve(self, **state)
        over_host = context.reductions.collectives["host"] - before
        counts.append((len(result["solver_diagnostics"]), over_host))
        return result

    PFFSubSolver.solve = counted_solve
    try:
        yield counts
    finally:
        PFFSubSolver.solve = solve


def simulate_on_tensors(ctx, raw, store, fence):
    """:func:`simulate` over Torch tensors: the code path of the ``nccl`` transport on CPU tensors,
    with gloo in place of NCCL. The ranks meet in the new file ``store``.

    Also returns the types of the message buffers, the number of posts, the number of calls of the
    transport's gather and of its device reduction, and :func:`count_phase_solves`."""
    import tidist
    from tidist.transport import TorchTensorTransport

    transport = TorchTensorTransport(
        ctx.rank,
        ctx.size,
        device="cpu",
        fence=fence,
        init_method="file://" + store,
        timeout=600,
    )
    used = {"buffers": set(), "posts": 0, "gathers": 0, "device reductions": 0}
    post, gather = transport.post, transport.allgather_object
    reduce = transport.allreduce_device

    def counted_post(sends, recvs):
        used["posts"] += 1
        used["buffers"] |= {type(m.buffer).__name__ for m in (*sends, *recvs)}
        return post(sends, recvs)

    def counted_gather(*args, **kwargs):
        used["gathers"] += 1
        return gather(*args, **kwargs)

    def counted_reduce(*args, **kwargs):
        used["device reductions"] += 1
        return reduce(*args, **kwargs)

    transport.post, transport.allgather_object = counted_post, counted_gather
    transport.allreduce_device = counted_reduce
    context = tidist.init(transport)
    try:
        with count_phase_solves(context) as used["phase solves"]:
            history, modes = simulate(context, raw)
        names = {"name": context.transport_name, "route": context.reduction_route}
        return history, modes, {**used, **names}
    finally:
        context.close()


def serial_residuals(ctx, raw, strains):
    """``||G : sigma||`` of the serial operator at each strain field of the whole grid."""
    manager = manager_of(None, raw)
    sd = manager._bridge.sim_data
    norms = []
    for strain in strains:
        sd.strain.from_numpy(strain)
        sd.Mech_RHS()
        norms.append(float(np.linalg.norm(sd.b_mech.to_numpy())))
    return norms


# -- storage ----------------------------------------------------------------------------------


Placed = list[tuple[tuple[int, ...], int]]
"""Shape and bytes of field components."""


def _placed(node) -> Placed:
    """Every component placed under ``node``, with its shape and bytes."""
    from taichi._lib import core
    from taichi.lang.util import to_numpy_type

    if node.ptr.type == core.SNodeType.place:
        shape = tuple(node.shape)
        return [(shape, math.prod(shape) * np.dtype(to_numpy_type(node._dtype)).itemsize)]
    return [entry for child in node._get_children() for entry in _placed(child)]


def record_fields():
    """Follow the SNode trees of this process from here on.

    Returns a function that gives shape and bytes of every component, of three or more axes, that
    is allocated or waits for the next launch. A field that Python has dropped still counts until
    its tree is destroyed. A field of a destroyed tree must not be asked for its shape: Taichi
    reads freed memory. So the shapes are taken when the tree is made, and an entry goes with it.
    """
    from taichi._lib import core
    from taichi._snode.fields_builder import FieldsBuilder
    from taichi.lang import impl

    trees: dict[int, Placed] = {}
    finalize, destroy = FieldsBuilder._finalize, core.SNodeTree.destroy_snode_tree

    def finalize_and_record(self, *args, **kwargs):
        tree = finalize(self, *args, **kwargs)
        trees[tree.ptr.id()] = _placed(self.root)
        return tree

    def destroy_and_forget(self, program):
        number = self.id()  # the next tree may get it
        destroy(self, program)
        trees.pop(number, None)

    FieldsBuilder._finalize = finalize_and_record
    # Taichi's SNodeTree and the handles of tisolvers all destroy a tree through this method.
    core.SNodeTree.destroy_snode_tree = destroy_and_forget

    def fields() -> Placed:
        waiting = [_placed(b.root) for b in impl.get_runtime().unfinalized_fields_builder]
        return [e for part in (*trees.values(), *waiting) for e in part if len(e[0]) >= 3]

    return fields


def recorded_fields(ctx, dims):
    """What :func:`record_fields` finds after each change of the fields of a process."""
    import taichi as ti

    from tisolvers.utils.snode_trees import finalize_tree

    fields = record_fields()

    def tree(field):
        builder = ti.FieldsBuilder()
        builder.dense(ti.ijk, dims).place(field)
        return builder

    seen = {"empty": fields()}
    first = tree(ti.field(ti.f64)).finalize()  # nothing keeps the field itself
    seen["dropped"] = fields()
    second = finalize_tree(tree(ti.Vector.field(2, ti.f32)))
    seen["two trees"] = fields()
    first.destroy()
    seen["first destroyed"] = fields()
    third = finalize_tree(tree(ti.field(ti.i32)))
    seen["number used again"] = fields()
    second.destroy()
    third.destroy()
    seen["all destroyed"] = fields()
    root = ti.field(ti.f64, shape=dims)
    seen["waiting"] = fields()
    root[0, 0, 0] = 1.0
    seen["on the root"] = fields()
    return seen


def _host_arrays(root) -> list[tuple[int, ...]]:
    """Shapes of the NumPy arrays and Torch tensors reachable from ``root`` through the objects of
    this workspace."""
    import torch

    shapes, seen, queue = [], set(), [root]
    while queue:
        item = queue.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, (np.ndarray, torch.Tensor)):
            shapes.append(tuple(item.shape))
        elif isinstance(item, dict):
            queue.extend(item.values())
        elif isinstance(item, (list, tuple, set)):
            queue.extend(item)
        elif type(item).__module__.split(".")[0] in ("tifft", "tisolvers", "tidist"):
            queue.extend(getattr(item, "__dict__", {}).values())
    return shapes


def storage(ctx, raw):
    """What the rank holds inside the loop, after the first step."""
    fields = record_fields()
    manager = manager_of(ctx, raw)
    found = {}

    def measure():
        if not found:
            found["fields"] = fields()
            found["arrays"] = _host_arrays(manager)
            found["buffer"] = manager.output_manager.largest_buffer_bytes

    write = manager.output_manager.dump

    def dump(**kwargs):
        path = write(**kwargs)
        measure()
        return path

    manager.output_manager.dump = dump
    manager.run()
    geometry = manager.slab_run.slab.geometry
    return found, (geometry.x_range, geometry.y_range)


# -- rejected increments ----------------------------------------------------------------------


def _state(bridge) -> dict[str, np.ndarray]:
    """What an accepted increment leaves and a rejected one must not touch."""
    sd = bridge.sim_data
    if sd.finite_strain:
        fields = {"F": sd.strain, "F_t": sd.F_t, "be_t": sd.be_t, "ep_t": sd.ep_t}
        fields.update({"output F": bridge.deformation_gradient, "output P": bridge.piola_stress})
    else:
        fields = {"strain": sd.strain, "stress": sd.stress, "strain_t": sd.strain_t}
        fields.update({"stress_t": sd.stress_t, "peeq_t": sd.peeq_t})
    return {name: field.to_numpy() for name, field in fields.items()}


def stepped(ctx, raw, reject):
    """The load path of ``raw``, step by step through the bridge; the state of this process at the end.

    With ``reject`` the second increment is refused twice before it is accepted: first by a return
    map that fails on the last rank only, then by a Newton solve that may take one iteration. The
    outcomes say, for each refusal, whether the step converged, the residual it reported and the
    fields of :func:`_state` that it changed.
    """
    manager = manager_of(ctx if "parallel" in raw else None, raw)
    bridge, strategy = manager._bridge, manager.strategy
    sd, stepper = bridge.sim_data, bridge.sim_manager
    finite = sd.finite_strain
    outcomes = []

    def refused(step, increment) -> None:
        before = _state(bridge)
        diagnostics = bridge.mech_step(step, increment, strategy.dt)
        after = _state(bridge)
        changed = [name for name in before if not np.array_equal(before[name], after[name])]
        outcomes.append((diagnostics["converged"], diagnostics["residual"], changed))

    reached = np.eye(3)
    for step in range(strategy.n_steps):
        target = strategy.loading_fn(step)
        increment = target - reached if finite else target
        reached = target
        if reject and step == 1:
            if ctx.rank == ctx.size - 1:
                evaluate = sd._calc_mechanical_stress_fields

                def failing(out):
                    evaluate(out)
                    sd.local_constitutive_failed[None] = 1

                sd._calc_mechanical_stress_fields = failing
            refused(step, increment)
            sd.__dict__.pop("_calc_mechanical_stress_fields", None)
            allowed, stepper.max_newton = stepper.max_newton, 1
            refused(step, increment)
            stepper.max_newton = allowed
        assert bridge.mech_step(step, increment, strategy.dt)["converged"]
    state = _state(bridge)
    if sd.slab is not None:
        sd.close_mechanical_field_fft()
        manager.slab_run.close()
    return outcomes, state


def retried(ctx, raw):
    """The load path of ``raw`` with one rejected line search in its second step.

    The first search of that step evaluates one point far along the direction and gives up, so the
    linear system is solved again with a wider restart. Returns the state of this process at the
    end, the projected tangent on one random field as it was at the first solve, after the trial
    and at the retry, and the number of times the restart was widened.
    """
    manager = manager_of(ctx if "parallel" in raw else None, raw)
    bridge, strategy = manager._bridge, manager.strategy
    sd, stepper = bridge.sim_data, bridge.sim_manager
    tangent = tangent_probe(sd)
    seen: dict[str, Any] = {}

    def reject_once(nk):
        search, solve = nk._backtracking_line_search, nk.linear_solver.solve

        def rejecting(x, F, delta, *args, **kwargs):
            if not seen["armed"]:
                return search(x, F, delta, *args, **kwargs)
            seen["armed"] = False
            seen["base"] = tangent()
            nk.copy(nk.x_trial, x)
            nk.axpy(nk.x_trial, 5.0, delta)
            nk._eval_F_on_field(nk.x_trial, nk.F_trial)
            seen["trial"] = tangent()
            return 0.0, False, 1

        def solving(*args, **kwargs):
            if "trial" in seen and "retry" not in seen:
                seen["retry"] = tangent()
            return solve(*args, **kwargs)

        nk._backtracking_line_search, nk.linear_solver.solve = rejecting, solving

    _when_newton_is_built(stepper, reject_once)
    finite, reached = sd.finite_strain, np.eye(3)
    widened = []
    for step in range(strategy.n_steps):
        target = strategy.loading_fn(step)
        increment = target - reached if finite else target
        reached = target
        seen["armed"] = step == 1
        assert bridge.mech_step(step, increment, strategy.dt)["converged"]
        widened.append(stepper._last_gmres_work["restart_escalations"])
    state = _state(bridge)
    if sd.slab is not None:
        sd.close_mechanical_field_fft()
        manager.slab_run.close()
    return state, [seen[name] for name in ("base", "trial", "retry")], widened


# -- failures ---------------------------------------------------------------------------------


def _outcome(call) -> tuple[str, str]:
    try:
        call()
    except Exception as exc:
        return type(exc).__name__, str(exc)
    return "none", ""


def refusals(ctx, raw):
    """Runs that no rank may start; the outcome of each on this rank. The folder ``taken`` beside
    the output directory holds the shards of another run."""
    import copy

    from tifft.Sim_managers.config.loader import ConfigLoader
    from tifft.Sim_managers.unified_manager import UnifiedSimManager

    fields = record_fields()
    mine = copy.deepcopy(raw)
    if ctx.rank == 1:
        mine["solver"]["mechanical"]["rtol"] = 1e-9
    config = ConfigLoader.from_dict(raw)
    thin = copy.deepcopy(raw)
    thin["grid"]["dims"] = [ctx.size - 1, *raw["grid"]["dims"][1:]]
    serial = copy.deepcopy(raw)
    del serial["parallel"]
    taken = copy.deepcopy(raw)
    taken["output"]["directory"] = str(Path(raw["output"]["directory"]).with_name("taken"))
    outcomes = {
        "directory": _outcome(lambda: manager_of(ctx, taken)),
        "configs": _outcome(lambda: manager_of(ctx, mine)),
        "overrides": _outcome(
            lambda: UnifiedSimManager(config, context=ctx, loading_fn=lambda k: np.zeros((3, 3)))
        ),
        "planes": _outcome(lambda: manager_of(ctx, thin)),
        "no decomposition": _outcome(lambda: manager_of(ctx, serial)),
    }
    return outcomes, fields(), Path(raw["output"]["directory"]).exists()


def rejected(ctx, raw):
    """The outcome of a run whose phase solve fails, and what the failed step left behind."""
    manager = manager_of(ctx, raw)
    outcome = _outcome(manager.run)
    bridge = manager._bridge
    fields = (bridge.sim_data.strain, bridge.sim_data.damage, bridge.sim_data.History)
    return outcome, [float(np.abs(f.to_numpy()).max()) for f in fields]


def failure(ctx, raw, where):
    """Rank 1 fails at ``where``, or rank 0 in a file that only it writes; the exception every rank
    gets."""
    from tifft.parallel import output
    from tifft.Sim_managers import unified_manager
    from tifft.Sim_managers.run_diagnostics import RunDiagnostics

    if where == "setup" and ctx.rank == 1:

        def build(*args, **kwargs):
            raise FileNotFoundError("no voxel file on this node")

        unified_manager.MicrostructureFactory.build = staticmethod(build)
        return _outcome(lambda: manager_of(ctx, raw))
    if where == "setup":
        return _outcome(lambda: manager_of(ctx, raw))
    manager = manager_of(ctx, raw)
    if where == "output" and ctx.rank == 1:
        write = output.SlabOutputManager._write_shard

        def full_disk(self, path, field):
            if "step_000001" in str(path) and "strain" in path.name:
                raise OSError("no space left on this node")
            write(self, path, field)

        output.SlabOutputManager._write_shard = full_disk
    if where == "stagger csv" and ctx.rank == 0:

        def no_row(self, step_idx, record):
            raise OSError("no space left for the row")

        RunDiagnostics.on_stagger = no_row
    if where == "step" and ctx.rank == 1:
        sd = manager._bridge.sim_data
        _after_each_step(manager, lambda: sd.stress.fill(float("nan")))
    return _outcome(manager.run)


class FailingManager:
    """In place of ``UnifiedSimManager``: rank 1 fails where no check reaches rank 0."""

    def __init__(self, *, config, context, device) -> None:
        self.rank = context.rank

    def run(self) -> None:
        if self.rank == 1:
            raise OSError("no memory left on rank 1")
        time.sleep(BLOCKED_S)


if __name__ == "__main__":
    import tifft.Sim_managers.unified_manager as unified_manager
    from tifft.parallel.launch import main

    unified_manager.UnifiedSimManager = FailingManager
    raise SystemExit(main(sys.argv[1:]))
