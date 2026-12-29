"""Decks and rank programs of the bounded phase solvers on x slabs; the programs run by
``tidist.testing.run_ranks``.

A program takes several decks, because each process compiles its kernels anew. A deck without a
``parallel`` block runs serially in the one process of its launch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import tifft_slab_run_programs as prog

AT1 = {"model": "canonical", "xi": 1.0, "m": 2.0, "a1": 2.0, "a2": -0.5}
LAWS: dict[str, tuple[dict | None, dict]] = {
    # The largest drive K <tr eps>^2 / 2 of the load path is 0.013 in the soft material.
    "at1": ({**AT1, "Gc": 0.1, "ell": 1.0}, {**AT1, "Gc": 0.4, "ell": 1.0}),
    "at2": ({"model": "at2_miehe", "Gc": 0.1, "ell": 0.5}, {"model": "at2_miehe", "Gc": 0.4, "ell": 0.4}),
    "wu": (
        {"model": "wu_pfczm", "Gc": 0.05, "ell": 1.0, "ft": 15.0},
        {"model": "wu_pfczm", "Gc": 1.5, "ell": 1.0, "ft": 80.0},
    ),
    "inclusion": (None, {**AT1, "Gc": 1e-2, "ell": 0.5}),
}  # fmt: skip
"""Fracture parameters of the two materials. ``inclusion``: only material 1 breaks, in a part of the
first two x planes, so the later slabs have no phase-field voxel."""

GRADIENT = {"stop_units": "gradient", "atol_state_units": "a0", "atol_state": 1e-10}
"""The solvers stop at a gradient of 1e-10 residual scales."""
KKT = 1e-8
"""The certificate of the coupled state, in residual scales."""
KKT_BY_ENERGY = 1e-6
"""The same where a step is accepted on the energy. A residual ``r`` changes the energy by about its
square, and below ``r = 1e-7`` that is lost in the round-off of a sum over the grid."""

CASES: dict[str, dict[str, Any]] = {
    # law, solver.damage.phi_solver, the other keys of solver.damage, other changes of the config
    "fista-analytic": {
        "law": "at1",
        "phi_solver": {"type": "fista", "lipschitz_mode": "analytic", "maxiter": 4000,
                       "stop_units": "gradient"},
        "stagger": {"kkt_tol": KKT_BY_ENERGY, "kkt_rms_tol": KKT_BY_ENERGY / 2, "pff_lhs_mode": "newton",
                    "newton_inner_maxiter": 40, "line_search": "armijo"},
        "fft": {"mechanical_scheme": "rotated", "nyquist": "native"},
    },
    "fista-power": {
        "law": "inclusion",
        "phi_solver": {"type": "fista", "maxiter": 4000, **GRADIENT},
        "parallel": {"check_exchanges": True},
    },
    "fista-diagonal": {
        "law": "at2",
        "phi_solver": {"type": "fista", "lipschitz_mode": "analytic", "maxiter": 4000,
                       "diagonal_preconditioner": True, "rtol": 1e-12, "stop_units": "gradient"},
        "stagger": {"kkt_tol": KKT},
    },
    "pdas-cg": {
        "law": "at1",
        "phi_solver": {"type": "pdas_cg", "maxiter": 60, "inner_maxiter": 400,
                       "inner_rtol": 1e-12, **GRADIENT},
        "stagger": {"kkt_tol": KKT},
    },
    "pdas-vi": {
        "law": "at2",
        "phi_solver": {"type": "pdas_vi", "inner_method": "minres", "maxiter": 60,
                       "inner_maxiter": 400, "inner_rtol": 1e-12, **GRADIENT},
        "stagger": {"stagger_norm": "relative_l2"},
        "mechanical": {"linear_solver": "gmres", "preconditioner": "reference_green"},
    },
    "hybrid": {
        "law": "wu",
        "phi_solver": {"type": "hybrid", "maxiter": 200, "warmup_iters": 10,
                       "inner_maxiter": 400, "inner_rtol": 1e-12, **GRADIENT},
        "stagger": {"kkt_tol": 10 * KKT_BY_ENERGY, "pff_lhs_mode": "newton",
                    "newton_inner_maxiter": 60,
                    "line_search": "armijo", "tangent_floor_over_a0": 0.5},
        "fft": {"mechanical_scheme": "fd"},
    },
    "lbfgs-b": {
        "law": "at1",
        "phi_solver": {"type": "lbfgs_b", "maxiter": 400},
        "stagger": {"kkt_tol": KKT_BY_ENERGY},
    },
}  # fmt: skip
"""Together they cover the five solvers, the three laws, both assemblies of the gradient and every
option around a bounded solve that a slab run takes."""

PASS_KEYS = ("iterations", "relinearisations", "bounded_solves", "line_search_failures",
             "stop_reason", "kkt_end_over_a0")  # fmt: skip
"""Of each phase solve. The solve of a certified pass, the last one, takes no iteration."""
PHASE_KEYS = (
    *prog.PHASE_KEYS,
    "residual_scale",
    "kkt_start_over_a0",
    "kkt_end_over_a0",
    "damage_kkt_over_a0",
    "damage_kkt_converged",
    "coupled_state_consistent",
)


def deck(
    folder: Path, name: str, dims, case: dict[str, Any], *, ranks: bool, steps: int = 3
) -> dict:
    """The config of ``case``, an entry of :data:`CASES`."""
    changes = {key: value for key, value in case.items() if key not in ("law", "homogeneous")}
    if not ranks:
        changes.pop("parallel", None)
    kind = "inclusion" if case["law"] == "inclusion" else "het"
    changes["stagger"] = {"max_stagger": 400, **changes.get("stagger", {})}
    raw = prog.deck(folder, name, dims, ranks=ranks, steps=steps, damage=kind, **changes)
    for material, law in zip(raw["materials"], LAWS[case["law"]], strict=True):
        material.pop("PF_model", None)
        if law is not None:
            material["PF_model"] = {"pf_type": "spall", "params": dict(law)}
    if case.get("homogeneous"):
        phases = folder / f"one_{'x'.join(map(str, dims))}.npz"
        np.savez(phases, phase=np.zeros(dims, dtype=np.int32))
        raw["microstructure"]["params"]["path"] = str(phases)
    return raw


def _manager(ctx, raw):
    return prog.manager_of(ctx if "parallel" in raw else None, raw)


def _close(manager) -> None:
    """Release the transforms of a manager whose ``run`` was not called."""
    if manager.slab_run is not None:
        sd = manager._bridge.sim_data
        sd.close_mechanical_field_fft()
        sd.close_phase_field_fft()
        manager.slab_run.close()


def _certificate(manager) -> dict[str, float]:
    """The damage KKT residual of the present state, from a freshly built operator and load."""
    bridge = manager._bridge
    kkt = manager.pff_subsolver.evaluate_kkt(**bridge.pff_state_provider(0))
    return {
        name: kkt[name] for name in ("kkt_over_a0", "kkt_rms_over_a0", "residual_scale", "ndof")
    }


def _energies(phase: dict[str, Any]) -> list[float]:
    """The energies that the last phase solve with any reports: of L-BFGS, or before and after each
    line search."""
    values = [item["energy"] for item in phase["solver_diagnostics"] if "energy" in item]
    for search in phase.get("line_search_history", ()):
        values += [search["energy_before"], search["energy_after"]]
    return values


def run(ctx, *raws):
    """Per deck, the steps of its run: the fields of this process and the global numbers."""
    return [_run(ctx, raw) for raw in raws]


def _run(ctx, raw):
    manager = _manager(ctx, raw)
    bridge, strategy = manager._bridge, manager.strategy
    sd = bridge.sim_data
    history: list[dict[str, Any]] = []
    energies: list[float] = []
    passes: list[tuple] = []
    solve = manager.pff_subsolver.solve

    def solving(**state):
        result = solve(**state)
        energies.extend(_energies(result))
        passes.append(tuple(result.get(key) for key in PASS_KEYS))
        return result

    manager.pff_subsolver.solve = solving

    def record():
        average = (
            [f.to_numpy().mean(axis=(0, 1, 2)) for f in (sd.strain, sd.stress)]
            if sd.slab is None
            else [sd.Output.homogenize_tensor(f) for f in (sd.strain, sd.stress)]
        )
        history.append(
            {
                "strain": sd.strain.to_numpy(),
                "stress": sd.stress.to_numpy(),
                "damage": bridge.damage_full.to_numpy(),
                "average": average,
                "residual": float(bridge.sim_manager._last_final_true_residual),
                "certificate": _certificate(manager),
                "energies": list(energies),
                "passes": list(passes),
            }
        )
        energies.clear()
        passes.clear()

    prog._after_each_step(manager, record)
    for entry, result in zip(history, manager.run(), strict=True):
        phase = result.diagnostics["pff"]
        entry["phase"] = {key: phase.get(key) for key in PHASE_KEYS}
    assert strategy.damage_enabled
    return history


def serial_certificates(ctx, *runs):
    """For each ``(deck, states)``: the KKT residuals of the serial operator at the given states of
    the whole grid, ``(strain, damage, damage of the step before)``."""
    found = []
    for raw, states in runs:
        manager = _manager(None, raw)
        bridge = manager._bridge
        sd = bridge.sim_data
        dofs = sd.domain_manager.pff_dof_map.voxel_to_dof.to_numpy()

        def compact(field, values, dofs=dofs):
            array = field.to_numpy()
            array[dofs[dofs >= 0]] = values[dofs >= 0]
            field.from_numpy(array)

        residuals = []
        for strain, damage, before in states:
            sd.strain.from_numpy(strain)
            compact(sd.damage, damage)
            compact(bridge.damage_prev, before)
            bridge.update_history_for_domain()
            residuals.append(_certificate(manager))
        found.append(residuals)
    return found


# -- failed passes ------------------------------------------------------------------------------


def _state(bridge) -> dict[str, np.ndarray]:
    """What a failed load step must leave as it was."""
    sd = bridge.sim_data
    fields = {"strain": sd.strain, "stress": sd.stress, "damage": sd.damage, "drive": sd.History}
    return {name: field.to_numpy() for name, field in fields.items()}


def _poison_once(manager, step: int, at_pass: int, voxel) -> None:
    """The first load of pass ``at_pass`` of step ``step`` has a NaN at ``voxel`` of the whole grid,
    which one rank owns."""
    sub, strategy = manager.pff_subsolver, manager.strategy
    build, solve = sub._rhs_builder, sub.solve
    slab = manager._bridge.sim_data.slab
    begin, end = (0, manager.config.grid.dims[0]) if slab is None else slab.geometry.x_range
    passes = {"count": 0, "step": -1, "done": False}
    loading = strategy.loading_fn

    def loaded(k):
        passes.update(count=0, step=k)
        return loading(k)

    def solving(**state):
        passes["count"] += 1
        return solve(**state)

    def building(*args):
        rhs = build(*args)
        if not passes["done"] and (passes["step"], passes["count"]) == (step, at_pass):
            passes["done"] = True
            if begin <= voxel[0] < end:
                rhs[voxel[0] - begin, voxel[1], voxel[2]] = np.nan
        return rhs

    strategy.loading_fn, sub.solve, sub._rhs_builder = loaded, solving, building


def _disagree(manager, step: int) -> None:
    """The last rank reads another increment of the damage in step ``step``, by one bit."""
    strategy, slab = manager.strategy, manager._bridge.sim_data.slab
    if slab is None or slab.geometry.x_range[1] != slab.dims[0]:
        return
    measure, loading, now = strategy._phi_stagger_metrics, strategy.loading_fn, {}

    def loaded(k):
        now["step"] = k
        return loading(k)

    def measured(*args):
        relative, largest = measure(*args)
        return relative, float(np.nextafter(largest, 1.0)) if now["step"] == step else largest

    strategy.loading_fn, strategy._phi_stagger_metrics = loaded, measured


PARTS = {"nonfinite": 2, "stagger": 4}


def cut_back(ctx, raw, fault):
    """The load path of ``raw`` whose second step fails and is then taken in ``PARTS[fault]`` parts.

    ``fault``: ``nonfinite`` poisons the load of the phase solve in the second pass at one voxel of
    the last plane; ``stagger`` leaves the deck to run out of passes on its own; ``verdict`` lets the
    last rank disagree on an increment, and the step is not taken again. Returns the message of the failure, the fields of
    :func:`_state` that it changed, the fields and the numbers of each accepted step."""
    manager = _manager(ctx, raw)
    bridge, strategy = manager._bridge, manager.strategy
    increments = [np.asarray(strategy.loading_fn(k)) for k in range(strategy.n_steps)]
    strategy.loading_fn = lambda k: increments[k]
    if fault == "nonfinite":
        nx, ny, nz = manager.config.grid.dims
        _poison_once(manager, 1, 2, (nx - 1, ny // 2, nz // 2))
    elif fault == "verdict":
        _disagree(manager, 1)
    accepted: list[dict[str, Any]] = []

    def advance():
        for result in strategy.execute():
            phase = result.diagnostics["pff"]
            fields = {"strain": bridge.sim_data.strain, "damage": bridge.damage_full}
            accepted.append(
                {
                    **{name: field.to_numpy() for name, field in fields.items()},
                    "phase": {key: phase.get(key) for key in PHASE_KEYS},
                }
            )

    # The state that the failed step has to restore is the one its transaction opens with.
    begin, opened = strategy.begin_load_step_fn, {}

    def beginning():
        opened.clear()
        opened.update(_state(bridge))
        begin()

    strategy.begin_load_step_fn = beginning
    kind, message = prog._outcome(advance)
    left = _state(bridge)
    changed = [name for name, before in opened.items() if not np.array_equal(left[name], before)]
    if fault == "verdict":
        _close(manager)
        return (kind, message), changed, accepted
    steps_before = len(accepted)
    increments[1:2] = [increments[1] / PARTS[fault]] * PARTS[fault]
    strategy.n_steps, strategy.first_step = len(increments), steps_before
    advance()
    _close(manager)
    return (kind, message), changed, accepted


def failures(ctx, *runs):
    """:func:`cut_back` for each ``(deck, fault)``."""
    return [cut_back(ctx, raw, fault) for raw, fault in runs]


# -- energy -------------------------------------------------------------------------------------


def energy_diagnostics(ctx, *raws):
    """Per deck, the energy diagnostics and the number of passes of each step of its run."""
    return [
        [
            (phase["energy_diagnostics"], phase["stagger_iterations"])
            for phase in (result.diagnostics["pff"] for result in _manager(ctx, raw).run())
        ]
        for raw in raws
    ]


def energies_of(ctx, raw):
    """The energy diagnostics of ``raw``, which needs one material, at random damage and strain of the
    whole grid; a loaded homogeneous cell would stay uniform."""
    manager = _manager(ctx, raw)
    bridge = manager._bridge
    sd = bridge.sim_data
    planes, rng = prog._x_planes(sd), np.random.default_rng(3)
    damage = rng.random(sd.global_dims)[planes]
    strain = 1e-3 * rng.standard_normal((*sd.global_dims, 3, 3))[planes]
    dofs = sd.domain_manager.pff_dof_map.voxel_to_dof.to_numpy()
    values = sd.damage.to_numpy()
    values[dofs] = damage
    sd.damage.from_numpy(values)
    sd.strain.from_numpy(strain)
    found = bridge.pff_energy_diagnostics_provider(0)
    _close(manager)
    return found
