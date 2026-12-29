"""Rank programs of the fiber channel tests on x slabs; run by ``tidist.testing.run_ranks``.

Every program also runs without slabs (``slabs=False``, one process), which is the reference. All
values are made for the whole grid and cut, so a rank and the reference see the same numbers.
"""

# No `from __future__ import annotations`: Taichi reads kernel annotations at runtime.

from contextlib import contextmanager, nullcontext
from unittest.mock import patch

import numpy as np
import taichi as ti

import tidist.schedule as schedule_module
import tifft.Operators.compact_fd_neumann as operator_module
from tifft.domains.slab_state import SlabState
from tifft.Operators.compact_fd_neumann import (
    CompactFDNeumann,
    build_compact_fd_neumann,
    connected_components,
)

SPACING = (0.5, 0.25, 0.4)
"""Different on every axis, so that an exchanged axis changes the matrix."""


# -- masks ------------------------------------------------------------------------------------

DIMS = (7, 4, 3)


def wrapped() -> np.ndarray:
    """Three components of the 7 x 4 x 3 grid.

    One goes through every x plane in an uneven tube, so it crosses each cut and the periodic wrap.
    One is the pair ``(6, 3, 2)``, ``(0, 3, 2)``: a single edge, on the wrap. The third lies inside
    one plane. ``(3, 2, 2)`` faces inactive voxels on both sides along x.
    """
    active = np.zeros(DIMS, dtype=bool)
    active[:, 0, 0] = True
    active[2:5, 1, 0] = True
    active[5:, 0, 1] = active[0, 0, 1] = True
    active[[6, 0], 3, 2] = True
    active[3, 2, 1:3] = True
    return active


def bare_slabs() -> np.ndarray:
    """Active in the first two x planes only: on three ranks the last two hold nothing."""
    active = np.zeros(DIMS, dtype=bool)
    active[:2, 1:3, :2] = True
    active[1, 3, 1] = True
    return active


def mixed(dims, share=0.6) -> np.ndarray:
    return np.random.default_rng(12).random(dims) < share


MASKS = {
    # active voxels, periodic axes, policy for isolated voxels
    "wrapped": (wrapped(), (True, True, True), "reject"),
    "bare slabs": (bare_slabs(), (True, True, True), "reject"),
    "mixed": (mixed(DIMS), (True, True, True), "local_only"),
    "open ends": (mixed(DIMS), (False, True, False), "local_only"),
    "one plane each": (mixed((3, 4, 3)), (True, True, True), "local_only"),
}
"""``one plane each`` has as many x planes as the largest run has ranks: a plane is both ends of its
slab, and on two ranks the same neighbour lies on both sides of the other one."""


def _ids(dims, slab) -> np.ndarray:
    """Flat indices in the whole grid of the voxels of this process."""
    ids = np.arange(int(np.prod(dims)), dtype=np.int64).reshape(dims)
    return ids if slab is None else ids[slice(*slab.geometry.x_range)]


def _vector(op):
    return ti.field(ti.f64, shape=max(op.ndof, 1))


def matrices(ctx, slabs=True):
    """Per mask, what this process knows of ``K``: the columns of its rows, found with unit vectors.

    Also the image of a constant on each component, that of a random vector, the row bound, the
    coverage, the number of voxels sent, and what a rank without a row leaves in its unused entry.
    """
    found = {}
    for name, (active, periodic, policy) in MASKS.items():
        dims = active.shape
        slab = SlabState(ctx, dims, check=True) if slabs else None
        ids = _ids(dims, slab)
        own = active if slab is None else active[slice(*slab.geometry.x_range)]
        rows = ids[own]
        rng = np.random.default_rng(3)
        q, x_all = rng.uniform(0.5, 2.0, active.size), rng.normal(size=active.size)
        op = build_compact_fd_neumann(
            own, spacing=SPACING, periodic=periodic, q=q[rows], isolated_voxels=policy, slab=slab
        )
        assert op.ndof == len(rows)
        x, y = _vector(op), _vector(op)

        def image(values, rows=rows, op=op, x=x, y=y):
            if len(rows):
                x.from_numpy(values[rows].astype(np.float64))
            y.fill(np.nan)
            op.apply(y, x)
            return y.to_numpy()[: len(rows)], y.to_numpy()[len(rows) :]

        every = np.flatnonzero(active)
        columns = [image(np.arange(active.size) == j)[0] for j in every]
        labels = connected_components(active, periodic).reshape(-1)
        constants = [image(1.0 + (labels == c))[0] for c in range(labels.max() + 1)]
        random_image, unused = image(x_all)
        added = _vector(op)
        added.fill(1.0)
        op.apply_add(added, x)
        found[name] = {
            "rows": rows,
            "matrix": np.stack(columns, axis=1),
            "constants": constants,
            "image": random_image,
            "added": added.to_numpy()[: len(rows)],
            "unused": unused,
            "bound": op.row_sum_bound(),
            "coverage": (op.coverage.as_dict(), op.coverage.isolated_flat_indices),
            "sent": 0 if op._halo is None else op._halo.n_sent,
            "dense": op.dense() if slab is None else None,
        }
    return found


def _outcome(action):
    try:
        action()
    except Exception as exc:
        return type(exc).__name__, str(exc)
    return "no error", ""


def refusals(ctx):
    """What each rank gets when the arguments are wrong everywhere, or on rank 1 only."""
    slab = SlabState(ctx, DIMS)
    begin, end = slab.geometry.x_range
    last = ctx.rank == ctx.size - 1

    def build(active, q=1.0, spacing=SPACING):
        build_compact_fd_neumann(active, spacing=spacing, q=q, slab=slab)

    lonely = wrapped()
    lonely[3, 2, 1] = False  # leaves (3, 2, 2) alone, on one rank
    whole = wrapped()[begin:end]
    outcomes = {
        "isolated": _outcome(lambda: build(lonely[begin:end])),
        "empty": _outcome(lambda: build(np.zeros_like(whole))),
        "shape": _outcome(lambda: build(whole[:, :2] if last else whole)),
        "coefficient": _outcome(lambda: build(whole, q=-1.0 if last else 1.0)),
        "spacing": _outcome(lambda: build(whole, spacing=(1.0 if last else 0.5, 0.25, 0.4))),
        "no spacing": _outcome(lambda: build(whole, spacing=("x" if last else 0.5, 0.25, 0.4))),
    }
    build(whole)  # the ranks still agree on the next exchange
    return outcomes


def no_room_for_the_exchange(ctx, part):
    """The last rank has no memory for one ``part`` of the operator: what it computes from its mask,
    the list of exchanged voxels, the message buffers or the row maps."""
    slab = SlabState(ctx, DIMS)
    own = wrapped()[slice(*slab.geometry.x_range)]
    owner, function = {
        "edges": (operator_module, "edge_masks"),
        "lists": (np, "union1d"),
        "buffers": (type(ctx.transport), "allocate_buffer"),
        "maps": (schedule_module, "_to_ndarray"),
    }[part]

    def full(*_args):
        raise MemoryError("no room")

    def build():
        build_compact_fd_neumann(own, spacing=SPACING, q=1.0, slab=slab)

    with patch.object(owner, function, full) if ctx.rank == ctx.size - 1 else nullcontext():
        outcome = _outcome(build)
    build()  # the ranks still agree on the next exchange
    return outcome


def family_refusals(ctx):
    """What each rank gets when an argument of the fiber family is wrong on the last rank only."""
    slab = SlabState(ctx, DIMS)
    own = np.flatnonzero(wrapped()[slice(*slab.geometry.x_range)])
    wrong = {
        "unsorted": {"active_flat": own[::-1]},
        "outside": {"active_flat": np.append(own, np.prod(slab.local_dims))},
        "formulation": {"formulation": "none"},
        "toughness": {"G_Ic": 0.4},
    }
    last = ctx.rank == ctx.size - 1
    outcomes = {
        name: _outcome(lambda c=changes: _family(slab, wrapped(), **(c if last else {})))
        for name, changes in wrong.items()
    }
    _family(slab, wrapped())  # the ranks still agree on the next exchange
    return outcomes


# -- the channel of a yarn --------------------------------------------------------------------

CELL = (0.05, 0.04, 0.06)
"""Voxels as large as the length of the channel, 0.065, so that the gradient term matters."""


def _solver(kind, **options):
    return {
        "type": kind,
        "rtol": 1e-12,
        "maxiter": 4000,
        "stop_units": "gradient",
        "atol_state": 1e-10,
        "atol_state_units": "a0",
        **options,
    }


ANALYTIC = {"lipschitz_mode": "analytic", "lipschitz_safety": 1.05}
SOLVERS = {
    "fista": {"phi_solver": _solver("fista", **ANALYTIC)},
    "fista, newton": {
        "phi_solver": _solver("fista", **ANALYTIC),
        "pff_lhs_mode": "newton",
        "newton_inner_maxiter": 40,
    },
    "fista, power": {"phi_solver": _solver("fista", lipschitz_mode="power")},
    "pdas_cg": {"phi_solver": _solver("pdas_cg", inner_atol=1e-11)},
    "pdas_vi": {"phi_solver": _solver("pdas_vi", inner_atol=1e-11)},
    "pdas_vi, minres": {"phi_solver": _solver("pdas_vi", inner_atol=1e-11, inner_method="minres")},
    "pdas_vi, gmres": {"phi_solver": _solver("pdas_vi", inner_atol=1e-11, inner_method="gmres")},
    "hybrid": {"phi_solver": _solver("hybrid", inner_atol=1e-11, warmup_iters=20)},
    "lbfgs_b": {"phi_solver": {"type": "lbfgs_b", "maxiter": 400}, "kkt_tol": 1e-6},
    "fista, certified": {
        "phi_solver": _solver("fista", **ANALYTIC, diagonal_preconditioner=True),
        "pff_lhs_mode": "newton",
        "newton_inner_maxiter": 40,
        "kkt_tol": 1e-6,
        "kkt_rms_tol": 5e-7,
        "line_search": "armijo",
    },
}


def _family(slab, active, **changes):
    """The axial rupture channel of the first yarn of the fiber deck on the voxels ``active``."""
    from fiber_channel_deck import fiber_configs

    from tifft.domains.fiber_channel_state import FiberFamilyState
    from tifft.domains.yarn_cohesive_fields import build_fiber_pf_model
    from tifft.Sim_managers.config.schema import FiberRupturePlaneParams

    params = fiber_configs()[1].PF_model.params
    card = FiberRupturePlaneParams(
        fiber_axis=(1.0, 0.0, 0.0), X_t=300.0, G_Ic=0.3, formulation="wu_nguyen_axial", ell=0.065
    )
    modulus = 2.3e5
    law = build_fiber_pf_model(params, card, card.X_t, modulus, ti.f64)
    own = active if slab is None else active[slice(*slab.geometry.x_range)]
    arguments = {
        "mat_id": 1, "formulation": card.formulation, "axis_unit": np.array([1.0, 0.0, 0.0]), "eta_F": 1.0,
        "beta": card.beta, "K_n_ref": 0.0, "K_s_ref": 0.0, "acoustic_ref": np.eye(3),
        "kappa_Gamma": float(law.Params.kappa), "X_t": card.X_t, "G_Ic": card.G_Ic,
        "ell": float(law.Params.ell), "c_alpha": float(law.Params.c_alpha), "pf": law,
        "params": {"E_axial": modulus}, "active_flat": np.flatnonzero(own), "shape": own.shape,
        "spacing": CELL, "isolated_voxels": "reject", "ti_type": ti.f64, "slab": slab,
    }  # fmt: skip
    return FiberFamilyState(**{**arguments, **changes})


def channel_solves(ctx, slabs=True):
    """Two solves of the fiber channel with every solver, on two sets of voxels.

    The first starts from intact fibers. The second has the first result as its lower bound and a
    drive that is gone from some voxels, so that the bound acts there. Returned per solver and
    solve: the damage of this process, and the diagnostics.
    """
    from tifft.Sim_managers.config.schema import DamageSolverConfig
    from tifft.Sim_managers.wiring.damage_channels import FiberDamageChannel

    found = {}
    for name, active in (("wrapped", wrapped()), ("bare slabs", bare_slabs())):
        slab = SlabState(ctx, DIMS) if slabs else None
        state = _family(slab, active)
        ids = _ids(DIMS, slab).reshape(-1)[state.active_flat]
        rng = np.random.default_rng(8)
        share, stiffer = rng.uniform(0.3, 40.0, active.size), rng.uniform(0.8, 1.2, active.size)
        # The drive at which an intact voxel starts to break: 2 a0 = a1 H.
        kept = rng.random(active.size) < 0.5
        onset = 2.0 * state.G_Ic / (state.c_alpha * state.ell) / state.a1_seed

        def fill(field, values, ids=ids):
            if len(ids):
                field.from_numpy(values[ids])

        fill(state.gc_scale, stiffer)
        for solver, options in SOLVERS.items():
            channel = FiberDamageChannel(state)
            channel.configure_solver(DamageSolverConfig(**options), ti.f64)
            state.damage.fill(0.0)
            state.damage_prev.fill(0.0)
            steps = []
            for drive in (share, share * kept):
                fill(state.history, onset * drive)
                diagnostics = channel.solve(0)
                if "kkt_tol" in options:
                    diagnostics["certificate"] = channel.evaluate_kkt()
                steps.append((state.damage.to_numpy()[: len(ids)].copy(), diagnostics))
                unused = state.damage.to_numpy()[len(ids) :]
                assert (unused == 0.0).all()
                state.damage_prev.copy_from(state.damage)
            found[name, solver] = steps
    return found


@contextmanager
def _on_tensors(ctx, store):
    """A context over ``TorchTensorTransport`` with CPU tensors, the code path of ``nccl``."""
    import tidist
    from tidist.transport import TorchTensorTransport

    context = tidist.init(
        TorchTensorTransport(
            ctx.rank, ctx.size, device="cpu", init_method="file://" + store, timeout=600
        )
    )
    try:
        yield context
    finally:
        context.close()


def wrapped_yarn_solves(ctx, store=None, stale=None):
    """Solves of the channel of a yarn across every cut and the wrap, with a new gradient coefficient
    before each: the damage of this process after each solve.

    With a ``store`` over tensors. ``stale`` names the operator's method that skips its exchange after
    the first call, so that the neighbours' values of the unknown or of the coefficient stay old.
    """
    from tifft.Sim_managers.config.schema import DamageSolverConfig
    from tifft.Sim_managers.wiring.damage_channels import FiberDamageChannel

    exchange = getattr(CompactFDNeumann, stale) if stale else None
    calls = []

    def once(operator, *args):
        calls.append(stale)
        if len(calls) == 1:
            exchange(operator, *args)

    def solves(context):
        slab = SlabState(context, DIMS)
        state = _family(slab, wrapped())
        assert state.grad._halo.n_sent > 0
        ids = _ids(DIMS, slab).reshape(-1)[state.active_flat]
        rng = np.random.default_rng(8)
        onset = 2.0 * state.G_Ic / (state.c_alpha * state.ell) / state.a1_seed
        state.history.from_numpy(onset * rng.uniform(0.3, 40.0, wrapped().size)[ids])
        channel = FiberDamageChannel(state)
        options = {
            **SOLVERS["fista, newton"],
            "phi_solver": _solver("fista", **ANALYTIC, maxiter=400),
        }
        channel.configure_solver(DamageSolverConfig(**options), ti.f64)
        found = []
        for _ in range(3):
            state.damage.fill(0.0)
            state.gc_scale.from_numpy(rng.uniform(0.2, 5.0, wrapped().size)[ids])
            channel.solve(0)
            found.append(state.damage.to_numpy())
        return found

    with (
        patch.object(CompactFDNeumann, stale, once) if stale else nullcontext(),
        nullcontext(ctx) if store is None else _on_tensors(ctx, store) as context,
    ):
        return solves(context)


def modal_solves(ctx, slabs=True):
    """The assembly and the frozen solve of the fiber-modal channel, on the same two sets."""
    from tifft.domains.fiber_modal_channel import FiberModalChannel

    found = {}
    for name, active in (("wrapped", wrapped()), ("bare slabs", bare_slabs())):
        slab = SlabState(ctx, DIMS) if slabs else None
        own = active if slab is None else active[slice(*slab.geometry.x_range)]
        channel = FiberModalChannel(
            name="tow", mat_id=1, runtime_phase_id=1, axis="x", active=own, spacing=CELL,
            G_F=0.3, ell_F=0.13, kappa=1e-6, upper_cap=0.9, slab=slab,
        )  # fmt: skip
        ids = _ids(DIMS, slab)[own]
        rng = np.random.default_rng(8)
        drive, start = rng.uniform(0.2, 6.0, active.size), rng.uniform(0.0, 0.8, active.size)
        channel._upload(channel.H, channel.H_c * drive[ids])
        channel.install(start[ids])
        channel.residual()
        zero, cap = np.zeros(channel.ndof), np.full(channel.ndof, 0.9)
        entry = {
            "residual": channel.residual_numpy(),
            "map": channel.natural_map(lower_np=zero, upper_np=cap),
            "majorizer": channel.frozen_system(),
        }
        record, phi = channel.solve_frozen(
            anchor=start[ids], lower=start[ids], upper=cap, max_iterations=4000,
            certificate_tol=1e-11, tol_max=1e-10, tol_rms=1e-10,
        )  # fmt: skip
        work, described = channel.work(), channel.describe()
        described.pop("dof_map_sha256")
        entry.update(record=record, phi=phi, work=work, describe=described)
        if slab is not None:
            wrong = np.full(channel.ndof + (ctx.rank == 0), 0.9)
            entry["refused"] = [
                _outcome(channel.refresh_precond),
                _outcome(lambda c=channel: c.precond),
                _outcome(lambda c=channel, w=wrong: c.natural_map(upper_np=w)),
            ]
        found[name] = entry
    return found


# -- whole runs -------------------------------------------------------------------------------

RUN_DIMS = (5, 4, 4)
FIBERS = ("damage_fiber_m1_full", "damage_fiber_m2_full")
STEPS = 3
ACTIVE_SET = {"atol_state": 1e-8, "inner_atol": 1e-9}
PHASE_SOLVERS = {
    "pdas_cg": _solver("pdas_cg", **ACTIVE_SET),
    "pdas_vi": _solver("pdas_vi", **ACTIVE_SET),
    "pdas_vi, minres": _solver("pdas_vi", **ACTIVE_SET, inner_method="minres"),
    "pdas_vi, gmres": _solver("pdas_vi", **ACTIVE_SET, inner_method="gmres"),
    "hybrid": _solver("hybrid", **ACTIVE_SET, warmup_iters=200),
    "fista": _solver("fista", **ANALYTIC) | {"atol_state": 1e-8},
    "fista, power": _solver("fista", lipschitz_mode="power") | {"atol_state": 1e-8},
    "fista, diagonal": _solver("fista", **ANALYTIC, diagonal_preconditioner=True)
    | {"atol_state": 1e-8},
    "lbfgs_b": {"type": "lbfgs_b", "maxiter": 400},
}


def tows() -> np.ndarray:
    """A tow along x, which crosses every cut and the wrap, and one along y in the first two planes,
    in a matrix. On two and on three ranks the second tow lies on rank 0 alone."""
    phase = np.zeros(RUN_DIMS, dtype=np.int32)
    phase[:, 1:3, 1:3] = 1
    phase[:2, :, 3] = 2
    return phase


def short_tows() -> np.ndarray:
    """Both tows in the first two planes only, so the later slabs hold nothing but matrix."""
    phase = tows()
    phase[2:] = 0
    return phase


def yarn_deck(
    folder,
    name,
    *,
    solver="pdas_cg",
    ranks=True,
    steps=STEPS,
    elastic_matrix=False,
    preconditioner="none",
    **damage,
) -> dict:
    """An AT1 matrix and the two anisotropic yarns of ``fiber_channel_deck``, each with its
    transverse crack plane. The yarn along x has the cohesive fiber plane, the other one the axial
    formulation and a transverse plane whose ``gc_scale`` follows the mode mix (``G_IIc``).

    The toughnesses are large enough for the damage to grow with the load instead of jumping to one,
    and ``kappa`` for CG to solve the broken yarns. The third load is a partial unloading.

    ``elastic_matrix`` takes the phase field from the matrix and shortens the tows: on two and on
    three ranks only the first slab has a phase-field voxel.
    """
    from fiber_channel_deck import fiber_configs

    phases = folder / ("short_tows.npz" if elastic_matrix else "tows.npz")
    if not phases.exists():
        np.savez(phases, phase=short_tows() if elastic_matrix else tows())
    axial = {"formulation": "wu_nguyen_axial", "ell": 1.0, "G_Ic": 3.0}
    configs = fiber_configs({"G_Ic": 6.0}, axial)
    materials = [config.model_dump(mode="json", exclude_unset=True) for config in configs]
    params = [material["PF_model"]["params"] for material in materials]
    params[0].update(Gc=1e-2, ell=2.0)
    for yarn in params[1:]:
        yarn.update(Gc=0.1, kappa=0.05)
        yarn["yarn_cohesive"].update(sigma_n=10.0, sigma_s=15.0)
    params[2]["yarn_cohesive"].update(G_IIc=0.15)
    if elastic_matrix:
        del materials[0]["PF_model"]
    path = {
        "eps_xx": [0.0, 1.5e-3, 2.5e-3, 1.0e-3],
        "eps_yy": [0.0, 1.0e-3, 2.2e-3, 1.2e-3],
        "eps_xy": [0.0, 0.0, 4.0e-4, 4.0e-4],
    }
    components = [
        {
            "field": field,
            "value": {"type": "tabular", "table": [[float(t), v] for t, v in enumerate(values)]},
        }
        for field, values in path.items()
    ]
    components += [{"field": field, "value": 0.0} for field in ("eps_zz", "eps_yz", "eps_zx")]
    raw = {
        "name": "tows",
        "allow_experimental": True,
        "allow_pfczm_nonconvex_onset": True,
        "grid": {"dims": list(RUN_DIMS), "spacing": [2.0, 1.6, 2.4]},
        "materials": materials,
        "microstructure": {"type": "voxel_file", "params": {"path": str(phases)}},
        "loading": {"control": "strain", "components": components},
        "physics": {"damage": {"enabled": True, "model": "phase_field"}},
        "solver": {
            "time": {"total": float(steps), "n_steps": steps, "dt": 1.0},
            "mechanical": {
                "linear_solver": "cg",
                "preconditioner": preconditioner,
                "rtol": 1e-10,
                "krylov_maxiter": 3000,
            },
            "damage": {
                "stagger_phi_tol": 1e-2,
                "stagger_strain_tol": 1e-2,
                "max_stagger": 200,
                "snapback_fence": "off",
                "phi_solver": dict(PHASE_SOLVERS[solver]),
                **damage,
            },
        },
        "output": {
            "directory": str(folder / name),
            "format": "npz",
            "fields": ["stress", "strain", "damage", "phase_indicator", *FIBERS],
        },
    }
    if ranks:
        raw["parallel"] = {"decomposition": "x_slab", "check_exchanges": True}
    return raw


def yarn_run(ctx, raw):
    """Run ``raw``; per step the fields of this process and what the stagger loop decides on."""
    from tifft_slab_run_programs import PHASE_KEYS, _after_each_step, manager_of

    manager = manager_of(ctx if "parallel" in raw else None, raw)
    bridge = manager._bridge
    sd = bridge.sim_data
    channels = [c for c in bridge.damage_channels if c.kind == "fiber"]
    preconditioner = getattr(bridge.sim_manager, "mechanical_preconditioner", None)
    history = []

    def record():
        fibers = {}
        for channel in channels:
            channel.scatter_to_full()
            fibers[channel.output_field] = channel.record.damage_full.to_numpy()
        history.append(
            {
                "strain": sd.strain.to_numpy(),
                "stress": sd.stress.to_numpy(),
                "damage": bridge.damage_full.to_numpy(),
                **fibers,
                "kept": _kept(bridge, channels),
                "voxels": [channel.ndof for channel in channels],
                "channels": {channel.name: channel._last_diagnostics for channel in channels},
                "certificate": bridge.mechanical_certificate(),
                "phase_field_voxels": bridge.domain_manager.pff_dof_map.ndof,
                "preconditioned": getattr(preconditioner, "apply_calls", 0),
            }
        )

    _after_each_step(manager, record)
    for entry, result in zip(history, manager.run(), strict=True):
        phase = result.diagnostics["pff"]
        entry["phase"] = {key: phase[key] for key in PHASE_KEYS}
        entry["coupled"] = phase.get("coupled_state_changes")
        entry["damage_kkt"] = phase.get("damage_kkt_over_a0")
        entry["energy"] = phase["energy_diagnostics"]
    return history


def yarn_run_on_tensors(ctx, raw, store):
    """:func:`yarn_run` over ``TorchTensorTransport`` with CPU tensors, the code path of ``nccl``."""
    from tifft_slab_run_programs import count_phase_solves

    with _on_tensors(ctx, store) as context:
        with count_phase_solves(context) as solves:
            history = yarn_run(context, raw)
        rows = [r for r in context.schedules.records() if r["label"] == "compact_fd_neumann"]
        return history, [(r["kind"], r["staging_location"]) for r in rows], solves


def _kept(bridge, channels) -> list[np.ndarray]:
    """The fields of this process that a rejected step has to restore."""
    fields = [bridge.sim_data.strain, bridge.sim_data.stress, bridge.sim_data.damage]
    for channel in channels:
        fields += [channel.record.damage, channel.record.history, channel.record.H_env]
    return [field.to_numpy() for field in fields]


def yarn_rejected(ctx, raw):
    """The outcome of a run whose second step fails in the channel ``fiber_m2``, all of whose voxels
    are on rank 0, and the fields that this step left."""
    from tifft_slab_run_programs import manager_of

    from tifft.Sim_managers.wiring.damage_channels import FiberDamageChannel

    solve = FiberDamageChannel.solve

    def capped(self, step_idx):
        # The phase field shares the config, so the cap goes away again.
        options = self._damage_cfg.phi_solver
        kept = options.maxiter
        options.maxiter = 1 if step_idx == 1 and self.name == "fiber_m2" else kept
        try:
            return solve(self, step_idx)
        finally:
            options.maxiter = kept

    FiberDamageChannel.solve = capped
    manager = manager_of(ctx, raw)
    outcome = _outcome(manager.run)
    bridge = manager._bridge
    return outcome, _kept(bridge, [c for c in bridge.damage_channels if c.kind == "fiber"])
