"""Small elastic and plastic models on a distorted mesh, whole or one rank's piece, for the tangent tests.

The mesh is the L of six bricks of ``parallel_family.distorted_mesh``. ``pieces`` cuts it along
x into unequal parts, and ``build_model`` builds the serial manager of the whole mesh or of one
part. The rank programs run under ``tidist.testing.run_ranks``, which needs them importable by
name.
"""

from __future__ import annotations

import copy
import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

E, NU = 1000.0, 0.3
SHIFT = 100.0
"""Added to the diagonal in the solves, so the matrix is definite without supports."""
TANGENTS = ("stored", "quadrature")
# Share of the elements before each cut.
_CUTS = {1: (), 2: (1.0 / 3.0,), 3: (1.0 / 6.0, 1.0 / 2.0)}


def _orthotropic():
    C = np.diag([2000.0, 1500.0, 1200.0, 500.0, 420.0, 380.0])
    C[0, 1] = C[1, 0] = 600.0
    C[0, 2] = C[2, 0] = 500.0
    C[1, 2] = C[2, 1] = 450.0
    C[0, 3] = C[3, 0] = 40.0
    return C.tolist()


LAWS = {
    "isotropic": {"type": "Elastic", "Elastic": {"E": E, "nu": NU, "rho": 1.0}},
    "stiff": {"type": "Elastic", "Elastic": {"E": 3.0 * E, "nu": 0.2, "rho": 1.0}},
    "orthotropic": {
        "type": "Elastic",
        "Elastic": {"model": "anisotropic", "C_voigt": _orthotropic(), "rho": 1.0},
        "orientation": {"palette": [{"input_form": "euler_xyz", "ax": 0.3, "ay": -0.4, "az": 0.7}]},
    },
    "field": {
        "type": "Elastic",
        "Elastic": {"model": "field", "C_voigt": _orthotropic(), "rho": 1.0},
    },
    "neo_hookean": {
        "type": "HyperElastic",
        "HyperElastic": {"model": "neo_hookean", "mu": 400.0, "kappa": 900.0},
        "Physical": {"rho": 1.0},
    },
    "stvenant_kirchhoff": {
        "type": "HyperElastic",
        "HyperElastic": {"model": "stvenant_kirchhoff", "mu": 610.0, "K": 1430.0},
        "Physical": {"rho": 1.0},
    },
    # Yield strain 1e-3 and linear hardening.
    "plastic": {
        "type": "PowerLawSimp",
        "Elastic": {"E": E, "nu": NU, "rho": 1.0},
        "Plastic": {"sigma0": 1.0, "K": 100.0, "n": 1.0},
        "Physical": {"cp": 1.0, "taylor_quinney": 0.0},
    },
    # Power-law hardening with rate dependence, thermal softening and heating.
    "viscoplastic": {
        "type": "PowerLawModel",
        "Elastic": {"E": 3.0 * E, "nu": 0.2, "rho": 1.0},
        "Plastic": {
            "sigma0": 2.0,
            "eps0": 1.0e-3,
            "n": 0.3,
            "edot0": 1.0e-6,
            "m": 0.02,
            "k": 1.0,
            "T_ref": 293.0,
            "T_melt": 1793.0,
        },
        "Thermal": {"specific_heat": 1.0, "QT_factor": 0.9},
    },
}

_BULK_SHEAR = {"K": E / (3.0 * (1.0 - 2.0 * NU)), "mu": E / (2.0 * (1.0 + NU))}
_HILL = {"F": 0.3, "G": 0.9, "H": 0.6, "L": 3.0, "M": 1.0, "N": 2.0}
# Entry 0 is the identity; a test turns elements by their ``orient_id``.
_PALETTE = {
    "palette": [
        {"input_form": "euler_xyz", "ax": 0.0, "ay": 0.0, "az": 0.0},
        {"input_form": "euler_xyz", "ax": 0.3, "ay": -0.4, "az": 0.7},
    ]
}


def _log_strain(model, oriented=False, **parameters):
    card = {
        "type": "HyperElastic",
        "HyperElastic": {"model": model, **_BULK_SHEAR, **parameters},
        "Physical": {"rho": 1.0},
    }
    return {**card, "orientation": _PALETTE} if oriented else card


def _associative(criterion, **hardening):
    """A ``log_strain_associative`` card, linear hardening unless ``hardening`` names a law."""
    linear = {"type": "PowerLawSimp", "sigma0": 1.0, "K": 100.0, "n": 1.0, "p0": 1.0e-4}
    return _log_strain(
        "log_strain_associative",
        oriented=criterion["model"] != "j2",
        Plastic=hardening or linear,
        Criterion=criterion,
        max_iter=60,
        line_search_steps=30,
        rel_tol=1.0e-13,
        abs_tol=1.0e-13,
    )


def _yld(model):
    from _helpers.generalized_gtn_reference import yld_criterion_card

    return {"model": model, **yld_criterion_card(model)["params"]}


def _rate_dependent(criterion, sigma0=1.0):
    """Rate-dependent power-law hardening; J2 cards of this kind run side by side."""
    card = _associative(
        criterion,
        type="PowerLawModel",
        sigma0=sigma0,
        eps0=1.0e-3,
        n=0.3,
        edot0=1.0e-6,
        m=0.02,
        k=0.0,
        T_melt=1793.0,
    )
    return {**card, "Elastic": {"E": E, "nu": NU, "rho": 1.0}}


LAWS.update(
    {
        "hencky_j2": _log_strain("log_strain_j2", H=100.0, tauy0=1.0),
        "hencky_hill": _log_strain(
            "log_strain_hill",
            oriented=True,
            H=100.0,
            tauy0=1.0,
            Hc=_HILL["H"],
            **{name: value for name, value in _HILL.items() if name != "H"},
        ),
        "associative_j2": _associative({"model": "j2"}),
        "associative_hill48": _associative({"model": "hill48", **_HILL}),
        "associative_yld2004": _associative(_yld("yld2004_18p")),
        "associative_yld2011": _associative(_yld("yld2011_27p")),
        "associative_rate": _rate_dependent({"model": "hill48", **_HILL}),
        "associative_soft": _rate_dependent({"model": "j2"}),
        "associative_hard": _rate_dependent({"model": "j2"}, sigma0=2.0),
    }
)
# Two cards of one law: ``_straight`` on region 0, ``_turned`` on region 1.
for _name in ("hencky_hill", "associative_hill48"):
    _straight, _turned = _PALETTE["palette"]
    LAWS[f"{_name}_straight"] = {**LAWS[_name], "orientation": {"palette": [_straight]}}
    LAWS[f"{_name}_turned"] = {
        **LAWS[_name],
        "orientation": {
            "palette": [_turned],
            "assignments": [{"orient_id": 0, "regions": [1]}],
        },
    }


def global_mesh(family: str, cards: int = 1):
    """The whole mesh; its elements belong to the regions ``0 .. cards - 1`` in turn."""
    from _helpers.parallel_family import distorted_mesh
    from tifem.parallel.local_mesh import GlobalMesh

    points, conn, loaded, held = distorted_mesh(family)
    owners = np.arange(len(conn)) % cards
    return GlobalMesh(
        points=points,
        connectivity=conn,
        element_sets={i: np.flatnonzero(owners == i) for i in range(cards)},
        point_sets={
            "held": held,
            "loaded": np.array([loaded]),
            "end": np.flatnonzero(points[:, 0] > points[:, 0].max() - 1.0e-9),
        },
    )


def pieces(mesh, size: int):
    """The parts of ``size`` ranks: elements in order of their centroid's x, cut at ``_CUTS``."""
    from tifem.Mesh.partition import partition_mesh

    count = len(mesh.connectivity)
    order = np.argsort(mesh.points[mesh.connectivity].mean(axis=1)[:, 0], kind="stable")
    labels = np.zeros(count, dtype=np.int64)
    for share in _CUTS[size]:
        labels[order[round(share * count) :]] += 1
    return partition_mesh(mesh.points, mesh.connectivity, labels)


def deformed(points):
    """A finite displacement: stretch, shear, a 0.3 rad rotation and seeded nodal noise."""
    c, s = np.cos(0.3), np.sin(0.3)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    stretch = np.array([[1.08, 0.03, 0.0], [0.03, 0.95, 0.02], [0.0, 0.02, 1.04]])
    noise = 0.01 * np.random.default_rng(17).uniform(-1.0, 1.0, points.shape)
    return points @ (rotation @ stretch - np.eye(3)).T + noise


def mirrored(points):
    """The displacement that reflects the mesh at ``x = 0``: ``F = diag(-1, 1, 1)`` everywhere."""
    u = np.zeros_like(points)
    u[:, 0] = -2.0 * points[:, 0]
    return u


def one_of_two_ranks():
    """Stands for the node schedule of a rank that shares no node with its only peer."""
    transport = SimpleNamespace(
        size=lambda: 2, allgather_array=lambda values: np.stack([values, values])
    )
    return SimpleNamespace(
        transport=transport, refresh=lambda field: None, assemble=lambda field: None
    )


def direction(points, seed: int = 23):
    """A seeded nodal vector with entries of order one."""
    return np.random.default_rng(seed).standard_normal(points.shape)


def build_model(
    directory,
    family: str,
    formulation: str,
    laws=("isotropic",),
    *,
    tangent: str | None = None,
    hourglass: bool = False,
    geometric: bool = True,
    preconditioner: str = "diagonal",
    mechanics: dict | None = None,
    edit=None,
    size: int = 1,
    rank: int = 0,
):
    """Build the manager of ``rank``'s part; ``tangent=None`` leaves the key out of the config.

    The nodes at ``x = 0`` are held and one node is loaded, on each part that has them.
    ``mechanics`` holds further keys of ``physics.mechanics``; ``edit`` changes the raw config
    last.
    """
    import meshio

    from _helpers.hourglass_hex8 import elastic_config
    from tifem.parallel.local_mesh import build_local_mesh
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh = global_mesh(family, len(laws))
    local = build_local_mesh(mesh, pieces(mesh, size)[rank], size=size, owned_only_sets=())
    directory.mkdir(parents=True, exist_ok=True)
    meshio.write(directory / "mesh.inp", local.to_meshio())
    held = {"field": "displacement", "region": "held", "components": ["x", "y", "z"], "value": 0.0}
    raw = elastic_config(
        directory,
        "deviatoric_fluctuation" if hourglass else "none",
        [held] if len(local.point_sets["held"]) else [],
        integration="full" if family == "hex8" and not hourglass else "reduced",
    )
    raw["mesh"]["element_type"] = family
    raw["materials"] = [
        {"id": i, "regions": [i], **copy.deepcopy(LAWS[law])} for i, law in enumerate(laws)
    ]
    if len(local.point_sets["loaded"]):
        raw["boundary_conditions"]["loads"] = [
            {"type": "traction", "region": "loaded", "value": [1.0, -2.0, 1.5]}
        ]
    raw["solver"]["mechanical"]["preconditioner"] = preconditioner
    settings = raw["physics"]["mechanics"]
    settings.update(formulation=formulation, **(mechanics or {}))
    if settings.get("tl_tangent", "symmetric") != "symmetric":
        # Short cycles of GMRES take many times as long on these small meshes.
        raw["solver"]["mechanical"].update(linear_solver="gmres", nk_krylov_restart=100)
    if not geometric:
        settings["geometric_stiffness"] = False
    if tangent is not None:
        settings["element_tangent"] = tangent
        raw["allow_experimental"] = tangent != "stored"
    if edit is not None:
        edit(raw)
    # On one of several ranks the manager is still a serial one, of this part.
    alone = {"RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0"}
    with patch.dict(os.environ, alone) if size > 1 else nullcontext():
        manager = UnifiedSimManager(config=SimConfig(**raw))
    op = manager.strategy.components.fe_operators["mechanical"]
    return SimpleNamespace(manager=manager, op=op, sim=op.sim, local=local)


def action(op, v):
    """``K v`` of the operator as a host array."""
    import taichi as ti

    x = ti.Vector.field(3, ti.f64, shape=len(v))
    y = ti.Vector.field(3, ti.f64, shape=len(v))
    x.from_numpy(v)
    op.apply_A(x, None, y)
    return y.to_numpy()


def nodal_blocks(op, count):
    """The nodal 3x3 diagonal blocks of the operator as a host array."""
    import taichi as ti

    D = ti.Matrix.field(3, 3, ti.f64, shape=count)
    D.fill(0.0)
    op.assemble_block_jacobi(D)
    return D.to_numpy()


def linearised(op, sim, u, v):
    """Residual and tangent at ``u``: action, diagonal and nodal blocks."""
    sim.Displacement.from_numpy(u)
    op.assemble_residual(None, None, None)
    op.update_operator(None, {"force": True})
    return {
        "action": action(op, v),
        "diagonal": sim.GlobalDiag.to_numpy(),
        "blocks": nodal_blocks(op, len(u)),
    }


HARD = 1.0e6
"""A plastic strain that hardens every plastic card here far beyond the stress of a step."""
STATES = {"loaded": 0.0, "unloaded": 1.0, "yielding": 0.5}
"""The share of the points that start hard, and so stay elastic."""


def step_displacement(points, noise):
    """``(u0, u)`` of a step: a stretched and turned start, then a further turn, a strain of one
    percent (ten times the yield strain) and the nodal ``noise``."""
    u0 = 0.2 * deformed(points)
    spin = np.array([[0.0, -0.03, 0.01], [0.03, 0.0, -0.02], [-0.01, 0.02, 0.0]])
    strain = 0.01 * np.array([[1.0, 0.5, 0.0], [0.5, -0.6, 0.3], [0.0, 0.3, 0.2]])
    return u0, u0 + points @ (spin + strain).T + noise


def hard_points(shape, share):
    """The start plastic strain with ``share`` (0, 0.5 or 1) of the points hard, 0.5 in turn
    over the points of an element and over neighbouring elements."""
    row, gp = np.indices(shape)
    order = (row + gp) % 2 if share == 0.5 else np.zeros(row.shape)
    return np.where((order == 0) & (share > 0.0), HARD, 0.0)


def set_log_strain_start(sim, points, share_hard):
    """Set the accepted state of a ``log_strain_*`` run; returns the displacement of the step.

    The elastic strain differs from point to point, and every second element is turned.
    """
    rng = np.random.default_rng(5)
    u0, u = step_displacement(points, 2.0e-4 * rng.standard_normal(points.shape))
    sim.dt = 0.1
    sim.Displacement0.from_numpy(u0)
    if sim.R_palette.shape[0] > 1:
        sim.orient_id.from_numpy(np.arange(sim.NELM, dtype=np.int32) % 2)
    shape = sim.ep_t0.shape
    unit = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    sim.be_t0.from_numpy(unit + 2.0e-4 * rng.standard_normal((*shape, 6)))
    sim.ep_t0.from_numpy(hard_points(shape, share_hard))
    return u


def load_cycle(analysis="quasi_static", pull=0.03):
    """An ``edit`` that pulls the end of the held mesh by ``pull``, back and out again.

    Load, unload and reload, two steps each.
    """
    scale = 0.05 if analysis == "implicit_dynamic" else 1.0
    levels = ((0.0, 0.0), (1.0, 1.0), (2.0, 0.0), (3.0, 1.0))

    def edit(raw):
        raw["boundary_conditions"].pop("loads", None)
        raw["boundary_conditions"]["dirichlet"].append(
            {
                "field": "displacement",
                "region": "end",
                "components": ["x"],
                "value": {
                    "type": "tabular",
                    "table": [[scale * t, pull * level] for t, level in levels],
                },
            }
        )
        raw["solver"]["time"] = {"total": 3.0 * scale, "dt": 0.5 * scale, "n_steps": 6}
        # The return map converges to its own tolerance, so the residual ends near 1e-10.
        raw["solver"]["mechanical"].update(rtol=1.0e-8, atol=1.0e-9)
        if analysis == "implicit_dynamic":
            raw["physics"]["mechanics"]["analysis_type"] = analysis
            raw["solver"]["time"]["integrator"] = {"type": "newmark_average_accel"}

    return edit


def run_cycle(model, *names):
    """Run the six steps of ``load_cycle``: per step the Newton iterations and the fields ``names``."""
    strategy, history = model.manager.strategy, []
    strategy.initialize()
    for step in range(6):
        result = strategy._advance_execution_step(step)
        strategy._time = result.time
        assert result.converged, (step, result)
        fields = {name: getattr(model.sim, name).to_numpy() for name in names}
        history.append((result.iterations, fields))
    return history


def dense_stored(sim):
    """The dense matrix of the stored element tangents."""
    n = 3 * int(sim.Nnodes)
    conn = sim.ICON.to_numpy().astype(np.int64)
    dofs = (3 * conn[:, :, None] + np.arange(3)).reshape(len(conn), -1)
    K = np.zeros((n, n))
    np.add.at(K, (dofs[:, :, None], dofs[:, None, :]), sim.Ktangent.to_numpy())
    return K


def excess(value, expected, rtol: float = 1.0e-10) -> float:
    """Largest error over the bound ``rtol (|expected| + max |expected|)``."""
    assert np.isfinite(value).all()
    assert np.abs(expected).max() > 0.0
    bound = rtol * (np.abs(expected) + np.abs(expected).max())
    return float(np.max(np.abs(value - expected) / bound))


# ------------------------------------------------------------------------------- rank programs


def _solve(ctx, op, owned, b):
    """CG on ``K + SHIFT I`` with dots over the owned rows."""
    import taichi as ti

    from tisolvers.linear import CGPCGSolver, LayoutSpec
    from tisolvers.utils.collective import CollectiveSpace

    n = len(owned)
    layout = LayoutSpec(ndim=1, dims=(n,), kind="vector", vec_dim=3)
    space = CollectiveSpace(layout, owned.astype(np.int32), ctx.reductions, dtype=ti.f64)
    solver = CGPCGSolver(layout, dtype=ti.f64, space=space)

    def apply(y, x):
        op.apply_A(x, None, y)
        y.from_numpy(y.to_numpy() + SHIFT * x.to_numpy())

    solver.set_operator(apply)
    rhs = ti.Vector.field(3, ti.f64, shape=n)
    x = ti.Vector.field(3, ti.f64, shape=n)
    rhs.from_numpy(b)
    info, iterations, _ = solver.solve(rhs, x, rtol=1.0e-13, atol=0.0, maxiter=2000)
    return {"info": info, "iterations": iterations, "solution": x.to_numpy()[owned]}


def tangent_program(ctx, directory, family, formulation, law, hourglass):
    """Residual, diagonal, action, difference quotient and solve of both tangents.

    Every ghost row of an input holds NaN, so a missing refresh shows. The results are the
    owned rows. One rank also returns the matrix of the stored tangents.
    """
    import taichi as ti

    mesh = global_mesh(family)
    piece = pieces(mesh, ctx.size)[ctx.rank]
    ids, owned = piece.node_ids, piece.owned_mask
    nodes = ctx.schedules.nodes(piece, components=(3,), check=True)

    def on_rank(values):
        local = values[ids].copy()
        local[~owned] = np.nan
        return local

    # A small-strain matrix does not depend on the state; the residual does.
    u, v = on_rank(deformed(mesh.points)), on_rank(direction(mesh.points))
    out = {"ids": ids[owned], "elements": len(piece.element_ids), "ghosts": int((~owned).sum())}
    for tangent in TANGENTS:
        model = build_model(
            directory / f"{tangent}_{ctx.size}_{ctx.rank}",
            family,
            formulation,
            (law,),
            tangent=tangent,
            hourglass=hourglass,
            size=ctx.size,
            rank=ctx.rank,
        )
        op, sim = model.op, model.sim
        x = ti.Vector.field(3, ti.f64, shape=len(ids))
        y = ti.Vector.field(3, ti.f64, shape=len(ids))

        def evaluate(op=op, sim=sim, x=x, y=y):
            """The three operations at ``u``, and the exchanges each of them started."""
            started = [nodes.sequence]
            sim.Displacement.from_numpy(u)
            op.assemble_residual(None, None, None)
            residual = sim.Force.to_numpy()[owned]
            started.append(nodes.sequence)
            sim.Displacement.from_numpy(u)
            op.update_operator(None)
            diagonal = sim.GlobalDiag.to_numpy()[owned]
            started.append(nodes.sequence)
            x.from_numpy(v)
            transport = ctx.transport
            with (
                patch.object(
                    transport, "allgather_object", wraps=transport.allgather_object
                ) as objects,
                patch.object(
                    transport, "allgather_array", wraps=transport.allgather_array
                ) as arrays,
            ):
                op.apply_A(x, None, y)
            started.append(nodes.sequence)
            return {
                "residual": residual,
                "diagonal": diagonal,
                "action": y.to_numpy()[owned],
                "exchanges": np.diff(started).tolist(),
                "gathers": objects.call_count + arrays.call_count,
            }

        unbound = evaluate() if ctx.size == 1 else None
        op.bind_exchange(nodes)
        result = evaluate()
        result["unbound"] = unbound
        load = ti.Vector.field(3, ti.f64, shape=len(ids))
        op.assemble_external_loads(None, load)
        result["load"] = load.to_numpy()[owned]
        if formulation == "total_lagrangian":
            h, forces = 1.0e-6, []
            for sign in (1.0, -1.0):
                sim.Displacement.from_numpy(u + sign * h * v)
                op.assemble_residual(None, None, None)
                forces.append(sim.Force.to_numpy()[owned])
            result["quotient"] = (forces[0] - forces[1]) / (2.0 * h)
        result.update(_solve(ctx, op, owned, v))
        if ctx.size == 1 and tangent == "stored":
            out["matrix"] = dense_stored(sim)
        out[tangent] = result
    return out


def refill_program(ctx, directory):
    """A small-strain stiffness field, assembled, then bound, then doubled on rank 1 only.

    Returns the owned rows of the diagonal after three updates (bound, refilled, unchanged) and
    the exchanges each update started. One rank doubles the elements rank 1 of two would hold.
    """
    from tifem.Sim_managers.elastic_field import elastic_field_law

    mesh = global_mesh("hex8")
    piece = pieces(mesh, ctx.size)[ctx.rank]
    doubled = np.isin(piece.element_ids, pieces(mesh, 2)[1].element_ids)
    owned = piece.owned_mask
    nodes = ctx.schedules.nodes(piece, components=(3,))
    out = {"ids": piece.node_ids[owned]}
    for tangent in TANGENTS:
        model = build_model(
            directory / f"refill_{tangent}_{ctx.size}_{ctx.rank}",
            "hex8",
            "small_strain",
            ("field",),
            tangent=tangent,
            size=ctx.size,
            rank=ctx.rank,
        )
        op, sim = model.op, model.sim
        # The rows of the field are the rows of the piece.
        np.testing.assert_array_equal(sim.ICON.to_numpy(), model.local.connectivity)
        op.update_operator(None)
        op.bind_exchange(nodes)
        diagonals, exchanges = [], []
        for step in range(3):
            if step == 1 and doubled.any():
                law = elastic_field_law(sim)
                C = law.get_C_voigt()
                C[doubled] *= 2.0
                law.set_C_voigt(C)
            started = nodes.sequence
            op.update_operator(None)
            exchanges.append(nodes.sequence - started)
            diagonals.append(sim.GlobalDiag.to_numpy()[owned])
        out[tangent] = {"diagonal": np.stack(diagonals, axis=1), "exchanges": exchanges}
    return out


def inverted_program(ctx, directory):
    """The kinematic flag and the agreed norm while one element of rank 1 is turned inside out.

    The states are a valid one, one with a node that only rank 1 holds moved through the
    opposite face of its element, and the valid one again.
    """
    import taichi as ti

    from tifem.Sim_managers.strategies._material_trial import reset_failure_flags
    from tisolvers.linear import LayoutSpec
    from tisolvers.utils.collective import CollectiveSpace
    from tisolvers.utils.partials import InvalidResidual

    mesh = global_mesh("tet4")
    parts = pieces(mesh, ctx.size)
    piece = parts[ctx.rank]
    inner = np.setdiff1d(parts[1].node_ids, parts[0].node_ids)[0]
    element = mesh.connectivity[np.flatnonzero((mesh.connectivity == inner).any(axis=1))[0]]
    valid = deformed(mesh.points)
    position = mesh.points + valid
    # The mirror image of the node about the centroid of the face: det F changes its sign.
    position[inner] = 2.0 * position[element[element != inner]].mean(axis=0) - position[inner]
    inverted = position - mesh.points

    model = build_model(
        directory / f"inverted_{ctx.rank}",
        "tet4",
        "total_lagrangian",
        ("neo_hookean",),
        size=ctx.size,
        rank=ctx.rank,
    )
    op, sim = model.op, model.sim
    op.bind_exchange(ctx.schedules.nodes(piece, components=(3,)))
    fields = op.trial_state_fields()
    flags = tuple(fields.values())
    layout = LayoutSpec(ndim=1, dims=(piece.num_nodes,), kind="vector", vec_dim=3)
    space = CollectiveSpace(
        layout,
        piece.owned_mask.astype(np.int32),
        ctx.reductions,
        dtype=ti.f64,
        flags=len(flags),
    )
    raised, norms = [], []
    for u in (valid, inverted, valid):
        reset_failure_flags(flags)
        sim.Displacement.from_numpy(u[piece.node_ids])
        op.assemble_residual(None, None, None)
        raised.append(int(fields["kinematic_failure"][None]))
        try:
            norms.append(space.norm_checked(sim.Force, flags))
        except InvalidResidual:
            norms.append(None)
    return {"raised": raised, "norms": norms}


def failing_program(ctx, directory):
    """Rank 1 raises between the two exchanges of an application."""
    import taichi as ti

    piece = pieces(global_mesh("hex8"), ctx.size)[ctx.rank]
    model = build_model(
        directory / f"failing_{ctx.rank}", "hex8", "small_strain", size=ctx.size, rank=ctx.rank
    )
    model.op.update_operator(None)
    model.op.bind_exchange(ctx.schedules.nodes(piece, components=(3,)))
    if ctx.rank == 1:

        def broken(x, Ax):
            raise RuntimeError("no memory for the element loop")

        model.op.integrator.Mat_Vec_Ku = broken
    x = ti.Vector.field(3, ti.f64, shape=piece.num_nodes)
    y = ti.Vector.field(3, ti.f64, shape=piece.num_nodes)
    model.op.apply_A(x, None, y)
