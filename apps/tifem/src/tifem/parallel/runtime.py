"""Collective setup and shared-node exchanges of a distributed run.

:class:`ParallelRun` holds one rank's mesh piece, the two node exchange schedules (``vector``
for three-component nodal fields, ``scalar`` for one-component ones) and the step status.
The nodal fields the explicit routes exchange are bound to those schedules as
:class:`tidist.field.DistributedField` objects (:meth:`ParallelRun.bind_fields`), so a
refresh or an assembly runs the field's bound operation, and a promised assembly
(:meth:`ParallelRun.expect_assembly`) goes through the status's promise: a rank that fails
between the promise and the assembly runs the assembly once on its way to the common
failure (see "Promised exchanges" in :mod:`tidist.status`). Host arrays (the lumped mass, the
start residual, the ghost check) go through two host-only fields on the same schedules.

Implicit runs. The mechanical operator exchanges the nodal vectors itself, inside the residual,
the tangent update and the tangent action (``MechanicalOperatorPartial.bind_exchange``), on the
``vector`` schedule and, for block Jacobi, on one of 3x3 node rows. Newton and its Krylov solver
sum over the owned nodes (:meth:`ParallelRun.solver_space`), so every norm, line-search decision,
rejected trial and cut-back is the same on every rank without a status check. The state a step
commits or rolls back is copied row by row, ghosts included. The history of a plastic card lives on
elements, which one rank holds, so only the flag of a failed local return is shared, with the
residual norm. The coarse correction of block Jacobi exchanges its one nodal vector through
:meth:`ParallelRun.vector_exchange`. A failure on one rank inside a solve
ends the job (:meth:`ParallelRun.solving`); one outside it, for example in the output, reaches
every rank at the end of the step (:meth:`ParallelRun.finish_solve_step`).

Quasi-static fracture staggers that solve with one of the phase field. The phase-field operator
exchanges on the ``scalar`` schedule: the phase field before its stiffness and its residual are
assembled, both sums, the vectors of the damage solver, and the solved field, so ``Phi`` is
current at the ghosts when the mechanics, the history drive or the energy report reads it. The
damage solver sums over the owned nodes (:meth:`ParallelRun.damage_space`) and the change the
stagger test compares is the largest of all ranks. The bound ``Phi0`` and the histories are copied
row by row.

Restart. The files are in :mod:`tifem.parallel.checkpoint`. The ranks agree on a step
(:meth:`ParallelRun.finish_step`, :meth:`ParallelRun.finish_solve_step`) before its checkpoint is
written. A restart changes no file until every rank has accepted the checkpoint and the output it
adds to; only then come the partition and the records (:meth:`ParallelRun.publish`).

The rest of this text is about the explicit routes.

Exchange count: one force assembly is two directional exchanges (the reverse sum into the
owners and the publication of the sums), on the ``vector`` schedule; the damage routes add
two per damage sweep on the ``scalar`` schedule, so a step of the coupled route without split
sweeps runs six. Status checks and reductions are collectives of the status, not exchanges.
With element erosion a step without an event adds one status check and no exchange; a step in
which any rank deletes an element adds four assemblies on the ``scalar`` schedule (the live-element
counts and the three lumped masses, :mod:`tifem.Sim_managers.strategies._erosion_distributed`).
In ``mode: compression_only`` an event adds three (the counts of the elements with a phase field
and the two damage masses), and two more when an element of any rank is deleted (the counts of the
elements with mass and the nodal mass).

Ghost reads of a step of the damage routes. Each kernel reads nodal fields at the ghosts of its
elements; what makes each of them current, in step order:

- predictor, corrector and velocity conditions: pointwise on every held node, from the
  published ``Force`` and lumped mass, so a ghost follows its owner to round-off (bit for bit
  unless the compiler vectorizes the two rows differently);
- stress update and internal force: ``Displacement``, ``Displacement0`` (pointwise, above) and,
  through the degradation, ``Phi`` and on the coupled route ``Phi_shear``, both as the sweeps of
  the previous step left them on every held node;
- spall residual: ``Phi`` and, through the combined damage ``1 - (1 - Phi)(1 - Phi_shear)``,
  ``Phi_shear``, neither written since the previous step, and ``Displacement`` where the drive
  reads the volume ratio;
- spall sweep: pointwise from ``Phi``, the published ``Force_phi`` and ``Mass_phi``, so ``Phi``
  is current at the ghosts when it returns;
- shear residual: ``Phi_shear``, and ``Phi`` as that sweep just wrote it;
- shear sweep: pointwise from ``Phi_shear``, the published ``Force_phi_shear`` and
  ``Mass_phi_shear``.

Neither damage field is therefore exchanged after the start refresh: only the residuals are.
An erosion event writes the velocity, the acceleration, both damage fields and the masses
pointwise from the published counts and masses, so it keeps them current too.
Drive energies, plastic work, the EOS energy and the yield scale live on elements, which one
rank holds.

Replaced exchange methods: fields resolve their operations when they are bound. A test may
replace an exchange method on one of the two schedule objects, or a public packing wrapper
of :mod:`tidist.pack`, after the run is built; every exchange entry point here first compares
those objects with the ones the fields were bound against and rebinds the fields when they
differ (:meth:`ParallelRun._follow_replacements`). While a packing wrapper is replaced, the
fields run the schedules' public exchange methods, which call the wrappers; the bound field
path launches the private pack kernels directly.
"""

import hashlib
import json
import logging
import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import tidist.pack
from tidist.field import DistributedField, Footprint
from tidist.requirements import CapabilityRequirements
from tidist.status import abort_entered_exchange
from tifem.Mesh.partition import ELEMENT_NODES
from tifem.parallel.admission import (
    BLOCK_PRECONDITIONERS,
    COUPLED_ROUTE,
    ELASTIC_FRACTURE_ROUTE,
    IMPLICIT_ANALYSES,
    POWERLAW_SPALL_ROUTE,
    admitted_route,
    assert_parallel_default_fp,
    centroid_slab_refusals,
)
from tifem.parallel.decomposition import centroid_slab, recursive_bisection
from tifem.parallel.local_mesh import (
    PIECE_FILE,
    GlobalMesh,
    local_config,
    nodal_load_regions,
    rank_directory,
    scatter_local_meshes,
    surface_faces,
)
from tifem.parallel.output import (
    INDEX_FILE,
    SHARD_FILE,
    publish_partition_output,
    read_partition_shard,
    write_rank_record,
    write_run_metadata,
    write_run_record,
)

logger = logging.getLogger(__name__)

RESTART_PIECES = ".restart_pieces"
"""Folder of the output directory through which a restart gives the ranks their pieces."""

VECTOR_FIELDS = {
    "Force": Footprint(depth=1, assemble=True),
    "Displacement": Footprint(depth=1),
    "Displacement0": Footprint(depth=1),
    "Velocity": Footprint(depth=1),
    "Velocity0": Footprint(depth=1),
    "Acceleration": Footprint(depth=1),
}
"""The three-component nodal fields of the explicit routes, by ``sim`` attribute."""

SCALAR_FIELDS = {
    "Phi": Footprint(depth=1),
    "Phi0": Footprint(depth=1),
    "Mass_phi": Footprint(depth=1, assemble=True),
    "Force_phi": Footprint(depth=1, assemble=True),
}
"""The one-component nodal fields of the spall damage, by ``sim`` attribute."""

SHEAR_FIELDS = {
    "Phi_shear": Footprint(depth=1),
    "Phi0_shear": Footprint(depth=1),
    "Mass_phi_shear": Footprint(depth=1, assemble=True),
    "Force_phi_shear": Footprint(depth=1, assemble=True),
}
"""The one-component nodal fields the coupled route adds for the shear damage."""

_BOUND_SCALARS = {**SCALAR_FIELDS, **SHEAR_FIELDS}

EROSION_FIELDS = {
    "Mass": Footprint(depth=1, assemble=True),
    "live element count": Footprint(depth=1, assemble=True),
    "phase-live element count": Footprint(depth=1, assemble=True),
}
"""The one-component nodal fields an erosion event assembles besides the damage masses; the last
one only in ``mode: compression_only``, where an element without a phase field can have mass."""

COARSE_VECTOR = "coarse correction"
"""The nodal vector of the coarse correction of block Jacobi."""

_FOOTPRINTS = {
    **VECTOR_FIELDS,
    **_BOUND_SCALARS,
    **EROSION_FIELDS,
    COARSE_VECTOR: Footprint(depth=1, assemble=True),
}
"""The footprint of every Taichi field a run binds, by name."""

_ROUTE_DAMAGE = {
    POWERLAW_SPALL_ROUTE: ("explicit spall damage", SCALAR_FIELDS, ("Force_phi",)),
    COUPLED_ROUTE: (
        "explicit coupled damage",
        _BOUND_SCALARS,
        ("Force_phi", "Force_phi_shear"),
    ),
}
"""Per damage route: the operator's name, its scalar fields and the residuals its sweeps
assemble, in step order."""

TANGENT_SLOTS = ("max", "max_shear")
"""The status scalars the reaction tangents of a step's damage drivers are reduced in, in
driver order (spall, shear)."""

SUM_SLOTS = tuple(f"sum{k}" for k in range(11))
"""The status scalars of :meth:`ParallelRun.sum`; the erosion ledger's row uses all of them.
Part of every run's status: it is built before the ranks have compared their configurations, and
ranks with different scalars could not complete a check."""

HOST_VECTOR = "host vector"
HOST_SCALAR = "host scalar"
_HOST_FIELDS = {
    HOST_VECTOR: Footprint(depth=1, assemble=True),
    HOST_SCALAR: Footprint(depth=1),
}

IMPLICIT_FIELDS = {
    "Displacement": Footprint(depth=1),
    "Force": Footprint(depth=1, assemble=True),
    HOST_VECTOR: _HOST_FIELDS[HOST_VECTOR],
}
"""The nodal vectors an implicit solve exchanges; a Krylov direction and its product have the
footprints of the displacement and the force."""

FRACTURE_FIELDS = {name: SCALAR_FIELDS[name] for name in ("Phi", "Force_phi")}
"""The one-component nodal fields a staggered phase-field solve exchanges; the vectors of the
damage solver have the footprints of these two."""

TRIAL_FLAGS = 1
"""Failure flags of the mechanical operator that travel with a residual norm: the inverted points
of a stateless total-Lagrangian law, or the failed local returns of a plastic one
(:func:`tifem.Sim_managers.strategies._material_trial.rank_failure_flags`)."""

_SCHEDULE_METHODS = (
    "refresh",
    "assemble",
    "start",
    "finish",
    "poison",
    "refresh_ghosts",
    "reduce_to_owners",
    "poison_host",
)
"""Schedule methods a bound field takes from the schedule instance when they are replaced
there (see "Replacing schedule methods" in :mod:`tidist.field`)."""

_PACK_WRAPPERS = ("gather_rows", "scatter_rows", "add_rows_csr")
"""The public packing functions the schedules' own exchange methods call."""


def _pack_wrapped(functions):
    """Whether any of ``functions`` (the current :data:`_PACK_WRAPPERS`) is not tidist's own.

    Told by the function's module and name rather than by identity with a copy taken at
    import, so a wrapper installed before this module was imported counts as a replacement.
    """
    return any(
        getattr(f, "__module__", None) != "tidist.pack" or getattr(f, "__qualname__", None) != n
        for f, n in zip(functions, _PACK_WRAPPERS, strict=True)
    )


def route_requirements(route, vector_layout, scalar_layout, *, implicit=False):
    """What ``route`` needs from the distributed layer, one declaration per
    operator, for :meth:`tidist.requirements.CapabilityRequirements.check`.

    The exchange order is that of one steady step: the force assembly and its publication,
    then on a damage route each damage residual's in sweep order. An ``implicit`` route
    refreshes the displacement before it assembles the force, and does not publish it; with a
    phase field it does the same with ``Phi`` and its residual.
    """
    capabilities = (
        "refresh",
        "reverse_sum",
        "publish",
        "host_exchange",
        "collective_status",
        "scalar_reductions",
    )
    vector = {**VECTOR_FIELDS, HOST_VECTOR: _HOST_FIELDS[HOST_VECTOR]}
    exchanges = (("Force", "assemble"), ("Force", "publish"))
    if implicit:
        vector, exchanges = IMPLICIT_FIELDS, (("Displacement", "refresh"), ("Force", "assemble"))
    declarations = [
        CapabilityRequirements(
            footprints=vector,
            layouts=dict.fromkeys(vector, vector_layout),
            capabilities=capabilities,
            exchanges=exchanges,
            name="implicit mechanics" if implicit else "explicit mechanics",
        )
    ]
    name, damage, residuals = _ROUTE_DAMAGE.get(route, ("ghost check", {}, ()))
    scalar_exchanges = tuple((r, op) for r in residuals for op in ("assemble", "publish"))
    if route == ELASTIC_FRACTURE_ROUTE:
        name, damage = "staggered damage", FRACTURE_FIELDS
        scalar_exchanges = (("Phi", "refresh"), ("Force_phi", "assemble"))
    scalar = {HOST_SCALAR: _HOST_FIELDS[HOST_SCALAR], **damage}
    declarations.append(
        CapabilityRequirements(
            footprints=scalar,
            layouts=dict.fromkeys(scalar, scalar_layout),
            capabilities=capabilities,
            exchanges=scalar_exchanges,
            name=name,
        )
    )
    return declarations


class _VectorExchange:
    """``refresh`` and ``assemble`` (sum, then publish) of one nodal vector inside a solve.

    The vector is bound to the run's schedule at the first call, which every rank makes at the
    same point of the solve. There is no status check: a Krylov iteration could not afford one.
    """

    def __init__(self, run, name):
        self._run = run
        self._name = name

    def _bound(self, storage):
        run = self._run
        field = run._by_storage.get(id(storage))
        if field is None:
            field = run._bind(
                storage, self._name, run.layouts["vector"], run.vector, promised=False
            )
            run._by_storage[id(storage)] = field
        run._follow_replacements()
        return field

    def refresh(self, storage):
        self._bound(storage).refresh()

    def assemble(self, storage):
        field = self._bound(storage)
        field.assemble(publish=True, pending=field.prepare_assembly(publish=True))


class ParallelFailure(RuntimeError):
    """A failure already reported to every rank."""


class ParallelRun:
    """The piece, exchange schedules and collective status of one simulation rank."""

    files_beside_output = (PIECE_FILE, SHARD_FILE)
    """The files this class writes into the rank's directory before the first output, which must
    not go with the VTU dump of an earlier run there."""

    def __init__(self, ctx, config):
        self._start(ctx, config.parallel)
        self.global_config = config
        self.global_bcs = config.boundary_conditions
        self.directory = Path(config.output.directory)
        restarts = config.restart.restart_from is not None
        with self.collective():
            reasons = centroid_slab_refusals(config)
            if reasons:
                raise ValueError(", ".join(reasons))
            assert_parallel_default_fp(config)
            digest = hashlib.sha256(config.model_dump_json().encode()).digest()
        if len(set(ctx.transport.allgather_object(digest))) != 1:
            raise ParallelFailure("ranks have different simulation configurations")

        facts = None

        def build():
            nonlocal facts
            from tifem.Sim_managers.allocation.mat_phys_id_builder import check_card_regions

            mesh = GlobalMesh.read(config.mesh.file)
            check_card_regions(config, mesh.region_names, mesh.empty_regions)
            for load in config.boundary_conditions.loads:
                if not len(mesh.point_sets.get(load.region, ())):
                    raise ValueError(f"{load.type} needs a nonempty node set {load.region!r}")
            width = ELEMENT_NODES[config.mesh.element_type]
            arrays = mesh.points, mesh.connectivity, ctx.size
            if self.options.decomposition == "recursive_bisection":
                cut = recursive_bisection(*arrays, nodes_per_element=width)
            else:
                cut = centroid_slab(*arrays, self.options.axis, nodes_per_element=width)
            digest = hashlib.sha256(np.asarray(mesh.points, dtype=np.float64).tobytes())
            digest.update(np.asarray(mesh.connectivity, dtype=np.int64).tobytes())
            facts = cut.axis, len(cut.labels), digest.hexdigest()
            return mesh, cut

        # Until a restart is accepted the output directory keeps the pieces of the earlier run.
        pieces = self.directory / RESTART_PIECES if restarts else self.directory
        try:
            self.local = scatter_local_meshes(
                ctx, pieces, build, owned_only_sets=nodal_load_regions(config)
            )
        finally:
            if restarts and ctx.rank == 0:
                shutil.rmtree(pieces, ignore_errors=True)
        self.axis, self.global_elements, self.mesh_digest = ctx.transport.allgather_object(facts)[0]
        with self.collective():
            directory = rank_directory(self.directory, ctx.rank)
            self.config = local_config(config, self.local, output_directory=directory)
        self.pressure_quads = {}
        for region in sorted(
            {load.region for load in config.boundary_conditions.loads if load.type == "pressure"}
        ):
            with self.collective():
                # Pressure is admitted on HEX8 meshes only, whose faces are all of this type.
                faces = surface_faces(self.local, self.local.point_sets[region])["quad4"]
            if not any(ctx.transport.allgather_object(len(faces))):
                raise ParallelFailure(
                    f"pressure region {region!r} contains no global exterior faces"
                )
            self.pressure_quads[region] = faces
            if not len(faces):
                bc = self.config.boundary_conditions
                bc.loads = [
                    load for load in bc.loads if (load.type, load.region) != ("pressure", region)
                ]
        with self.collective():
            piece = self.local.piece
        self.implicit = config.physics.mechanics.analysis_type in IMPLICIT_ANALYSES
        route = admitted_route(config)
        self.fracture = route == ELASTIC_FRACTURE_ROUTE
        self._setup_exchanges(
            piece,
            route,
            implicit=self.implicit,
            nodal_blocks=config.solver.mechanical.preconditioner in BLOCK_PRECONDITIONERS,
        )
        if not restarts:
            self.publish()

    def check_resumed_output(self):
        """Refuse to add to an output directory that holds the shards of another partition (local);
        its fields are read with the one partition the directory names."""
        path = rank_directory(self.directory, self.ctx.rank) / SHARD_FILE
        index = self.directory / INDEX_FILE
        if not index.is_file():
            return
        size = json.loads(index.read_text())["size"]
        held = read_partition_shard(path) if size == self.ctx.size and path.is_file() else None
        mine = {
            "global_node_ids": self.local.node_ids,
            "global_element_ids": self.local.element_ids,
            "owned_nodes": self.local.owned_mask,
        }
        if held is None or not all(np.array_equal(held[key], mine[key]) for key in mine):
            raise ValueError(
                f"{self.directory} holds the output of another partition of the mesh. Set another "
                "output.directory for the restart"
            )

    def publish(self):
        """Write the partition and the records of this run into the output directory (collective).

        A restart does so once its checkpoint and the output it adds to have been accepted.
        """
        ctx, config = self.ctx, self.global_config
        if config.restart.restart_from is not None:
            with self.collective():
                self.local.save(rank_directory(self.directory, ctx.rank) / PIECE_FILE)
        entries = publish_partition_output(
            ctx,
            self.directory,
            self.local,
            decomposition=self.options.decomposition,
            axis=self.axis,
            global_elements=self.global_elements,
            output_format=config.output.format,
        )
        with self.collective():
            if ctx.rank == 0:
                from nw_capabilities.experimental import (
                    experimental_options_in_use,
                    warn_experimental_options,
                )

                warn_experimental_options(experimental_options_in_use(config), app="tifem")
                write_run_metadata(self.directory, ctx, config)
                write_run_record(
                    self.directory,
                    ctx,
                    entries,
                    decomposition=self.options.decomposition,
                    axis=self.axis,
                    global_elements=self.global_elements,
                    check_ghosts=self.options.check_ghosts,
                    debug=self.options.debug,
                )

    def _start(self, ctx, options):
        """The state every rank holds before its piece exists (local)."""
        self.ctx = ctx
        self.options = options
        self.status = ctx.status.step_status(
            failures={"failure": ParallelFailure},
            scalars={
                "min": "min",
                **dict.fromkeys(TANGENT_SLOTS, "max"),
                **dict.fromkeys(SUM_SLOTS, "sum"),
            },
            promises=True,
        )
        self.pending = None
        self.fields = {}
        self._by_storage = {}
        self._installed = []
        self.next_length = None
        self.implicit = self.fracture = False
        self.max_ghost_ulp = 0
        self.guard = None

    def _setup_exchanges(self, piece, route, *, implicit=False, nodal_blocks=False):
        """Admit ``route`` on every rank, build the two node schedules of ``piece`` and bind
        the host-only fields (collective). ``nodal_blocks`` adds the schedule of 3x3 node rows
        an ``implicit`` route with block Jacobi needs."""
        with self.collective():
            layouts = [piece.layout("node", c, np.float64) for c in ((3,), ())]
            declarations = route_requirements(route, *layouts, implicit=implicit)
        CapabilityRequirements.check(self.ctx, declarations)
        self.layouts = dict(zip(("vector", "scalar"), layouts, strict=True))
        self.vector, self.scalar = [
            self.ctx.schedules.nodes(piece, components=c, check=self.options.debug)
            for c in ((3,), ())
        ]
        self.node_blocks = None
        if implicit and nodal_blocks:
            self.node_blocks = self.ctx.schedules.nodes(
                piece, components=(3, 3), check=self.options.debug
            )
        self.host_vector, self.host_scalar = [
            self._bind(None, name, layout, schedule)
            for name, layout, schedule in (
                (HOST_VECTOR, layouts[0], self.vector),
                (HOST_SCALAR, layouts[1], self.scalar),
            )
        ]
        # Compared with the pristine state, so a method or wrapper replaced before the run
        # was built is followed too.
        self._bound_against = (
            *(None,) * len(_PACK_WRAPPERS),
            *(None,) * (2 * len(_SCHEDULE_METHODS)),
        )

    @contextmanager
    def collective(self):
        """Meet peers at their next communication boundary even after a local error."""
        try:
            yield
        except ParallelFailure:
            raise
        except Exception as exc:
            self.status.fail(exc)
        self.status.check()

    def bind_fields(self, sim):
        """Bind the route's nodal fields of ``sim`` to the schedules (collective).

        Every rank binds the same names in the same order: the names of
        :data:`VECTOR_FIELDS`, :data:`SCALAR_FIELDS` and :data:`SHEAR_FIELDS` that ``sim``
        holds as Taichi fields.
        A field that is the same storage as one bound before (``Phi0`` when the archive is
        kept in place) is the same distributed field. The ranks first agree, in one gather,
        on the ordered names and aliases; if they differ every rank raises
        :class:`ParallelFailure` before any binding. The record of replaced exchange methods
        is left as it was, so a replacement made since then still rebinds every field at the
        next exchange.
        """
        groups = (
            (VECTOR_FIELDS, self.layouts["vector"], self.vector),
            (_BOUND_SCALARS, self.layouts["scalar"], self.scalar),
        )
        plan, first = [], {}
        for names, _, _ in groups:
            for name in names:
                storage = getattr(sim, name, None)
                if storage is None or not hasattr(storage, "to_numpy"):
                    continue
                plan.append((name, first.get(id(storage))))
                first.setdefault(id(storage), name)
        # Every rank must enter the same bindings: agree on the names and aliases first.
        plans = self.ctx.transport.allgather_object(plan)
        differing = [rank for rank, theirs in enumerate(plans) if theirs != plans[0]]
        if differing:
            raise ParallelFailure(
                f"ranks bind different nodal fields: rank 0 {plans[0]}, rank {differing[0]} "
                f"{plans[differing[0]]} (name, field it is the same storage as)"
            )
        for names, layout, schedule in groups:
            for name in names:
                storage = getattr(sim, name, None)
                if storage is None or not hasattr(storage, "to_numpy"):
                    continue
                if id(storage) in self._by_storage:
                    self.fields[name] = self._by_storage[id(storage)]
                    continue
                field = self._bind(storage, name, layout, schedule)
                self.fields[name] = self._by_storage[id(storage)] = field

    def bind_erosion(self, mass, live_count, phase_live_count=None):
        """Bind the nodal mass and the live-element counts of an erosion driver (collective).

        ``phase_live_count`` is given in ``mode: compression_only``, by every rank or by none.
        """
        storages = (mass, live_count, phase_live_count)
        for name, storage in zip(EROSION_FIELDS, storages, strict=True):
            if storage is None:
                continue
            field = self._bind(storage, name, self.layouts["scalar"], self.scalar)
            self.fields[name] = self._by_storage[id(storage)] = field

    def _bind(self, storage, name, layout, schedule, *, promised=True):
        return DistributedField.bind(
            storage,
            layout,
            schedule=schedule,
            footprint=_HOST_FIELDS[name] if storage is None else _FOOTPRINTS[name],
            check=self.options.debug,
            name=name,
            # Host arrays are exchanged at once and never promised: no status.
            status=self.status if promised and storage is not None else None,
        )

    def field(self, storage):
        """The distributed field bound to Taichi field ``storage``."""
        try:
            return self._by_storage[id(storage)]
        except KeyError:
            raise KeyError(
                f"{getattr(storage, 'name', storage)!r} is not a bound nodal field"
            ) from None

    @contextmanager
    def step(self):
        """Finish a promised assembly if local work fails before it is entered.

        The failing rank runs the promised assembly once, so its peers waiting inside it can
        finish, and every rank raises the common :class:`ParallelFailure`.
        """
        try:
            with self.status.boundary():
                yield
        finally:
            self.pending = None

    def expect_assembly(self, storage, schedule=None):
        """Promise the next assembly of ``storage`` (collective status check).

        ``schedule``, when given, must be the schedule the field is bound to.
        A peer can fail before entering this assembly. See lesson L20261207-z7bp.
        """
        field = self._checked_field(storage, schedule)
        self._follow_replacements()
        self.pending = field.prepare_assembly(publish=True)

    def solver_space(self):
        """The ``CollectiveSpace`` of the nodal vectors, for the solvers of an implicit run on
        several ranks; ``None`` on one rank and on the explicit routes (local).

        Its norms take :data:`TRIAL_FLAGS` failure flags. Its sums stay on the device where the
        transport can sum there.
        """
        if not self.implicit or self.ctx.size == 1:
            return None
        return self.nodal_space()

    def nodal_space(self):
        """The ``CollectiveSpace`` of the nodal vectors on any number of ranks (local)."""
        return self._space("nodal_space", kind="vector", vec_dim=3, flags=TRIAL_FLAGS)

    def damage_space(self):
        """The ``CollectiveSpace`` of the nodal phase field, for the damage solver of a
        quasi-static fracture run on several ranks; ``None`` elsewhere (local)."""
        if not self.fracture or self.ctx.size == 1:
            return None
        return self._space("damage_space", kind="scalar")

    def _space(self, name, *, flags=0, **layout):
        import taichi as ti

        from tisolvers.linear import LayoutSpec
        from tisolvers.utils.collective import CollectiveSpace

        owned = self.local.owned_mask.astype(np.int32)
        return CollectiveSpace(
            LayoutSpec(ndim=1, dims=(len(owned),), **layout),
            owned,
            self.ctx.reductions,
            dtype=ti.f64,
            flags=flags,
            name=name,
        )

    def vector_exchange(self, name):
        """The exchanges of the nodal vector ``name`` for a preconditioner that couples ranks.

        The vector is bound like the other fields of the run, so the debug check and a replaced
        exchange method reach it too.
        """
        return _VectorExchange(self, name)

    def bind_operator(self, mechanical, phase=None):
        """Let the mechanical operator of an implicit run, and the ``phase`` field operator of a
        fracture run, complete their nodal sums."""
        mechanical.bind_exchange(self.vector, blocks=self.node_blocks)
        if phase is not None:
            phase.bind_exchange(self.scalar)

    @contextmanager
    def solving(self):
        """End the job when this rank alone fails inside a solve.

        Its peers wait in a reduction or an exchange then, where no status check reaches them.
        The failures that pass are those every rank raises from the same reduced values.
        """
        from tifem.Sim_managers.strategies._pf_helper import PhaseFieldSolveError
        from tisolvers.utils.collective import CollectiveFailure, DistributedReductionsUnsupported
        from tisolvers.utils.partials import InvalidResidual

        collective = (
            InvalidResidual,
            CollectiveFailure,
            DistributedReductionsUnsupported,
            PhaseFieldSolveError,
        )
        try:
            yield
        except collective:
            raise
        except Exception:
            abort_entered_exchange(self.ctx.transport, "implicit solve")

    def finish_solve_step(self, strategy):
        """End a step of an implicit run: the ghost check when due, then one status check that
        gives a failure on one rank since the solve, in the output for instance, to all."""
        self._compare_ghosts(strategy)
        self.status.check()

    def reduce(self, op, value):
        self.status.contribute(op, value)
        return self.status.check()[op]

    def sum(self, *values):
        """The sum over the ranks of each of ``values``, by one status check (collective).

        The status adds in rank order, so every rank gets the same bits.
        """
        slots = SUM_SLOTS[: len(values)]
        for slot, value in zip(slots, values, strict=True):
            self.status.contribute(slot, value)
        sums = self.status.check()
        return tuple(sums[slot] for slot in slots)

    def refresh(self, storage):
        """Overwrite the ghost rows of ``storage`` with their owners' values."""
        self._follow_replacements()
        field = self.field(storage)
        self.status.check()
        field.refresh()

    def assemble(self, storage, schedule=None):
        """Sum the partial rows of ``storage`` into their owners and publish the sums.

        Enters the assembly :meth:`expect_assembly` promised; without a promise this one is
        promised first, which is the status check before an exchange. ``schedule``, when
        given, must be the schedule the field is bound to.
        """
        field = self._checked_field(storage, schedule)
        self._follow_replacements()
        pending = self.pending
        if pending is None or pending.field is not field or not pending.active:
            pending = field.prepare_assembly(publish=True)
        self.pending = None
        field.assemble(publish=True, pending=pending)

    def assemble_host(self, rows):
        """Sum and publish the shared rows of the host array ``rows`` of a vector field.

        The array is checked before the status check, so an array refused on one rank fails
        every rank there instead of leaving the peers inside the exchange.
        """
        self._follow_replacements()
        field = self.host_vector
        self._check_host(field, rows, assemble=True)
        field.assemble_host(rows, publish=True, pending=field.prepare_assembly(publish=True))

    def refresh_host(self, rows):
        """Overwrite the ghost rows of a host array of a vector or scalar nodal field.

        Checked before the status check, as :meth:`assemble_host`.
        """
        self._follow_replacements()
        field = self.host_vector if getattr(rows, "ndim", 1) == 2 else self.host_scalar
        self._check_host(field, rows, assemble=False)
        field.refresh_host(rows)

    def _check_host(self, field, rows, *, assemble):
        try:
            field.check_host(rows, assemble=assemble)
        except Exception as exc:
            self.status.fail(exc)
        self.status.check()

    def _checked_field(self, storage, schedule):
        field = self.field(storage)
        if schedule is not None and schedule is not field.schedule:
            raise ValueError(
                f"{field.name} is bound to schedule {field.schedule.schedule_id}, not "
                f"schedule {getattr(schedule, 'schedule_id', schedule)!r}"
            )
        return field

    def _replaceable(self):
        """The exchange methods and packing wrappers the fields depend on, by identity."""
        return (
            *(getattr(tidist.pack, name) for name in _PACK_WRAPPERS),
            *(s.__dict__.get(n) for s in (self.vector, self.scalar) for n in _SCHEDULE_METHODS),
        )

    def _follow_replacements(self):
        """Rebind the fields when an exchange method or packing wrapper was replaced or
        restored.

        While a packing wrapper is replaced, the schedules' own ``refresh`` and ``assemble``
        (bound methods, which pack through the wrappers) are set on the schedule objects so
        the rebound fields run them; they are removed again once every wrapper is restored.
        """
        current = self._replaceable()
        if current == self._bound_against:
            return
        wrapped = _pack_wrapped(current[: len(_PACK_WRAPPERS)])
        if wrapped and not self._installed:
            for schedule in (self.vector, self.scalar):
                for name in ("refresh", "assemble"):
                    if name not in schedule.__dict__:
                        method = getattr(schedule, name)
                        setattr(schedule, name, method)
                        self._installed.append((schedule, name, method))
        elif not wrapped and self._installed:
            for schedule, name, method in self._installed:
                if schedule.__dict__.get(name) is method:
                    del schedule.__dict__[name]
            self._installed = []
        for field in (self.host_vector, self.host_scalar, *self._by_storage.values()):
            field.rebind()
        self._bound_against = self._replaceable()

    def finish_step(self, strategy, refresh_length):
        """Compare ghosts when due, then agree on what sizes the next step (collective).

        One status check reduces the next deformed length and the reaction tangent of every
        damage driver, each in its own slot of :data:`TANGENT_SLOTS`, so the coupled route
        needs no collective beyond the spall route's here. Every rank then sizes the next step
        from the same bits.
        """
        self._compare_ghosts(strategy)
        if refresh_length:
            length = strategy._min_current_dilatational_length(strategy._sim, displaced=True)
            if length is not None:
                self.status.contribute("min", length)
        drivers = getattr(strategy, "_reaction_drivers", ())
        if len(drivers) > len(TANGENT_SLOTS):
            raise ValueError(f"{len(drivers)} damage drivers, at most {len(TANGENT_SLOTS)}")
        slots = tuple(zip(TANGENT_SLOTS, drivers, strict=False))
        for slot, driver in slots:
            self.status.contribute(slot, driver.last_k2())
        controls = self.status.check()
        self.next_length = controls["min"]
        for slot, driver in slots:
            driver.k2[0] = controls[slot]

    def _compare_ghosts(self, strategy):
        """Every ``parallel.check_ghosts`` steps, the largest difference in ulps between a ghost
        row and its owner's (collective)."""
        every = self.options.check_ghosts
        if every and strategy._step_count % every == 0:
            maximum = 0
            for name in ("Displacement", "Velocity", "Acceleration", "Phi", "Phi_shear"):
                field = getattr(strategy._sim, name, None)
                if field is None:
                    continue
                values = field.to_numpy()
                owners = values.copy()
                self.refresh_host(owners)
                a, b = (_ordered_bits(x) for x in (values, owners))
                maximum = max(maximum, int((np.maximum(a, b) - np.minimum(a, b)).max()))
            self.status.check()
            self.max_ghost_ulp = max(
                self.max_ghost_ulp, *self.ctx.transport.allgather_object(maximum)
            )
            logger.info("ghost difference: %d ulp", self.max_ghost_ulp)

    def record(self):
        write_rank_record(
            self.directory,
            self.ctx,
            self.local,
            check_ghosts=self.options.check_ghosts,
            debug=self.options.debug,
            extra={"start_guard": self.guard, "max_ghost_ulp": self.max_ghost_ulp},
        )


def _ordered_bits(values):
    """Map binary64 to monotone integers with one representation for zero."""
    bits = values.view(np.uint64)
    sign = np.uint64(1 << 63)
    return np.where(bits & sign, ~bits + np.uint64(1), bits | sign)
