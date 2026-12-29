"""Device-resident LOBPCG (:class:`LOBPCGSolver`) for symmetric ``A x = lambda B x``.

Every top-level kernel loop is one backend task (one CUDA launch), so the
per-iteration kernels use few tasks, compile-time flags instead of scalar launch
arguments, and chunk-wise maxima instead of float atomics.
see lesson L393 (three-term recurrence on device).
"""

import math

import taichi as ti

from .base import DeviceEigenResult, EigenLayout
from .block_ops import finite, kahan_add, lanes_add, lanes_total
from .orthogonalization import BlockOrthogonalizer
from .preconditioners import qualify_spd_action
from .projected import ProjectedJacobi
from .scales import INFINITY_BITS, SMALLEST_NORMAL_BITS, magnitude_bits


@ti.data_oriented
class LOBPCGSolver:
    """Block LOBPCG for a few extreme eigenpairs of a matrix-free operator.

    Runs on one rank only: it takes no reduction provider, so on fields split
    between ranks its block inner products, Rayleigh quotients and residual norms
    are rank-local and the eigenpairs are wrong.
    """

    def __init__(
        self,
        layout,
        nev,
        block_size=None,
        dtype=ti.f64,
        which="smallest_algebraic",
        maxiter=100,
        rtol=1e-8,
        atol=0.0,
        memory_budget_bytes=None,
        jacobi_sweeps=40,
        poll_interval=None,
        projected_symmetry_tolerance=None,
        fused_orthogonalization=None,
        final_reorthogonalize=False,
        reuse_operator_images=False,
        image_refresh_interval=20,
    ):
        """
        Args:
            fused_orthogonalization: trial-block compression schedule (None: fused
                on CPU, per-column kernels on CUDA); same arithmetic either way.
            final_reorthogonalize: after the last iteration re-orthonormalize ``X``
                in the solve's metric, then recompute ``A X``, ``B X``, the Rayleigh
                quotients and the certificate. Compile-time: off adds no kernels.
            reuse_operator_images: carry ``A X`` / ``A P`` for an operator registered
                with ``fixed_linear=True``, refreshing every ``image_refresh_interval``
                iterations; the final certificate always uses a fresh ``A X``.
        """
        self.layout = layout if isinstance(layout, EigenLayout) else EigenLayout(layout)
        self.n = self.layout.size
        self.b = nev if block_size is None else block_size
        self.nev = nev
        if not 1 <= nev <= self.b <= self.n or maxiter < 0:
            raise ValueError("invalid block size or iteration budget")
        if dtype != ti.f64:
            raise ValueError("initial qualification supports f64 only")
        if ti.lang.impl.current_cfg().arch not in (ti.cpu, ti.cuda):
            raise ValueError("initial f64 qualification requires CPU or CUDA")
        if which not in ("smallest_algebraic", "largest_algebraic"):
            raise ValueError("unsupported algebraic target")
        if not math.isfinite(rtol) or not math.isfinite(atol) or rtol < 0 or atol < 0:
            raise ValueError("tolerances must be finite and nonnegative")
        if poll_interval is not None and (
            isinstance(poll_interval, bool)
            or not isinstance(poll_interval, int)
            or poll_interval < 1
        ):
            raise ValueError("poll_interval must be None or a positive integer")
        if projected_symmetry_tolerance is not None and (
            not math.isfinite(projected_symmetry_tolerance) or projected_symmetry_tolerance <= 0
        ):
            raise ValueError("projected_symmetry_tolerance must be None or finite and positive")
        if not isinstance(final_reorthogonalize, bool):
            raise ValueError("final_reorthogonalize must be a bool")
        if not isinstance(reuse_operator_images, bool):
            raise ValueError("reuse_operator_images must be a bool")
        if (
            isinstance(image_refresh_interval, bool)
            or not isinstance(image_refresh_interval, int)
            or image_refresh_interval < 1
        ):
            raise ValueError("image_refresh_interval must be a positive integer")
        self.reuse_operator_images = reuse_operator_images
        self.image_refresh_interval = image_refresh_interval
        self.operator_fixed_linear = False
        self.final_reorthogonalize = final_reorthogonalize
        self.largest = which == "largest_algebraic"
        self.maxiter = maxiter
        self.poll_interval = poll_interval
        self.status_polls = 0
        self.scheduled_iterations = 0
        self.rtol, self.atol = rtol, atol
        self.c = 3 * self.b
        self.chunks = (self.n + 255) // 256
        # Workspace ledger: 20 (N, b) blocks + 5 columns; dense projected/orth
        # algebra (4c^2 + cb + 9b + 3c + 6); chunked partials for the Gram, the
        # certificate and the orth dots; integers: b + c flags and 13 scalars
        # (+1 with final re-orthogonalization).
        blocks = 20 * self.n * self.b + 5 * self.n
        dense = 4 * self.c * self.c + self.c * self.b + 9 * self.b + 3 * self.c + 6
        dense += self.chunks * (
            self.c * self.c + (3 + 2 * self.b) * self.b + 3 * self.b + 2 * self.c + 2
        )
        integers = self.b + self.c + 13 + int(final_reorthogonalize)
        self.memory_bytes = 8 * (blocks + dense) + 4 * integers
        self.allocation_manifest = {
            "floating_point_bytes": 8 * (blocks + dense),
            "integer_bytes": 4 * integers,
            "block_staging_bytes": 0,
            "metric_bytes": 0,
            "total_bytes": self.memory_bytes,
        }
        self.memory_budget_bytes = memory_budget_bytes
        if memory_budget_bytes is not None and self.memory_bytes > memory_budget_bytes:
            raise MemoryError("eigensolver workspace exceeds memory budget")
        for name in (
            "X",
            "AX",
            "R",
            "W",
            "AW",
            "P",
            "AP",
            "next_X",
            "next_AX",
            "next_P",
            "next_AP",
        ):
            setattr(self, name, ti.field(dtype, shape=(self.n, self.b)))
        self.S = ti.field(dtype, shape=(self.n, self.c))
        self.AU = ti.field(dtype, shape=(self.n, self.c))
        self.coeff = ti.field(dtype, shape=(self.c, self.b))
        self.input_column = ti.field(dtype, shape=self.n)
        self.output_column = ti.field(dtype, shape=self.n)
        self.project_column = ti.field(dtype, shape=self.n)
        self.values = ti.field(dtype, shape=self.b)
        self.residuals = ti.field(dtype, shape=self.b)
        self.normalized_residuals = ti.field(dtype, shape=self.b)
        self.converged = ti.field(ti.i32, shape=self.b)
        self.status = ti.field(ti.i32, shape=())
        self.converged_count = ti.field(ti.i32, shape=())
        self.iterations = ti.field(ti.i32, shape=())
        self.operator_count = ti.field(ti.i32, shape=())
        self.preconditioner_count = ti.field(ti.i32, shape=())
        self.projector_count = ti.field(ti.i32, shape=())
        self.metric_count = ti.field(ti.i32, shape=())
        self.order = ti.field(ti.i32, shape=())
        self.orthogonality = ti.field(dtype, shape=())
        self.gram_partials = ti.field(dtype, shape=(self.c, self.c, self.chunks))
        # Certificate scratch: chunk maxima of |R|, |A X|, |B X| (stored as their magnitude
        # bits, see _certificate_scale); chunk partials of the
        # scaled norms (rows 0-2), X^T X (rows 3..2+b) and X^T B X (rows 3+b..2+2b).
        self.scale_partials = ti.field(dtype, shape=(3, self.b, self.chunks))
        self.scales = ti.field(dtype, shape=(3, self.b))
        self.cert_partials = ti.field(dtype, shape=(3 + 2 * self.b, self.b, self.chunks))
        self.norm_sums = ti.field(dtype, shape=(3, self.b))
        self.reorthogonalized = ti.field(ti.i32, shape=()) if final_reorthogonalize else None
        self.orth = BlockOrthogonalizer(self.n, self.c, dtype, fused=fused_orthogonalization)
        # Relative asymmetry gate of the projected matrix (default 1e-12).
        self.projected = ProjectedJacobi(
            self.c, dtype, sweeps=jacobi_sweeps, symmetry_tolerance=projected_symmetry_tolerance
        )
        self.operator = self.preconditioner = self.projector = self.metric = None
        self.block_callbacks = {
            "operator": False,
            "preconditioner": False,
            "projector": False,
            "metric": False,
        }
        self.block_input = None
        self.BX = self.b_orthogonality = None
        self.result = self._make_result(self.orthogonality)

    def _make_result(self, b_orthogonality):
        return DeviceEigenResult(
            self.X,
            self.values,
            self.residuals,
            self.normalized_residuals,
            self.converged,
            self.status,
            self.converged_count,
            self.iterations,
            self.orthogonality,
            b_orthogonality,
        )

    def set_operator(self, apply_A, *, block=False, fixed_linear=False):
        """Scalar ``apply_A(out, inp)`` or block ``apply_A(out, inp, columns)``.

        ``fixed_linear=True`` asserts a linear operator with coefficients fixed for
        each whole solve (including the final certificate); image reuse requires it.
        """
        if not isinstance(fixed_linear, bool):
            raise ValueError("fixed_linear must be a bool")
        if self.reuse_operator_images and not fixed_linear:
            raise ValueError("cached images require explicit fixed_linear=True for the whole solve")
        self.operator_fixed_linear = fixed_linear
        self._register("operator", apply_A, block)

    def set_metric(self, apply_B, *, block=False):
        """Register a fixed SPD metric ``B`` for ``A x = lambda B x`` (same callback forms as A).

        ``B`` is not tested (qualify it on the host). Iterates become B-orthonormal,
        residuals are ``A x - theta B x`` with convergence
        ``||A x - theta B x|| <= atol + rtol (||A x|| + |theta| ||B x||)``, and
        CONVERGED also needs ``max |X^T B X - I| < 1e-8``. A projector must be
        B-self-adjoint. The first call allocates ``metric_bytes`` of workspace.
        """
        if self.reuse_operator_images:
            raise ValueError(
                "cached operator images currently require the Euclidean metric (B = I)"
            )
        if apply_B is None or not callable(apply_B):
            raise TypeError("apply_B must be a callable device action")
        extra = 0 if self.BX is not None else self._metric_bytes()
        if block and self.block_input is None:
            extra += 8 * self.n * self.c
        budget = self.memory_budget_bytes
        if budget is not None and self.memory_bytes + extra > budget:
            raise MemoryError("metric workspace exceeds memory budget")
        if self.BX is None:
            self._allocate_metric()
        self._register("metric", apply_B, block)

    def _metric_entries(self):
        """Added (f64, i32) entries for the metric: B X, B-orthogonality and orth's metric mode."""
        orth = BlockOrthogonalizer.float_entries(self.n, self.c, True)
        orth -= BlockOrthogonalizer.float_entries(self.n, self.c)
        integers = BlockOrthogonalizer.integer_entries(self.c, True)
        integers -= BlockOrthogonalizer.integer_entries(self.c)
        return self.n * self.b + 1 + orth, integers

    def _metric_bytes(self):
        floats, integers = self._metric_entries()
        return 8 * floats + 4 * integers

    def _allocate_metric(self):
        metric = self._metric_bytes()
        integers = 4 * self._metric_entries()[1]
        self.BX = ti.field(ti.f64, shape=(self.n, self.b))
        self.b_orthogonality = ti.field(ti.f64, shape=())
        self.orth.enable_metric()
        self.memory_bytes += metric
        manifest = dict(self.allocation_manifest)
        manifest["floating_point_bytes"] += metric - integers
        manifest["integer_bytes"] += integers
        manifest["metric_bytes"] = metric
        manifest["total_bytes"] = self.memory_bytes
        self.allocation_manifest = manifest
        self.result = self._make_result(self.b_orthogonality)

    def set_preconditioner(self, apply_M, *, spd=False, block=False):
        """Fixed SPD residual action; a declared ``spd_contract`` is qualified first."""
        if not spd:
            raise ValueError("preconditioner requires explicit SPD qualification")
        if hasattr(apply_M, "spd_contract") or hasattr(apply_M, "solve"):
            # A declared action is held to its contract; a solver object is never a
            # fixed SPD action. A bare kernel is the caller's assertion.
            callback = qualify_spd_action(apply_M, block=block)
        else:
            callback = apply_M.apply if hasattr(apply_M, "apply") else apply_M
        self._register("preconditioner", callback, block)

    def set_projector(self, apply_projector, *, block=False):
        self._register("projector", apply_projector, block)

    def _register(self, role, callback, block):
        if block and self.block_input is None:
            self._allocate_block_staging()
        setattr(self, role, callback)
        self.block_callbacks[role] = bool(block)

    def _allocate_block_staging(self):
        """One (N, c) input block; the output block is AU (see _apply_block)."""
        staging = 8 * self.n * self.c
        budget = self.memory_budget_bytes
        if budget is not None and self.memory_bytes + staging > budget:
            raise MemoryError("block callback staging exceeds memory budget")
        self.block_input = ti.field(ti.f64, shape=(self.n, self.c))
        self.memory_bytes += staging
        manifest = dict(self.allocation_manifest)
        manifest["floating_point_bytes"] += staging
        manifest["block_staging_bytes"] = staging
        manifest["total_bytes"] = self.memory_bytes
        self.allocation_manifest = manifest

    def _uses_block_path(self):
        return any(
            block and getattr(self, role) is not None
            for role, block in self.block_callbacks.items()
        )

    def _apply(
        self, source, target, columns, callback, *, final=False, precond=False, metric=False
    ):
        """Apply one scheduled callback to ``columns``; A and T are chained with Pi.

        Roles: 0 operator, 1 preconditioner, 2 projector, 3 metric. The metric is
        never chained with Pi (Pi must be B-self-adjoint).
        """
        role = 1 if precond else (3 if metric else (2 if callback is self.projector else 0))
        chain = int(role in (0, 1) and self.projector is not None)
        basis = int(source is self.orth.basis)
        if self._uses_block_path():
            self._apply_block(source, target, columns, callback, role, chain, basis, final)
        else:
            self._apply_columns(source, target, columns, callback, role, chain, basis, final)

    def _apply_columns(self, source, target, columns, callback, role, chain, basis, final):
        # Scalar callbacks: unpacking column j and packing column j + 1 share a launch.
        result = self.project_column if chain else self.output_column
        self._pack(source, 0, final, role, chain, basis)
        for j in range(columns):
            callback(self.output_column, self.input_column)
            if chain:
                self.projector(self.project_column, self.output_column)
            if j + 1 < columns:
                self._unpack_pack(result, target, source, j, final, role, chain, basis)
            else:
                self._unpack(result, target, j, final)

    def _apply_block(self, source, target, columns, callback, role, chain, basis, final):
        # Operator/preconditioner/metric map block_input -> AU, the projector AU ->
        # block_input. AU is dead from _update until the next basis application.
        if columns != source.shape[1]:
            raise ValueError("block applications span every source column")
        self._pack_block(source, final, role, chain, basis)
        if role == 2:
            self._invoke(callback, "projector", self.block_input, self.AU, columns)
            result = self.block_input
        else:
            name = {0: "operator", 1: "preconditioner", 3: "metric"}[role]
            self._invoke(callback, name, self.AU, self.block_input, columns)
            result = self.AU
            if chain:
                self._zero_block_input(target)
                self._invoke(self.projector, "projector", self.block_input, self.AU, columns)
                result = self.block_input
        if result is target:
            # The basis application lands in AU itself: only the finite test remains.
            self._check_block(target)
        else:
            self._unpack_block(result, target, final)

    def _invoke(self, callback, role, out_block, in_block, columns):
        if self.block_callbacks[role]:
            callback(out_block, in_block, columns)
            return
        for j in range(columns):
            self._extract_column(in_block, j)
            callback(self.output_column, self.input_column)
            self._insert_column(out_block, j)

    def solve_device(self, X0):
        if self.operator is None:
            raise RuntimeError("set_operator is required")
        if self.reuse_operator_images and (
            not self.operator_fixed_linear or self.metric is not None
        ):
            raise ValueError("cached images require a fixed linear operator and Euclidean metric")
        if tuple(X0.shape) != (self.n, self.b):
            raise ValueError("X0 must be a scalar field of shape (N, block_size)")
        if X0.dtype != ti.f64:
            raise ValueError("X0 must use f64 scalar coordinates")
        if any(X0 is value for value in vars(self).values()):
            raise ValueError("initial vectors must not alias solver workspace")
        self.status_polls = 0
        self.scheduled_iterations = 0
        self._initialize(X0)
        if self.metric is not None:
            self._initialize_metric()
        if self.projector is not None:
            self._apply(self.X, self.W, self.b, self.projector)
            self._copy_start()
        self._trial(0, False)
        self._compress()
        self._rank_check()
        self._apply(self.orth.basis, self.AU, self.c, self.operator)
        self._gram(self.orth.basis, self.AU)
        self.projected.solve_device(self.orth.rank)
        self._extract_step(0)
        self._enforce_admissibility()
        self._residual(False)
        for iteration in range(self.maxiter):
            if self._poll_terminal(iteration):
                break
            self.scheduled_iterations += 1
            if self.preconditioner is None and self.projector is None:
                self._residual_trial()
            else:
                if self.preconditioner is None:
                    self._copy_residual()
                else:
                    self._apply(self.R, self.W, self.b, self.preconditioner, precond=True)
                if self.projector is not None:
                    self._apply(self.W, self.AW, self.b, self.projector)
                    self._copy_projected_direction()
                self._trial(1, False)
            self._compress()
            self._rank_check()
            if self.reuse_operator_images and self.image_refresh_interval > 1:
                self._apply(self.W, self.AW, self.b, self.operator)
            if self.reuse_operator_images and (iteration + 1) % self.image_refresh_interval:
                self._transform_operator_images()
            else:
                # Fresh basis images bound roundoff in the carried AX/AP.
                self._apply(self.orth.basis, self.AU, self.c, self.operator)
            self._gram(self.orth.basis, self.AU)
            self.projected.solve_device(self.orth.rank)
            self._extract_step(1)
            if (
                self.reuse_operator_images
                and self.image_refresh_interval > 1
                and (iteration + 1) % self.image_refresh_interval == 0
            ):
                # Reset the carried search image, too: AX was refreshed from AU.
                self._apply(self.P, self.AP, self.b, self.operator)
            self._enforce_admissibility()
            self._residual(False)
        if self.final_reorthogonalize:
            self._final_reorthogonalize()
        self._apply(self.X, self.AX, self.b, self.operator, final=True)
        if self.metric is not None:
            self._apply(self.X, self.BX, self.b, self.metric, final=True, metric=True)
        self._residual(True)
        return self.result

    def _final_reorthogonalize(self):
        """Opt-in device re-orthonormalization of the returned block in the solve's metric.

        Runs the trial-block compression on ``[X | 0 | 0]``; ``X`` is replaced
        (``reorthogonalized = 1``) only when all b columns survive and stay finite.
        The caller then recomputes ``A X``, ``B X`` and the certificate.
        """
        self._trial(0, True)
        if self.metric is None:
            self.orth.compress_device(self.S, self.order)
        else:
            self.orth.compress_device(self.S, self.order, self._apply_metric_to_final_basis)
        self._commit_reorthogonalized()

    def _apply_metric_to_final_basis(self, image, basis):
        self._apply(basis, image, self.c, self.metric, final=True, metric=True)

    def _compress(self):
        if self.metric is None:
            self.orth.compress_device(self.S, self.order)
        else:
            self.orth.compress_device(self.S, self.order, self._apply_metric_to_basis)

    def _apply_metric_to_basis(self, image, basis):
        # Columns past the Euclidean rank arrive as zeros (masked in _active).
        self._apply(basis, image, self.c, self.metric, metric=True)

    def _extract_step(self, full):
        if self.metric is None:
            self._extract(full)
        else:
            self._extract_metric(full)

    def _poll_terminal(self, iteration):
        """Opt-in host boundary: one scalar status read every poll_interval iterations.

        Inactive iterations leave the terminal device state unchanged, so leaving
        early returns the same result fields as the full fixed schedule.
        """
        if self.poll_interval is None or iteration % self.poll_interval:
            return False
        self.status_polls += 1
        return self.status[None] != 0

    def _enforce_admissibility(self):
        if self.projector is not None:
            self._apply(self.X, self.W, self.b, self.projector)
            self._copy_start()
            self._apply(self.P, self.AP, self.b, self.projector)
            self._copy_projected_search()
            self._apply(self.X, self.AX, self.b, self.operator)
            self._apply(self.P, self.AP, self.b, self.operator)
            if self.metric is not None:
                self._apply(self.X, self.BX, self.b, self.metric, metric=True)

    def read_diagnostics(self):
        return {
            "status": int(self.status[None]),
            "iterations": int(self.iterations[None]),
            "converged_count": int(self.converged_count[None]),
            "values": self.values.to_numpy(),
            "residuals": self.residuals.to_numpy(),
            "orthogonality": float(self.orthogonality[None]),
            "b_orthogonality": float(self.result.b_orthogonality[None]),
            "operator_count": int(self.operator_count[None]),
            "preconditioner_count": int(self.preconditioner_count[None]),
            "projector_count": int(self.projector_count[None]),
            "metric_count": int(self.metric_count[None]),
            "scheduled_iterations": self.scheduled_iterations,
            "status_polls": self.status_polls,
            "projected_asymmetry": float(self.projected.asymmetry[None]),
            "final_reorthogonalized": (
                int(self.reorthogonalized[None]) if self.final_reorthogonalize else None
            ),
        }

    @ti.kernel
    def _initialize(self, start: ti.template()):
        self.status[None] = 0
        self.iterations[None] = 0
        self.operator_count[None] = 0
        self.preconditioner_count[None] = 0
        self.projector_count[None] = 0
        self.metric_count[None] = 0
        self.converged_count[None] = 0
        self.projected.asymmetry[None] = 0.0
        for i, j in self.X:
            self.X[i, j] = start[i, j]
            self.P[i, j] = 0.0
            self.AP[i, j] = 0.0
        for j in range(self.b):
            self.values[j] = 0.0
            self.converged[j] = 0

    @ti.func
    def _active(self, j, final, role, basis):
        active = (self.status[None] == 0 or final) and (not basis or j < self.orth.rank[None])
        if role == 1:
            active = active and self.converged[j] == 0
        return active

    @ti.func
    def _count(self, columns, role, chain):
        if role == 1:
            self.preconditioner_count[None] += columns
        elif role == 2:
            self.projector_count[None] += columns
        elif role == 3:
            self.metric_count[None] += columns
        else:
            self.operator_count[None] += columns
        if chain:
            self.projector_count[None] += columns

    @ti.kernel
    def _pack(
        self,
        source: ti.template(),
        j: ti.i32,
        final: ti.i32,
        role: ti.i32,
        chain: ti.i32,
        basis: ti.i32,
    ):
        for i in range(self.n):
            self.input_column[i] = 0.0
            self.output_column[i] = 0.0
            if chain:
                self.project_column[i] = 0.0
            if self._active(j, final, role, basis):
                self.input_column[i] = source[i, j]
        self._count(1, role, chain)

    @ti.kernel
    def _unpack(self, source: ti.template(), target: ti.template(), j: ti.i32, final: ti.i32):
        for i in range(self.n):
            target[i, j] = 0.0
            if self.status[None] == 0 or final:
                target[i, j] = source[i]
                if not finite(source[i]):
                    ti.atomic_max(self.status[None], 4)

    @ti.kernel
    def _unpack_pack(
        self,
        result: ti.template(),
        target: ti.template(),
        source: ti.template(),
        j: ti.i32,
        final: ti.i32,
        role: ti.i32,
        chain: ti.i32,
        basis: ti.i32,
    ):
        # Top-level loops run in order, so column j + 1 observes column j's status.
        for i in range(self.n):
            target[i, j] = 0.0
            if self.status[None] == 0 or final:
                target[i, j] = result[i]
                if not finite(result[i]):
                    ti.atomic_max(self.status[None], 4)
        for i in range(self.n):
            self.input_column[i] = 0.0
            self.output_column[i] = 0.0
            if chain:
                self.project_column[i] = 0.0
            if self._active(j + 1, final, role, basis):
                self.input_column[i] = source[i, j + 1]
        self._count(1, role, chain)

    @ti.kernel
    def _pack_block(
        self,
        source: ti.template(),
        final: ti.template(),
        role: ti.template(),
        chain: ti.template(),
        basis: ti.template(),
    ):
        # Compile-time flags: a scalar launch argument costs a buffer upload per call on CUDA.
        for i, j in source:
            value = ti.cast(0.0, ti.f64)
            if self._active(j, final, role, basis):
                value = source[i, j]
            if ti.static(role == 2):
                self.AU[i, j] = value
                self.block_input[i, j] = 0.0
            else:
                self.block_input[i, j] = value
                self.AU[i, j] = 0.0
            if i == 0 and j == 0:
                self._count(source.shape[1], role, chain)

    @ti.kernel
    def _zero_block_input(self, shape: ti.template()):
        for i, j in shape:
            self.block_input[i, j] = 0.0

    @ti.kernel
    def _unpack_block(self, source: ti.template(), target: ti.template(), final: ti.template()):
        # Copy, then test: the gate never observes this launch's own failure.
        for i, j in target:
            value = ti.cast(0.0, ti.f64)
            if self.status[None] == 0 or final:
                value = source[i, j]
            target[i, j] = value
        for i, j in target:
            if not finite(target[i, j]):
                ti.atomic_max(self.status[None], 4)

    @ti.kernel
    def _check_block(self, target: ti.template()):
        for i, j in target:
            if not finite(target[i, j]):
                ti.atomic_max(self.status[None], 4)

    @ti.kernel
    def _extract_column(self, block: ti.template(), j: ti.i32):
        for i in range(self.n):
            self.input_column[i] = block[i, j]
            self.output_column[i] = 0.0

    @ti.kernel
    def _insert_column(self, block: ti.template(), j: ti.i32):
        for i in range(self.n):
            block[i, j] = self.output_column[i]

    @ti.kernel
    def _copy_start(self):
        for i, j in self.X:
            if self.status[None] == 0:
                self.X[i, j] = self.W[i, j]

    @ti.kernel
    def _copy_projected_search(self):
        for i, j in self.P:
            if self.status[None] == 0:
                self.P[i, j] = self.AP[i, j]

    @ti.kernel
    def _copy_projected_direction(self):
        for i, j in self.W:
            self.W[i, j] = self.AW[i, j]

    @ti.kernel
    def _copy_residual(self):
        for i, j in self.W:
            self.W[i, j] = 0.0
            if self.status[None] == 0 and self.converged[j] == 0:
                self.W[i, j] = self.R[i, j]

    @ti.kernel
    def _trial(self, full: ti.template(), final: ti.template()):
        """Trial block ``[X | W | P]`` (or ``[X]``) in one task; ``final`` also admits status <= 2."""
        for i, j in self.S:
            if i == 0 and j == 0:
                self.order[None] = self.c if ti.static(full) else self.b
            value = ti.cast(0.0, ti.f64)
            live = self.status[None] == 0
            if ti.static(final):
                live = self.status[None] <= 2
            if live:
                if j < self.b:
                    value = self.X[i, j]
                elif ti.static(full):
                    if j < 2 * self.b:  # noqa: SIM108 -- a select would read P out of range
                        value = self.W[i, j - self.b]
                    else:
                        value = self.P[i, j - 2 * self.b]
            self.S[i, j] = value

    @ti.kernel
    def _residual_trial(self):
        """Unprojected, unpreconditioned ``W = R`` (active columns) and trial block in one task."""
        for i, j in self.S:
            if i == 0 and j == 0:
                self.order[None] = self.c
            value = ti.cast(0.0, ti.f64)
            if j < self.b:
                if self.status[None] == 0:
                    value = self.X[i, j]
            elif j < 2 * self.b:
                if self.status[None] == 0 and self.converged[j - self.b] == 0:
                    value = self.R[i, j - self.b]
                self.W[i, j - self.b] = value
            elif self.status[None] == 0:
                value = self.P[i, j - 2 * self.b]
            self.S[i, j] = value

    @ti.kernel
    def _rank_check(self):
        if self.status[None] == 0:
            if self.orth.invalid[None]:
                self.status[None] = 4
            elif self.orth.rank[None] < self.b:
                self.status[None] = 3

    @ti.kernel
    def _commit_reorthogonalized(self):
        """``X <- basis[:, :b]`` when the final compression kept the whole block (two tasks)."""
        self.reorthogonalized[None] = ti.cast(
            self.status[None] <= 2
            and self.orth.invalid[None] == 0
            and self.orth.rank[None] == self.b,
            ti.i32,
        )
        for i, j in self.X:
            if self.reorthogonalized[None]:
                self.X[i, j] = self.orth.basis[i, j]

    @ti.kernel
    def _transform_operator_images(self):
        """``AU = [AX, AW, AP] Q`` for ``U = S Q`` (Q includes both CGS2 passes and rank compression).

        Drift is reset by a fresh basis application every ``image_refresh_interval``.
        """
        for i, j in self.AU:
            total, correction = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            zero = self.orth.opaque_zero()
            if self.status[None] == 0 and j < self.orth.rank[None]:
                for k in range(self.c):
                    image = ti.cast(0.0, ti.f64)
                    if k < self.b:
                        image = self.AX[i, k]
                    elif k < 2 * self.b:
                        image = self.AW[i, k - self.b]
                    else:
                        image = self.AP[i, k - 2 * self.b]
                    total, correction = kahan_add(
                        total,
                        correction,
                        image * self.orth.transform[k, j],
                        zero,
                        self.orth.guarded,
                    )
            self.AU[i, j] = total
            if not finite(total):
                ti.atomic_max(self.status[None], 4)

    @ti.kernel
    def _gram(self, vectors: ti.template(), images: ti.template()):
        """Projected matrix ``U^T A U`` over the kept basis: chunk partials, then one fold (two tasks)."""
        lanes = ti.static(self.orth.lanes)
        for p, q, chunk in self.gram_partials:
            acc = ti.Matrix.zero(ti.f64, 2, lanes)
            zero = self.orth.opaque_zero()
            bound = self.orth.rank[None]
            if p < bound and q < bound:
                for step in range(256 // lanes):
                    for lane in ti.static(range(lanes)):
                        i = chunk * 256 + step * lanes + lane
                        if i < self.n:
                            acc = lanes_add(
                                acc, lane, vectors[i, p] * images[i, q], zero, self.orth.guarded
                            )
            self.gram_partials[p, q, chunk] = lanes_total(acc, zero, self.orth.guarded)
        for p, q in self.projected.matrix:
            total, correction = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            zero = self.orth.opaque_zero()
            for chunk in range(self.chunks):
                total, correction = kahan_add(
                    total, correction, self.gram_partials[p, q, chunk], zero, self.orth.guarded
                )
            self.projected.matrix[p, q] = total

    @ti.kernel
    def _extract(self, full: ti.template()):
        """Ritz coefficients and the recurrence update in three tasks (coefficients, update, commit)."""
        self._coefficients()
        self._update(full, False)

    @ti.func
    def _ritz_index(self, j):
        index = j
        if ti.static(self.largest):
            index = self.orth.rank[None] - 1 - j
        return index

    @ti.func
    def _coefficients(self):
        # Every thread evaluates the gate itself instead of observing the one thread's write.
        for i, j in self.coeff:
            admissible = self.status[None] == 0 and self.projected.status[None] == 1
            if i == 0 and j == 0 and self.status[None] == 0 and self.projected.status[None] != 1:
                self.status[None] = 5
            value = ti.cast(0.0, ti.f64)
            if admissible:
                index = self._ritz_index(j)
                for k in range(self.orth.rank[None]):
                    value += self.orth.transform[i, k] * self.projected.vectors[k, index]
                if i == 0:
                    self.values[j] = self.projected.values[index]
            self.coeff[i, j] = value

    @ti.func
    def _update(self, full: ti.template(), metric: ti.template()):
        for i, j in self.next_X:
            x, p, ax = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            if ti.static(metric):
                self._update_metric_image_entry(i, j)
            if self.status[None] == 0:
                for k in range(self.c):
                    if k >= self.b:
                        p += self.S[i, k] * self.coeff[k, j]
                index = self._ritz_index(j)
                for k in range(self.orth.rank[None]):
                    x += self.orth.basis[i, k] * self.projected.vectors[k, index]
                    ax += self.AU[i, k] * self.projected.vectors[k, index]
                ap = ti.cast(0.0, ti.f64)
                if ti.static(full):
                    if ti.static(self.reuse_operator_images and self.image_refresh_interval > 1):
                        # Form the search image from new directions directly;
                        # AX_new - AX_old Cx loses digits near convergence.
                        correction = ti.cast(0.0, ti.f64)
                        zero = self.orth.opaque_zero()
                        for k in range(self.b):
                            ap, correction = kahan_add(
                                ap,
                                correction,
                                self.AW[i, k] * self.coeff[k + self.b, j],
                                zero,
                                self.orth.guarded,
                            )
                            ap, correction = kahan_add(
                                ap,
                                correction,
                                self.AP[i, k] * self.coeff[k + 2 * self.b, j],
                                zero,
                                self.orth.guarded,
                            )
                    else:
                        ap = ax
                        for k in range(self.b):
                            ap -= self.AX[i, k] * self.coeff[k, j]
                self.next_X[i, j] = x
                self.next_P[i, j] = p
                self.next_AX[i, j] = ax
                self.next_AP[i, j] = ap
        for i, j in self.X:
            if self.status[None] == 0:
                self.X[i, j] = self.next_X[i, j]
                self.P[i, j] = self.next_P[i, j]
                self.AX[i, j] = self.next_AX[i, j]
                self.AP[i, j] = self.next_AP[i, j]
                if ti.static(full):  # noqa: SIM102 -- compile-time specialization
                    if i == 0 and j == 0:
                        self.iterations[None] += 1

    # Metric specializations are separate kernels so the B = I path compiles
    # exactly the baseline kernels.

    @ti.kernel
    def _initialize_metric(self):
        for i, j in self.BX:
            self.BX[i, j] = 0.0

    @ti.kernel
    def _extract_metric(self, full: ti.template()):
        """``_extract`` plus ``B X <- (B U) Y`` from the kept basis images (three tasks)."""
        self._coefficients()
        self._update(full, True)

    @ti.func
    def _update_metric_image_entry(self, i, j):
        # Shares the update task; reads only orth.image and the projected vectors.
        if self.status[None] == 0:
            index = self._ritz_index(j)
            bx = ti.cast(0.0, ti.f64)
            for k in range(self.orth.rank[None]):
                bx += self.orth.image[i, k] * self.projected.vectors[k, index]
            self.BX[i, j] = bx

    def _residual(self, final):
        reorth = bool(final) and self.final_reorthogonalize
        if self.metric is None:
            self._residual_certificate(final, reorth)
        else:
            self._metric_residual_certificate(final, reorth)

    @ti.kernel
    def _residual_certificate(self, final: ti.template(), reorth: ti.template()):
        """``R = A X - X Theta``, scaled norms, orthogonality and status in four tasks.

        No float atomics in the reductions; ``reorth`` prepends the two
        Rayleigh-quotient tasks.
        """
        if ti.static(reorth):
            self._rayleigh_values(self.X)
        self._residual_vectors(self.X, False)
        self._certificate_parts(self.X, False)
        self._certificate_fold(self.X, False)
        self._certificate_decide(final, False)

    @ti.kernel
    def _metric_residual_certificate(self, final: ti.template(), reorth: ti.template()):
        """Generalized certificate: ``R = A X - B X Theta`` scaled by ``||A x|| + |theta| ||B x||``.

        Reports the Euclidean ``max |X^T X - I|`` (informational) and gates
        CONVERGED on the B-orthogonality ``max |X^T B X - I|``.
        """
        if ti.static(reorth):
            self._rayleigh_values(self.BX)
        self._residual_vectors(self.BX, True)
        self._certificate_parts(self.BX, True)
        self._certificate_fold(self.BX, True)
        self._certificate_decide(final, True)

    @ti.func
    def _rayleigh_values(self, image: ti.template()):
        """``theta_j = (x_j . A x_j) / (x_j . B x_j)`` after a committed re-orthogonalization.

        Uses rows 0-1 of ``cert_partials`` as scratch; values are kept when the
        block was not replaced or a quotient is not finite and positive.
        """
        lanes = ti.static(self.orth.lanes)
        for row, j, chunk in ti.ndrange(2, self.b, self.chunks):
            acc = ti.Matrix.zero(ti.f64, 2, lanes)
            zero = self.orth.opaque_zero()
            for step in range(256 // lanes):
                for lane in ti.static(range(lanes)):
                    i = chunk * 256 + step * lanes + lane
                    if i < self.n:
                        other = self.AX[i, j]
                        if row == 1:
                            other = image[i, j]
                        acc = lanes_add(acc, lane, self.X[i, j] * other, zero, self.orth.guarded)
            self.cert_partials[row, j, chunk] = lanes_total(acc, zero, self.orth.guarded)
        for j in range(self.b):
            if self.reorthogonalized[None]:
                zero = self.orth.opaque_zero()
                numerator, nc, denominator, dc = (
                    ti.cast(0.0, ti.f64),
                    ti.cast(0.0, ti.f64),
                    ti.cast(0.0, ti.f64),
                    ti.cast(0.0, ti.f64),
                )
                for chunk in range(self.chunks):
                    numerator, nc = kahan_add(
                        numerator, nc, self.cert_partials[0, j, chunk], zero, self.orth.guarded
                    )
                    denominator, dc = kahan_add(
                        denominator, dc, self.cert_partials[1, j, chunk], zero, self.orth.guarded
                    )
                if denominator > 0.0 and finite(numerator) and finite(denominator):
                    self.values[j] = numerator / denominator

    @ti.func
    def _residual_vectors(self, image: ti.template(), metric: ti.template()):
        for j, chunk in ti.ndrange(self.b, self.chunks):
            if j == 0 and chunk == 0:
                self.orthogonality[None] = 0.0
                if ti.static(metric):
                    self.b_orthogonality[None] = 0.0
            peaks = ti.Vector.zero(ti.i64, 3)
            bad = 0
            for step in range(256):
                i = chunk * 256 + step
                if i < self.n:
                    residual = self.AX[i, j] - self.values[j] * image[i, j]
                    self.R[i, j] = residual
                    if (
                        not finite(residual)
                        or not finite(self.AX[i, j])
                        or not finite(self.X[i, j])
                        or not finite(self.values[j])
                    ):
                        bad = 1
                    if ti.static(metric):  # noqa: SIM102 -- compile-time specialization
                        if not finite(image[i, j]):
                            bad = 1
                    entries = ti.Vector([residual, self.AX[i, j], image[i, j]])
                    for k in ti.static(range(3)):
                        bits = magnitude_bits(entries[k])
                        if bits <= ti.i64(INFINITY_BITS):
                            peaks[k] = ti.max(peaks[k], bits)
            for k in ti.static(range(3)):
                self.scale_partials[k, j, chunk] = ti.bit_cast(peaks[k], ti.f64)
            if bad:
                ti.atomic_max(self.status[None], 4)

    @ti.func
    def _certificate_scale(self, k, j):
        """Folded maximum of a residual-scale row (exact, order-free); a subnormal one is zero.

        ``scale_partials`` holds the chunk maxima as bits (see :mod:`.scales`):
        integer maxima of the magnitude bits, with NaN entries left out as the
        float maximum left them out. A non-zero subnormal maximum is returned as
        zero, so its row's norm is zero on every device: a float scale was
        divided by and multiplied back on CUDA and on CPU threads without
        flush-to-zero, and seen as zero on threads with it. It is not an error:
        the data is finite. The batched certificate applies the same rule.
        """
        peak = ti.i64(0)
        for chunk in range(self.chunks):
            peak = ti.max(peak, ti.bit_cast(self.scale_partials[k, j, chunk], ti.i64))
        if peak < ti.i64(SMALLEST_NORMAL_BITS):
            peak = 0
        return ti.bit_cast(peak, ti.f64)

    @ti.func
    def _certificate_parts(self, image: ti.template(), metric: ti.template()):
        # Rows 0-2: (value / scale)^2 of R, A X and the image; rows 3..2+b:
        # X[:, row-3] . X[:, j]; rows 3+b..2+2b (metric): X[:, row-3-b] . image[:, j].
        lanes = ti.static(self.orth.lanes)
        rows = ti.static(3 + 2 * self.b if metric else 3 + self.b)
        for row, j, chunk in ti.ndrange(rows, self.b, self.chunks):
            acc = ti.Matrix.zero(ti.f64, 2, lanes)
            zero = self.orth.opaque_zero()
            scale = ti.cast(0.0, ti.f64)
            if row < 3:
                scale = self._certificate_scale(row, j)
            for step in range(256 // lanes):
                for lane in ti.static(range(lanes)):
                    i = chunk * 256 + step * lanes + lane
                    if i < self.n:
                        if row < 3:
                            if scale > 0:
                                value = self.R[i, j]
                                if row == 1:
                                    value = self.AX[i, j]
                                elif row == 2:
                                    value = image[i, j]
                                ratio = value / scale
                                acc = lanes_add(acc, lane, ratio * ratio, zero, self.orth.guarded)
                        elif row < 3 + self.b:
                            acc = lanes_add(
                                acc,
                                lane,
                                self.X[i, row - 3] * self.X[i, j],
                                zero,
                                self.orth.guarded,
                            )
                        else:
                            acc = lanes_add(
                                acc,
                                lane,
                                self.X[i, row - 3 - self.b] * image[i, j],
                                zero,
                                self.orth.guarded,
                            )
            self.cert_partials[row, j, chunk] = lanes_total(acc, zero, self.orth.guarded)

    @ti.func
    def _certificate_fold(self, image: ti.template(), metric: ti.template()):
        rows = ti.static(3 + 2 * self.b if metric else 3 + self.b)
        for row, j in ti.ndrange(rows, self.b):
            total, correction = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            zero = self.orth.opaque_zero()
            for chunk in range(self.chunks):
                total, correction = kahan_add(
                    total, correction, self.cert_partials[row, j, chunk], zero, self.orth.guarded
                )
            if row < 3:
                self.norm_sums[row, j] = total
                self.scales[row, j] = self._certificate_scale(row, j)
            else:
                if not finite(total):
                    ti.atomic_max(self.status[None], 4)
                p = row - 3
                if ti.static(metric):
                    if row >= 3 + self.b:
                        p = row - 3 - self.b
                        ti.atomic_max(
                            self.b_orthogonality[None], ti.abs(total - ti.cast(p == j, ti.f64))
                        )
                    else:
                        ti.atomic_max(
                            self.orthogonality[None], ti.abs(total - ti.cast(p == j, ti.f64))
                        )
                else:
                    ti.atomic_max(self.orthogonality[None], ti.abs(total - ti.cast(p == j, ti.f64)))

    @ti.func
    def _certificate_decide(self, final: ti.template(), metric: ti.template()):
        ti.loop_config(serialize=True)
        for _ in range(1):
            for j in range(self.b):
                nr = self.scales[0, j] * ti.sqrt(self.norm_sums[0, j])
                na = self.scales[1, j] * ti.sqrt(self.norm_sums[1, j])
                nx = self.scales[2, j] * ti.sqrt(self.norm_sums[2, j])
                denominator = na + ti.abs(self.values[j]) * nx
                self.residuals[j] = nr
                self.normalized_residuals[j] = nr / ti.max(denominator, ti.f64(1e-300))
                self.converged[j] = ti.cast(
                    nr <= self.atol + self.rtol * denominator and nx > 0, ti.i32
                )
                if not finite(nr) or not finite(denominator) or not finite(nx):
                    self.status[None] = ti.max(self.status[None], 4)
                    self.converged[j] = 0
            if ti.static(metric):
                self._finish_status(final, self.b_orthogonality)
            else:
                self._finish_status(final, self.orthogonality)

    @ti.func
    def _finish_status(self, final: ti.template(), orthogonality: ti.template()):
        self.converged_count[None] = 0
        for j in range(self.nev):
            self.converged_count[None] += self.converged[j]
        # CONVERGED is terminal inside the loop; only the final certificate may revise it.
        if self.status[None] == 0 or (final and self.status[None] <= 2):
            if self.converged_count[None] == self.nev and orthogonality[None] < ti.f64(1e-8):
                self.status[None] = 1
            elif final:
                self.status[None] = 2
            else:
                self.status[None] = 0
        if self.status[None] >= 3:
            self.converged_count[None] = 0
            for j in range(self.b):
                self.converged[j] = 0


# see lesson L450
