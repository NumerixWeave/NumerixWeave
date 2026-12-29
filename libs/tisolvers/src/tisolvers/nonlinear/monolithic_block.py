"""Monolithic block Newton on the (mechanics, damage) pair, one A application per Krylov iteration.

Entry point: :class:`MonolithicBlockNewton`, a drop-in for
:class:`~tisolvers.nonlinear.reduced_schur.ReducedSchurNewton` without the
nested ``A^-1``. GMRES runs on the packed pair with
``J [dx; dd] = [A dx + B dd ; m (C dx + D dd) + (1 - m) dd]`` (``m`` the free
mask, held rows identity). Extra damage-like fields enter via :class:`DamageBlock`.
"""

import math
from collections.abc import Callable, Sequence
from typing import Any

import taichi as ti

from ..linear.base import PreconditionerBase
from ..linear.chebyshev_semi_iteration import PreconditionedChebyshevSemiIteration
from ..linear.deflation import CoarseSpace, DeflatedPreconditioner
from ..linear.gmres import GMRESSolver
from ..utils.layout import Layout
from .reduced_schur import ReducedSchurOps, _axpy, _copy, _mask_in_place, _norm2, _norm_inf

_KERNELS: dict[int, tuple] = {}


def _kernels(mat_dim: int):
    """Pack/unpack kernels for ``mat_dim``, cached per size."""
    if mat_dim in _KERNELS:
        return _KERNELS[mat_dim]
    n = mat_dim * mat_dim

    @ti.kernel
    def pack(out: ti.template(), x: ti.template(), d: ti.template()):
        for I in ti.grouped(d):
            for a, b in ti.static(ti.ndrange(mat_dim, mat_dim)):
                out[I][a * mat_dim + b] = x[I][a, b]
            out[I][n] = d[I]

    @ti.kernel
    def unpack(v: ti.template(), x: ti.template(), d: ti.template()):
        for I in ti.grouped(d):
            for a, b in ti.static(ti.ndrange(mat_dim, mat_dim)):
                x[I][a, b] = v[I][a * mat_dim + b]
            d[I] = v[I][n]

    _KERNELS[mat_dim] = (pack, unpack)
    return pack, unpack


_SLOT_KERNELS: dict[int, tuple] = {}


def _slot_kernels(slot: int):
    """Pack/unpack of one scalar slot of the packed vector, cached per slot."""
    if slot in _SLOT_KERNELS:
        return _SLOT_KERNELS[slot]

    @ti.kernel
    def pack_slot(out: ti.template(), e: ti.template()):
        for I in ti.grouped(e):
            out[I][slot] = e[I]

    @ti.kernel
    def unpack_slot(v: ti.template(), e: ti.template()):
        for I in ti.grouped(e):
            e[I] = v[I][slot]

    _SLOT_KERNELS[slot] = (pack_slot, unpack_slot)
    return pack_slot, unpack_slot


class DamageBlock:
    """One extra damage-like scalar field coupled to the mechanics.

    The packed unknown per site is ``[x (mat_dim^2); d; e_0; e_1; ...]``.

    Args:
        name: key in records and certificates; unique, not ``"d"`` or ``"m"``.
        apply_B: ``apply_B(out_x, v_k)``, its column in the mechanical row.
        apply_C: ``apply_C(out_k, v_x)``, the mechanical column in its row.
        apply_D: ``apply_D(out_k, v_k)``, its diagonal block.
        free_mask: 1 on free rows, 0 on held (ones when there is no active set).
        precond: ``precond.apply(z_k, r_k)`` on free rows, ``None`` for identity;
            replaceable between solves, never inside one.
    """

    RESERVED_NAMES = ("d", "m")

    def __init__(self, name: str, *, apply_B, apply_C, apply_D, free_mask, precond=None):
        name = str(name)
        if not name or name in self.RESERVED_NAMES:
            raise ValueError(
                f"a damage block name must be non-empty and not one of {self.RESERVED_NAMES}; "
                f"got {name!r}"
            )
        for label, fn in (("apply_B", apply_B), ("apply_C", apply_C), ("apply_D", apply_D)):
            if fn is None:
                raise ValueError(f"damage block {name!r} needs every block action; missing {label}")
        if free_mask is None:
            raise ValueError(
                f"damage block {name!r} needs a free_mask (ones for a field with no active set)"
            )
        self.name = name
        self.apply_B = apply_B
        self.apply_C = apply_C
        self.apply_D = apply_D
        self.free_mask = free_mask
        self.precond = precond

    def __repr__(self) -> str:
        return f"DamageBlock({self.name!r})"


@ti.kernel
def _mask_blend(
    dst: ti.template(), masked_src: ti.template(), passthrough: ti.template(), mask: ti.template()
):
    for I in ti.grouped(dst):
        dst[I] = mask[I] * masked_src[I] + (1.0 - mask[I]) * passthrough[I]


@ti.kernel
def _divide(dst: ti.template(), src: ti.template(), diag: ti.template()):
    for I in ti.grouped(dst):
        dst[I] = src[I] / diag[I]


class MonolithicBlockOperator:
    """``J v`` on the packed layout, each field's active set as identity rows.

    Per extra field ``k`` with mask ``m_k``: ``out_x += B_k m_k v_k`` and
    ``out_k = m_k (C_k v_x + D_k m_k v_k) + (1 - m_k) v_k``.
    """

    def __init__(
        self,
        ops: ReducedSchurOps,
        *,
        make_x_field: Callable[[], Any],
        make_d_field: Callable[[], Any],
        mat_dim: int,
        extra_blocks: Sequence[DamageBlock] = (),
    ):
        for name in ("apply_A", "apply_B", "apply_C", "apply_D"):
            if getattr(ops, name) is None:
                raise ValueError(f"the block operator needs every block action; missing {name}")
        extra_blocks = tuple(extra_blocks)
        for blk in extra_blocks:
            if not isinstance(blk, DamageBlock):
                raise TypeError(f"extra_blocks must hold DamageBlock objects; got {blk!r}")
        names = [blk.name for blk in extra_blocks]
        if len(set(names)) != len(names):
            raise ValueError(f"damage block names must be unique; got {names}")
        self.ops = ops
        self.mat_dim = int(mat_dim)
        self.extra_blocks = extra_blocks
        self.vec_dim = self.mat_dim * self.mat_dim + 1 + len(extra_blocks)
        self._pack, self._unpack = _kernels(self.mat_dim)
        self._vx = make_x_field()
        self._vd = make_d_field()
        self._ox = make_x_field()
        self._od = make_d_field()
        self._tx = make_x_field()
        self._td = make_d_field()
        self._dscratch = make_d_field()
        if self.extra_blocks:
            first = self.mat_dim * self.mat_dim + 1
            self._slot = tuple(_slot_kernels(first + k) for k in range(len(extra_blocks)))
            self._ve = tuple(make_d_field() for _ in extra_blocks)
            self._oe = tuple(make_d_field() for _ in extra_blocks)
            self._te = tuple(make_d_field() for _ in extra_blocks)
        self.applications = 0
        # Reported beside the Schur counters so both routes share one ledger shape.
        self.sensitivity_solves = 0
        self.uncertified_inner_solves = 0

    def _check_extra(self, extra) -> tuple:
        extra = tuple(extra)
        if len(extra) != len(self.extra_blocks):
            raise ValueError(
                f"expected {len(self.extra_blocks)} extra damage fields, got {len(extra)}"
            )
        return extra

    def unpack(self, v, x, d, extra=()) -> None:
        self._unpack(v, x, d)
        if self.extra_blocks:
            for (_, unpack_slot), e in zip(self._slot, self._check_extra(extra), strict=True):
                unpack_slot(v, e)

    def pack(self, out, x, d, extra=()) -> None:
        self._pack(out, x, d)
        if self.extra_blocks:
            for (pack_slot, _), e in zip(self._slot, self._check_extra(extra), strict=True):
                pack_slot(out, e)

    def apply(self, out_v, v) -> None:
        ops = self.ops
        extras = self.extra_blocks
        self._unpack(v, self._vx, self._vd)
        _copy(self._td, self._vd)
        if ops.free_mask is not None:
            _mask_in_place(self._td, ops.free_mask)  # masked damage input
        ops.apply_A(self._ox, self._vx)
        ops.apply_B(self._tx, self._td)
        _axpy(self._ox, 1.0, self._tx)
        if extras:
            for (_, unpack_slot), blk, ve, te in zip(
                self._slot, extras, self._ve, self._te, strict=True
            ):
                unpack_slot(v, ve)
                _copy(te, ve)
                _mask_in_place(te, blk.free_mask)
                blk.apply_B(self._tx, te)
                _axpy(self._ox, 1.0, self._tx)
        ops.apply_C(self._od, self._vx)
        ops.apply_D(self._dscratch, self._td)
        _axpy(self._od, 1.0, self._dscratch)
        if ops.free_mask is not None:
            _mask_blend(self._dscratch, self._od, self._vd, ops.free_mask)
            _copy(self._od, self._dscratch)
        if extras:
            for blk, ve, te, oe in zip(extras, self._ve, self._te, self._oe, strict=True):
                blk.apply_C(oe, self._vx)
                blk.apply_D(self._dscratch, te)
                _axpy(oe, 1.0, self._dscratch)
                _mask_blend(self._dscratch, oe, ve, blk.free_mask)
                _copy(oe, self._dscratch)
        self._pack(out_v, self._ox, self._od)
        if extras:
            for (pack_slot, _), oe in zip(self._slot, self._oe, strict=True):
                pack_slot(out_v, oe)
        self.applications += 1

    __call__ = apply


class MonolithicBlockPreconditioner(PreconditionerBase):
    """Fixed linear ``M^-1`` on the packed layout (the outer GMRES is not flexible).

    ``form="diagonal"``: ``z_x = P_x r_x``, ``z_d = M_d^-1 r_d``.
    ``form="triangular"``: ``z_d = M_d^-1 (r_d - C z_x)``.
    ``M_d^-1`` is identity, ``1/diag_d`` or ``precond_d``; with
    ``schur_degree = p`` it is the Neumann series ``sum_{k<=p} N^k P_D^-1``,
    ``N = P_D^-1 C P_x B``, bounded while ``rho(N) < 1``.
    ``P_x`` is one ``precond_x`` application (``"gamma0"``) or a fixed-degree
    preconditioned Chebyshev polynomial for ``A^-1`` (``"chebyshev"``), optionally
    deflated by a caller-owned coarse space. Refresh intervals and coarse spaces
    between solves only. Active damage rows get the identity.
    """

    FORMS = ("diagonal", "triangular")
    X_MODES = ("gamma0", "chebyshev")

    def __init__(
        self,
        operator: MonolithicBlockOperator,
        *,
        precond_x=None,
        diag_d=None,
        precond_d=None,
        form: str = "diagonal",
        schur_degree: int = 0,
        precond_x_mode: str = "gamma0",
        precond_x_degree: int = 8,
        precond_x_lower_fraction: float = 0.05,
        precond_x_deflation: CoarseSpace | None = None,
        precond_x_deflation_form: str = "hybrid",
        make_x_field,
        make_d_field,
    ):
        if form not in self.FORMS:
            raise ValueError(f"unknown block preconditioner form {form!r}; one of {self.FORMS}")
        if precond_x_mode not in self.X_MODES:
            raise ValueError(
                f"unknown block strain preconditioner mode {precond_x_mode!r}; "
                f"one of {self.X_MODES}"
            )
        if int(schur_degree) < 0:
            raise ValueError(f"schur_degree must be >= 0; got {schur_degree!r}")
        if diag_d is not None and precond_d is not None:
            raise ValueError("pass diag_d or precond_d for the damage block, not both")
        extras = tuple(getattr(operator, "extra_blocks", ()))
        if extras and int(schur_degree) > 0:
            raise ValueError(
                "schur_degree > 0 with extra damage blocks: the multi-field Neumann series "
                "(N = P^-1 C P_x B coupling the fields through the mechanics) is refused, "
                "it is untested; use schur_degree=0"
            )
        self.extra_blocks = extras
        self.operator = operator
        self.precond_x = precond_x
        self.diag_d = diag_d
        self.precond_d = precond_d
        self.form = str(form)
        self.schur_degree = int(schur_degree)
        self.precond_x_mode = str(precond_x_mode)
        # Built here so a bad degree or fraction is refused at construction.
        self._chebyshev = None
        if self.precond_x_mode == "chebyshev":
            self._chebyshev = PreconditionedChebyshevSemiIteration(
                operator.ops.apply_A,
                make_field=make_x_field,
                inner_apply=self._apply_inner_x,
                degree=precond_x_degree,
                lower_fraction=precond_x_lower_fraction,
            )
        # The coarse space is the caller's; this class only composes it with P_x.
        self._deflation = None
        if precond_x_deflation is not None:
            self._deflation = DeflatedPreconditioner(
                self._apply_base_x,
                apply_A=operator.ops.apply_A,
                coarse=precond_x_deflation,
                make_field=make_x_field,
                form=precond_x_deflation_form,
            )
        self._rx = make_x_field()
        self._rd = make_d_field()
        self._zx = make_x_field()
        self._zd = make_d_field()
        self._yd = make_d_field()
        self._term = make_d_field()
        self._cd = make_d_field()
        self._bx = make_x_field()
        self._px = make_x_field()
        if self.extra_blocks:
            self._re = tuple(make_d_field() for _ in extras)
            self._ye = tuple(make_d_field() for _ in extras)
            self._ze = tuple(make_d_field() for _ in extras)
            self._ce = tuple(make_d_field() for _ in extras)
            self.extra_precond_applications = [0] * len(extras)
            self.extra_C_applications = [0] * len(extras)
        self.apply_calls = 0
        self.precond_x_applications = 0
        self.precond_d_applications = 0
        self.coupling_B_applications = 0
        self.coupling_C_applications = 0

    @property
    def has_precond_x(self) -> bool:
        """Whether an ``A^-1`` approximation exists (Chebyshev mode has one even without ``precond_x``)."""
        return self.precond_x is not None or self._chebyshev is not None

    def _apply_inner_x(self, z, r) -> None:
        """``M^-1 r`` via the current ``precond_x`` (identity when absent), never a stale reference."""
        if self.precond_x is None:
            _copy(z, r)
        else:
            self.precond_x.apply(z, r)

    def _apply_x(self, z_x, r_x) -> None:
        if self._deflation is None:
            self._apply_base_x(z_x, r_x)
        else:
            self._deflation.apply(z_x, r_x)

    def apply_base_x(self, z_x, r_x) -> None:
        """``P_x`` without the coarse correction, for Krylov-recycling builders."""
        self._apply_base_x(z_x, r_x)

    def _apply_base_x(self, z_x, r_x) -> None:
        if self._chebyshev is not None:
            self._chebyshev.apply(z_x, r_x)
            self.precond_x_applications += 1
        elif self.precond_x is None:
            _copy(z_x, r_x)
        else:
            self.precond_x.apply(z_x, r_x)
            self.precond_x_applications += 1

    def refresh_precond_x(self) -> dict[str, Any] | None:
        """Re-estimate the Chebyshev interval at the current ``A``; ``None`` in ``gamma0`` mode.

        Once per base linearization, never inside a solve.
        """
        if self._chebyshev is None:
            return None
        return self._chebyshev.estimate()

    def _apply_pd_inverse(self, z_d, r_d) -> None:
        """``z_d = P_D^-1 r_d`` on the free rows (``r_d`` already masked)."""
        if self.precond_d is not None:
            self.precond_d.apply(z_d, r_d)
            self.precond_d_applications += 1
        elif self.diag_d is not None:
            _divide(z_d, r_d, self.diag_d)
        else:
            _copy(z_d, r_d)

    def _mask(self, f) -> None:
        mask = self.operator.ops.free_mask
        if mask is not None:
            _mask_in_place(f, mask)

    def _apply_d_inverse(self, z_d, y_d) -> None:
        """``z_d = S~^-1 y_d`` to the configured Neumann degree, on the free rows."""
        self._apply_pd_inverse(z_d, y_d)
        if self.schur_degree == 0:
            return
        if not self.has_precond_x:
            raise ValueError(
                "schur_degree > 0 needs precond_x: the approximate Schur complement "
                "S~ = P_D - C P_x B is not defined without an A^-1 approximation"
            )
        ops = self.operator.ops
        _copy(self._term, z_d)
        for _ in range(self.schur_degree):
            # term <- P_D^-1 C P_x B term, masked in and out (S~ lives on the free set)
            self._mask(self._term)
            ops.apply_B(self._bx, self._term)
            self.coupling_B_applications += 1
            self._apply_x(self._px, self._bx)
            ops.apply_C(self._cd, self._px)
            self.coupling_C_applications += 1
            self._mask(self._cd)
            self._apply_pd_inverse(self._term, self._cd)
            _axpy(z_d, 1.0, self._term)

    def apply(self, z, r) -> None:
        op = self.operator
        ops = op.ops
        if self.extra_blocks:
            op.unpack(r, self._rx, self._rd, self._re)
        else:
            op.unpack(r, self._rx, self._rd)
        self._apply_x(self._zx, self._rx)
        _copy(self._yd, self._rd)
        self._mask(self._yd)
        if self.form == "triangular":
            ops.apply_C(self._cd, self._zx)
            self.coupling_C_applications += 1
            self._mask(self._cd)
            _axpy(self._yd, -1.0, self._cd)
        self._apply_d_inverse(self._zd, self._yd)
        if ops.free_mask is not None:
            _mask_blend(self._zd, self._zd, self._rd, ops.free_mask)
        if self.extra_blocks:
            self._apply_extra(self._zx)
            op.pack(z, self._zx, self._zd, self._ze)
        else:
            op.pack(z, self._zx, self._zd)
        self.apply_calls += 1

    def _apply_extra(self, z_x) -> None:
        """``z_k = P_k^-1 (m_k r_k - [triangular] m_k C_k z_x)`` on free rows, ``r_k`` on held ones."""
        for k, blk in enumerate(self.extra_blocks):
            rk, yk, zk, ck = self._re[k], self._ye[k], self._ze[k], self._ce[k]
            _copy(yk, rk)
            _mask_in_place(yk, blk.free_mask)
            if self.form == "triangular":
                blk.apply_C(ck, z_x)
                self.extra_C_applications[k] += 1
                _mask_in_place(ck, blk.free_mask)
                _axpy(yk, -1.0, ck)
            if blk.precond is not None:
                blk.precond.apply(zk, yk)
                self.extra_precond_applications[k] += 1
            else:
                _copy(zk, yk)
            _mask_blend(zk, zk, rk, blk.free_mask)

    def work(self) -> dict[str, Any]:
        cheb = self._chebyshev
        extra = {}
        if self.extra_blocks:
            extra = {
                "block_precond_extra": {
                    blk.name: {
                        "precond_applications": int(self.extra_precond_applications[k]),
                        "C_applications": int(self.extra_C_applications[k]),
                    }
                    for k, blk in enumerate(self.extra_blocks)
                }
            }
        return {
            "block_precond_applications": self.apply_calls,
            "block_precond_x_applications": self.precond_x_applications,
            "block_precond_d_applications": self.precond_d_applications,
            "block_precond_B_applications": self.coupling_B_applications,
            "block_precond_C_applications": self.coupling_C_applications,
            # A applications spent inside P_x: the Chebyshev arm trades Krylov
            # iterations for A applications, so iteration counts alone are not cost.
            "block_precond_x_inner_applications": (0 if cheb is None else cheb.A_applications),
            "block_precond_x_inner_precond_applications": (
                0 if cheb is None else cheb.inner_applications
            ),
            "block_precond_x_estimate_A_applications": (
                0 if cheb is None else cheb.estimate_A_applications
            ),
            # The coarse correction's own A applications (apply and assembly).
            **(
                {
                    "block_precond_x_deflation_applications": 0,
                    "block_precond_x_deflation_A_applications": 0,
                    "block_precond_x_coarse_A_applications": 0,
                }
                if self._deflation is None
                else {
                    "block_precond_x_deflation_applications": int(self._deflation.apply_calls),
                    "block_precond_x_deflation_A_applications": int(self._deflation.A_applications),
                    "block_precond_x_coarse_A_applications": int(
                        self._deflation.coarse.A_applications
                    ),
                }
            ),
            **extra,
        }

    def describe(self) -> dict[str, Any]:
        if self.precond_d is not None:
            d = type(self.precond_d).__name__
        elif self.diag_d is not None:
            d = "diagonal"
        else:
            d = None
        cheb = self._chebyshev
        return {
            "form": self.form,
            # In chebyshev mode this is the polynomial's inner operator; ``x_mode`` says which.
            "x": None if self.precond_x is None else type(self.precond_x).__name__,
            "d": d,
            "schur_degree": self.schur_degree,
            "x_mode": self.precond_x_mode,
            "x_degree": None if cheb is None else cheb.degree,
            "x_lower_fraction": None if cheb is None else cheb.lower_fraction,
            # None: no coarse space was built.
            "x_deflation": (None if self._deflation is None else self._deflation.describe()),
            **(
                {
                    "extra_blocks": [
                        {
                            "name": blk.name,
                            "precond": (
                                None if blk.precond is None else type(blk.precond).__name__
                            ),
                        }
                        for blk in self.extra_blocks
                    ]
                }
                if self.extra_blocks
                else {}
            ),
        }


class MonolithicBlockNewton:
    """Newton on the packed pair with GMRES on the block Jacobian.

    ``step`` has :meth:`ReducedSchurNewton.step`'s signature and record shape;
    ``residual_x`` is required. With ``extra_blocks``, ``residual_extra`` is
    required, ``evaluate_trial`` gets ``delta_extra`` as a fourth argument, the
    trust radius is shared over every field, and records carry per-field
    ``step_inf_by_field`` and ``r_<name>_lin`` / ``R_<name>`` / ``eta_<name>``.

    Runs on one rank only: its GMRES is built without a reduction provider, so on
    fields split between ranks the Krylov dot products, the step cap and the
    residual norms are rank-local and the result is wrong.
    """

    def __init__(
        self,
        ops: ReducedSchurOps,
        layout_d: Layout,
        *,
        make_x_field: Callable[[], Any],
        make_d_field: Callable[[], Any],
        mat_dim: int,
        dtype=ti.f64,
        restart: int = 30,
        krylov_maxiter: int = 500,
        krylov_rtol: float = 1.0e-6,
        trust_radius: float = 0.05,
        alpha_min: float = 1.0 / 64.0,
        alpha_min_unconverged: float | None = None,
        precond_x=None,
        diag_d=None,
        precond_d=None,
        block_precond_form: str = "diagonal",
        schur_degree: int = 0,
        precond_x_mode: str = "gamma0",
        precond_x_degree: int = 8,
        precond_x_lower_fraction: float = 0.05,
        precond_x_deflation=None,
        precond_x_deflation_form: str = "hybrid",
        extra_blocks: Sequence[DamageBlock] = (),
    ):
        if layout_d.kind != "scalar":
            raise ValueError(
                f"the damage block must be a scalar layout; got kind={layout_d.kind!r}"
            )
        self.ops = ops
        self.mat_dim = int(mat_dim)
        self.extra_blocks = tuple(extra_blocks)
        self.vec_dim = self.mat_dim * self.mat_dim + 1 + len(self.extra_blocks)
        self.layout = Layout(
            ndim=layout_d.ndim, dims=tuple(layout_d.dims), kind="vector", vec_dim=self.vec_dim
        )
        self.dtype = dtype
        self.operator = MonolithicBlockOperator(
            ops,
            make_x_field=make_x_field,
            make_d_field=make_d_field,
            mat_dim=self.mat_dim,
            extra_blocks=self.extra_blocks,
        )
        self.preconditioner = MonolithicBlockPreconditioner(
            self.operator,
            precond_x=precond_x,
            diag_d=diag_d,
            precond_d=precond_d,
            form=block_precond_form,
            schur_degree=schur_degree,
            precond_x_mode=precond_x_mode,
            precond_x_degree=precond_x_degree,
            precond_x_lower_fraction=precond_x_lower_fraction,
            precond_x_deflation=precond_x_deflation,
            precond_x_deflation_form=precond_x_deflation_form,
            make_x_field=make_x_field,
            make_d_field=make_d_field,
        )
        self.linear_solver = GMRESSolver(layout=self.layout, dtype=dtype, restart=restart)
        self.linear_solver.set_operator(self.operator)
        self.restart = int(restart)
        self.krylov_maxiter = int(krylov_maxiter)
        self.krylov_rtol = float(krylov_rtol)
        self.trust_radius = float(trust_radius)
        self.alpha_min = float(alpha_min)
        self.alpha_min_unconverged = (
            None if alpha_min_unconverged is None else float(alpha_min_unconverged)
        )
        self._rhs = self._make_v()
        self._sol = self._make_v()
        self._jv = self._make_v()
        self._delta_x = make_x_field()
        self._delta_d = make_d_field()
        self._neg_rx = make_x_field()
        self._neg_rd = make_d_field()
        self._cert_x = make_x_field()
        self._cert_d = make_d_field()
        self.delta_extra: tuple = ()
        if self.extra_blocks:
            self.delta_extra = tuple(make_d_field() for _ in self.extra_blocks)
            self._neg_re = tuple(make_d_field() for _ in self.extra_blocks)
            self._cert_e = tuple(make_d_field() for _ in self.extra_blocks)

    def _make_v(self):
        f = ti.Vector.field(self.vec_dim, dtype=self.dtype)
        builder = ti.FieldsBuilder()
        builder.dense(self.layout.axes(), self.layout.dims).place(f)
        builder.finalize()
        return f

    def set_diag_d(self, diag_d) -> None:
        self.preconditioner.diag_d = diag_d

    def refresh_precond_x(self) -> dict[str, Any] | None:
        """Re-estimate the strain block's Chebyshev interval after installing ``precond_x``; not mid-step."""
        return self.preconditioner.refresh_precond_x()

    def step(
        self, residual_d, residual_x, evaluate_trial, base_gate: float, residual_extra=None
    ) -> dict[str, Any]:
        if residual_x is None:
            raise ValueError(
                "the monolithic block Newton needs the mechanical residual (residual_x)"
            )
        extras = self.extra_blocks
        if extras:
            if residual_extra is None or len(residual_extra) != len(extras):
                raise ValueError(
                    f"residual_extra must hold one residual per extra damage block "
                    f"({[blk.name for blk in extras]}); got "
                    f"{None if residual_extra is None else len(residual_extra)}"
                )
            residual_extra = tuple(residual_extra)
        elif residual_extra is not None and len(residual_extra) > 0:
            raise ValueError("residual_extra was passed but no extra damage blocks were built")
        op = self.operator
        # rhs = -[R_m ; free R_d], zero on active damage rows.
        _copy(self._neg_rx, residual_x)
        _axpy(self._neg_rx, -2.0, residual_x)
        _copy(self._neg_rd, residual_d)
        _axpy(self._neg_rd, -2.0, residual_d)
        if self.ops.free_mask is not None:
            _mask_in_place(self._neg_rd, self.ops.free_mask)
        if extras:
            for blk, neg, res in zip(extras, self._neg_re, residual_extra, strict=True):
                _copy(neg, res)
                _axpy(neg, -2.0, res)
                _mask_in_place(neg, blk.free_mask)
            op.pack(self._rhs, self._neg_rx, self._neg_rd, self._neg_re)
        else:
            op.pack(self._rhs, self._neg_rx, self._neg_rd)
        self.linear_solver.set_operator(op)
        self.linear_solver.zero_fields(self._sol)
        info, iterations, linear_residual = self.linear_solver.solve(
            self._rhs,
            self._sol,
            rtol=self.krylov_rtol,
            atol=0.0,
            maxiter=self.krylov_maxiter,
            precond=self.preconditioner,
        )
        if int(info) == 2 or not math.isfinite(float(linear_residual)):
            return {
                "termination_reason": "block_linear_failure",
                "accepted": False,
                "krylov_info": int(info),
                "krylov_iterations": int(iterations),
                "linear_residual": float(linear_residual),
            }
        step_inf_by_field = None
        if extras:
            op.unpack(self._sol, self._delta_x, self._delta_d, self.delta_extra)
        else:
            op.unpack(self._sol, self._delta_x, self._delta_d)
        if self.ops.free_mask is not None:
            _mask_in_place(self._delta_d, self.ops.free_mask)
        step_inf = _norm_inf(self._delta_d)
        if extras:
            step_inf_by_field = {"d": step_inf}
            for blk, delta in zip(extras, self.delta_extra, strict=True):
                _mask_in_place(delta, blk.free_mask)
                step_inf_by_field[blk.name] = _norm_inf(delta)
            # max() would drop a NaN that is not its first argument: check every field.
            if not all(math.isfinite(v) for v in step_inf_by_field.values()):
                return {
                    "termination_reason": "block_linear_failure",
                    "accepted": False,
                    "step_inf_by_field": step_inf_by_field,
                }
            step_inf = max(step_inf_by_field.values())
        if not math.isfinite(step_inf):
            return {"termination_reason": "block_linear_failure", "accepted": False}
        alpha_trust = 1.0 if step_inf <= self.trust_radius else self.trust_radius / step_inf
        certificate = self._certify(residual_d, residual_x, residual_extra)
        converged_solve = int(info) == 0
        backtrack_floor = self.alpha_min
        if not converged_solve and self.alpha_min_unconverged is not None:
            backtrack_floor = max(self.alpha_min, self.alpha_min_unconverged)
        common = {
            "alpha_initial": alpha_trust,
            "alpha_trust": alpha_trust,
            "krylov_info": int(info),
            "krylov_iterations": int(iterations),
            "linear_residual": float(linear_residual),
            "linear_certificate": certificate,
            "step_inf": step_inf,
            "krylov_converged": converged_solve,
            "backtrack_floor": backtrack_floor,
        }
        if extras:
            common["step_inf_by_field"] = step_inf_by_field
        trials: list[dict[str, Any]] = []
        beta = 1.0
        while beta >= backtrack_floor:
            alpha = alpha_trust * beta
            if extras:
                outcome = evaluate_trial(alpha, self._delta_d, self._delta_x, self.delta_extra)
            else:
                outcome = evaluate_trial(alpha, self._delta_d, self._delta_x)
            trials.append(
                {"alpha": alpha, "beta": beta, "gate": outcome.gate, "valid": outcome.valid}
            )
            if outcome.valid and (
                outcome.accepted_by_caller
                or (math.isfinite(outcome.gate) and outcome.gate < base_gate)
            ):
                return {
                    "termination_reason": "accepted",
                    "accepted": True,
                    "alpha": alpha,
                    "beta": beta,
                    "gate": outcome.gate,
                    "trials": trials,
                    "info": outcome.info,
                    **common,
                }
            beta *= 0.5
        return {
            "termination_reason": (
                "block_globalization_failure" if converged_solve else "block_unconverged_direction"
            ),
            "accepted": False,
            "trials": trials,
            **common,
        }

    def _certify(self, residual_d, residual_x, residual_extra=None) -> dict[str, Any]:
        """``J delta + R`` on the recovered pair, per block, against its own right-hand side."""
        op = self.operator
        extras = self.extra_blocks
        if extras:
            op.pack(self._sol, self._delta_x, self._delta_d, self.delta_extra)
        else:
            op.pack(self._sol, self._delta_x, self._delta_d)
        op.apply(self._jv, self._sol)
        op.applications -= 1  # the certificate is not a Krylov iteration
        if extras:
            op.unpack(self._jv, self._cert_x, self._cert_d, self._cert_e)
        else:
            op.unpack(self._jv, self._cert_x, self._cert_d)
        _axpy(self._cert_x, 1.0, residual_x)
        _copy(self._neg_rd, residual_d)
        if self.ops.free_mask is not None:
            _mask_in_place(self._neg_rd, self.ops.free_mask)
            _mask_in_place(self._cert_d, self.ops.free_mask)
        _axpy(self._cert_d, 1.0, self._neg_rd)
        r_m, r_m_ref = _norm2(self._cert_x), _norm2(residual_x)
        r_d, r_d_ref = _norm2(self._cert_d), _norm2(self._neg_rd)
        certificate = {
            "r_m_lin": r_m,
            "R_m": r_m_ref,
            "eta_m": (r_m / r_m_ref) if r_m_ref > 0.0 else None,
            "r_d_lin": r_d,
            "R_d": r_d_ref,
            "eta_d": (r_d / r_d_ref) if r_d_ref > 0.0 else None,
        }
        if extras:
            for blk, cert, neg, res in zip(
                extras, self._cert_e, self._neg_re, residual_extra, strict=True
            ):
                # neg <- m_k R_k (the masked reference); cert <- m_k (J delta)_k + m_k R_k
                _copy(neg, res)
                _mask_in_place(neg, blk.free_mask)
                _mask_in_place(cert, blk.free_mask)
                _axpy(cert, 1.0, neg)
                r_k, r_k_ref = _norm2(cert), _norm2(neg)
                certificate[f"r_{blk.name}_lin"] = r_k
                certificate[f"R_{blk.name}"] = r_k_ref
                certificate[f"eta_{blk.name}"] = (r_k / r_k_ref) if r_k_ref > 0.0 else None
        return certificate

    def work(self) -> dict[str, Any]:
        return {
            "block_apply_count": self.operator.applications,
            **self.preconditioner.work(),
            "schur_apply_count": 0,
            "schur_A_sensitivity_solves": 0,
            "schur_uncertified_inner_solves": 0,
        }
