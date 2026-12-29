"""Quadratic-AT1 rupture field ``phi_F`` of one fiber family on its compact pure-voxel dofs.

Entry point: ``FiberModalChannel``; dofs follow ``build_compact_fd_neumann`` (sorted C-order).
``R_F = S_F - 2(1-kappa)(1-phi) H + K_F phi`` with ``S_F = G_F/(c_alpha ell_F)``,
``q_F = 2 G_F ell_F/c_alpha``, ``c_alpha = 8/3``; frozen ``A = diag(2(1-kappa)H) + K_F``.
Assembly only (INV-IMP-4): FISTA and the Chebyshev inverse come from ``tisolvers``.

On x slabs (``slab``) a rank holds the dofs of its own planes, possibly none; ``active``, ``dims``,
``dof_to_flat`` and every compact array are those of the rank. The residual, the operators, the
natural map and :meth:`FiberModalChannel.solve_frozen` are collectives with the same record on every
rank. The Chebyshev inverse estimates its spectrum over one process, so it is refused there.
"""

# No ``from __future__ import annotations``: Taichi resolves annotations at runtime.

import hashlib
import math
from typing import Any

import numpy as np
import taichi as ti

from tifft.Operators.compact_fd_neumann import build_compact_fd_neumann
from tisolvers.damage.fista import FISTASolver
from tisolvers.linear.masked_chebyshev import MaskedScalarChebyshevInverse
from tisolvers.utils.layout import Layout
from tisolvers.utils.reductions import finite_as, isnan_as
from tisolvers.utils.snode_trees import finalize_tree

__all__ = ["C_ALPHA_AT1", "FiberModalChannel"]

#: Quadratic AT1 normalisation, ``c_alpha = 4 int_0^1 sqrt(alpha) = 8/3``.
C_ALPHA_AT1 = 8.0 / 3.0
#: Start value of the minimum and maximum reductions.
_FINITE_BIG = 1.0e300
_MIN_ELL_OVER_H = 2.0


class _FullLatticePreconditioner:
    """``z_full = scatter(P_F^-1 gather(r_full))`` -- the monolithic carrier's view."""

    def __init__(self, channel: "FiberModalChannel") -> None:
        self._channel = channel
        self.applications = 0

    @property
    def inverse(self) -> MaskedScalarChebyshevInverse:
        return self._channel._inverse

    def apply(self, z_full, r_full) -> None:
        ch = self._channel
        ch.gather(ch._s1, r_full)
        ch._inverse.apply(ch._s2, ch._s1)
        ch.scatter(z_full, ch._s2)
        self.applications += 1


@ti.data_oriented
class FiberModalChannel:
    """Compact-dof AT1 rupture channel of one fiber family."""

    def __init__(
        self,
        *,
        name: str,
        mat_id: int,
        runtime_phase_id: int,
        axis,
        active: np.ndarray,
        spacing,
        G_F: float,
        ell_F: float,
        kappa: float,
        upper_cap: float,
        isolated_voxels: str = "reject",
        precond_degree: int = 6,
        precond_relative_floor: float = 1e-3,
        estimate_method: str | None = None,
        estimate_steps: int | None = None,
        dtype=ti.f64,
        slab: Any = None,
    ) -> None:
        self.slab = slab
        self.name = str(name)
        parameters = {
            "mat_id": mat_id,
            "runtime_phase_id": runtime_phase_id,
            "axis": axis,
            "spacing": spacing,
            "G_F": G_F,
            "ell_F": ell_F,
            "kappa": kappa,
            "upper_cap": upper_cap,
            "isolated_voxels": isolated_voxels,
            "precond_degree": precond_degree,
            "precond_relative_floor": precond_relative_floor,
            "estimate_method": estimate_method,
            "estimate_steps": estimate_steps,
            "dtype": dtype,
        }
        act = self._agreed(
            "the parameters",
            lambda: self._set_parameters(active, **parameters),
            same=repr({**parameters, "dtype": str(dtype)}),
        )
        try:
            self.operator = build_compact_fd_neumann(
                act,
                spacing=self.spacing,
                periodic=(True, True, True),
                q=self.q_F,
                isolated_voxels=self.isolated_voxels,
                dtype=dtype,
                slab=slab,
            )
        except ValueError as exc:
            raise ValueError(f"fiber channel {self.name!r}: {exc}") from exc
        self.coverage = self.operator.coverage
        self.ndof = int(self.operator.ndof)
        self.dof_to_flat = np.flatnonzero(act.reshape(-1)).astype(np.int64)
        self.voxel_to_dof = self.operator.voxel_to_dof
        self._dof_to_flat_dev = self.operator.dof_to_flat
        self._work = {
            "residual_evaluations": 0,
            "natural_map_evaluations": 0,
            "fista_solves": 0,
            "fista_iterations": 0,
            "operator_applications": 0,
            "precond_refreshes": 0,
            "D_applications": 0,
        }
        self._agreed("the state", self._place_fields)

    def _set_parameters(
        self,
        active: np.ndarray,
        *,
        mat_id: int,
        runtime_phase_id: int,
        axis,
        spacing,
        G_F: float,
        ell_F: float,
        kappa: float,
        upper_cap: float,
        isolated_voxels: str,
        precond_degree: int,
        precond_relative_floor: float,
        estimate_method: str | None,
        estimate_steps: int | None,
        dtype,
    ) -> np.ndarray:
        """Validate and store the arguments; returns the active mask of this process."""
        self.mat_id = int(mat_id)
        self.runtime_phase_id = int(runtime_phase_id)
        if isinstance(axis, str):
            self.axis = axis
        else:
            self.axis = tuple(float(v) for v in np.asarray(axis, dtype=np.float64).reshape(-1))
        act = np.asarray(active)
        if act.ndim != 3:
            raise ValueError(
                f"fiber channel {self.name!r}: active mask must be 3-D; got shape {act.shape}"
            )
        act = act.astype(bool)
        sp = tuple(float(v) for v in np.asarray(spacing, dtype=np.float64).reshape(-1))
        if len(sp) != 3:
            raise ValueError(
                f"fiber channel {self.name!r}: spacing must have 3 entries (dims "
                f"{act.shape}); got {len(sp)}"
            )
        if not all(math.isfinite(h) and h > 0.0 for h in sp):
            raise ValueError(f"fiber channel {self.name!r}: spacing must be finite > 0; got {sp}")
        if self.slab is None and not bool(act.any()):
            raise ValueError(f"fiber channel {self.name!r}: the active set is empty")
        G_F = float(G_F)
        ell_F = float(ell_F)
        kappa = float(kappa)
        if not (math.isfinite(G_F) and G_F > 0.0):
            raise ValueError(f"fiber channel {self.name!r}: G_F must be finite > 0; got {G_F!r}")
        if not (math.isfinite(ell_F) and ell_F > 0.0):
            raise ValueError(
                f"fiber channel {self.name!r}: ell_F must be finite > 0; got {ell_F!r}"
            )
        if not (math.isfinite(kappa) and 0.0 < kappa < 1.0):
            raise ValueError(f"fiber channel {self.name!r}: kappa must be in (0, 1); got {kappa!r}")
        upper_cap = float(upper_cap)
        if not (math.isfinite(upper_cap) and 0.0 < upper_cap <= 1.0):
            raise ValueError(
                f"fiber channel {self.name!r}: upper_cap must be in (0, 1]; got {upper_cap!r}"
            )
        ell_over_h = tuple(ell_F / h for h in sp)
        if min(ell_over_h) < _MIN_ELL_OVER_H:
            raise ValueError(
                f"fiber channel {self.name!r}: ell_F/h = {min(ell_over_h):.6g} < "
                f"{_MIN_ELL_OVER_H} (ell_F = {ell_F!r}, spacing = {sp}); the AT1 band is "
                "unresolved -- raise G_F or refine the grid"
            )

        self.dims = tuple(int(v) for v in act.shape)
        self.spacing = sp
        self.G_F = G_F
        self.ell_F = ell_F
        self.kappa = kappa
        self.one_minus_kappa = 1.0 - kappa
        self.upper_cap = upper_cap
        self.c_alpha = C_ALPHA_AT1
        self.S_F = G_F / (self.c_alpha * ell_F)
        self.q_F = 2.0 * G_F * ell_F / self.c_alpha
        self.H_c = 3.0 * G_F / (16.0 * self.one_minus_kappa * ell_F)
        self.ell_over_h = ell_over_h
        self.dtype = dtype
        self.isolated_voxels = str(isolated_voxels)
        self.precond_degree = int(precond_degree)
        self.precond_relative_floor = float(precond_relative_floor)
        self.estimate_method = None if estimate_method is None else str(estimate_method)
        self.estimate_steps = None if estimate_steps is None else int(estimate_steps)
        self._np_dtype = np.float32 if dtype == ti.f32 else np.float64
        return act

    def _agreed(self, what: str, factory: Any, *, same: Any = None) -> Any:
        """``factory()``; on x slabs a failure on one rank raises on every rank."""
        if self.slab is None:
            return factory()
        return self.slab.build(f"fiber channel {self.name!r}: {what}", factory, same=same)

    def _over_ranks(self, op: str, *values: float) -> tuple[float, ...]:
        """``values`` reduced over the slabs with ``sum`` or ``max``; unchanged in a serial run."""
        return values if self.slab is None else getattr(self.slab, op)(*values)

    def _place_fields(self) -> None:
        """Allocate and seed the fields and the solvers of this process."""
        dtype, ndof = self.dtype, self.ndof
        n = max(ndof, 1)
        self.phi = ti.field(dtype, name=f"{self.name}_phi")
        self.H = ti.field(dtype, name=f"{self.name}_H")
        self.R = ti.field(dtype, name=f"{self.name}_R")
        self.lb = ti.field(dtype, name=f"{self.name}_lb")
        self.ub = ti.field(dtype, name=f"{self.name}_ub")
        self.mask = ti.field(dtype, name=f"{self.name}_mask")
        self.corner = ti.field(dtype, name=f"{self.name}_corner")
        self.mass_tilde = ti.field(dtype, name=f"{self.name}_mass_tilde")
        self._x = ti.field(dtype, name=f"{self.name}_x")
        self._m = ti.field(dtype, name=f"{self.name}_mass")  # 2(1-kappa)H
        self._b = ti.field(dtype, name=f"{self.name}_rhs")
        self._s1 = ti.field(dtype, name=f"{self.name}_s1")
        self._s2 = ti.field(dtype, name=f"{self.name}_s2")
        self._s3 = ti.field(dtype, name=f"{self.name}_s3")
        self._red = ti.field(ti.f64, name=f"{self.name}_red")
        self.phi_full = ti.field(dtype, name=f"{self.name}_phi_full")
        self.mask_full = ti.field(dtype, name=f"{self.name}_mask_full")
        builder = ti.FieldsBuilder()
        builder.dense(ti.i, n).place(
            self.phi,
            self.H,
            self.R,
            self.lb,
            self.ub,
            self.mask,
            self.corner,
            self.mass_tilde,
            self._x,
            self._m,
            self._b,
            self._s1,
            self._s2,
            self._s3,
        )
        builder.dense(ti.i, 4).place(self._red)
        builder.dense(ti.ijk, self.dims).place(self.phi_full, self.mask_full)
        self._snode = finalize_tree(builder)
        layout = Layout(ndim=1, dims=(n,), kind="scalar")
        space = (
            None
            if self.slab is None
            else self.slab.space(layout, dtype, f"{self.name}_space", owned=ndof)
        )
        self._fista = FISTASolver(
            layout,
            dtype=dtype,
            name=f"{self.name}_fista",
            space=space,
            global_index=None if self.slab is None else self.operator.first_dof,
        )
        self._fista.finalize()
        self._fista.set_rhs(self._b)
        self._fista.set_operator(self._apply_frozen_A)
        self._inverse = self._precond = self.window = None
        if self.slab is None:
            self._build_inverse(n, dtype)

        zeros = np.zeros(ndof, dtype=self._np_dtype)
        self.ub.from_numpy(np.full(n, self.upper_cap, dtype=self._np_dtype))
        self.mass_tilde.from_numpy(np.ones(n, dtype=self._np_dtype))
        self.load_free_mask(zeros)
        self.install(zeros)

    def _build_inverse(self, n: int, dtype: Any) -> None:
        """``P_F^-1`` on the compact dofs, and its lattice view."""
        est = {}
        if self.estimate_method is not None:
            est["estimate_method"] = self.estimate_method
        if self.estimate_steps is not None:
            est["estimate_steps"] = self.estimate_steps
        self._inverse = MaskedScalarChebyshevInverse(
            (n,),
            self._apply_P,
            self.mass_tilde,
            free_mask=self.mask,
            degree=self.precond_degree,
            dtype=dtype,
            lower_edge=1.0,
            corner_mode=self.corner,
            **est,
        )
        self._precond = _FullLatticePreconditioner(self)
        ijk = np.stack(np.unravel_index(self.dof_to_flat, self.dims), axis=0)
        corner = 1.0 - 2.0 * (ijk.sum(axis=0) % 2)
        self.corner.from_numpy(corner.astype(self._np_dtype))

    @ti.kernel
    def _gather_k(self, out: ti.template(), full: ti.template()):
        ny = ti.static(self.dims[1])
        nz = ti.static(self.dims[2])
        for d in range(self.ndof):
            f = self._dof_to_flat_dev[d]
            out[d] = full[f // (ny * nz), (f // nz) % ny, f % nz]

    @ti.kernel
    def _scatter_k(self, full: ti.template(), compact: ti.template()):
        for I in ti.grouped(full):
            dof = self.voxel_to_dof[I]
            v = 0.0
            if dof >= 0:
                v = compact[dof]
            full[I] = v

    def gather(self, out_compact, full_field) -> None:
        """``out[d] = full[voxel(d)]`` (compact <- lattice)."""
        self._gather_k(out_compact, full_field)

    def scatter(self, full_field, compact_field) -> None:
        """``full[I] = compact[dof(I)]`` on the union, ``0`` outside it."""
        self._scatter_k(full_field, compact_field)

    def _host(self, arr, what: str) -> np.ndarray:
        a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64).reshape(-1))
        if a.shape != (self.ndof,):
            raise ValueError(
                f"fiber channel {self.name!r}: {what} must have {self.ndof} compact entries; "
                f"got shape {np.shape(arr)}"
            )
        return a

    def _upload(self, field: Any, values: np.ndarray) -> None:
        """Compact host values into ``field``; a rank without a dof keeps its unused zero."""
        if self.ndof:
            field.from_numpy(values.astype(self._np_dtype, copy=False))

    def _download(self, field: Any) -> np.ndarray:
        return np.asarray(field.to_numpy(), dtype=np.float64)[: self.ndof]

    def install(self, phi_np) -> None:
        """Upload the compact state into ``phi`` and scatter it into ``phi_full``."""
        self._upload(self.phi, self._host(phi_np, "phi"))
        self.scatter(self.phi_full, self.phi)

    def phi_numpy(self) -> np.ndarray:
        return self._download(self.phi)

    def load_free_mask(self, mask_np) -> None:
        """Compact 0/1 free mask -> ``mask`` and ``mask_full`` (0 outside the union)."""
        m = self._host(mask_np, "free mask")
        if not np.all((m == 0.0) | (m == 1.0)):
            raise ValueError(f"fiber channel {self.name!r}: the free mask must be 0/1")
        self._upload(self.mask, m)
        self.scatter(self.mask_full, self.mask)

    def _apply_K_add(self, y, x) -> None:
        self.operator.apply_add(y, x)
        self._work["operator_applications"] += 1

    @ti.kernel
    def _local_residual(
        self, out: ti.template(), phi: ti.template(), H: ti.template(), s_f: ti.f64, c: ti.f64
    ):
        for d in range(self.ndof):
            out[d] = s_f - c * (1.0 - phi[d]) * H[d]

    def residual(self, phi_field=None, H_field=None, out=None):
        """``out = R_F(phi; H)``; defaults ``self.phi``, ``self.H``, ``self.R``."""
        phi_field = self.phi if phi_field is None else phi_field
        H_field = self.H if H_field is None else H_field
        out = self.R if out is None else out
        self._local_residual(out, phi_field, H_field, self.S_F, 2.0 * self.one_minus_kappa)
        self._apply_K_add(out, phi_field)
        self._work["residual_evaluations"] += 1
        return out

    def residual_numpy(self) -> np.ndarray:
        return self._download(self.R)

    @ti.kernel
    def _natural_map_k(
        self,
        phi: ti.template(),
        R: ti.template(),
        lower: ti.template(),
        upper: ti.template(),
        inv_scale: ti.f64,
    ):
        """``_red = (max |N|, sum N^2, dofs with a non-finite input)``.

        The inputs are tested, not ``N``: the clip returns the bound for a NaN or infinite trial.
        """
        self._red[0] = 0.0
        self._red[1] = 0.0
        self._red[2] = 0.0
        for d in range(self.ndof):
            trial = phi[d] - R[d] * inv_scale
            nm = phi[d] - ti.min(ti.max(trial, lower[d]), upper[d])
            ti.atomic_max(self._red[0], ti.abs(nm))
            ti.atomic_add(self._red[1], nm * nm)
            usable = (
                finite_as(phi[d], phi.dtype)
                and finite_as(R[d], R.dtype)
                and finite_as(lower[d], lower.dtype)
                and finite_as(upper[d], upper.dtype)
                and not isnan_as(trial, phi.dtype)
            )
            if not usable:
                ti.atomic_add(self._red[2], 1.0)

    def natural_map(self, phi_field=None, R_field=None, lower_np=None, upper_np=None) -> dict:
        """Max/rms of ``N = phi - clip(phi - R/S_F, lb, ub)``; ``R_field`` is read as given.

        The norms are NaN when ``finite`` is False, so a gate that reads only them fails.
        """
        phi_field = self.phi if phi_field is None else phi_field
        R_field = self.R if R_field is None else R_field

        def bounds() -> None:
            if lower_np is not None:
                self._upload(self.lb, self._host(lower_np, "lower"))
            if upper_np is not None:
                self._upload(self.ub, self._host(upper_np, "upper"))

        self._agreed("the bounds", bounds)
        self._natural_map_k(phi_field, R_field, self.lb, self.ub, 1.0 / self.S_F)
        self._work["natural_map_evaluations"] += 1
        peak, sq, n_bad = (float(self._red[i]) for i in range(3))
        (peak,) = self._over_ranks("max", peak)
        sq, n_bad = self._over_ranks("sum", sq, n_bad)
        n_dofs = self.coverage.n_active
        finite = n_bad == 0.0
        if not finite:
            peak = sq = float("nan")
        return {
            "max": peak,
            "rms": float(math.sqrt(sq / n_dofs)),
            "l2": float(math.sqrt(sq)),
            "scale_S_F": self.S_F,
            "finite": finite,
            "n_dofs": n_dofs,
        }

    @ti.kernel
    def _assemble_frozen(self, H: ti.template(), s_f: ti.f64, c: ti.f64):
        """``m = c H``, ``b = c H - S_F``; ``_red = [max m, min H, #nonfinite H]``."""
        self._red[0] = -_FINITE_BIG
        self._red[1] = _FINITE_BIG
        self._red[2] = 0.0
        for d in range(self.ndof):
            h = H[d]
            m = c * h
            self._m[d] = m
            self._b[d] = m - s_f
            ti.atomic_max(self._red[0], m)
            ti.atomic_min(self._red[1], h)
            if not finite_as(h, H.dtype):
                ti.atomic_add(self._red[2], 1.0)

    @ti.kernel
    def _mass_mul(self, y: ti.template(), m: ti.template(), x: ti.template()):
        for d in range(self.ndof):
            y[d] = m[d] * x[d]

    def _apply_frozen_A(self, y, x) -> None:
        """``y = diag(2(1-kappa)H) x + K_F x`` at the assembled frozen drive."""
        self._mass_mul(y, self._m, x)
        self._apply_K_add(y, x)

    def frozen_system(self) -> dict:
        """Assemble ``(m, b)`` from the current ``H``; return the majorizer record."""
        self._assemble_frozen(self.H, self.S_F, 2.0 * self.one_minus_kappa)
        mass_max = float(self._red[0])
        h_min = float(self._red[1])
        nonfinite = float(self._red[2])
        mass_max, below = self._over_ranks("max", mass_max, -h_min)
        h_min = -below
        nonfinite = int(self._over_ranks("sum", nonfinite)[0])
        k_bound = float(self.operator.row_sum_bound())
        return {
            "kind": "L_safe = max(2(1-kappa)H) + row_sum_bound(K_F) (Gershgorin bound of "
            "diag(2(1-kappa)H) + K_F)",
            "L_safe": mass_max + k_bound,
            "mass_max": mass_max,
            "K_row_sum_bound": k_bound,
            "H_min": h_min,
            "H_nonfinite": nonfinite,
        }

    def solve_frozen(
        self,
        *,
        anchor,
        lower,
        upper,
        max_iterations: int,
        certificate_tol: float,
        tol_max: float,
        tol_rms: float,
        check_interval: int = 10,
    ) -> tuple[dict, np.ndarray | None]:
        """Restarted FISTA on the frozen quadratic at the current ``H``, from ``clip(anchor)``.

        Success needs FISTA's certificate AND a natural-map re-measure; ``phi`` is
        not touched -- the caller installs the returned ``phi_next``.
        """
        apps0 = int(self._work["operator_applications"])
        lower, upper, anchor = self._agreed(
            "the bounds and tolerances",
            lambda: tuple(
                self._host(values, what)
                for values, what in ((lower, "lower"), (upper, "upper"), (anchor, "anchor"))
            ),
            same=(max_iterations, certificate_tol, tol_max, tol_rms, check_interval),
        )
        phi0 = np.clip(anchor, lower, upper)
        rec: dict[str, Any] = {
            "solver": "tisolvers.damage.FISTASolver (adaptive gradient restart, fresh momentum)",
            "channel": self.name,
            "lower_bound": "caller-supplied (the committed anchor, never an iterate)",
            "certificate": {
                "natural_map_max_tol": float(tol_max),
                "natural_map_rms_tol": float(tol_rms),
                "fista_inf_certificate_tol": float(certificate_tol),
                "scale_S_F": self.S_F,
            },
            "n_dofs": self.coverage.n_active,
        }
        self._upload(self.lb, lower)
        self._upload(self.ub, upper)
        self._upload(self._x, phi0)
        maj = self.frozen_system()
        rec["majorizer"] = maj

        def _finish(status, passed, phi_next):
            rec["status"] = status
            rec["passed"] = bool(passed)
            rec["operator_applications"] = int(self._work["operator_applications"]) - apps0
            return rec, phi_next

        if maj["H_nonfinite"] or maj["H_min"] < 0.0:
            # A negative drive makes A indefinite; the quadratic is not the law.
            return _finish("fiber_phase_invalid_drive", False, None)
        self.residual(self._x, self.H, self.R)
        nm0 = self.natural_map(self._x, self.R)
        rec["initial_natural_map"] = {"max": nm0["max"], "rms": nm0["rms"], "finite": nm0["finite"]}
        fista = None
        if nm0["finite"] and nm0["max"] <= tol_max and nm0["rms"] <= tol_rms:
            status = "converged_initial"
        else:
            if not maj["L_safe"] > 0.0:
                return _finish("fiber_phase_degenerate_majorizer", False, None)
            fista = self._fista.solve(
                self._x,
                self.lb,
                ub_field=self.ub,
                lipschitz=float(maj["L_safe"]),
                max_iter=int(max_iterations),
                tol=1.0e-300,
                certificate_scale=self.S_F,
                certificate_tol=float(certificate_tol),
                stop_units="gradient",
                adaptive_restart=True,
                verbose=0,
                check_interval=int(check_interval),
            )
            self._work["fista_solves"] += 1
            self._work["fista_iterations"] += int(fista.get("iterations") or 0)
            status = "converged" if fista.get("converged") else "fista_not_certified"
        self.residual(self._x, self.H, self.R)
        nm = self.natural_map(self._x, self.R)
        phi_next = self._download(self._x)
        passed = bool(
            nm["finite"]
            and nm["max"] <= tol_max
            and nm["rms"] <= tol_rms
            and (fista is None or bool(fista.get("converged")))
            and np.all(np.isfinite(phi_next))  # the same on every rank: ``finite`` covers phi
        )
        if status == "converged" and not passed:
            status = "certificate_remeasure_failed"
        rec["final_natural_map"] = {"max": nm["max"], "rms": nm["rms"], "finite": nm["finite"]}
        if fista is not None:
            rec["fista"] = {
                k: fista.get(k)
                for k in (
                    "converged",
                    "iterations",
                    "stop_reason",
                    "n_restarts",
                    "projected_residual_inf",
                    "projected_residual_rms",
                    "n_free",
                    "n_lower_active",
                    "n_upper_active",
                )
            }
        counts = self._over_ranks(
            "sum",
            *(
                np.count_nonzero(v)
                for v in (phi_next <= lower, phi_next >= upper, phi_next > anchor)
            ),
        )
        names = ("at_lower", "at_upper", "released_from_anchor")
        rec["bound_activity"] = {name: int(c) for name, c in zip(names, counts, strict=True)}
        return _finish(status, passed, phi_next if passed else None)

    @ti.kernel
    def _drive_mul(self, y: ti.template(), H: ti.template(), x: ti.template(), c: ti.f64):
        for d in range(self.ndof):
            y[d] = c * H[d] * x[d]

    def apply_D(self, out_compact, v_compact) -> None:
        """``out = 2(1-kappa) H v + K_F v`` (compact, live ``H``)."""
        self._drive_mul(out_compact, self.H, v_compact, 2.0 * self.one_minus_kappa)
        self._apply_K_add(out_compact, v_compact)
        self._work["D_applications"] += 1

    def apply_D_full(self, out_full, v_full) -> None:
        """Lattice twin of :meth:`apply_D`: gather, apply, scatter (0 outside)."""
        self.gather(self._s1, v_full)
        self.apply_D(self._s3, self._s1)
        self.scatter(out_full, self._s3)

    @ti.kernel
    def _mass_peak(self, H: ti.template(), c: ti.f64):
        self._red[3] = 0.0
        for d in range(self.ndof):
            ti.atomic_max(self._red[3], ti.abs(c * H[d]))

    @ti.kernel
    def _mass_tilde_k(self, H: ti.template(), c: ti.f64, floor: ti.f64):
        for d in range(self.ndof):
            self.mass_tilde[d] = ti.max(ti.abs(c * H[d]), floor)

    def _apply_P(self, out, v) -> None:
        """``out = m~ v + K_F v`` -- SPD by construction (``m~ > 0``, ``K_F`` PSD)."""
        self._mass_mul(out, self.mass_tilde, v)
        self._apply_K_add(out, v)

    def refresh_precond(self) -> dict:
        """Rebuild ``m~ = max(|2(1-kappa)H|, floor)`` and ``P_F^-1``; the scaled lower edge is 1."""
        if self.slab is not None:
            raise NotImplementedError("the Chebyshev inverse is not available on x slabs")
        c = 2.0 * self.one_minus_kappa
        self._mass_peak(self.H, c)
        peak = float(self._red[3])
        floor = self.precond_relative_floor * max(peak, self.S_F)
        self._mass_tilde_k(self.H, c, floor)
        self._inverse.assemble(lower_edge=1.0)
        self.window = self._inverse.window_report()
        self._work["precond_refreshes"] += 1
        cheb = self._inverse._chebyshev
        n_free = int(np.count_nonzero(self.mask.to_numpy()))
        return {
            "mass_peak": peak,
            "relative_floor": self.precond_relative_floor,
            "floor": floor,
            "degree": self.precond_degree,
            "lambda_max": self.window["lambda_max"],
            "beta": self.window["beta"],
            "alpha": self.window["alpha"],
            "checkerboard_ratio": self.window["checkerboard_ratio"],
            "free_set_empty": bool(self.window.get("free_set_empty", False)),
            "estimate_method": cheb.estimate_method,
            "estimate_steps": int(cheb.estimate_steps),
            "lower_edge": 1.0,
            "n_dofs": self.ndof,
            "n_free": n_free,
        }

    @property
    def precond(self) -> _FullLatticePreconditioner:
        """``P_F^-1`` on the FULL lattice (``.apply(z_full, r_full)``, ``.applications``)."""
        if self._precond is None:
            raise NotImplementedError("the Chebyshev inverse is not available on x slabs")
        return self._precond

    def dof_map_sha256(self) -> str:
        return hashlib.sha256(self.dof_to_flat.astype(np.int64).tobytes()).hexdigest()

    def describe(self) -> dict:
        return {
            "name": self.name,
            "mat_id": self.mat_id,
            "runtime_phase_id": self.runtime_phase_id,
            "axis": list(self.axis) if isinstance(self.axis, tuple) else self.axis,
            "law": "quadratic AT1 (c_alpha=8/3, single_surface, penalty-free)",
            "G_F": self.G_F,
            "ell_F": self.ell_F,
            "ell_over_h": list(self.ell_over_h),
            "S_F": self.S_F,
            "q_F": self.q_F,
            "H_c": self.H_c,
            "kappa": self.kappa,
            "upper_cap": self.upper_cap,
            "coverage": self.coverage.as_dict(),
            "n_dofs": self.coverage.n_active,
            # The hash covers the map of the whole grid, which no rank holds on x slabs.
            "dof_map_sha256": None if self.slab is not None else self.dof_map_sha256(),
            "operator": "compact_fd_neumann (arithmetic support mean, active-only periodic wraps)",
            "mu_F": 0.0,
        }

    def work(self) -> dict:
        out = dict(self._work)
        out["precond_applications"] = 0 if self._precond is None else self._precond.applications
        return out
