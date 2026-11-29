"""Quadratic-AT1 rupture field ``phi_F`` of one fiber family on its compact pure-voxel dofs.

Entry point: ``FiberModalChannel``; dofs follow ``build_compact_fd_neumann`` (sorted C-order).
``R_F = S_F - 2(1-kappa)(1-phi) H + K_F phi`` with ``S_F = G_F/(c_alpha ell_F)``,
``q_F = 2 G_F ell_F/c_alpha``, ``c_alpha = 8/3``; frozen ``A = diag(2(1-kappa)H) + K_F``.
Assembly only (INV-IMP-4): FISTA and the Chebyshev inverse come from ``tisolvers``.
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
from tisolvers.utils.snode_trees import finalize_tree

__all__ = ["C_ALPHA_AT1", "FiberModalChannel"]

#: Quadratic AT1 normalisation, ``c_alpha = 4 int_0^1 sqrt(alpha) = 8/3``.
C_ALPHA_AT1 = 8.0 / 3.0
#: ``|n| < BIG`` is the finite test in the reductions (NaN fails every compare).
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
    ) -> None:
        self.name = str(name)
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
        if not bool(act.any()):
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

        try:
            self.operator = build_compact_fd_neumann(
                act,
                spacing=sp,
                periodic=(True, True, True),
                q=self.q_F,
                isolated_voxels=self.isolated_voxels,
                dtype=dtype,
            )
        except ValueError as exc:
            raise ValueError(f"fiber channel {self.name!r}: {exc}") from exc
        self.coverage = self.operator.coverage
        self.ndof = int(self.operator.ndof)
        self.dof_to_flat = np.flatnonzero(act.reshape(-1)).astype(np.int64)
        self.voxel_to_dof = self.operator.voxel_to_dof
        self._dof_to_flat_dev = self.operator.dof_to_flat

        n = self.ndof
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
        self._fista = FISTASolver(
            Layout(ndim=1, dims=(n,), kind="scalar"), dtype=dtype, name=f"{self.name}_fista"
        )
        self._fista.finalize()
        self._fista.set_rhs(self._b)
        self._fista.set_operator(self._apply_frozen_A)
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
        self.window = None

        ijk = np.stack(np.unravel_index(self.dof_to_flat, self.dims), axis=0)
        corner = 1.0 - 2.0 * (ijk.sum(axis=0) % 2)
        self.corner.from_numpy(corner.astype(self._np_dtype))
        zeros = np.zeros(n, dtype=self._np_dtype)
        self.H.from_numpy(zeros)
        self.lb.from_numpy(zeros)
        self.ub.from_numpy(np.full(n, upper_cap, dtype=self._np_dtype))
        self.mass_tilde.from_numpy(np.ones(n, dtype=self._np_dtype))
        self.load_free_mask(zeros)
        self.install(zeros)

        self._work = {
            "residual_evaluations": 0,
            "natural_map_evaluations": 0,
            "fista_solves": 0,
            "fista_iterations": 0,
            "operator_applications": 0,
            "precond_refreshes": 0,
            "D_applications": 0,
        }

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

    def install(self, phi_np) -> None:
        """Upload the compact state into ``phi`` and scatter it into ``phi_full``."""
        self.phi.from_numpy(self._host(phi_np, "phi").astype(self._np_dtype, copy=False))
        self.scatter(self.phi_full, self.phi)

    def phi_numpy(self) -> np.ndarray:
        return np.asarray(self.phi.to_numpy(), dtype=np.float64)

    def load_free_mask(self, mask_np) -> None:
        """Compact 0/1 free mask -> ``mask`` and ``mask_full`` (0 outside the union)."""
        m = self._host(mask_np, "free mask")
        if not np.all((m == 0.0) | (m == 1.0)):
            raise ValueError(f"fiber channel {self.name!r}: the free mask must be 0/1")
        self.mask.from_numpy(m.astype(self._np_dtype, copy=False))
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
        return np.asarray(self.R.to_numpy(), dtype=np.float64)

    @ti.kernel
    def _natural_map_k(
        self,
        phi: ti.template(),
        R: ti.template(),
        lower: ti.template(),
        upper: ti.template(),
        inv_scale: ti.f64,
    ):
        self._red[0] = 0.0
        self._red[1] = 0.0
        self._red[2] = 0.0
        for d in range(self.ndof):
            trial = phi[d] - R[d] * inv_scale
            nm = phi[d] - ti.min(ti.max(trial, lower[d]), upper[d])
            ti.atomic_max(self._red[0], ti.abs(nm))
            ti.atomic_add(self._red[1], nm * nm)
            if not (ti.abs(nm) < _FINITE_BIG):
                ti.atomic_add(self._red[2], 1.0)

    def natural_map(self, phi_field=None, R_field=None, lower_np=None, upper_np=None) -> dict:
        """Max/rms of ``N = phi - clip(phi - R/S_F, lb, ub)``; ``R_field`` is read as given."""
        phi_field = self.phi if phi_field is None else phi_field
        R_field = self.R if R_field is None else R_field
        if lower_np is not None:
            self.lb.from_numpy(self._host(lower_np, "lower").astype(self._np_dtype, copy=False))
        if upper_np is not None:
            self.ub.from_numpy(self._host(upper_np, "upper").astype(self._np_dtype, copy=False))
        self._natural_map_k(phi_field, R_field, self.lb, self.ub, 1.0 / self.S_F)
        self._work["natural_map_evaluations"] += 1
        sq = float(self._red[1])
        return {
            "max": float(self._red[0]),
            "rms": float(math.sqrt(sq / self.ndof)),
            "l2": float(math.sqrt(sq)),
            "scale_S_F": self.S_F,
            "finite": float(self._red[2]) == 0.0,
            "n_dofs": self.ndof,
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
            if not (ti.abs(h) < _FINITE_BIG):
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
        nonfinite = int(float(self._red[2]))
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
        lower = self._host(lower, "lower")
        upper = self._host(upper, "upper")
        anchor = self._host(anchor, "anchor")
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
            "n_dofs": self.ndof,
        }
        self.lb.from_numpy(lower.astype(self._np_dtype, copy=False))
        self.ub.from_numpy(upper.astype(self._np_dtype, copy=False))
        self._x.from_numpy(phi0.astype(self._np_dtype, copy=False))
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
        phi_next = np.asarray(self._x.to_numpy(), dtype=np.float64)
        passed = bool(
            nm["finite"]
            and nm["max"] <= tol_max
            and nm["rms"] <= tol_rms
            and (fista is None or bool(fista.get("converged")))
            and np.all(np.isfinite(phi_next))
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
        rec["bound_activity"] = {
            "at_lower": int(np.count_nonzero(phi_next <= lower)),
            "at_upper": int(np.count_nonzero(phi_next >= upper)),
            "released_from_anchor": int(np.count_nonzero(phi_next > anchor)),
        }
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
            "n_dofs": self.ndof,
            "dof_map_sha256": self.dof_map_sha256(),
            "operator": "compact_fd_neumann (arithmetic support mean, active-only periodic wraps)",
            "mu_F": 0.0,
        }

    def work(self) -> dict:
        out = dict(self._work)
        out["precond_applications"] = int(self._precond.applications)
        return out
