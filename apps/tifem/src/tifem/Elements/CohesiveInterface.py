"""3-D cohesive interface element bonding two solid faces: ``CohesiveInterface``.

Nodes 0..nface-1 are the bottom face, nface..2*nface-1 the top face (paired one-to-one),
3 DOF/node; the opening is delta = x_top - x_bot. The local frame and surface Jacobian
use the current midsurface (X + U), so rigid rotations give no traction. A
``ticonstit.Cohesive.CohesiveLaw`` is called inline in the force/stiffness kernels, with the
law's own parameters or, when ``point_params`` is given, with one parameter set per element.

The tangent is kept in one of two forms, chosen at construction (``tangent=``):
``"assembled"`` (default) stores the dense element matrix ``Ktangent``; ``"matrix_free"``
stores one weighted 3x3 modulus per Gauss point and applies ``sum_gp N_a (D_gp (N_b u_b))``.
Independently, ``tangent_variant=`` chooses the modulus: ``"symmetric"`` (default) keeps the
symmetric part of the law's derivative, ``"exact"`` the derivative itself. The two differ in
mixed mode while the damage grows, where the derivative is not symmetric.
"""

import numpy as np
import taichi as ti

from ticonstit.Cohesive import (
    CohesiveInput,
    dissipation_point_problem,
    require_incremental_dissipation,
)


@ti.data_oriented
class CohesiveInterface:
    """Full-3-D cohesive interface element (2*nface nodes, 3 DOF/node)."""

    TANGENT_FORMS = ("assembled", "matrix_free")
    TANGENT_VARIANTS = ("symmetric", "exact")

    def __init__(
        self,
        n_elements,
        face=None,
        law=None,
        rule=None,
        dtype=ti.f64,
        tangent="assembled",
        point_params=None,
        tangent_variant="symmetric",
    ):
        """Build the element over ``n_elements`` cohesive elements.

        Args:
            face: face provider (``FaceQuad8`` / ``FaceQuad4``); defaults to
                ``FaceQuad8(rule="newton_cotes")``, since nodal integration avoids the serendipity
                traction oscillation.
            law: ticonstit ``CohesiveLaw``; its ``@ti.func update`` is inlined in the kernels.
            rule: quadrature rule for the default face only; ignored when ``face`` is given.
            tangent: ``"assembled"`` allocates the dense ``Ktangent``
                (``(6*nface)**2`` scalars per element). ``"matrix_free"`` allocates
                ``tangent_gp`` instead (``9*nGP`` scalars per element); ``Ktangent`` and
                ``Calc_Element_Stiffness_Cohesive`` are then unavailable and raise.
            point_params: ``None`` (default) runs every element with the law's parameters.
                An ``(n_elements, len(law.POINT_PARAMS))`` array gives each element its own
                parameter set, in the law's ``POINT_PARAMS`` order; the force, tangent and
                secant passes then call ``law.update_at`` / ``law.secant_stiffness_at``.
                Every element is then evaluated with its own row, so the law's own parameters
                are not read.
            tangent_variant: ``"symmetric"`` stores ``(D + D^T) / 2`` of the point modulus,
                ``"exact"`` stores ``D``, the derivative of the traction with the opening. Only
                a solver that takes an unsymmetric matrix may use ``"exact"``. Both leave out
                the change of the midsurface frame and area with the displacement. The secant
                moduli of the preconditioners are symmetric either way.
        """
        if tangent not in self.TANGENT_FORMS:
            raise ValueError(
                f"CohesiveInterface tangent must be one of {self.TANGENT_FORMS}; got {tangent!r}."
            )
        if tangent_variant not in self.TANGENT_VARIANTS:
            raise ValueError(
                f"CohesiveInterface tangent_variant must be one of {self.TANGENT_VARIANTS}; got "
                f"{tangent_variant!r}."
            )
        if face is None:
            # Deferred import: default face provider.
            from tifem.Ref_elements.face_elements import FaceQuad8

            face = FaceQuad8(rule=(rule if rule is not None else "newton_cotes"))

        if law is None:
            raise ValueError(
                "CohesiveInterface requires a cohesive law object (ticonstit "
                "CohesiveLaw); none was supplied."
            )

        self.n_elements = int(n_elements)
        self.face = face
        self.law = law
        self.dtype = dtype
        self.matrix_free_tangent = tangent == "matrix_free"
        # Read by ti.static in the tangent kernels: fixed before the first tangent.
        self.symmetric_tangent = tangent_variant == "symmetric"

        self.nface = int(face.nverts)
        self.nnodes = 2 * self.nface
        self.ndof = 3
        self.nGP = int(face.nGP)
        self.n_eldof = self.nnodes * self.ndof

        N_qp = np.zeros((self.nGP, self.nface), dtype=np.float64)
        dN_qp = np.zeros((self.nGP, self.nface, 2), dtype=np.float64)
        gp_w = np.asarray(face.GP_weights, dtype=np.float64).reshape(self.nGP)
        for g, (xi, eta) in enumerate(face.GP_coords):
            N_qp[g, :] = np.asarray(face.ShapeFunction(xi, eta)).reshape(self.nface)
            dN_qp[g, :, :] = np.asarray(face.get_dN(xi, eta)).reshape(self.nface, 2)

        self.N_qp = ti.field(dtype=dtype, shape=(self.nGP, self.nface))
        self.dN_qp = ti.field(dtype=dtype, shape=(self.nGP, self.nface, 2))
        self.gp_w = ti.field(dtype=dtype, shape=(self.nGP,))
        self.N_qp.from_numpy(N_qp)
        self.dN_qp.from_numpy(dN_qp)
        self.gp_w.from_numpy(gp_w)

        # Committed (accepted-step) history, read by the force and tangent passes.
        self.max_delta = ti.field(dtype=dtype, shape=(self.n_elements, self.nGP))
        self.damage = ti.field(dtype=dtype, shape=(self.n_elements, self.nGP))
        # Trial history staged by the force pass, so line-search / JVP residual probes stay
        # idempotent; promoted only on an accepted step. see lesson L001
        self.max_delta_new = ti.field(dtype=dtype, shape=(self.n_elements, self.nGP))
        self.damage_new = ti.field(dtype=dtype, shape=(self.n_elements, self.nGP))
        # Local normal opening and shear magnitude at the last commit: the step-start opening
        # of the viscous dissipation. Staged and promoted with the damage.
        self.opening_n = ti.field(dtype=dtype, shape=(self.n_elements, self.nGP))
        self.opening_s = ti.field(dtype=dtype, shape=(self.n_elements, self.nGP))
        self.opening_n_new = ti.field(dtype=dtype, shape=(self.n_elements, self.nGP))
        self.opening_s_new = ti.field(dtype=dtype, shape=(self.n_elements, self.nGP))

        self.f_elem = ti.Vector.field(3, dtype=dtype, shape=(self.n_elements, self.nnodes))

        # Exactly one tangent store exists; the other is None.
        self._Ktangent = None
        self.tangent_gp = None
        if self.matrix_free_tangent:
            # Global-frame modulus times (quadrature weight * surface Jacobian).
            self.tangent_gp = ti.Matrix.field(3, 3, dtype=dtype, shape=(self.n_elements, self.nGP))
        else:
            self._Ktangent = ti.field(
                dtype=dtype, shape=(self.n_elements, self.n_eldof, self.n_eldof)
            )

        # Weighted secant moduli per Gauss point, filled on request for preconditioners.
        self.secant_gp = ti.Matrix.field(3, 3, dtype=dtype, shape=(self.n_elements, self.nGP))

        self.connectivity = ti.field(dtype=ti.i32, shape=(self.n_elements, self.nnodes))

        # Per-element law parameters, or None for the law's own (the kernels branch statically).
        self.law_params = None
        # Rows each named parameter region sets, for messages; filled by the component factory.
        self.region_param_rows = {}
        self.regional = point_params is not None
        names = tuple(getattr(law, "POINT_PARAMS", ()))
        self._bk_eta_column = names.index("bk_eta") if "bk_eta" in names else 0
        if self.regional:
            table = np.asarray(point_params, dtype=np.float64)
            if not names or table.shape != (self.n_elements, len(names)):
                raise ValueError(
                    f"CohesiveInterface point_params must have shape ({self.n_elements}, "
                    f"{len(names)}) (one row per element in the order {names} of the law); "
                    f"got {table.shape}."
                )
            if not np.isfinite(table).all() or (table <= 0.0).any():
                raise ValueError("CohesiveInterface point_params must be positive and finite.")
            self.law_params = ti.Vector.field(len(names), dtype=dtype, shape=self.n_elements)
            self.law_params.from_numpy(table.astype(np.float32 if dtype == ti.f32 else np.float64))

        self.max_delta.fill(0.0)
        self.damage.fill(0.0)
        self.max_delta_new.fill(0.0)
        self.damage_new.fill(0.0)
        for opening in (self.opening_n, self.opening_s, self.opening_n_new, self.opening_s_new):
            opening.fill(0.0)
        self.f_elem.fill(0.0)
        if self.matrix_free_tangent:
            self.tangent_gp.fill(0.0)
        else:
            self._Ktangent.fill(0.0)

    @property
    def Ktangent(self):
        """Dense element tangent ``(n_elements, n_eldof, n_eldof)``; assembled form only."""
        if self._Ktangent is None:
            raise RuntimeError(
                "CohesiveInterface was built with tangent='matrix_free': the dense element "
                "matrix Ktangent is not stored, so it cannot be read or assembled "
                "(Calc_Element_Stiffness_Cohesive). Use Calc_Tangent_Points_Cohesive, "
                "tangent_matvec_accumulate and tangent_diag_accumulate, or build the element "
                "with tangent='assembled'."
            )
        return self._Ktangent

    def set_connectivity(self, connectivity_array):
        """Load connectivity (n_elements, 2*nface): bottom-face nodes, then the paired top-face nodes."""
        conn = np.asarray(connectivity_array, dtype=np.int32)
        if conn.ndim != 2:
            raise ValueError(
                f"Connectivity array must be 2-D with shape "
                f"({self.n_elements}, {self.nnodes}); got ndim={conn.ndim}, "
                f"shape={conn.shape}."
            )
        if conn.shape[0] != self.n_elements or conn.shape[1] != self.nnodes:
            raise ValueError(
                f"Connectivity array has invalid shape {conn.shape}; expected "
                f"({self.n_elements}, {self.nnodes})."
            )
        if (conn < 0).any():
            raise ValueError(
                "Connectivity array contains negative node indices, which are invalid."
            )
        self.connectivity.from_numpy(conn)

    def seed_failed(self, elements):
        """Start the listed elements fully failed (a pre-existing crack): ``seed_damage(.., 1)``.

        A point with ``damage = 1`` carries no shear and no tension at any opening and keeps
        the normal penalty in compression, with or without viscosity.
        """
        self.seed_damage(elements, 1.0)

    def seed_damage(self, elements, value):
        """Start the listed elements with ``damage = value`` at every Gauss point.

        ``value`` lies in [0, 1]; it is written to the committed and the trial history of
        ``elements`` (row indices). Damage is the law's state and never decreases, so the
        point starts on the secant ``(1 - value) K`` and damages further only where the
        opening's own damage exceeds ``value``; compression keeps the undamaged normal
        penalty. ``max_delta`` is an output only and is left as it is. The other elements keep
        their committed history and whatever trial update is staged for them.
        """
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"seed_damage value must lie in [0, 1]; got {value!r}.")
        rows = np.unique(np.asarray(elements, dtype=np.int64).reshape(-1))
        if rows.size == 0:
            return
        if rows[0] < 0 or rows[-1] >= self.n_elements:
            raise ValueError(
                f"seed_damage element indices must lie in [0, {self.n_elements}); got "
                f"min={int(rows[0])}, max={int(rows[-1])}."
            )
        for history in (self.damage, self.damage_new):
            values = history.to_numpy()
            values[rows, :] = value
            history.from_numpy(values)

    def exceeds_damage_fraction(self, X, U, dt, limit):
        """Check loss of remaining stiffness at the candidate displacement before commit."""
        # Line search can leave a different trial staged. Use the same evaluation as commit.
        self._force_pass1(X, U, dt)
        old = self.damage.to_numpy()
        trial = self.damage_new.to_numpy()
        # Avoid division by zero and spurious cuts on the last bit before saturation.
        return bool(np.any(trial - old > limit * (1.0 - old) + np.finfo(old.dtype).eps))

    @ti.kernel
    def _driven_damage_kernel(self, X: ti.template(), U: ti.template(), dt: ti.f64):
        for elem, gp in ti.ndrange(self.n_elements, self.nGP):
            delta_local, _, _ = self._midsurface_kinematics(X, U, elem, gp)
            delta_s = ti.sqrt(delta_local[1] * delta_local[1] + delta_local[2] * delta_local[2])
            trial = CohesiveInput(
                delta_n=delta_local[0],
                delta_s=delta_s,
                delta_max_in=self.max_delta[elem, gp],
                damage_in=self.damage[elem, gp],
                dt=dt,
                eta=ti.f64(0.0),
            )
            start = CohesiveInput(
                delta_n=self.opening_n[elem, gp],
                delta_s=self.opening_s[elem, gp],
                delta_max_in=self.max_delta[elem, gp],
                damage_in=self.damage[elem, gp],
                dt=dt,
                eta=ti.f64(0.0),
            )
            # d_0 + w h_1 less d_0 + w h_0: the damage the opening change drives, without the
            # relaxation of the lag the start opening already had.
            driven = (
                self._law_update(trial, elem).damage_out - self._law_update(start, elem).damage_out
            )
            self._driven[elem, gp] = ti.max(driven, ti.cast(ti.f64(0.0), self.dtype))

    def driven_damage(self, X, U, dt):
        """Per point ``w max(h_1 - h_0, 0)`` at ``U`` from the committed history, on the host.

        ``h_1`` and ``h_0`` are the leads of the rate-independent target over the committed
        damage at the opening of ``U`` and at the committed opening, ``w = dt / (eta + dt)``
        (1 without viscosity). Relaxation of a lagging or failed point is excluded.
        """
        if getattr(self, "_driven", None) is None:
            self._driven = ti.field(dtype=self.dtype, shape=(self.n_elements, self.nGP))
        self._driven_damage_kernel(X, U, float(dt))
        return np.asarray(self._driven.to_numpy(), dtype=np.float64)

    def require_dissipation(self):
        """Raise unless the law provides the incremental dissipation at every element.

        The law's own parameters are checked by ``require_incremental_dissipation``. Rows with
        their own parameters (``mesh.cohesive_regions``) are checked when resolved only as
        traction-law parameters, and one with ``bk_eta <= 0.5`` and unequal toughnesses has no
        dissipation gradient at pure mode I even when the law's own set has one. The
        ``NotImplementedError`` names the regions of the offending rows
        (``region_param_rows``), or the rows if they belong to no named region.
        """
        require_incremental_dissipation(self.law)
        if not self.regional:
            return
        names = list(self.law.POINT_PARAMS)
        table = np.asarray(self.law_params.to_numpy(), dtype=np.float64)
        columns = [names.index(k) for k in ("G_Ic", "G_IIc", "bk_eta")]
        unique, inverse = np.unique(table[:, columns], axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        problems = []
        for k, (g1, g2, eta) in enumerate(unique):
            problem = dissipation_point_problem(self.law.law_kind, g1, g2, eta)
            if not problem:
                continue
            rows = np.flatnonzero(inverse == k)
            named = sorted(
                name
                for name, picked in self.region_param_rows.items()
                if np.isin(rows, picked).any()
            )
            where = (
                "mesh.cohesive_regions " + ", ".join(repr(n) for n in named)
                if named
                else f"interface element {int(rows[0])}"
                + (f" (and {rows.size - 1} more)" if rows.size > 1 else "")
            )
            problems.append(f"{where}: {problem}")
        if problems:
            raise NotImplementedError(
                "incremental dissipation: the resolved parameters of "
                + "; ".join(problems)
                + " The global cohesive card passes this check; a region's own parameters must too."
            )

    @ti.kernel
    def _energy_defect_kernel(
        self, X: ti.template(), U: ti.template(), dt: ti.f64, out: ti.template()
    ):
        defect = ti.f64(0.0)
        booked = ti.f64(0.0)
        ti.loop_config(serialize=True)
        for elem in range(self.n_elements):
            for gp in range(self.nGP):
                delta_local, _, detJ = self._midsurface_kinematics(X, U, elem, gp)
                n1 = delta_local[0]
                s1 = ti.sqrt(delta_local[1] * delta_local[1] + delta_local[2] * delta_local[2])
                n0 = self.opening_n[elem, gp]
                s0 = self.opening_s[elem, gp]
                trial = CohesiveInput(
                    delta_n=n1,
                    delta_s=s1,
                    delta_max_in=self.max_delta[elem, gp],
                    damage_in=self.damage[elem, gp],
                    dt=dt,
                    eta=ti.f64(0.0),
                )
                # No elapsed time: the committed traction at the committed opening.
                start = CohesiveInput(
                    delta_n=n0,
                    delta_s=s0,
                    delta_max_in=self.max_delta[elem, gp],
                    damage_in=self.damage[elem, gp],
                    dt=ti.f64(0.0),
                    eta=ti.f64(0.0),
                )
                t1 = self._law_update(trial, elem)
                t0 = self._law_update(start, elem)
                # Endpoint trapezoid of the traction work less the change of the secant store.
                cross = ti.f64(0.5) * (t0.T_n * n1 + t0.T_s * s1 - t1.T_n * n0 - t1.T_s * s0)
                m = self._law_dissipation(trial, elem, gp).m
                area = self.gp_w[gp] * detJ
                defect += area * (cross - m)
                booked += area * m
        out[0] = defect
        out[1] = booked

    def energy_defect(self, X, U, dt):
        """``(r, D)`` of the step from the committed history to ``U``, summed over the points.

        ``D`` is the law's booked dissipation and ``r`` is the endpoint trapezoid of the traction
        work less the change of the secant store less ``D``. Per point the first two terms are
        ``(T_0 . delta_1 - T_1 . delta_0) / 2``, with ``T_0`` the committed traction at the
        committed opening. Shear enters by magnitude and the current area weighs both ends.
        For quadratic bulk and contact stores, ``r`` is the step's whole energy imbalance
        ``W - dU - D``.

        ``r`` is a signed sum, so errors of opposite sign at different points cancel: a point
        crossing onset gives ``r < 0`` and one crossing failure ``r > 0``. It measures the balance
        of the step, not the error of the solution. The first call checks the law
        (``require_dissipation``).
        """
        if getattr(self, "_defect", None) is None:
            self.require_dissipation()
            self._defect = ti.field(dtype=ti.f64, shape=2)
        self._energy_defect_kernel(X, U, float(dt), self._defect)
        values = self._defect.to_numpy()
        return float(values[0]), float(values[1])

    def sync_trial_history(self):
        """Copy the committed history into the trial buffers.

        Called after the whole committed history is written from outside a force pass (a
        checkpoint load), so that promoting the staged trial keeps it.
        """
        self.max_delta_new.copy_from(self.max_delta)
        self.damage_new.copy_from(self.damage)
        self.opening_n_new.copy_from(self.opening_n)
        self.opening_s_new.copy_from(self.opening_s)

    @ti.func
    def _law_update(self, inp, elem):
        """The law's update at one point of ``elem``, with the element's parameters if any."""
        if ti.static(not self.regional):
            return self.law.update(inp)
        else:
            return self.law.update_at(inp, self.law_params[elem])

    @ti.func
    def _law_secant(self, damage, delta_n, floor, elem):
        """The law's secant stiffnesses at one point of ``elem`` (see ``_law_update``)."""
        if ti.static(not self.regional):
            return self.law.secant_stiffness(damage, delta_n, floor)
        else:
            return self.law.secant_stiffness_at(damage, delta_n, floor, self.law_params[elem])

    @ti.func
    def _coupling_is_bounded(self, elem):
        """Whether the normal-shear derivatives of the law stay bounded as the shear opening
        goes to zero.

        With ``e`` the ratio of shear to normal opening they go as ``e`` for the bilinear law
        and as ``e**(2 bk_eta - 1)`` for the Benzeggagh-Kenane law while that is the larger, so
        for ``bk_eta <= 0.5`` they do not vanish and below 0.5 grow without bound. There the
        exact tangent keeps the shear floor of the symmetric one: below it the opening is
        round-off, and so would be the direction of a very large coupling.
        """
        bounded = True
        if ti.static(getattr(self.law, "law_kind", "") == "bk"):
            if ti.static(self.regional):
                bk_eta = self.law_params[elem][self._bk_eta_column]
                bounded = bk_eta > ti.f64(0.5)
            else:
                bounded = self.law.bk_eta[None] > ti.f64(0.5)
        return bounded

    @ti.func
    def _midsurface_kinematics(self, X: ti.template(), U: ti.template(), elem, gp):
        """Current-config midsurface kinematics at one Gauss point.

        Returns ``(delta_local, R, detJ)``: the opening in the local frame (n, s1, s2), the
        rotation with rows ``[n; s1; s2]`` (``delta_local = R @ delta``), and ``|g1 x g2|``.
        The midsurface is the face average, so the frame is symmetric in the two faces.
        """
        x_mid = ti.Vector.zero(self.dtype, 3)
        g1 = ti.Vector.zero(self.dtype, 3)  # d x_mid / d xi
        g2 = ti.Vector.zero(self.dtype, 3)  # d x_mid / d eta
        delta = ti.Vector.zero(self.dtype, 3)  # x_top - x_bot
        for k in ti.static(range(self.nface)):
            nb = self.connectivity[elem, k]
            nt = self.connectivity[elem, self.nface + k]
            xb = X[nb] + U[nb]
            xt = X[nt] + U[nt]
            xm = 0.5 * (xb + xt)
            N = self.N_qp[gp, k]
            dNxi = self.dN_qp[gp, k, 0]
            dNeta = self.dN_qp[gp, k, 1]
            x_mid += N * xm
            g1 += dNxi * xm
            g2 += dNeta * xm
            delta += N * (xt - xb)

        # Current-config normal and surface Jacobian.
        cross = g1.cross(g2)
        detJ = cross.norm()
        normal = cross / (detJ + 1e-30)

        # Orthonormal in-plane axes: s1 along g1, s2 = n x s1.
        s1 = g1 / (g1.norm() + 1e-30)
        s2 = normal.cross(s1)

        R = ti.Matrix.zero(self.dtype, 3, 3)
        for c in ti.static(range(3)):
            R[0, c] = normal[c]
            R[1, c] = s1[c]
            R[2, c] = s2[c]

        delta_local = R @ delta
        return delta_local, R, detJ

    @ti.kernel
    def _force_pass1(self, X: ti.template(), U: ti.template(), dt: ti.f64):
        """Pass 1: per-element traction integration into ``f_elem`` (no atomics)."""
        for elem in range(self.n_elements):
            for a in ti.static(range(self.nnodes)):
                self.f_elem[elem, a] = ti.Vector.zero(self.dtype, 3)

            for gp in range(self.nGP):
                delta_local, R, detJ = self._midsurface_kinematics(X, U, elem, gp)
                delta_n = delta_local[0]
                delta_s1 = delta_local[1]
                delta_s2 = delta_local[2]
                delta_s = ti.sqrt(delta_s1 * delta_s1 + delta_s2 * delta_s2)

                # The law reads the committed history and its update goes to the trial buffers.
                inp = CohesiveInput(
                    delta_n=delta_n,
                    delta_s=delta_s,
                    delta_max_in=self.max_delta[elem, gp],
                    damage_in=self.damage[elem, gp],
                    dt=dt,
                    eta=0.0,
                )
                out = self._law_update(inp, elem)

                self.max_delta_new[elem, gp] = out.delta_max_out
                self.damage_new[elem, gp] = out.damage_out
                self.opening_n_new[elem, gp] = delta_n
                self.opening_s_new[elem, gp] = delta_s

                # Split the effective shear traction back onto s1, s2 along the shear direction.
                inv_ds = 1.0 / (delta_s + 1e-30)
                T_local = ti.Vector(
                    [
                        out.T_n,
                        out.T_s * delta_s1 * inv_ds,
                        out.T_s * delta_s2 * inv_ds,
                    ],
                    self.dtype,
                )
                T_global = R.transpose() @ T_local

                w = self.gp_w[gp] * detJ
                for k in ti.static(range(self.nface)):
                    Nk = self.N_qp[gp, k]
                    fk = Nk * T_global * w
                    # delta = x_top - x_bot: the top face gets +N T, the bottom face -N T.
                    self.f_elem[elem, k] += -fk
                    self.f_elem[elem, self.nface + k] += fk

    @ti.kernel
    def _force_pass2(self, Force: ti.template()):
        """Pass 2: atomic-scatter ``f_elem`` into the global force vector."""
        for elem in range(self.n_elements):
            for a in ti.static(range(self.nnodes)):
                node = self.connectivity[elem, a]
                for c in ti.static(range(3)):
                    ti.atomic_add(Force[node][c], self.f_elem[elem, a][c])

    @ti.kernel
    def _promote_history(self):
        """Promote the trial history into the committed history (accepted step)."""
        for elem, gp in ti.ndrange(self.n_elements, self.nGP):
            self.max_delta[elem, gp] = self.max_delta_new[elem, gp]
            self.damage[elem, gp] = self.damage_new[elem, gp]
            self.opening_n[elem, gp] = self.opening_n_new[elem, gp]
            self.opening_s[elem, gp] = self.opening_s_new[elem, gp]

    def Calc_Inner_Force_Cohesive(self, X, U, Force, dt=0.0, commit=True):
        """Compute and scatter cohesive internal forces into ``Force`` (``+=``; caller zeroes it).

        ``commit=True`` promotes the staged trial history at once, for monotone direct drivers.
        The FE-operator residual passes ``commit=False`` so line-search and JVP probes are
        idempotent, and calls ``commit_history`` after a converged step. ``dt`` is the step's
        time increment; only a viscous law reads it, and ``dt = 0`` keeps its committed damage.
        see lesson L001
        """
        self._force_pass1(X, U, dt)
        self._force_pass2(Force)
        if commit:
            self._promote_history()

    # ------------------------------------------------------------------ dissipation

    @ti.func
    def _law_dissipation(self, inp, elem, gp):
        """The law's incremental dissipation at one point of ``elem`` (see ``_law_update``),
        from the committed opening of the point."""
        start_n = self.opening_n[elem, gp]
        start_s = self.opening_s[elem, gp]
        if ti.static(not self.regional):
            return self.law.dissipation(inp, start_n, start_s)
        else:
            return self.law.dissipation_at(inp, start_n, start_s, self.law_params[elem])

    @ti.kernel
    def held_dissipation(self, X: ti.template(), start: ti.template(), dt: ti.f64) -> ti.f64:
        """Integrate held-opening relaxation on the committed surface, including its area."""
        total = ti.f64(0.0)
        ti.loop_config(serialize=True)
        for elem in range(self.n_elements):
            for gp in range(self.nGP):
                gap, _, area = self._midsurface_kinematics(X, start, elem, gp)
                n = gap[0]
                s = ti.sqrt(gap[1] * gap[1] + gap[2] * gap[2])
                inp = CohesiveInput(
                    delta_n=n,
                    delta_s=s,
                    delta_max_in=self.max_delta[elem, gp],
                    damage_in=self.damage[elem, gp],
                    dt=dt,
                    eta=0.0,
                )
                # Relaxation depends only on the start opening and the attempted time.
                if ti.static(self.regional):
                    split = self.law.dissipation_split_at(inp, n, s, self.law_params[elem])
                    total += self.gp_w[gp] * area * split.relaxation.m
                else:
                    split = self.law.dissipation_split(inp, n, s)
                    total += self.gp_w[gp] * area * split.relaxation.m
        return total

    def _dissipation_buffers(self):
        if getattr(self, "_m_elem", None) is None:
            self._m_elem = ti.field(dtype=self.dtype, shape=(self.n_elements,))
            self._g_elem = ti.Vector.field(
                3, dtype=self.dtype, shape=(self.n_elements, self.nnodes)
            )

    @ti.kernel
    def _dissipation_pass1(self, X: ti.template(), U: ti.template(), dt_step: ti.f64):
        """Per element: ``m_elem = sum_gp w J m`` and its gradient by node (no atomics).

        With ``c = g1 x g2``, ``J = |c|``, ``n = c / J``, ``s1 = g1 / |g1|``, ``s2 = n x s1``
        (the frame of ``_midsurface_kinematics``) and ``delta_l = R delta``, the variation of
        ``J m`` is ``m dJ + J g_l . (R d delta + dR delta)``, ``g_l = (dm_dn, dm_ds s1 / s,
        dm_ds s2 / s)``. The frame term collects onto ``dg1`` and ``dg2``; ``g1``, ``g2`` take
        half of each top and bottom node (midsurface), ``delta`` takes ``+N`` top, ``-N``
        bottom.
        """
        for elem in range(self.n_elements):
            for a in ti.static(range(self.nnodes)):
                self._g_elem[elem, a] = ti.Vector.zero(self.dtype, 3)
            m_sum = ti.cast(0.0, self.dtype)
            for gp in range(self.nGP):
                g1 = ti.Vector.zero(self.dtype, 3)
                g2 = ti.Vector.zero(self.dtype, 3)
                delta = ti.Vector.zero(self.dtype, 3)
                for k in ti.static(range(self.nface)):
                    nb = self.connectivity[elem, k]
                    nt = self.connectivity[elem, self.nface + k]
                    xb = X[nb] + U[nb]
                    xt = X[nt] + U[nt]
                    xm = 0.5 * (xb + xt)
                    g1 += self.dN_qp[gp, k, 0] * xm
                    g2 += self.dN_qp[gp, k, 1] * xm
                    delta += self.N_qp[gp, k] * (xt - xb)
                c = g1.cross(g2)
                detJ = c.norm()
                n = c / (detJ + 1e-30)
                g1n = g1.norm()
                s1 = g1 / (g1n + 1e-30)
                s2 = n.cross(s1)
                d_n = n.dot(delta)
                d_s1 = s1.dot(delta)
                d_s2 = s2.dot(delta)
                d_s = ti.sqrt(d_s1 * d_s1 + d_s2 * d_s2)
                inp = CohesiveInput(
                    delta_n=d_n,
                    delta_s=d_s,
                    delta_max_in=self.max_delta[elem, gp],
                    damage_in=self.damage[elem, gp],
                    dt=dt_step,
                    eta=0.0,
                )
                r = self._law_dissipation(inp, elem, gp)
                if r.m != 0.0 or r.dm_dn != 0.0 or r.dm_ds != 0.0:
                    # Shear magnitude: the direction s_i / s, zero at s = 0 (as the traction
                    # split of the force pass); the law's dm_ds there is its s -> 0+ value.
                    inv_s = 1.0 / (d_s + 1e-30)
                    gl0 = r.dm_dn
                    gl1 = r.dm_ds * d_s1 * inv_s
                    gl2 = r.dm_ds * d_s2 * inv_s
                    g_delta = detJ * (gl0 * n + gl1 * s1 + gl2 * s2)  # J R^T g_l
                    # Frame rotation: a.dn + b.ds1 + e.ds2 with a = gl0 delta, ...
                    a_v = gl0 * delta
                    b_v = gl1 * delta
                    e_v = gl2 * delta
                    A_v = a_v + s1.cross(e_v)
                    B_v = b_v + e_v.cross(n)
                    P_v = (A_v - n * n.dot(A_v)) / (detJ + 1e-30)
                    Q_v = (B_v - s1 * s1.dot(B_v)) / (g1n + 1e-30)
                    # Coefficients of dg1, dg2: area term m dJ plus J times the frame term.
                    G1 = r.m * g2.cross(n) + detJ * (g2.cross(P_v) + Q_v)
                    G2 = r.m * n.cross(g1) + detJ * P_v.cross(g1)
                    w = self.gp_w[gp]
                    m_sum += w * detJ * r.m
                    for k in ti.static(range(self.nface)):
                        geo = 0.5 * (self.dN_qp[gp, k, 0] * G1 + self.dN_qp[gp, k, 1] * G2)
                        jump = self.N_qp[gp, k] * g_delta
                        self._g_elem[elem, k] += w * (geo - jump)
                        self._g_elem[elem, self.nface + k] += w * (geo + jump)
            self._m_elem[elem] = m_sum

    @ti.kernel
    def _dissipation_pass2(self, grad: ti.template(), M: ti.template()):
        """Scatter the element gradients into ``grad`` (``+=``) and sum ``M`` in element order."""
        for elem in range(self.n_elements):
            for a in ti.static(range(self.nnodes)):
                node = self.connectivity[elem, a]
                for c in ti.static(range(3)):
                    ti.atomic_add(grad[node][c], self._g_elem[elem, a][c])
        ti.loop_config(serialize=True)
        for elem in range(self.n_elements):
            M[None] += self._m_elem[elem]

    def dissipation_accumulate(self, X, U, grad, M, dt=0.0):
        """Add the interface's incremental dissipation from the committed history at ``U``,
        ``M += sum_gp w J m``, and its gradient ``dM/dU`` into ``grad`` (device only).

        ``m`` is the law's ``dissipation`` (``dissipation_at`` for a regional interface) of the
        point's current local opening from its committed damage: the trial increment from the
        last commit, integrated on the current area like the tractions. The gradient holds the
        area term, the rotation of the local frame and the jump term; at zero shear opening its
        shear part is zero. ``M`` is a 0-d field; ``grad`` a 3-vector nodal field. For viscous damage
        pass the same ``dt`` as for the residual and tangent.
        """
        self._dissipation_buffers()
        self._dissipation_pass1(X, U, float(dt))
        self._dissipation_pass2(grad, M)

    @ti.kernel
    def _area_kernel(self, X: ti.template(), out: ti.template()):
        ti.loop_config(serialize=True)
        for elem in range(self.n_elements):
            for gp in range(self.nGP):
                g1 = ti.Vector.zero(self.dtype, 3)
                g2 = ti.Vector.zero(self.dtype, 3)
                for k in ti.static(range(self.nface)):
                    xm = 0.5 * (
                        X[self.connectivity[elem, k]] + X[self.connectivity[elem, self.nface + k]]
                    )
                    g1 += self.dN_qp[gp, k, 0] * xm
                    g2 += self.dN_qp[gp, k, 1] * xm
                out[None] += self.gp_w[gp] * g1.cross(g2).norm()

    def reference_area(self, X):
        """Midsurface area of the interface in the positions ``X`` (host float, one read)."""
        out = ti.field(self.dtype, shape=())
        self._area_kernel(X, out)
        return float(out[None])

    @ti.kernel
    def _area_gp_kernel(self, X: ti.template(), out: ti.template()):
        for elem, gp in ti.ndrange(self.n_elements, self.nGP):
            g1 = ti.Vector.zero(self.dtype, 3)
            g2 = ti.Vector.zero(self.dtype, 3)
            for k in ti.static(range(self.nface)):
                xm = 0.5 * (
                    X[self.connectivity[elem, k]] + X[self.connectivity[elem, self.nface + k]]
                )
                g1 += self.dN_qp[gp, k, 0] * xm
                g2 += self.dN_qp[gp, k, 1] * xm
            out[elem, gp] = self.gp_w[gp] * g1.cross(g2).norm()

    def quadrature_areas(self, X):
        """Midsurface area carried by each quadrature point, ``(n_elements, nGP)`` on the host;
        their sum is :meth:`reference_area`."""
        out = ti.field(self.dtype, shape=(self.n_elements, self.nGP))
        self._area_gp_kernel(X, out)
        return np.asarray(out.to_numpy(), dtype=np.float64)

    def commit_history(self, X=None, U=None, dt=0.0):
        """Promote the trial history to the committed history on an accepted step.

        Pass both ``X`` and ``U`` to re-evaluate the trial history at the accepted displacement
        first, or neither to promote the last staged trial; passing one raises ``ValueError``.
        see lesson L002
        """
        if (X is None) != (U is None):
            raise ValueError(
                "commit_history requires either both X and U (re-evaluate the "
                "trial history at that accepted displacement before promoting) "
                "or neither (promote the already-staged trial history); got "
                "exactly one of X / U."
            )
        if X is not None:
            self._force_pass1(X, U, dt)
        self._promote_history()

    @ti.kernel
    def Calc_Element_Stiffness_Cohesive(self, X: ti.template(), U: ti.template(), dt: ti.f64):
        """Assemble the dense per-element cohesive tangent into ``Ktangent``.

        The law's 2x2 (n, s) tangent is embedded in a 3x3 (n, s1, s2) modulus along the shear
        direction m, rotated as D = R^T D_local R (its symmetric part unless the tangent
        variant is "exact"), then K[a,b] = sum_gp s_ab N_a N_b D detJ w, with s_ab = +1 for
        same-face and -1 for opposite-face node pairs. At delta_s = 0 the shear block falls back
        to (1-d) K_s; so it does below a small shear floor, which the exact variant lowers where the
        normal-shear coupling is bounded (``_coupling_is_bounded``).
        see lesson L003
        """
        for elem in range(self.n_elements):
            K_local = ti.Matrix.zero(self.dtype, self.n_eldof, self.n_eldof)

            for gp in range(self.nGP):
                delta_local, R, detJ = self._midsurface_kinematics(X, U, elem, gp)
                delta_n = delta_local[0]
                delta_s1 = delta_local[1]
                delta_s2 = delta_local[2]
                delta_s = ti.sqrt(delta_s1 * delta_s1 + delta_s2 * delta_s2)

                inp = CohesiveInput(
                    delta_n=delta_n,
                    delta_s=delta_s,
                    delta_max_in=self.max_delta[elem, gp],
                    damage_in=self.damage[elem, gp],
                    dt=dt,
                    eta=0.0,
                )
                out = self._law_update(inp, elem)

                # Shear-shear block: tangent dTs_ds along m, secant T_s/delta_s transverse to it.
                # At delta_s -> 0, m and the secant vanish and would leave the sliding DOFs
                # rank-deficient (issue #424), so fall back to the isotropic (1-d) K_s, which is the
                # delta_s -> 0+ limit; the n-s coupling vanishes there too.
                delta_ref = ti.sqrt(delta_n * delta_n + delta_s * delta_s)
                tol_ds = 1e-9 * delta_ref + 1e-30
                if ti.static(not self.symmetric_tangent):
                    if self._coupling_is_bounded(elem):
                        tol_ds = ti.f64(1e-30)

                D_local = ti.Matrix.zero(self.dtype, 3, 3)
                D_local[0, 0] = out.dTn_dn
                if delta_s > tol_ds:
                    inv_ds = 1.0 / delta_s
                    m1 = delta_s1 * inv_ds
                    m2 = delta_s2 * inv_ds
                    Ts_sec = out.T_s * inv_ds
                    D_local[0, 1] = out.dTn_ds * m1
                    D_local[0, 2] = out.dTn_ds * m2
                    D_local[1, 0] = out.dTs_dn * m1
                    D_local[2, 0] = out.dTs_dn * m2
                    ds_minus_sec = out.dTs_ds - Ts_sec
                    D_local[1, 1] = Ts_sec + ds_minus_sec * m1 * m1
                    D_local[1, 2] = ds_minus_sec * m1 * m2
                    D_local[2, 1] = ds_minus_sec * m2 * m1
                    D_local[2, 2] = Ts_sec + ds_minus_sec * m2 * m2
                else:
                    # Shear direction undefined: isotropic in-plane elastic secant (1-d) K_s.
                    D_local[1, 1] = out.dTs_ds
                    D_local[2, 2] = out.dTs_ds

                D = R.transpose() @ D_local @ R
                if ti.static(self.symmetric_tangent):
                    D = 0.5 * (D + D.transpose())

                w = self.gp_w[gp] * detJ

                # Node a -> face index ka, sign sa (+1 top, -1 bottom).
                for a in range(self.nnodes):
                    ka = a if a < self.nface else a - self.nface
                    sa = -1.0 if a < self.nface else 1.0
                    Na = self.N_qp[gp, ka]
                    for b in range(self.nnodes):
                        kb = b if b < self.nface else b - self.nface
                        sb = -1.0 if b < self.nface else 1.0
                        Nb = self.N_qp[gp, kb]
                        coef = sa * sb * Na * Nb * w
                        for ci in ti.static(range(3)):
                            for cj in ti.static(range(3)):
                                K_local[a * 3 + ci, b * 3 + cj] += coef * D[ci, cj]

            for i, j in ti.ndrange(self.n_eldof, self.n_eldof):
                self.Ktangent[elem, i, j] = K_local[i, j]

    @ti.func
    def _weighted_point_tangent(self, X: ti.template(), U: ti.template(), elem, gp, dt):
        """Global-frame modulus at one Gauss point, times ``gp_w * detJ``; its symmetric part
        unless the tangent variant is ``"exact"``.

        The same modulus as in ``Calc_Element_Stiffness_Cohesive`` (committed history,
        isotropic shear fallback at ``delta_s -> 0``); the two must stay in step.
        """
        delta_local, R, detJ = self._midsurface_kinematics(X, U, elem, gp)
        delta_n = delta_local[0]
        delta_s1 = delta_local[1]
        delta_s2 = delta_local[2]
        delta_s = ti.sqrt(delta_s1 * delta_s1 + delta_s2 * delta_s2)

        inp = CohesiveInput(
            delta_n=delta_n,
            delta_s=delta_s,
            delta_max_in=self.max_delta[elem, gp],
            damage_in=self.damage[elem, gp],
            dt=dt,
            eta=0.0,
        )
        out = self._law_update(inp, elem)

        delta_ref = ti.sqrt(delta_n * delta_n + delta_s * delta_s)
        tol_ds = 1e-9 * delta_ref + 1e-30
        if ti.static(not self.symmetric_tangent):
            if self._coupling_is_bounded(elem):
                tol_ds = ti.f64(1e-30)

        D_local = ti.Matrix.zero(self.dtype, 3, 3)
        D_local[0, 0] = out.dTn_dn
        if delta_s > tol_ds:
            inv_ds = 1.0 / delta_s
            m1 = delta_s1 * inv_ds
            m2 = delta_s2 * inv_ds
            Ts_sec = out.T_s * inv_ds
            D_local[0, 1] = out.dTn_ds * m1
            D_local[0, 2] = out.dTn_ds * m2
            D_local[1, 0] = out.dTs_dn * m1
            D_local[2, 0] = out.dTs_dn * m2
            ds_minus_sec = out.dTs_ds - Ts_sec
            D_local[1, 1] = Ts_sec + ds_minus_sec * m1 * m1
            D_local[1, 2] = ds_minus_sec * m1 * m2
            D_local[2, 1] = ds_minus_sec * m2 * m1
            D_local[2, 2] = Ts_sec + ds_minus_sec * m2 * m2
        else:
            D_local[1, 1] = out.dTs_ds
            D_local[2, 2] = out.dTs_ds

        D = R.transpose() @ D_local @ R
        if ti.static(self.symmetric_tangent):
            return 0.5 * (D + D.transpose()) * (self.gp_w[gp] * detJ)
        else:
            return D * (self.gp_w[gp] * detJ)

    @ti.kernel
    def Calc_Tangent_Points_Cohesive(self, X: ti.template(), U: ti.template(), dt: ti.f64):
        """Store the weighted modulus of every Gauss point in ``tangent_gp`` (matrix-free form).

        It takes the place of ``Calc_Element_Stiffness_Cohesive``: the stored moduli stay
        fixed, and with them the operator, until the next call.
        """
        for elem in range(self.n_elements):
            for gp in range(self.nGP):
                self.tangent_gp[elem, gp] = self._weighted_point_tangent(X, U, elem, gp, dt)

    @ti.kernel
    def tangent_matvec_accumulate(self, x: ti.template(), out_y: ti.template()):
        """Add ``K x`` of the stored point moduli into ``out_y`` (matrix-free form).

        Per Gauss point the jump ``sum_k N_k (x_top_k - x_bot_k)`` is multiplied by the
        modulus; the result goes to the top face with ``+N_k`` and the bottom face with ``-N_k``.
        """
        for elem in range(self.n_elements):
            local = ti.Matrix.zero(self.dtype, self.nface, 3)
            for gp in range(self.nGP):
                jump = ti.Vector.zero(self.dtype, 3)
                for k in ti.static(range(self.nface)):
                    jump += self.N_qp[gp, k] * (
                        x[self.connectivity[elem, self.nface + k]] - x[self.connectivity[elem, k]]
                    )
                traction = self.tangent_gp[elem, gp] @ jump
                for k in ti.static(range(self.nface)):
                    for c in ti.static(range(3)):
                        local[k, c] += self.N_qp[gp, k] * traction[c]
            for k in ti.static(range(self.nface)):
                for c in ti.static(range(3)):
                    ti.atomic_add(out_y[self.connectivity[elem, k]][c], -local[k, c])
                    ti.atomic_add(out_y[self.connectivity[elem, self.nface + k]][c], local[k, c])

    @ti.kernel
    def Calc_Secant_Points_Cohesive(
        self, X: ti.template(), U: ti.template(), dt: ti.f64, floor: ti.f64
    ):
        """Store the weighted secant modulus of every Gauss point in ``secant_gp``.

        ``R^T diag(k_n, k_s, k_s) R`` with the law's ``secant_stiffness`` at the damage of the
        current opening (committed history, as the tangent passes use). It is positive
        definite for ``floor > 0``: preconditioners built from it stay positive where the
        consistent tangent of a softening point is indefinite. The Krylov operator keeps the
        consistent tangent.
        """
        for elem in range(self.n_elements):
            for gp in range(self.nGP):
                delta_local, R, detJ = self._midsurface_kinematics(X, U, elem, gp)
                delta_s = ti.sqrt(delta_local[1] * delta_local[1] + delta_local[2] * delta_local[2])
                inp = CohesiveInput(
                    delta_n=delta_local[0],
                    delta_s=delta_s,
                    delta_max_in=self.max_delta[elem, gp],
                    damage_in=self.damage[elem, gp],
                    dt=dt,
                    eta=0.0,
                )
                out = self._law_update(inp, elem)
                k_n, k_s = self._law_secant(out.damage_out, delta_local[0], floor, elem)
                D_local = ti.Matrix.zero(self.dtype, 3, 3)
                D_local[0, 0] = k_n
                D_local[1, 1] = k_s
                D_local[2, 2] = k_s
                D = R.transpose() @ D_local @ R
                self.secant_gp[elem, gp] = 0.5 * (D + D.transpose()) * (self.gp_w[gp] * detJ)

    def _point_moduli_to_elements(self, moduli, symmetric=True):
        """Dense element matrices ``sum_gp S_a S_b D_gp`` of host point moduli ``(n_el, nGP, 3, 3)``.

        ``symmetric`` removes the round-off asymmetry of the sum; pass ``False`` for moduli that
        are not symmetric.
        """
        N = self.N_qp.to_numpy().astype(np.float64)
        S = np.concatenate([-N, N], axis=1)
        K = np.einsum("ga,gb,egij->eaibj", S, S, moduli, optimize=True)
        K = K.reshape(self.n_elements, self.n_eldof, self.n_eldof)
        return 0.5 * (K + K.transpose(0, 2, 1)) if symmetric else K

    def secant_element_matrices(self):
        """Dense element matrices of ``secant_gp`` (last ``Calc_Secant_Points_Cohesive``), host."""
        return self._point_moduli_to_elements(self.secant_gp.to_numpy().astype(np.float64))

    @ti.kernel
    def secant_block_diag_accumulate(self, blocks: ti.template()):
        """Add the nodal 3x3 diagonal blocks of ``secant_gp`` into ``blocks`` (block Jacobi)."""
        for elem in range(self.n_elements):
            for k in ti.static(range(self.nface)):
                block = ti.Matrix.zero(self.dtype, 3, 3)
                for gp in range(self.nGP):
                    block += self.N_qp[gp, k] * self.N_qp[gp, k] * self.secant_gp[elem, gp]
                for ci in ti.static(range(3)):
                    for cj in ti.static(range(3)):
                        ti.atomic_add(blocks[self.connectivity[elem, k]][ci, cj], block[ci, cj])
                        ti.atomic_add(
                            blocks[self.connectivity[elem, self.nface + k]][ci, cj], block[ci, cj]
                        )

    def tangent_element_matrices(self):
        """Dense element matrices of the stored point moduli (matrix-free form), as a host array.

        ``K[a, b] = sum_gp S_a S_b D_gp`` with ``S = (-N, +N)`` over the bottom and top nodes,
        in the ``(n_elements, n_eldof, n_eldof)`` layout of ``Ktangent``. Symmetric to the last
        bit with the symmetric tangent variant.
        """
        if self.tangent_gp is None:
            raise RuntimeError(
                "tangent_element_matrices needs the matrix-free cohesive tangent; "
                "the assembled form keeps its element matrices in Ktangent"
            )
        return self._point_moduli_to_elements(
            self.tangent_gp.to_numpy().astype(np.float64), symmetric=self.symmetric_tangent
        )

    @ti.kernel
    def tangent_block_diag_accumulate(self, blocks: ti.template()):
        """Add the nodal 3x3 diagonal blocks of the stored point moduli into ``blocks``.

        Both nodes of a pair get ``sum_gp N_k^2 D_gp``, the nodal block of the dense element
        matrix (block Jacobi).
        """
        for elem in range(self.n_elements):
            for k in ti.static(range(self.nface)):
                block = ti.Matrix.zero(self.dtype, 3, 3)
                for gp in range(self.nGP):
                    block += self.N_qp[gp, k] * self.N_qp[gp, k] * self.tangent_gp[elem, gp]
                for ci in ti.static(range(3)):
                    for cj in ti.static(range(3)):
                        ti.atomic_add(blocks[self.connectivity[elem, k]][ci, cj], block[ci, cj])
                        ti.atomic_add(
                            blocks[self.connectivity[elem, self.nface + k]][ci, cj], block[ci, cj]
                        )

    @ti.kernel
    def tangent_diag_accumulate(self, global_diag: ti.template()):
        """Add the tangent diagonal of the stored point moduli into ``global_diag``.

        Both nodes of a pair get ``sum_gp N_k^2 D_gp[c, c]``, which is the diagonal of the
        dense element matrix.
        """
        for elem in range(self.n_elements):
            for k in ti.static(range(self.nface)):
                diag = ti.Vector.zero(self.dtype, 3)
                for gp in range(self.nGP):
                    N2 = self.N_qp[gp, k] * self.N_qp[gp, k]
                    for c in ti.static(range(3)):
                        diag[c] += N2 * self.tangent_gp[elem, gp][c, c]
                for c in ti.static(range(3)):
                    ti.atomic_add(global_diag[self.connectivity[elem, k]][c], diag[c])
                    ti.atomic_add(global_diag[self.connectivity[elem, self.nface + k]][c], diag[c])
