"""Reference-medium Green-operator preconditioner ``Gamma0(C_ref)`` for the Galerkin-FFT tangent.

Entry point: :class:`ReferenceGreenPreconditioner`. On ``range(G)``, for ``v_ij = u_i xi_j``,
``(A v)_ij = xi_j (K u)_i / |xi|^2`` with acoustic tensor ``K_km = C_klmn conj(xi_l) xi_n``,
so ``Gamma0(r)_ij = xi_j sum_m N_im sum_l conj(xi_l) r_ml`` with ``N = K_ref^-1`` is exactly
``A^-1`` there when ``C_tan == C_ref``. Local (diagonal/block) scalings do not commute with
``G`` and are worse at damaged-cell contrast. ``N`` is inverted once per reference on the
host (valid for complex ``xi`` schemes); each application is one FFT triple, which can cost
more wall time than the iterations it saves.
"""

import numpy as np
import taichi as ti

from tifft.Sim_managers.wiring.strain_block import _MANDEL_AXES, _SQRT2
from tisolvers.linear.base import PreconditionerBase


@ti.data_oriented
class ReferenceGreenPreconditioner(PreconditionerBase):
    """``M^-1 = Gamma0(C_ref)`` on the mechanical lattice.

    Args:
        reference: ``(lambda0, mu0)`` of the isotropic reference, or ``None`` to project the
            volume-averaged tangent (:meth:`isotropic_reference_from_tangent`).
        poisson: Override the reference Poisson ratio, keeping its shear modulus.
        pin_reference: Assemble only once, so a non-flexible Krylov method sees one fixed
            operator across a Newton solve.

    The magnitude of ``C_ref`` barely matters (uniform rescaling); its Poisson ratio does,
    and the derived reference sits near the optimum.
    """

    def __init__(
        self,
        sd,
        *,
        reference=None,
        poisson: float | None = None,
        assemble_hook=None,
        pin_reference: bool = False,
    ):
        # Pinning keeps M^-1 one fixed operator across re-linearizations (Arnoldi needs it).
        self.pin_reference = bool(pin_reference)
        self.sd = sd
        # Called after each assemble with the operator applications spent (6 derived, 0 explicit).
        self._assemble_hook = assemble_hook
        self.poisson = None if poisson is None else float(poisson)
        self._reference = reference
        shape = sd.Xis.shape
        self.N_real = ti.Matrix.field(3, 3, sd.default_fp, shape=shape)
        self.N_imag = ti.Matrix.field(3, 3, sd.default_fp, shape=shape)
        self.lame: tuple[float, float] | None = None
        self.apply_calls = 0
        self.field_apply_calls = 0
        self.ready = False
        # Six-probe assembly (6x6 field on the grid) allocated once: Taichi fields are never freed.
        self._assembly = None

    def isotropic_reference_from_tangent(self) -> tuple[float, float]:
        """``(lambda0, mu0)`` from the isotropic part of the mean tangent (six probes).

        ``9 K0 = sum_{i,j<3} Cbar_ij``; ``2 mu0`` = mean of the three Mandel shear diagonals.
        """
        from tifft.Sim_managers.wiring.strain_block import StrainBlockAssembly

        if self._assembly is None:
            self._assembly = StrainBlockAssembly(self.sd)
        assembly = self._assembly
        assembly.assemble()
        mean = assembly.blocks.to_numpy().reshape(-1, 6, 6).mean(axis=0)
        bulk = float(mean[:3, :3].sum()) / 9.0
        shear = float(np.trace(mean[3:, 3:])) / 6.0
        return bulk - 2.0 * shear / 3.0, shear

    def assemble(self) -> None:
        if self.pin_reference and self.ready:
            return
        self.ready = False
        lam, mu = (
            self.isotropic_reference_from_tangent()
            if self._reference is None
            else (float(self._reference[0]), float(self._reference[1]))
        )
        if self.poisson is not None:
            nu = self.poisson
            if not -1.0 < nu < 0.5:
                raise ValueError(f"reference poisson ratio must lie in (-1, 0.5); got {nu!r}")
            lam = 2.0 * mu * nu / (1.0 - 2.0 * nu)
        if not (np.isfinite(lam) and np.isfinite(mu)) or mu <= 0.0:
            raise ValueError(
                f"reference medium must have a positive finite shear modulus; got "
                f"lambda0={lam!r}, mu0={mu!r}. A non-positive mu0 makes the acoustic "
                "tensor singular and the preconditioner meaningless."
            )
        self.lame = (lam, mu)
        self._fill_symbol(lam, mu)
        self.ready = True
        if self._assemble_hook is not None:
            self._assemble_hook(0 if self._reference is not None else 6)

    def restore_reference(self, lam: float, mu: float) -> None:
        """Take the reference that the run before a restart derived at its first solve.

        A pinned reference is not derived again, so deriving one from the tangent at the restart
        would give another preconditioner. On x slabs a collective.
        """
        self.lame = (float(lam), float(mu))
        self._fill_symbol(*self.lame)
        self.ready = True

    def _fill_symbol(self, lam: float, mu: float) -> None:
        """Invert the acoustic tensor of every stored mode into ``N_real`` and ``N_imag``."""
        real = self.sd.Xis.to_numpy()
        imag = (
            np.zeros_like(real)
            if getattr(self.sd, "xi_flag", False)
            else self.sd.Xis_imag.to_numpy()
        )
        xi = real[..., :3] + 1j * imag[..., :3]
        xi_flat = xi.reshape(-1, 3)
        conj = np.conjugate(xi_flat)
        norm_sq = np.real(np.einsum("ni,ni->n", conj, xi_flat))

        # K_km = lam * conj(xi_k) xi_m + mu * |xi|^2 delta_km + mu * conj(xi_m) xi_k.
        # ``outer`` is Hermitian, so the shear term is its plain transpose: conjugating it
        # as well would give ``outer`` back and lose the mixed-phase terms of complex-xi
        # schemes (see lesson L20261127-zkha).
        outer = np.einsum("nk,nm->nkm", conj, xi_flat)
        k_tensor = (
            lam * outer
            + mu * np.swapaxes(outer, 1, 2)
            + mu * norm_sq[:, None, None] * np.eye(3)[None, :, :]
        )

        # Annihilate exactly the zero/Nyquist modes the projector masks, or a mean is reintroduced.
        live = norm_sq > 0.0
        inverse = np.zeros_like(k_tensor)
        if live.any():
            inverse[live] = np.linalg.inv(k_tensor[live])
        if not np.isfinite(inverse).all():
            raise ValueError("reference acoustic tensor inverse is not finite")

        inverse = inverse.reshape(*self.sd.Xis.shape, 3, 3)
        self.N_real.from_numpy(np.ascontiguousarray(inverse.real))
        self.N_imag.from_numpy(np.ascontiguousarray(inverse.imag))

    @ti.func
    def displacement_mode(self, I, v_real, v_imag):
        """``u = N v`` at one mode, for ``v = B conj(xi)``."""
        n_real, n_imag = self.N_real[I], self.N_imag[I]
        return n_real @ v_real - n_imag @ v_imag, n_real @ v_imag + n_imag @ v_real

    @ti.func
    def _gamma_mode(self, I, b_real, b_imag):
        """Apply Γ0 at one mode, shared by full-complex and packed spectra."""
        xr = self.sd.Xis[I]
        xi_imag = ti.Vector([0.0, 0.0, 0.0])
        if ti.static(not self.sd.xi_flag):
            xim = self.sd.Xis_imag[I]
            xi_imag = ti.Vector([xim[0], xim[1], xim[2]])

        r_real = ti.Vector([0.0, 0.0, 0.0])
        r_imag = ti.Vector([0.0, 0.0, 0.0])
        for m in ti.static(range(3)):
            acc_r = 0.0
            acc_i = 0.0
            for l in ti.static(range(3)):
                # conj(xi_l) * B_ml
                acc_r += xr[l] * b_real[m, l] + xi_imag[l] * b_imag[m, l]
                acc_i += xr[l] * b_imag[m, l] - xi_imag[l] * b_real[m, l]
            r_real[m] = acc_r
            r_imag[m] = acc_i

        s_real = ti.Vector([0.0, 0.0, 0.0])
        s_imag = ti.Vector([0.0, 0.0, 0.0])
        for i in ti.static(range(3)):
            acc_r = 0.0
            acc_i = 0.0
            for m in ti.static(range(3)):
                nr, ni = self.N_real[I][i, m], self.N_imag[I][i, m]
                acc_r += nr * r_real[m] - ni * r_imag[m]
                acc_i += nr * r_imag[m] + ni * r_real[m]
            s_real[i] = acc_r
            s_imag[i] = acc_i

        out_r = ti.Matrix.zero(ti.f64, 3, 3)
        out_i = ti.Matrix.zero(ti.f64, 3, 3)
        for i, j in ti.static(ti.ndrange(3, 3)):
            # xi_j (NOT conjugated) on the output leg.
            out_r[i, j] = xr[j] * s_real[i] - xi_imag[j] * s_imag[i]
            out_i[i, j] = xr[j] * s_imag[i] + xi_imag[j] * s_real[i]
        return out_r, out_i

    @ti.kernel
    def _apply_gamma0(
        self,
        res1: ti.types.ndarray(element_dim=2),
        res2: ti.types.ndarray(element_dim=2),
    ):
        """``out_ij = xi_j (N R)_i`` with ``R_m = sum_l conj(xi_l) B_ml`` (``Apply_Glocal`` with
        ``N``).
        """
        for I in ti.grouped(res1):
            res1[I], res2[I] = self._gamma_mode(I, res1[I], res2[I])

    def apply(self, z, r) -> None:
        if not self.ready:
            raise RuntimeError("assemble the reference Green preconditioner before applying it")
        sd = self.sd
        if getattr(sd, "_field_fft_enabled", False):
            sd._mechanical_field_projector().apply_reference(z, r, self)
            self.field_apply_calls += 1
            self.apply_calls += 1
            return
        from tifft.Sim_managers.wiring.sim_data_bridge import (
            _copy_field_to_torch_kernel,
            _copy_torch_to_field_kernel,
        )

        _copy_field_to_torch_kernel(sd.res1, r)
        sd.res2.zero_()
        sd.fft.fft_tensor(sd.res1, sd.res2)
        self._apply_gamma0(sd.res1, sd.res2)
        sd.fft.ifft_tensor(sd.res1, sd.res2)
        _copy_torch_to_field_kernel(z, sd.res1)
        self.apply_calls += 1


@ti.data_oriented
class SlabReferenceGreenPreconditioner(ReferenceGreenPreconditioner):
    """:class:`ReferenceGreenPreconditioner` for a grid cut into x slabs.

    The same operator: the reference is the isotropic part of the mean tangent over the whole
    grid, equal in every bit on every rank, and each rank holds the inverse acoustic tensors of
    its own modes. :meth:`assemble` and :meth:`apply` are collectives.

    Args:
        sd: a ``SimData`` built with ``slab``, with its mechanical projection enabled before the
            first :meth:`assemble`.
        **options: those of :class:`ReferenceGreenPreconditioner`.
    """

    COLLECTIVE_APPLY = True

    def __init__(self, sd, **options):
        if getattr(sd, "slab", None) is None:
            raise ValueError("SlabReferenceGreenPreconditioner needs a state on x slabs")
        super().__init__(sd, **options)

    def isotropic_reference_from_tangent(self) -> tuple[float, float]:
        """``(lambda0, mu0)`` from the mean tangent of the whole grid.

        The six probes of the serial class, reduced to their averages at once, so that no 6x6
        block is stored per voxel. The probe field is freed at the end.
        """
        sd = self.sd
        stress = sd._mechanical_field_projector().stress
        builder = ti.FieldsBuilder()

        def allocate():
            probe = ti.Matrix.field(3, 3, sd.default_fp)
            builder.dense(ti.ijk, sd.dims).place(probe)
            return probe, builder.finalize()

        probe, tree = sd.slab.build("the tangent probe", allocate)
        bulk_sum = shear_sum = 0.0
        try:
            for column, (i, j) in enumerate(_MANDEL_AXES):
                scale = 1.0 if i == j else 1.0 / _SQRT2
                sd._fill_mechanical_probe(probe, i, j, scale)
                sd._calc_mechanical_tangent_fields(probe, stress)
                mean = sd.Output.homogenize_tensor(stress)
                if column < 3:
                    bulk_sum += float(np.trace(mean))
                else:
                    shear_sum += _SQRT2 * 0.5 * float(mean[i, j] + mean[j, i])
        finally:
            tree.destroy()
        bulk, shear = bulk_sum / 9.0, shear_sum / 6.0
        return bulk - 2.0 * shear / 3.0, shear

    def _fill_symbol(self, lam: float, mu: float) -> None:
        fill = super()._fill_symbol
        self.sd.slab.build("the inverse acoustic tensors", lambda: fill(lam, mu))
