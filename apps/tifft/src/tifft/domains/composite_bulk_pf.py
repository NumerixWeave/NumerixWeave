"""Constituent-mixture bulk phase-field fracture inside composite boxels.

:class:`CompositeBulkPFClosure` weights each constituent's fracture density by
its fraction, ``F_h(d) = sum_i V sum_a f_ia Gc_a/(c_alpha_a ell_a) alpha_a(d_i)
+ 1/2 <D_h d, K_b D_h d>``, ``K_b,i = sum_a f_ia 2 Gc_a ell_a / c_alpha_a``;
:class:`CompositeBulkPFOperator` assembles it on the lattice. One ``d`` per voxel,
driven at the recovered constituent strains; interface keys are refused.
"""

# No ``from __future__ import annotations``: imported alongside Taichi kernels.

from dataclasses import dataclass

import numpy as np
import taichi as ti

from ticonstit.PFF.normalize_pf_params import QUADRATIC_AT1_PROFILE, normalize_pf_params
from ticonstit.PFF.SEdecomposition import volumetric_energy_tensile_host
from ticonstit.PFF.UniPF_Frac import (
    alpha_host,
    compute_c_alpha,
    dalpha_host,
    ddalpha_host,
    ddomega_host,
    domega_host,
    omega_host,
)
from ticonstit.utils.elastic_tensor import bulk_modulus_from_tensor4
from tisolvers.utils.snode_trees import finalize_tree

__all__ = [
    "INTERFACE_ONLY_KEYS",
    "CompositeBulkPFClosure",
    "CompositeBulkPFOperator",
    "ConstituentBulkPFProfile",
    "resolve_constituent_bulk_pf_profile",
]

#: Interface-law keys refused by the bulk closure.
INTERFACE_ONLY_KEYS = (
    "gc_scale",
    "a_gamma",
    "eta_Gamma",
    "z",
    "z_accepted",
    "GIc",
    "G_IIc",
    "sigma_s",
    "bk_eta",
    "beta",
    "t0n",
    "t0t",
    "eta_shape",
)


@dataclass(frozen=True)
class ConstituentBulkPFProfile:
    """One constituent's bulk fracture profile, as normalized by ticonstit.

    ``bulk_modulus`` is the constituent's ``K = 1/9 I : C_a : I``, used only by
    the volumetric drive.
    """

    name: str
    phase_id: int
    model: str
    Gc: float
    ell: float
    c_alpha: float
    xi: float
    kappa: float
    m: float
    a1: float
    a2: float
    a3: float
    bulk_modulus: float

    @property
    def local_coefficient(self) -> float:
        """``Gc / (c_alpha ell)`` -- the crack-density coefficient of ``alpha(d)``."""
        return float(self.Gc) / (float(self.c_alpha) * float(self.ell))

    @property
    def gradient_coefficient(self) -> float:
        """``2 Gc ell / c_alpha`` -- ``k0`` in ``D* k0 D`` (no interface ``gc_scale``)."""
        return 2.0 * float(self.Gc) * float(self.ell) / float(self.c_alpha)

    def to_dict(self) -> dict:
        d = {
            "name": self.name,
            "phase_id": int(self.phase_id),
            "model": self.model,
            "Gc": float(self.Gc),
            "ell": float(self.ell),
            "c_alpha": float(self.c_alpha),
            "xi": float(self.xi),
            "kappa": float(self.kappa),
            "m": float(self.m),
            "a1": float(self.a1),
            "a2": float(self.a2),
            "a3": float(self.a3),
            "bulk_modulus": float(self.bulk_modulus),
            "local_coefficient_Gc_over_c_alpha_ell": self.local_coefficient,
            "gradient_coefficient_k0": self.gradient_coefficient,
        }
        return d


def resolve_constituent_bulk_pf_profile(
    name: str,
    phase_id: int,
    raw: dict,
    *,
    C4: np.ndarray | None = None,
    bulk_modulus: float | None = None,
    elastic_E: float | None = None,
) -> ConstituentBulkPFProfile:
    """Resolve one constituent's bulk PF profile through ``normalize_pf_params``.

    ``c_alpha`` follows ``MaterialDomainManager``'s rule. Raises ``ValueError``
    on any key in :data:`INTERFACE_ONLY_KEYS`.
    """
    leaked = sorted(k for k in raw if k in INTERFACE_ONLY_KEYS)
    if leaked:
        raise ValueError(
            f"resolve_constituent_bulk_pf_profile({name!r}): interface keys {leaked} "
            "are not bulk fracture coefficients. The bulk closure must not read the "
            "interface law."
        )
    model = str(raw.get("model", "canonical"))
    resolved_raw = dict(raw)
    requested_xi = float(resolved_raw.get("xi", 1.0))
    is_canonical_at1 = model == "canonical" and abs(requested_xi - 1.0) <= 1e-12
    if is_canonical_at1:
        # Supply the AT1 tuple first so omitted coefficients never take generic defaults.
        resolved_raw = {**QUADRATIC_AT1_PROFILE, **resolved_raw}
        if float(resolved_raw["c_alpha"]) == 0.0:
            # ``0`` is the schema's auto-normalization sentinel.
            resolved_raw["c_alpha"] = QUADRATIC_AT1_PROFILE["c_alpha"]
    normalized = normalize_pf_params(resolved_raw, elastic_E=elastic_E)
    xi = float(normalized["xi"])
    if is_canonical_at1:
        expected = QUADRATIC_AT1_PROFILE
        mismatched = [
            key for key, value in expected.items() if abs(float(normalized[key]) - value) > 1e-12
        ]
        if mismatched:
            raise ValueError(
                "canonical bulk AT1 (xi=1) requires the quadratic degradation "
                "profile (xi,m,a1,a2,a3,c_alpha)=(1,2,2,-0.5,0,8/3); "
                f"mismatched {mismatched}"
            )
    # Explicit canonical c_alpha wins; at2_miehe takes the exact constant; else integrate.
    if model == "canonical" and float(resolved_raw.get("c_alpha", 0.0)) > 0.0:
        c_alpha = float(resolved_raw["c_alpha"])
    elif model == "at2_miehe":
        c_alpha = float(normalized["c_alpha"])
    else:
        c_alpha = float(compute_c_alpha(float(normalized["xi"])))
    if bulk_modulus is None:
        if C4 is None:
            raise ValueError(
                f"resolve_constituent_bulk_pf_profile({name!r}): supply either "
                "bulk_modulus or the constituent stiffness C4."
            )
        bulk_modulus = float(bulk_modulus_from_tensor4(np.asarray(C4, dtype=np.float64)))
    return ConstituentBulkPFProfile(
        name=str(name),
        phase_id=int(phase_id),
        model=model,
        Gc=float(normalized["Gc"]),
        ell=float(normalized["ell"]),
        c_alpha=c_alpha,
        xi=xi,
        kappa=float(normalized["kappa"]),
        m=float(normalized["m"]),
        a1=float(normalized["a1"]),
        a2=float(normalized["a2"]),
        a3=float(normalized["a3"]),
        bulk_modulus=float(bulk_modulus),
    )


class CompositeBulkPFClosure:
    """Fraction-weighted mixture of constituent bulk fracture densities (host NumPy).

    ``fractions`` has shape ``(*dims, n_constituents)`` with rows summing to one;
    a pure voxel is a single unit entry on the same code path.
    """

    PARTITION_TOL = 1.0e-12

    def __init__(self, profiles, fractions, *, partition_provenance=None):
        profiles = tuple(profiles)
        if len(profiles) < 1:
            raise ValueError("CompositeBulkPFClosure needs at least one constituent profile")
        f = np.ascontiguousarray(np.asarray(fractions, dtype=np.float64))
        if f.ndim < 2 or f.shape[-1] != len(profiles):
            raise ValueError(
                "CompositeBulkPFClosure: fractions must have shape (*dims, n_constituents); "
                f"got {f.shape} for {len(profiles)} profiles"
            )
        if not np.all(np.isfinite(f)) or float(f.min()) < 0.0:
            raise ValueError("CompositeBulkPFClosure: fractions must be finite and non-negative")
        defect = float(np.max(np.abs(f.sum(axis=-1) - 1.0)))
        row_tolerance = np.full(f.shape[:-1], self.PARTITION_TOL)
        if partition_provenance is not None:
            # float32 fractions widen the tolerance; see lesson L355
            provenance = dict(partition_provenance)
            if provenance == {
                "source_dtype": "float32",
                "storage_dtype": "float32",
                "partition_model": "independent-nearest-rounding",
            }:
                stored = f.astype(np.float32)
                if not np.array_equal(stored.astype(np.float64), f):
                    raise ValueError("fraction values do not match declared float32 provenance")
                # Summed half-ULPs bound the float32 rounding; FP64 summation adds n*eps64.
                quantization = 0.5 * np.sum(np.spacing(stored).astype(np.float64), axis=-1)
                row_tolerance = np.maximum(
                    row_tolerance, quantization + f.shape[-1] * np.finfo(np.float64).eps
                )
            elif provenance != {
                "source_dtype": "float64",
                "storage_dtype": "float64",
                "partition_model": "strict-fp64",
            }:
                raise ValueError("unsupported fraction partition provenance")
        if np.any(np.abs(f.sum(axis=-1) - 1.0) > row_tolerance):
            raise ValueError(
                "CompositeBulkPFClosure: constituent fractions must partition every voxel; "
                f"max |sum_a f_a - 1| = {defect:.3e} > {self.PARTITION_TOL:.1e}"
            )
        for p in profiles:
            if not (p.Gc > 0.0 and p.ell > 0.0 and p.c_alpha > 0.0):
                raise ValueError(
                    f"CompositeBulkPFClosure: constituent {p.name!r} has a non-positive "
                    "bulk fracture coefficient (Gc, ell, c_alpha must all be > 0)"
                )
        self.profiles = profiles
        self.fractions = f
        self.dims = tuple(int(n) for n in f.shape[:-1])
        self.partition_defect = defect
        self.partition_tolerance = float(np.max(row_tolerance))
        self.partition_provenance = (
            None if partition_provenance is None else dict(partition_provenance)
        )

    def gradient_coefficient(self) -> np.ndarray:
        """``K_b,i = sum_a f_ia 2 Gc_a ell_a / c_alpha_a`` (shape ``dims``)."""
        k0 = np.array([p.gradient_coefficient for p in self.profiles], dtype=np.float64)
        return self.fractions @ k0

    def local_coefficient(self) -> np.ndarray:
        """``sum_a f_ia Gc_a / (c_alpha_a ell_a)`` -- diagnostic only."""
        a0 = np.array([p.local_coefficient for p in self.profiles], dtype=np.float64)
        return self.fractions @ a0

    def residual_scale(self) -> float:
        """Residual scale ``S_b = max_a Gc_a / (c_alpha_a ell_a)`` from bulk parameters only.

        Not ``SimData.compute_pf_residual_scale``, which folds in interface ``gc_scale``.
        """
        return float(max(p.local_coefficient for p in self.profiles))

    def local_energy_density(self, d) -> np.ndarray:
        """``sum_a f_ia Gc_a/(c_alpha_a ell_a) alpha_a(d_i)`` (per unit volume)."""
        d = np.asarray(d, dtype=np.float64)
        out = np.zeros(d.shape, dtype=np.float64)
        for a, p in enumerate(self.profiles):
            out += self.fractions[..., a] * p.local_coefficient * alpha_host(d, p.xi)
        return out

    def local_residual(self, d) -> np.ndarray:
        """``sum_a f_ia Gc_a/(c_alpha_a ell_a) alpha'_a(d_i)``."""
        d = np.asarray(d, dtype=np.float64)
        out = np.zeros(d.shape, dtype=np.float64)
        for a, p in enumerate(self.profiles):
            out += self.fractions[..., a] * p.local_coefficient * dalpha_host(d, p.xi)
        return out

    def local_jacobian(self, d) -> np.ndarray:
        """``sum_a f_ia Gc_a/(c_alpha_a ell_a) alpha''_a(d_i)`` (the diagonal block)."""
        d = np.asarray(d, dtype=np.float64)
        out = np.zeros(d.shape, dtype=np.float64)
        for a, p in enumerate(self.profiles):
            out += self.fractions[..., a] * p.local_coefficient * ddalpha_host(d, p.xi)
        return out

    # Per constituent, g_a = kappa_a + (1-kappa_a) omega_a, so the drive is g_a'(d) H_a.
    # see lesson L311
    def drive_potential(self, d, H) -> np.ndarray:
        d = np.asarray(d, dtype=np.float64)
        H = self._check_H(H, d)
        out = np.zeros(d.shape, dtype=np.float64)
        for a, p in enumerate(self.profiles):
            out += (
                self.fractions[..., a]
                * (1.0 - p.kappa)
                * H[..., a]
                * omega_host(d, p.m, p.a1, p.a2, p.a3)
            )
        return out

    def drive_residual(self, d, H) -> np.ndarray:
        """``sum_a f_ia (1-kappa_a) omega'_a(d_i) H_ia`` at the recovered energies."""
        d = np.asarray(d, dtype=np.float64)
        H = self._check_H(H, d)
        out = np.zeros(d.shape, dtype=np.float64)
        for a, p in enumerate(self.profiles):
            out += (
                self.fractions[..., a]
                * (1.0 - p.kappa)
                * H[..., a]
                * domega_host(d, p.m, p.a1, p.a2, p.a3)
            )
        return out

    def drive_jacobian(self, d, H) -> np.ndarray:
        """``sum_a f_ia (1-kappa_a) omega''_a(d_i) H_ia``; non-negative only for quadratic AT1."""
        d = np.asarray(d, dtype=np.float64)
        H = self._check_H(H, d)
        out = np.zeros(d.shape, dtype=np.float64)
        for a, p in enumerate(self.profiles):
            out += (
                self.fractions[..., a]
                * (1.0 - p.kappa)
                * H[..., a]
                * ddomega_host(d, p.m, p.a1, p.a2, p.a3)
            )
        return out

    def drive_feedback(self, d, dH) -> np.ndarray:
        """``sum_a f_ia (1-kappa_a) omega'_a(d_i) dH_ia/dd`` -- the frozen-``H`` gap.

        Typically negative (destabilising). ``dH`` matches ``H`` in shape and is
        zero where the drive has no local damage dependence (every pure voxel).
        """
        d = np.asarray(d, dtype=np.float64)
        dH = self._check_H(dH, d)
        out = np.zeros(d.shape, dtype=np.float64)
        for a, p in enumerate(self.profiles):
            out += (
                self.fractions[..., a]
                * (1.0 - p.kappa)
                * dH[..., a]
                * domega_host(d, p.m, p.a1, p.a2, p.a3)
            )
        return out

    def drive_jacobian_reduced(self, d, H, dH) -> np.ndarray:
        """``drive_jacobian(d, H) + drive_feedback(d, dH)``: total derivative along ``d``."""
        return self.drive_jacobian(d, H) + self.drive_feedback(d, dH)

    def coupled_damage_jacobian(self, d, H, dH) -> np.ndarray:
        """``dR_d/dd|_x``: physical, unfloored local-plus-drive diagonal at frozen mechanics.

        ``sum_a f_a [c_a alpha''_a + (1-kappa_a)(omega''_a H_a + omega'_a dH_a/dd)]``.
        No ``K_MASS_FLOOR``: it would hide the sign change the Schur complement needs.
        ``dH`` is mandatory; pass zeros to declare the frozen approximation.
        """
        if dH is None:
            raise ValueError(
                "coupled_damage_jacobian requires an explicit dH/dd; None would "
                "silently substitute the frozen D for the total fixed-mechanics D. "
                "Pass np.zeros_like(H) to declare the approximation."
            )
        return self.local_jacobian(d) + self.drive_jacobian_reduced(d, H, dH)

    def constituent_drive_energy(self, strain_voigt_per_constituent) -> np.ndarray:
        """Bulk drive ``psi_vol^+ = 1/2 K_a <tr eps_a>_+^2`` per constituent.

        ``strain_voigt_per_constituent``: recovered constituent strains,
        shape ``(*dims, n_constituents, 6)``.
        """
        eps = np.asarray(strain_voigt_per_constituent, dtype=np.float64)
        if eps.shape[:-1] != (*self.dims, len(self.profiles)) or eps.shape[-1] != 6:
            raise ValueError(
                "constituent_drive_energy: expected shape (*dims, n_constituents, 6); "
                f"got {eps.shape}"
            )
        out = np.zeros((*self.dims, len(self.profiles)), dtype=np.float64)
        for a, p in enumerate(self.profiles):
            out[..., a] = volumetric_energy_tensile_host(p.bulk_modulus, eps[..., a, :])
        return out

    def _check_H(self, H, d):
        H = np.asarray(H, dtype=np.float64)
        want = (*np.shape(d), len(self.profiles))
        if H.shape != want:
            raise ValueError(
                f"CompositeBulkPFClosure: per-constituent drive H must have shape {want}; "
                f"got {H.shape}"
            )
        return H

    def profile_table(self) -> list[dict]:
        return [p.to_dict() for p in self.profiles]


class CompositeBulkPFOperator:
    """Assemble ``F_h``, ``R_frac`` and ``J_frac v`` on the tifft lattice.

    Gradients use ``SimData.PF_Grad_Het`` / ``PF_Grad_Form_Het`` with ``K_b``
    installed. Inner products carry the uniform voxel volume ``V``, so
    ``D_h* = D_h^T``.
    """

    def __init__(self, sim_data, closure: CompositeBulkPFClosure, voxel_volume: float):
        dims = tuple(int(n) for n in sim_data.dims)
        if dims != closure.dims:
            raise ValueError(
                f"CompositeBulkPFOperator: lattice {dims} != closure lattice {closure.dims}"
            )
        self.sim_data = sim_data
        self.closure = closure
        self.dims = dims
        self.voxel_volume = float(voxel_volume)
        self.K_b = closure.gradient_coefficient()
        self._np_fp = np.float64 if sim_data.default_fp == ti.f64 else np.float32
        builder = ti.FieldsBuilder()
        self._field = ti.field(sim_data.default_fp)
        builder.dense(ti.ijk, dims).place(self._field)
        # The SNode tree handle must outlive its field.
        self._snode = finalize_tree(builder)
        self._install(self.K_b)

    def _install(self, k_b):
        self.sim_data.set_pf_bulk_gradient_coefficient(k_b)

    def _upload(self, d):
        d = np.ascontiguousarray(np.asarray(d, dtype=np.float64))
        if d.shape != self.dims:
            raise ValueError(f"expected a lattice field of shape {self.dims}; got {d.shape}")
        self._field.from_numpy(d.astype(self._np_fp, copy=False))
        return self._field

    def gradient(self, d) -> np.ndarray:
        """``D_h d`` in real space, shape ``(*dims, 3)``."""
        if getattr(self.sim_data, "_phase_field_fft_enabled", False):
            return self.sim_data.phase_gradient_field(self._upload(d)).to_numpy()
        self.sim_data.PF_Grad_Het(self._upload(d))
        res = self.sim_data.res1
        return np.ascontiguousarray(
            np.asarray(res.detach().cpu().numpy() if hasattr(res, "detach") else res)[..., 0, 0:3],
            dtype=np.float64,
        )

    def gradient_form_action(self, d) -> np.ndarray:
        """``D_h* K_b D_h d`` in real space, shape ``dims``."""
        if getattr(self.sim_data, "_phase_field_fft_enabled", False):
            return self.sim_data.phase_gradient_form_field(self._upload(d)).to_numpy()
        self.sim_data.PF_Grad_Form_Het(self._upload(d))
        res = self.sim_data.res1
        arr = np.asarray(res.detach().cpu().numpy() if hasattr(res, "detach") else res)
        return np.ascontiguousarray(arr[..., 0, 0], dtype=np.float64)

    def laplacian_action(self, d) -> np.ndarray:
        """``D_h* D_h d`` with ``K_b = 1`` (diagnostic for the coefficient-jump term)."""
        self._install(np.ones(self.dims, dtype=np.float64))
        try:
            return self.gradient_form_action(d)
        finally:
            self._install(self.K_b)

    def flux(self, d) -> np.ndarray:
        """``K_b D_h d`` -- the heterogeneous phase flux, shape ``(*dims, 3)``."""
        return self.K_b[..., None] * self.gradient(d)

    def dof_inner(self, a, b) -> float:
        return float(self.voxel_volume * np.sum(np.asarray(a) * np.asarray(b)))

    def grad_inner(self, ga, gb) -> float:
        return float(self.voxel_volume * np.sum(np.asarray(ga) * np.asarray(gb)))

    def gradient_energy(self, d) -> float:
        g = self.gradient(d)
        return 0.5 * self.grad_inner(g, self.K_b[..., None] * g)

    def local_energy(self, d) -> float:
        return float(self.voxel_volume * np.sum(self.closure.local_energy_density(d)))

    def fracture_energy(self, d) -> float:
        """``F_h(d)`` -- the discrete fracture functional."""
        return self.local_energy(d) + self.gradient_energy(d)

    def fracture_residual(self, d) -> np.ndarray:
        """``R_frac = local' + D_h* K_b D_h d`` (per unit volume, dof-wise)."""
        return self.closure.local_residual(d) + self.gradient_form_action(d)

    def fracture_jacobian_action(self, d, v) -> np.ndarray:
        """``J_frac v = diag(local'') v + D_h* K_b D_h v`` at FROZEN coefficients."""
        return self.closure.local_jacobian(d) * np.asarray(v, dtype=np.float64) + (
            self.gradient_form_action(v)
        )

    def bulk_residual(self, d, H) -> np.ndarray:
        """``R_b = R_frac + sum_a f_a r_drive,a`` at the recovered constituent energies."""
        return self.fracture_residual(d) + self.closure.drive_residual(d, H)

    def coupled_damage_jacobian_action(self, d, H, dH, v) -> np.ndarray:
        """``D v = diag(coupled_damage_jacobian) v + D_h* K_b D_h v`` (reduced Schur block)."""
        diag = self.closure.coupled_damage_jacobian(d, H, dH)
        return diag * np.asarray(v, dtype=np.float64) + self.gradient_form_action(v)

    def bulk_jacobian_diagonal(self, d, H) -> np.ndarray:
        """Diagonal (local + drive) block of the bulk Jacobian; may be negative."""
        return self.closure.local_jacobian(d) + self.closure.drive_jacobian(d, H)
