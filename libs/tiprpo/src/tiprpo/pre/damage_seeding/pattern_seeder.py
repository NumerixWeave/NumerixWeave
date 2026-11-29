from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from .patterns import DamagePattern, DamagePatterns3D
from .pf_at import PFAT1SeederFFT, PFAT1SeedingResult, PFAT2SeederFFT, PFAT2SeedingResult
from .pf_czm import PFCZMSeederFFT
from .quality import PFCZMSeedingResult
from .relaxation import GridSpec, ImplicitRelaxation, RelaxOptions
from .relaxation import PFLawCallables as RelaxationLaw
from .spectral import _coerce_spacing

if TYPE_CHECKING:
    from .relaxation import (
        ConstrainedRelaxationSolver,
        RelaxationEngine,
        RelaxationResult,
    )

__all__ = [
    "PF_PatternSeeder",
    "PatternRunResult",
]

Spacing = float | tuple[float, float, float]

_SeederUnion = PFCZMSeederFFT | PFAT1SeederFFT | PFAT2SeederFFT
_ResultUnion = PFCZMSeedingResult | PFAT1SeedingResult | PFAT2SeedingResult


@dataclass
class PatternRunResult:
    pattern_name: str
    result: _ResultUnion


class PF_PatternSeeder:
    """Feed a :class:`DamagePattern` through a PF-CZM/AT1/AT2 FFT seeder.

    ``run_penny`` / ``run_cylinder_conic`` / ``run_curved_band`` seed cracks;
    ``run_sphere`` / ``run_ellipsoid`` / ``run_superellipsoid`` seed pores.
    """

    def __init__(
        self,
        seeder: _SeederUnion,
        *,
        engine: RelaxationEngine | ConstrainedRelaxationSolver | None = None,
    ):
        self.seeder = seeder
        # Equilibrium engine chosen by SeederFactory; run_* methods use the seeder's
        # own explicit FFT relaxation regardless; only `run_equilibrium` consumes it.
        self.engine = engine

    def run_pattern(
        self,
        *,
        d0: float,
        xyz: np.ndarray,
        Npoints: np.ndarray,
        pattern: DamagePattern,
        grid_size: tuple[int, int, int] = (64, 64, 64),
        spacing: Spacing | None = None,
        residual_tol: float = 1e-6,
        use_laplacian_history: bool = True,
        d_payload: object | None = None,
    ) -> PatternRunResult:
        """Run seeding with ``pattern`` as the ``d(x)`` generator."""
        res = self.seeder.run(
            d0=d0,
            xyz=xyz,
            d=d_payload,
            Npoints=Npoints,
            grid_size=grid_size,
            method="callable",
            d_func=pattern.eval,
            grad_func=pattern.grad,  # read only by method="taylor"
            spacing=spacing,
            residual_tol=residual_tol,
            use_laplacian_history=use_laplacian_history,
        )
        return PatternRunResult(pattern_name=pattern.name, result=res)

    def run_equilibrium(
        self,
        d0: np.ndarray,
        *,
        d_seed: np.ndarray,
        H: np.ndarray,
        spacing: Spacing,
        options: RelaxOptions | None = None,
    ) -> RelaxationResult:
        """Equilibrate an on-grid seed through ``engine`` with the seeder's PF law.

        An injected ``ConstrainedRelaxationSolver`` is wrapped in ``ImplicitRelaxation``.

        Args:
            d_seed: Seed cap (upper bound on damage).
            H: Fixed history field.
            spacing: Scalar ``h`` or ``(hx, hy, hz)``.
        """
        if self.engine is None:
            raise ValueError(
                "PF_PatternSeeder has no equilibrium engine to run; build it via "
                "SeederFactory.create(config, solver=...) or pass engine=... to "
                "the constructor."
            )
        engine = self._as_relaxation_engine()
        law = RelaxationLaw(
            ell0=self.seeder.ell0,
            Gf=self.seeder.Gf,
            c_alpha=self.seeder.c_alpha,
            omega_prime=self.seeder.omega_prime,
            alpha_prime=self.seeder.alpha_prime,
            d_clip_eps=self.seeder.d_clip_eps,
            history_floor=self.seeder.Y0,
        )
        damage0 = np.asarray(d0, dtype=float)
        grid = GridSpec(
            shape=tuple(int(n) for n in damage0.shape), spacing=_coerce_spacing(spacing)
        )
        return engine.solve(
            damage0,
            d_seed=np.asarray(d_seed, dtype=float),
            H=np.asarray(H, dtype=float),
            grid=grid,
            law=law,
            options=options if options is not None else RelaxOptions(),
        )

    def _as_relaxation_engine(self) -> RelaxationEngine:
        """Wrap a ``set_operator``/``set_rhs`` solver in ``ImplicitRelaxation``."""
        engine = self.engine
        if hasattr(engine, "set_operator") and hasattr(engine, "set_rhs"):
            return ImplicitRelaxation(engine)
        return engine  # type: ignore[return-value]

    def run_penny(
        self,
        *,
        d0: float,
        xyz: np.ndarray,
        Npoints: np.ndarray,
        center: np.ndarray,
        normal: np.ndarray,
        radius: float,
        ell0: float,
        profile: Literal["gaussian", "exp", "tanh"] = "gaussian",
        fd_grad: bool = False,
        grid_size: tuple[int, int, int] = (64, 64, 64),
        spacing: Spacing | None = None,
        residual_tol: float = 1e-6,
        use_laplacian_history: bool = True,
    ) -> PatternRunResult:
        pat = DamagePatterns3D.penny_shaped_crack(
            center=center,
            normal=normal,
            radius=radius,
            ell0=ell0,
            profile=profile,
            fd_grad=fd_grad,
        )
        return self.run_pattern(
            d0=d0,
            xyz=xyz,
            Npoints=Npoints,
            pattern=pat,
            grid_size=grid_size,
            spacing=spacing,
            residual_tol=residual_tol,
            use_laplacian_history=use_laplacian_history,
        )

    def run_cylinder_conic(
        self,
        *,
        d0: float,
        xyz: np.ndarray,
        Npoints: np.ndarray,
        center: np.ndarray,
        axis: np.ndarray,
        radius: float,
        length: float,
        cone_length: float,
        ell0: float,
        profile: Literal["gaussian", "exp", "tanh"] = "gaussian",
        fd_grad: bool = False,
        grid_size: tuple[int, int, int] = (64, 64, 64),
        spacing: Spacing | None = None,
        residual_tol: float = 1e-6,
        use_laplacian_history: bool = True,
    ) -> PatternRunResult:
        pat = DamagePatterns3D.cylindrical_crack_with_conic_faces(
            center=center,
            axis=axis,
            radius=radius,
            length=length,
            cone_length=cone_length,
            ell0=ell0,
            profile=profile,
            fd_grad=fd_grad,
        )
        return self.run_pattern(
            d0=d0,
            xyz=xyz,
            Npoints=Npoints,
            pattern=pat,
            grid_size=grid_size,
            spacing=spacing,
            residual_tol=residual_tol,
            use_laplacian_history=use_laplacian_history,
        )

    def run_curved_band(
        self,
        *,
        d0: float,
        xyz: np.ndarray,
        Npoints: np.ndarray,
        center: np.ndarray,
        normal: np.ndarray,
        radius: float,
        tx: float,
        ty: float,
        tz: float,
        ell0: float,
        theta0: float = 0.0,
        profile: Literal["gaussian", "exp", "tanh"] = "gaussian",
        use_anisotropic_metric: bool = True,
        fd_grad: bool = False,
        grid_size: tuple[int, int, int] = (64, 64, 64),
        spacing: Spacing | None = None,
        residual_tol: float = 1e-6,
        use_laplacian_history: bool = True,
    ) -> PatternRunResult:
        pat = DamagePatterns3D.curved_band_ring(
            center=center,
            normal=normal,
            radius=radius,
            tx=tx,
            ty=ty,
            tz=tz,
            ell0=ell0,
            theta0=theta0,
            profile=profile,
            use_anisotropic_metric=use_anisotropic_metric,
            fd_grad=fd_grad,
        )
        return self.run_pattern(
            d0=d0,
            xyz=xyz,
            Npoints=Npoints,
            pattern=pat,
            grid_size=grid_size,
            spacing=spacing,
            residual_tol=residual_tol,
            use_laplacian_history=use_laplacian_history,
        )

    def run_sphere(
        self,
        *,
        d0: float,
        xyz: np.ndarray,
        Npoints: np.ndarray,
        center: np.ndarray,
        radius: float,
        ell0: float,
        profile: Literal["gaussian", "exp", "tanh"] = "gaussian",
        surface_eps: float | None = None,
        fd_grad: bool = False,
        grid_size: tuple[int, int, int] = (64, 64, 64),
        spacing: Spacing | None = None,
        residual_tol: float = 1e-6,
        use_laplacian_history: bool = True,
    ) -> PatternRunResult:
        pat = DamagePatterns3D.sphere_shaped_pore(
            center=center,
            radius=radius,
            ell0=ell0,
            profile=profile,
            surface_eps=surface_eps,
            fd_grad=fd_grad,
        )
        return self.run_pattern(
            d0=d0,
            xyz=xyz,
            Npoints=Npoints,
            pattern=pat,
            grid_size=grid_size,
            spacing=spacing,
            residual_tol=residual_tol,
            use_laplacian_history=use_laplacian_history,
        )

    def run_ellipsoid(
        self,
        *,
        d0: float,
        xyz: np.ndarray,
        Npoints: np.ndarray,
        center: np.ndarray,
        semi_axes: np.ndarray,
        ell0: float,
        profile: Literal["gaussian", "exp", "tanh"] = "gaussian",
        surface_eps: float | None = None,
        fd_grad: bool = False,
        grid_size: tuple[int, int, int] = (64, 64, 64),
        spacing: Spacing | None = None,
        residual_tol: float = 1e-6,
        use_laplacian_history: bool = True,
    ) -> PatternRunResult:
        pat = DamagePatterns3D.ellipsoid_pore(
            center=center,
            semi_axes=semi_axes,
            ell0=ell0,
            profile=profile,
            surface_eps=surface_eps,
            fd_grad=fd_grad,
        )
        return self.run_pattern(
            d0=d0,
            xyz=xyz,
            Npoints=Npoints,
            pattern=pat,
            grid_size=grid_size,
            spacing=spacing,
            residual_tol=residual_tol,
            use_laplacian_history=use_laplacian_history,
        )

    def run_superellipsoid(
        self,
        *,
        d0: float,
        xyz: np.ndarray,
        Npoints: np.ndarray,
        center: np.ndarray,
        semi_axes: np.ndarray,
        exponent: float = 2.0,
        ell0: float,
        profile: Literal["gaussian", "exp", "tanh"] = "gaussian",
        surface_eps: float | None = None,
        fd_grad: bool = False,
        grid_size: tuple[int, int, int] = (64, 64, 64),
        spacing: Spacing | None = None,
        residual_tol: float = 1e-6,
        use_laplacian_history: bool = True,
    ) -> PatternRunResult:
        pat = DamagePatterns3D.superellipsoid_pore(
            center=center,
            semi_axes=semi_axes,
            exponent=exponent,
            ell0=ell0,
            profile=profile,
            surface_eps=surface_eps,
            fd_grad=fd_grad,
        )
        return self.run_pattern(
            d0=d0,
            xyz=xyz,
            Npoints=Npoints,
            pattern=pat,
            grid_size=grid_size,
            spacing=spacing,
            residual_tol=residual_tol,
            use_laplacian_history=use_laplacian_history,
        )
