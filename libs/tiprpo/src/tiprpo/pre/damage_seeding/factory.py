"""``SeederFactory`` — one configuration-driven construction path.

``SeederFactory.create`` maps a :class:`DamageSeedingConfig` to a wired
:class:`PF_PatternSeeder` (law + ``explicit_fft``/``implicit`` engine). INV-DG-1:
no ``ticonstit``/``tisolvers`` import; the caller injects the implicit solver.
Material scales (``Gf``, ``ell0``, ``ft``, ``E0``) always come from ``config.law``;
an injected ``law=`` overrides only the dissipation-function shape.
"""

from __future__ import annotations

from typing import Any

from .contracts import PFCanonicalParams, PFLawCallables
from .pattern_seeder import PF_PatternSeeder
from .pf_at import PFAT1SeederFFT, PFAT2SeederFFT
from .pf_czm import PFCZMSeederFFT
from .relaxation import ConstrainedRelaxationSolver, ExplicitSpectralRelaxation
from .schema import CanonicalLawConfig, DamageSeedingConfig, NamedLawConfig

_MISSING_IMPLICIT_SOLVER = (
    "equilibrium.method='implicit' requires an injected solver — e.g. "
    "tisolvers.damage.FISTASolver via NumpyGridAdapter; see "
    "docs/libs/tiprpo/contracts.md"
)

# Each subclass derives its canonical coefficients itself when law=None.
_SEEDER_BY_NAME: dict[str, type[PFCZMSeederFFT]] = {
    "czm_linear": PFCZMSeederFFT,
    "at1": PFAT1SeederFFT,
    "at2": PFAT2SeederFFT,
}


def _require_ft_e0(ft: float | None, E0: float | None, *, context: str) -> tuple[float, float]:
    """Require ``ft``/``E0``: they set the ``Y0`` nucleation floor (and ``a1`` for CZM)."""
    missing = [name for name, value in (("ft", ft), ("E0", E0)) if value is None]
    if missing:
        raise ValueError(
            f"{context} is missing required field(s) {missing}: SeederFactory "
            "needs ft and E0 (tensile strength, Young's modulus) to build a "
            "concrete seeder — they set the Wu-style Y0 nucleation floor and, "
            "for law.name='czm_linear', the CZM shape coefficient a1."
        )
    return float(ft), float(E0)


def _resolve_material_scale(
    config_law: NamedLawConfig | CanonicalLawConfig,
) -> tuple[float, float, float, float, PFCanonicalParams | None]:
    """Return ``(Gf, ell0, ft, E0, canonical)``; ``canonical`` is None for a named law."""
    if isinstance(config_law, NamedLawConfig):
        if config_law.Gf is None or config_law.ell0 is None:
            raise ValueError(
                "law block is missing required field(s) ['Gf', 'ell0']: "
                "SeederFactory needs law.Gf and law.ell0 to build a concrete "
                f"{config_law.name!r} seeder."
            )
        Gf, ell0 = float(config_law.Gf), float(config_law.ell0)
        context = f"law block (name={config_law.name!r})"
        ft, E0 = _require_ft_e0(config_law.ft, config_law.E0, context=context)
        return Gf, ell0, ft, E0, None

    canonical = config_law.to_canonical_params()
    ft, E0 = _require_ft_e0(config_law.ft, config_law.E0, context="law block (canonical)")
    return canonical.Gf, canonical.ell0, ft, E0, canonical


class SeederFactory:
    """Creates the wired :class:`PF_PatternSeeder` from a :class:`DamageSeedingConfig`."""

    @staticmethod
    def create(
        config: DamageSeedingConfig,
        *,
        solver: ConstrainedRelaxationSolver | None = None,
        law: PFCanonicalParams | PFLawCallables | None = None,
    ) -> PF_PatternSeeder:
        """Build the seeder selected by ``config.law`` and ``config.equilibrium``.

        Args:
            solver: ``tisolvers``-compatible solver; required iff the method is ``implicit``.
            law: Custom law overriding only the shape of ``config.law``.

        Returns:
            Seeder whose ``.engine`` is consumed by :meth:`PF_PatternSeeder.run_equilibrium`.
        """
        if config.equilibrium.method == "implicit" and solver is None:
            raise ValueError(_MISSING_IMPLICIT_SOLVER)

        Gf, ell0, ft, E0, canonical = _resolve_material_scale(config.law)

        if law is not None:
            seeder = SeederFactory._build_with_injected_law(law, ell0=ell0, Gf=Gf, ft=ft, E0=E0)
        elif isinstance(config.law, NamedLawConfig):
            seeder = SeederFactory._build_named_law(config.law, ell0=ell0, Gf=Gf, ft=ft, E0=E0)
        elif isinstance(config.law, CanonicalLawConfig):
            assert canonical is not None
            resolved = canonical
            # AT2 carrier skips the base czm_params guard; see lesson L056
            seeder = PFAT2SeederFFT(ell0=ell0, Gf=Gf, ft=ft, E0=E0, law=resolved)
        else:  # pragma: no cover
            raise TypeError(f"Unsupported law config type: {type(config.law).__name__}")

        engine = solver if config.equilibrium.method == "implicit" else ExplicitSpectralRelaxation()
        return PF_PatternSeeder(seeder, engine=engine)

    @staticmethod
    def _build_named_law(
        named: NamedLawConfig, *, ell0: float, Gf: float, ft: float, E0: float
    ) -> PFCZMSeederFFT:
        """Build a named-law seeder exactly as direct instantiation would (``law`` omitted)."""
        seeder_cls = _SEEDER_BY_NAME[named.name]
        kwargs: dict[str, Any] = {"ell0": ell0, "Gf": Gf, "ft": ft, "E0": E0}
        if named.c_alpha is not None:
            kwargs["c_alpha"] = named.c_alpha
        return seeder_cls(**kwargs)

    @staticmethod
    def _build_with_injected_law(
        law: PFCanonicalParams | PFLawCallables, *, ell0: float, Gf: float, ft: float, E0: float
    ) -> PFCZMSeederFFT:
        """Build a seeder for an injected law (canonical params use the AT2 carrier)."""
        seeder_cls = PFAT2SeederFFT if isinstance(law, PFCanonicalParams) else PFCZMSeederFFT
        return seeder_cls(ell0=ell0, Gf=Gf, ft=ft, E0=E0, law=law)


__all__ = ["SeederFactory"]
