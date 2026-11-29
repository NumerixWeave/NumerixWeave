"""Which generated plasticity laws an isotropic J2 card route can run, and with what parameters.

Taichi-free. Apps call :func:`check_generated_isotropic_card` on a card's flat parameter
mapping; it raises ``ValueError`` with the reason when the law cannot run on an isotropic J2
return map, and returns the parameters as floats otherwise.

Facts about the generated laws that the manifest does not carry live here:

- ``KinematicHardening_v1`` laws evolve a backstress at every point; an isotropic J2 return
  map stores only the accumulated plastic strain.
- ``IsotropicHardeningCoupled_v1`` laws evaluate ``R(p, edot, T)`` as one non-separable
  function, so routes that need ``get_R(p, yield_scale)``/``get_Q(T)`` separately (the
  anisotropic and Hencky bricks) cannot use them; only ``eval_components`` routes can.
- A law listed in :data:`RATE_COUPLED_GENERATED_PARAMETERS` folds a strain-rate coupling into
  ``R`` while its ``dR`` is the plastic-strain derivative only. With the listed parameter
  nonzero a return map's Newton slope misses ``dR/d(edot) / dt``, so the card is refused.
"""

from __future__ import annotations

from collections.abc import Mapping

from . import registry

__all__ = [
    "ISOTROPIC_GENERATED_CONTRACTS",
    "RATE_COUPLED_GENERATED_PARAMETERS",
    "SEPARABLE_GENERATED_CONTRACTS",
    "check_generated_isotropic_card",
    "isotropic_generated_laws",
]

#: Contracts whose laws are an isotropic flow resistance read through ``eval_components``.
ISOTROPIC_GENERATED_CONTRACTS = frozenset(
    {"VoceHardeningModel", "IsotropicHardening_v1", "IsotropicHardeningCoupled_v1"}
)

#: Isotropic contracts whose ``get_R(p, yield_scale)``, ``get_dR`` and ``get_Q(T)`` are separate
#: factors, as the separable static-yield adapter of the anisotropic bricks requires.
SEPARABLE_GENERATED_CONTRACTS = frozenset({"VoceHardeningModel", "IsotropicHardening_v1"})

#: Generated law -> parameter that switches on a strain-rate coupling inside ``R``.
RATE_COUPLED_GENERATED_PARAMETERS = {"ZerilliArmstrong": "C4"}


def isotropic_generated_laws() -> list[str]:
    """Registered generated plasticity laws with an isotropic contract, sorted."""
    return [
        name
        for name in registry.list_laws("plasticity")
        if registry.get("plasticity", name).generated
        and registry.get("plasticity", name).contract in ISOTROPIC_GENERATED_CONTRACTS
    ]


def check_generated_isotropic_card(name: str, params: Mapping[str, object]) -> dict[str, float]:
    """Check that the generated law ``name`` can run on an isotropic J2 card with ``params``.

    Returns the parameters as floats. Raises ``ValueError`` for an unknown or hand-written
    law, a kinematic-hardening law, a parameter mapping that
    :func:`ticonstit.registry.check_plasticity_parameters` refuses (a table or string value is
    reported as a scalar-only limitation), or a rate-coupled parameter set.
    """
    try:
        spec = registry.get("plasticity", name)
    except KeyError:
        raise ValueError(
            f"unknown plasticity law {name!r}. Generated isotropic laws: "
            f"{isotropic_generated_laws()}."
        ) from None
    if not spec.generated:
        raise ValueError(f"plasticity law {name!r} is hand-written, not a generated law.")
    if spec.contract not in ISOTROPIC_GENERATED_CONTRACTS:
        raise ValueError(
            f"type={name!r} implements contract {spec.contract!r}: kinematic-hardening laws "
            "evolve a backstress at every point, and the isotropic J2 return maps store only "
            f"the accumulated plastic strain. Generated isotropic laws: "
            f"{isotropic_generated_laws()}."
        )
    try:
        checked = registry.check_plasticity_parameters(name, params)
    except TypeError as exc:
        raise ValueError(
            f"{exc} A card's Plastic block holds scalar parameters only, so a law that needs "
            "a table or a string parameter cannot be named from a card."
        ) from None
    rate_parameter = RATE_COUPLED_GENERATED_PARAMETERS.get(name)
    if rate_parameter is not None and checked.get(rate_parameter, 0.0) != 0.0:
        raise ValueError(
            f"{name} with {rate_parameter}={checked[rate_parameter]!r} couples the strain rate "
            "into its flow stress R, but the law's hardening slope dR is the plastic-strain "
            "derivative only, so the return map's Newton slope would miss the strain-rate "
            f"term. Set {rate_parameter}: 0 (rate-independent flow stress)."
        )
    return checked
