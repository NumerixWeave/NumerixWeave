"""Phase-field models; importing this package pre-registers the first-party models.

Registration goes through :func:`tipf.Models.registry.preregister` only, so importing
``tipf.Models`` never imports a concrete model module or Taichi; the class is imported
by :func:`tipf.Models.registry.resolve` when a simulation is built.
"""

from __future__ import annotations

from tipf.Models.registry import BoundaryFieldSpec, ModelCapabilities, preregister

# KKSModel picks its initial condition from InitialConditionRegistry.CASE_1..CASE_9
# (a unit test pins this tuple); BinaryAllenCahn always seeds a tanh front.
KKS_INITIAL_CONDITIONS: tuple[str, ...] = tuple(f"CASE_{index}" for index in range(1, 10))
BINARY_INITIAL_CONDITIONS: tuple[str, ...] = ("tanh_front",)

# "multiphase_kks" (default physics.model) -> KKSModel. Capabilities are the kernels'
# hardcoded arity (3 phases, 1 species, binary-dilute), so SimConfig rejects other
# arities up front. supports_anisotropy refers to the injectable AnisotropyKernel, which
# physics.anisotropy.kind selects; "cubic" also needs a 2-D grid and explicit_fd.
preregister(
    "multiphase_kks",
    module="tipf.Models.kks",
    attr="KKSModel",
    capabilities=ModelCapabilities(
        n_phases=3,
        n_species=1,
        supports_anisotropy=True,
        boundary_fields=(
            BoundaryFieldSpec(
                "phis",
                "n_phases",
                simplex=True,
                unit_interval=True,
            ),
            BoundaryFieldSpec("c", "n_species"),
        ),
        initial_conditions=KKS_INITIAL_CONDITIONS,
        default_initial_condition="CASE_2",
        isothermal=True,
    ),
)

# "binary_allen_cahn": one non-conserved order parameter, no species, no temperature
# fields, no AnisotropyKernel injection point.
preregister(
    "binary_allen_cahn",
    module="tipf.Models.binary_ac",
    attr="BinaryAllenCahn",
    capabilities=ModelCapabilities(
        n_phases=1,
        n_species=0,
        supports_anisotropy=False,
        boundary_fields=(BoundaryFieldSpec("phis", 1, unit_interval=True),),
        initial_conditions=BINARY_INITIAL_CONDITIONS,
        default_initial_condition="tanh_front",
        isothermal=False,
    ),
)

# Name reserved for a grand-potential (Steinbach) model implementing
# ConcentrationCouplingMixin; nothing is registered for it.

__all__ = [
    "BINARY_INITIAL_CONDITIONS",
    "KKS_INITIAL_CONDITIONS",
    "BoundaryFieldSpec",
    "ModelCapabilities",
]
