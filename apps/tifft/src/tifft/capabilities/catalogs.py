"""Source-evidenced TiFFT catalogs, demo templates, and guided workflows."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import yaml

from nw_capabilities.contracts import (
    Catalog,
    CatalogEntry,
    CompatibilityPredicate,
    CompatibilityRange,
    DocumentBody,
    EvidenceKind,
    EvidenceRef,
    SemanticVersion,
    SupportMaturity,
    Template,
    VersionDomain,
    Workflow,
    WorkflowStep,
)
from nw_capabilities.experimental import OPT_IN_FIELD
from nw_capabilities.strict_yaml import about_case
from tifft.Sim_managers.config.loader import ConfigLoader

from .demo_sources import demo_tree
from .documents import APP_ID, DOCUMENT_VERSION
from .guided_setup import seed_groups

_V1 = SemanticVersion(major=1, minor=0, patch=0)
_DEMO_HEADING = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


def _compatibility() -> CompatibilityPredicate:
    return CompatibilityPredicate(
        app_id=APP_ID,
        schema_version=CompatibilityRange(
            domain=VersionDomain.DOCUMENT_SCHEMA,
            min_inclusive=DOCUMENT_VERSION,
            max_exclusive=SemanticVersion(major=2, minor=0, patch=0),
        ),
    )


def _revision(entries: Sequence[CatalogEntry]) -> str:
    encoded = json.dumps(
        [entry.model_dump(mode="json") for entry in entries],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _catalog(
    catalog_id: str,
    title: str,
    entries: Iterable[CatalogEntry],
    *,
    description: str,
) -> Catalog:
    values = tuple(entries)
    return Catalog(
        id=catalog_id,
        title=title,
        revision=_revision(values),
        entries=values,
        description=description,
    )


def _evidence(kind: EvidenceKind, reference: str, note: str = "") -> EvidenceRef:
    return EvidenceRef(kind=kind, reference=reference, note=note)


def _entry(
    value: Any,
    label: str,
    description: str,
    *evidence: EvidenceRef,
    available: bool = True,
    unavailable_reason: str = "",
    maturity: SupportMaturity = SupportMaturity.BETA,
) -> CatalogEntry:
    """A catalog record whose support claim is carried as neutral metadata."""
    return CatalogEntry(
        value=value,
        label=label,
        description=description,
        available=available,
        unavailable_reason=unavailable_reason,
        evidence=tuple(evidence),
        maturity=maturity.value,
        support_source="current TiFFT source and focused tests",
    )


def _evp_material_entries() -> tuple[CatalogEntry, ...]:
    """Small-strain EVP materials: every registered ticonstit plasticity law except ``Elastic``.

    ``type`` names the hardening law; the yield surface comes from ``Criterion`` and the update
    from ``Behaviour`` (``AssociativeAnisotropicPlasticity`` for anisotropic criteria).
    """
    from ticonstit import registry

    demo = "examples/fft/demos/07_anisotropic_plasticity/config.yaml"
    entries = []
    for name in registry.list_laws("plasticity"):
        if name == "Elastic":
            continue
        entries.append(
            _entry(
                name,
                f"{name} (small-strain EVP)",
                "Small-strain elasto-viscoplastic material with this registered hardening law "
                "(Plastic block; optional Criterion and Behaviour).",
                _evidence(EvidenceKind.DEMO, demo)
                if name == "PowerLawSimp"
                else _evidence(
                    EvidenceKind.DOCUMENT, "libs/ticonstit/src/ticonstit/Mat_Obj_builder.py"
                ),
                maturity=SupportMaturity.BETA
                if name == "PowerLawSimp"
                else SupportMaturity.EXPERIMENTAL,
            )
        )
    return tuple(entries)


def build_catalogs() -> tuple[Catalog, ...]:
    """Expose current schema/runtime choices with unavailable states made explicit."""
    schema = "apps/tifft/src/tifft/Sim_managers/config/schema.py"
    solver_factory = "apps/tifft/src/tifft/Sim_managers/factories/solver_factory.py"
    return (
        _catalog(
            "tifft.loading.controls",
            "TiFFT loading controls",
            (
                _entry(
                    "strain",
                    "Small-strain tensor",
                    "Six validated Voigt strain components.",
                    _evidence(
                        EvidenceKind.DEMO,
                        "examples/fft/demos/03_linear_elasticity_homogenization/config.yaml",
                    ),
                    maturity=SupportMaturity.STABLE,
                ),
                _entry(
                    "deformation_gradient",
                    "Finite deformation gradient",
                    "Nine validated components of the full deformation-gradient tensor.",
                    _evidence(
                        EvidenceKind.DEMO,
                        "examples/fft/demos/05_hyperelasticity_homogenization/config.yaml",
                    ),
                    maturity=SupportMaturity.STABLE,
                ),
                *(
                    _entry(
                        control,
                        control.replace("_", " ").title(),
                        "Accepted by the document schema for forward discovery only.",
                        _evidence(EvidenceKind.DOCUMENT, f"{schema}#LoadingConfig"),
                        available=False,
                        unavailable_reason=(
                            f"loading.control={control!r} is schema-visible but its solve strategy is not implemented."
                        ),
                        maturity=SupportMaturity.EXPERIMENTAL,
                    )
                    for control in ("stress", "mixed", "displacement")
                ),
            ),
            description="Runtime support is intentionally narrower than the document grammar.",
        ),
        _catalog(
            "tifft.loading.schedules",
            "TiFFT loading schedules",
            (
                _entry(
                    "component",
                    "Per-component",
                    "Each configured loading component supplies its own value or ramp.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#LoadingConfig"),
                    maturity=SupportMaturity.STABLE,
                ),
                _entry(
                    "multiplicative_pure_shear",
                    "Multiplicative pure shear",
                    "Finite-strain-only coupled schedule derived from the Fxx loading component.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#LoadingConfig"),
                ),
            ),
            description="Loading schedules validated by the TiFFT configuration authority.",
        ),
        _catalog(
            "tifft.microstructure.types",
            "TiFFT microstructure sources",
            (
                _entry(
                    "random_spheres",
                    "Random spheres",
                    "Deterministic seeded generator with phase labels 0 through nphases - 1.",
                    _evidence(
                        EvidenceKind.TEST,
                        "apps/tifft/tests/unit/factories/test_microstructure_factory.py",
                    ),
                    maturity=SupportMaturity.STABLE,
                ),
                _entry(
                    "voxel_file",
                    "Voxel archive",
                    "Contained .npz archive holding an integer phase field; inspect it before phase assignment.",
                    _evidence(
                        EvidenceKind.DEMO,
                        "examples/fft/demos/03_linear_elasticity_homogenization/config.yaml",
                    ),
                    maturity=SupportMaturity.STABLE,
                ),
                _entry(
                    "composite_boxel_bundle",
                    "Composite-boxel bundle",
                    "Precomputed composite-boxel bundle (pure, pair and mixture voxels) with "
                    "the composite_boxel options.",
                    _evidence(EvidenceKind.DEMO, "examples/fft/composite_boxel_4phase/config.yaml"),
                ),
                _entry(
                    "order_parameter_voxel",
                    "Order-parameter voxel archive",
                    "Schema-visible handoff format.",
                    _evidence(
                        EvidenceKind.DOCUMENT,
                        "libs/tiprpo/src/tiprpo/pre/microstructure/schema.py#OrderParameterVoxelParams",
                    ),
                    available=False,
                    unavailable_reason=(
                        "The current TiFFT MicrostructureFactory does not dispatch order_parameter_voxel inputs."
                    ),
                    maturity=SupportMaturity.EXPERIMENTAL,
                ),
            ),
            description="Only factory-dispatched sources are offered as runnable choices.",
        ),
        _catalog(
            "tifft.physics.formulations",
            "TiFFT mechanics formulations",
            (
                _entry(
                    "small_strain",
                    "Small strain",
                    "Symmetric small-strain FFT-Galerkin mechanics.",
                    _evidence(
                        EvidenceKind.DEMO,
                        "examples/fft/demos/03_linear_elasticity_homogenization/config.yaml",
                    ),
                    maturity=SupportMaturity.STABLE,
                ),
                _entry(
                    "finite_strain",
                    "Finite strain",
                    "Full deformation-gradient mechanics with material-factory dispatch.",
                    _evidence(
                        EvidenceKind.DEMO,
                        "examples/fft/demos/05_hyperelasticity_homogenization/config.yaml",
                    ),
                    maturity=SupportMaturity.STABLE,
                ),
            ),
            description="Mechanics formulations proven by current TiFFT demo and integration coverage.",
        ),
        _catalog(
            "tifft.damage.models",
            "TiFFT damage models",
            (
                _entry(
                    "none",
                    "No damage",
                    "Mechanical-only configuration.",
                    _evidence(
                        EvidenceKind.DEMO,
                        "examples/fft/demos/03_linear_elasticity_homogenization/config.yaml",
                    ),
                    maturity=SupportMaturity.STABLE,
                ),
                _entry(
                    "phase_field",
                    "Phase field",
                    "Staggered phase-field damage path.",
                    _evidence(
                        EvidenceKind.DEMO,
                        "examples/fft/demos/07_seeded_damage_npz/config.yaml",
                    ),
                    maturity=SupportMaturity.BETA,
                ),
                _entry(
                    "GTN",
                    "GTN",
                    "Reserved schema value.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#DamagePhysicsConfig"),
                    available=False,
                    unavailable_reason="damage.model='GTN' is reserved and rejected by the current runtime.",
                    maturity=SupportMaturity.EXPERIMENTAL,
                ),
            ),
            description="Runtime availability follows the current fail-closed damage validator.",
        ),
        _catalog(
            "tifft.damage.couplings",
            "TiFFT damage coupling",
            (
                _entry(
                    "staggered",
                    "Staggered",
                    "Current phase-field coupling path.",
                    _evidence(
                        EvidenceKind.DEMO,
                        "examples/fft/demos/02_constrained_damage/config.yaml",
                    ),
                    maturity=SupportMaturity.BETA,
                ),
                _entry(
                    "monolithic",
                    "Monolithic",
                    "Reserved schema value.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#DamagePhysicsConfig"),
                    available=False,
                    unavailable_reason="damage.coupling='monolithic' is reserved and rejected by the current runtime.",
                    maturity=SupportMaturity.EXPERIMENTAL,
                ),
            ),
            description="Coupling support follows the runtime validator, not just schema acceptance.",
        ),
        _catalog(
            "tifft.material.types",
            "TiFFT material models",
            (
                _entry(
                    "Elastic",
                    "Elastic",
                    "Isotropic with bulk/shear or Young's-modulus/Poisson-ratio values, or "
                    "anisotropic with a 6x6 stiffness (model: anisotropic).",
                    _evidence(
                        EvidenceKind.DEMO,
                        "examples/fft/demos/03_linear_elasticity_homogenization/config.yaml",
                    ),
                    maturity=SupportMaturity.STABLE,
                ),
                _entry(
                    "J2FiniteStrain",
                    "Finite-strain J2 plasticity",
                    "History-dependent log-strain J2 material.",
                    _evidence(
                        EvidenceKind.TEST,
                        "apps/tifft/tests/integration/aniso/test_anisotropic_manager_workflows.py",
                    ),
                ),
                _entry(
                    "ElasticAnisotropic",
                    "Anisotropic elastic",
                    "Finite-strain anisotropic elastic law in the material frame; the same law as "
                    "type Elastic with an anisotropic Elastic block.",
                    _evidence(
                        EvidenceKind.TEST,
                        "apps/tifft/tests/integration/aniso/test_stateless_oriented_route.py",
                    ),
                ),
                _entry(
                    "HyperElasticHGO",
                    "Fibre-reinforced HGO",
                    "Material-frame HGO law with provider-owned orientation data.",
                    _evidence(
                        EvidenceKind.DEMO,
                        "examples/fft/demos/06_woven_fibre_orientation/config.yaml",
                    ),
                ),
                _entry(
                    "LogStrainHill",
                    "Finite-strain Hill plasticity",
                    "History-dependent oriented Hill material; use the specialized woven example as evidence.",
                    _evidence(
                        EvidenceKind.TEST,
                        "apps/tifft/tests/integration/aniso/test_woven_fibre_demo.py",
                    ),
                ),
                _entry(
                    "HyperElasticNeoHookeanLogJ",
                    "Neo-Hookean (log J)",
                    "Finite-strain Neo-Hookean law with a logarithmic volumetric term "
                    "(NeoHookeanLogJ block).",
                    _evidence(
                        EvidenceKind.DEMO,
                        "examples/fft/demos/05_hyperelasticity_homogenization/config.yaml",
                    ),
                ),
                *_evp_material_entries(),
            ),
            description="Material values follow current MaterialFactory dispatch and its focused integration coverage.",
        ),
        _catalog(
            "tifft.fft.backends",
            "TiFFT backends",
            (
                _entry(
                    "auto",
                    "Automatic FFT selection",
                    "Use qualified field transforms on FP64 CUDA and PyTorch elsewhere.",
                    _evidence(
                        EvidenceKind.TEST,
                        "apps/tifft/tests/unit/factories/test_fft_backend_factory.py",
                    ),
                    maturity=SupportMaturity.STABLE,
                ),
                _entry(
                    "pytorch",
                    "PyTorch FFT",
                    "Portable tensor FFT backend.",
                    _evidence(
                        EvidenceKind.TEST,
                        "apps/tifft/tests/unit/factories/test_fft_backend_factory.py",
                    ),
                    maturity=SupportMaturity.STABLE,
                ),
                _entry(
                    "taichi_f64",
                    "Taichi f64 FFT",
                    "Explicit reference backend for validation-oriented runs.",
                    _evidence(
                        EvidenceKind.TEST,
                        "apps/tifft/tests/unit/factories/test_fft_backend_factory.py",
                    ),
                ),
                _entry(
                    "cufft",
                    "Direct cuFFT",
                    "CUDA FFT on existing tensor layouts. Stable in FP64 and experimental in FP32.",
                    _evidence(EvidenceKind.TEST, "apps/tifft/tests/unit/math/test_fft_cufft.py"),
                    maturity=SupportMaturity.STABLE,
                ),
            ),
            description="The manager resolves automatic selection before constructing the tensor FFT.",
        ),
        _catalog(
            "tifft.fft.schemes",
            "TiFFT frequency schemes",
            tuple(
                _entry(
                    scheme,
                    label,
                    description,
                    _evidence(
                        EvidenceKind.DOCUMENT,
                        "apps/tifft/src/tifft/Sim_managers/factories/operator_factory.py",
                    ),
                    maturity=SupportMaturity.STABLE
                    if scheme == "standard"
                    else SupportMaturity.BETA,
                )
                for scheme, label, description in (
                    ("standard", "Standard", "Classical FFT-Galerkin discretization."),
                    ("rotated", "Rotated", "Willot rotated frequency discretization."),
                    (
                        "fd",
                        "Finite difference",
                        "Finite-difference-consistent frequency discretization.",
                    ),
                    (
                        "central",
                        "Central difference",
                        "Central-difference frequency discretization.",
                    ),
                )
            ),
            description="OperatorFactory dispatches exactly these source-backed schemes.",
        ),
        _catalog(
            "tifft.fft.phase-field-schemes",
            "TiFFT phase-field frequency schemes",
            (
                _entry(
                    "standard",
                    "Standard physical frequency",
                    "Continuous physical Fourier symbol D_i = i q_i.",
                    _evidence(
                        EvidenceKind.DOCUMENT,
                        "apps/tifft/src/tifft/SimManager/SimData.py",
                    ),
                    maturity=SupportMaturity.STABLE,
                ),
            ),
            description="Phase-field Helmholtz operators use standard physical frequencies.",
        ),
        _catalog(
            "tifft.fft.nyquist",
            "TiFFT Nyquist conventions",
            (
                _entry(
                    "component",
                    "Component",
                    "Default convention; zeroes Nyquist components individually.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#FFTSolverConfig"),
                    maturity=SupportMaturity.STABLE,
                ),
                _entry(
                    "plane",
                    "Plane",
                    "GooseFFT-compatible even-grid Nyquist-plane convention.",
                    _evidence(
                        EvidenceKind.DEMO,
                        "examples/fft/demos/04_linear_elasticity_spheres/config.yaml",
                    ),
                ),
                _entry(
                    "native",
                    "Native (rotated/fd only)",
                    "Keeps the even-axis Nyquist bin for the rotated/fd forward-difference "
                    "symbols so single-voxel compliant layers are resolved on even grids.",
                    _evidence(
                        EvidenceKind.TEST,
                        "apps/tifft/tests/integration/wiring/test_nyquist_native_laminate.py",
                    ),
                ),
            ),
            description="Nyquist treatment is relevant only to even heterogeneous grids.",
        ),
        _catalog(
            "tifft.solver.mechanical.linear",
            "TiFFT mechanical linear solvers",
            tuple(
                _entry(
                    value,
                    label,
                    description,
                    _evidence(EvidenceKind.DOCUMENT, solver_factory),
                    maturity=SupportMaturity.STABLE if value == "cg" else SupportMaturity.BETA,
                )
                for value, label, description in (
                    ("cg", "CG", "Conjugate gradient for symmetric positive-definite systems."),
                    ("gmres", "GMRES", "General restarted Krylov solver (krylov_restart)."),
                    (
                        "fgmres",
                        "Flexible GMRES",
                        "Restarted flexible GMRES for a preconditioner that changes between "
                        "iterations (krylov_restart).",
                    ),
                    ("bicgstab", "BiCGSTAB", "Bi-conjugate-gradient stabilized solver."),
                    (
                        "minres",
                        "MINRES",
                        "Symmetry-aware solver for indefinite finite-strain tangents.",
                    ),
                )
            ),
            description="Every listed value is dispatched by the TiFFT SolverFactory.",
        ),
        _catalog(
            "tifft.solver.preconditioners",
            "TiFFT preconditioners",
            (
                _entry(
                    "none",
                    "None",
                    "Use the unpreconditioned solver path.",
                    _evidence(EvidenceKind.DOCUMENT, solver_factory),
                ),
                _entry(
                    "diagonal",
                    "Diagonal",
                    "Projected voxel diagonal; strain-Galerkin linear CG only.",
                    _evidence(EvidenceKind.DOCUMENT, solver_factory),
                ),
                _entry(
                    "reference_green",
                    "Reference Green",
                    "Reference-medium Green operator Gamma0; strain-Galerkin, linear or Newton.",
                    _evidence(
                        EvidenceKind.TEST,
                        "apps/tifft/tests/integration/manager/test_manager_knob_wiring.py",
                    ),
                ),
                _entry(
                    "green",
                    "Green (J-FFT)",
                    "Spectral Green preconditioner of the displacement_jfft formulation.",
                    _evidence(
                        EvidenceKind.TEST,
                        "apps/tifft/tests/integration/manager/test_unified_manager.py",
                    ),
                ),
                _entry(
                    "green_jacobi",
                    "Green-Jacobi (J-FFT)",
                    "Green preconditioner with a Jacobi correction; displacement_jfft only.",
                    _evidence(
                        EvidenceKind.TEST,
                        "apps/tifft/tests/integration/manager/test_unified_manager.py",
                    ),
                ),
            ),
            description=(
                "Preconditioner choices are recorded by SolverFactory and installed at the "
                "strategy layer; green/green_jacobi belong to displacement_jfft, diagonal and "
                "reference_green to strain_galerkin."
            ),
        ),
        _catalog(
            "tifft.solver.mechanical.composite-jacobian",
            "TiFFT composite-boxel Jacobian policies",
            (
                _entry(
                    "exact",
                    "Exact",
                    "Default. The Krylov operator keeps the exact damaged composite "
                    "tangent, so every existing deck stays byte-identical.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#MechanicalSolverConfig"),
                    maturity=SupportMaturity.STABLE,
                ),
                _entry(
                    "floor",
                    "Floor",
                    "Clamps the damage-induced contrast on composite boxels inside the "
                    "Krylov operator at solver.mechanical.composite_jacobian_floor, which "
                    "is required in (0, 1] for this policy. Forces Newton.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#MechanicalSolverConfig"),
                    _evidence(
                        EvidenceKind.DOCUMENT,
                        "apps/tifft/src/tifft/Sim_managers/wiring/sim_data_bridge.py",
                    ),
                ),
                _entry(
                    "undamaged",
                    "Undamaged",
                    "Uses the undamaged composite tangent inside the Krylov operator. "
                    "Forces Newton and never changes Calc_Stress or Apply_C_deps.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#MechanicalSolverConfig"),
                    _evidence(
                        EvidenceKind.DOCUMENT,
                        "apps/tifft/src/tifft/Sim_managers/wiring/sim_data_bridge.py",
                    ),
                ),
            ),
            description=(
                "Solver-only operator selection for small-strain ComBo scalar-g decks. "
                "'floor' and 'undamaged' are rejected with formulation='displacement_jfft', "
                "which is linear-only."
            ),
        ),
        _catalog(
            "tifft.solver.mechanical.nk-eta",
            "TiFFT Newton-Krylov forcing terms",
            (
                _entry(
                    "constant",
                    "Constant forcing",
                    "TiFFT default. Every Krylov solve uses solver.mechanical."
                    "nk_eta_constant; it overrides the tisolvers library default because "
                    "loose forcing stalls the plastic operator.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#MechanicalSolverConfig"),
                    _evidence(
                        EvidenceKind.DOCUMENT, "apps/tifft/src/tifft/SimManager/SimManager.py"
                    ),
                    maturity=SupportMaturity.STABLE,
                ),
                _entry(
                    "eisenstat_walker",
                    "Eisenstat-Walker",
                    "Adaptive forcing term from the tisolvers NewtonKrylov library default.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#MechanicalSolverConfig"),
                    _evidence(
                        EvidenceKind.DOCUMENT, "apps/tifft/src/tifft/SimManager/SimManager.py"
                    ),
                ),
            ),
            description=(
                "Forcing-term choice for the outer Newton-Krylov solve; the remaining "
                "nk_* knobs are plain numbers and booleans carried by the schema."
            ),
        ),
        _catalog(
            "tifft.pf.types",
            "TiFFT phase-field crack drives",
            (
                _entry(
                    "asb",
                    "Adiabatic shear band",
                    "Deviatoric-energy crack drive; the schema default.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#PFModelParams"),
                    maturity=SupportMaturity.STABLE,
                ),
                _entry(
                    "spall",
                    "Spall",
                    "Volumetric tensile-energy crack drive.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#PFModelParams"),
                    maturity=SupportMaturity.STABLE,
                ),
                _entry(
                    "spectral",
                    "Miehe spectral",
                    "Tension/compression spectral split crack drive.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#PFModelParams"),
                ),
                _entry(
                    "modal_amor",
                    "Modal Amor",
                    "Experimental stiffness-eigenmode split whose isotropic limit is Amor. "
                    "It is a MATCHED PAIR: mechanical_degradation must also be 'modal_amor', "
                    "or the configuration is rejected unless allow_split_mismatch is set.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#PFModelParams"),
                    _evidence(
                        EvidenceKind.TEST,
                        "apps/tifft/tests/unit/config/test_modal_amor_pf_schema.py",
                    ),
                    maturity=SupportMaturity.EXPERIMENTAL,
                ),
                _entry(
                    "coupled",
                    "Coupled asb and spall",
                    "Two crack drives on one damage field; params is a CoupledPFParams "
                    "block. Rejected together with mechanical_degradation='modal_amor'.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#PFModelParams"),
                ),
            ),
            description=(
                "PFModelParams.pf_type values. Availability is a matched-pair property, "
                "so the value alone does not decide acceptance."
            ),
        ),
        _catalog(
            "tifft.pf.material-families",
            "TiFFT pure-material phase-field families",
            (
                _entry(
                    "canonical",
                    "Canonical (low-level coefficients)",
                    "The default model: xi, m, a1..a3, c_alpha as given; selects no law, so xi, "
                    "a1 and a2 are required (m=2, a3=0 when absent). AT1 is xi=1 with "
                    "(m, a1, a2, a3) = (2, 2, -0.5, 0).",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#PFParams"),
                    maturity=SupportMaturity.STABLE,
                ),
                _entry(
                    "at2_miehe",
                    "AT2 / Miehe",
                    "Quadratic crack density (xi=0), no nucleation threshold.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#PFParams"),
                    maturity=SupportMaturity.STABLE,
                ),
                _entry(
                    "wu_pfczm",
                    "Wu PF-CZM",
                    "xi=2, c_alpha=pi, strength-gated at psi = ft^2/(2E); requires ft "
                    "and a scalar E on the Elastic block.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#PFParams"),
                ),
                _entry(
                    "smeared_cohesive",
                    "Yarn transverse fixed-crack cohesive plane",
                    "On a pure material only with the yarn_cohesive block (crack-plane "
                    "normal, sigma_n; sigma_s, G_IIc, bk_eta, beta, crack_spacing default "
                    "to the neutral values): the material keeps its exact (anisotropic) "
                    "stiffness and fails only across one fiber-parallel plane through the "
                    "ticonstit mixed-mode cohesive law -- nucleation at |t| = f_t(B), "
                    "closed-form directional degradation with contact, transactional "
                    "mode-mix history. The crack normal reaches the kernels through a "
                    "per-voxel provider (fixed per material today). Requires pf_type "
                    "'spall', mechanical_degradation 'isotropic', a stateless Elastic "
                    "carrier without an orientation palette, the heterogeneous PF "
                    "assembly; fenced from displacement_jfft and anisotropic ell. The "
                    "optional yarn_cohesive.fiber_rupture block adds a SECOND plane with "
                    "normal = fiber axis and its own damage channel phi_F (output "
                    "damage_fiber_m<id>_full): tension-triggered initiation at X_t, "
                    "mixed-mode growth, coupled two-plane condensation, restricted compact "
                    "FD Neumann regularization on the yarn's voxels only.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#YarnCohesiveParams"),
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#FiberRupturePlaneParams"),
                    _evidence(
                        EvidenceKind.TEST,
                        "apps/tifft/tests/integration/domains/test_yarn_cohesive.py",
                    ),
                    _evidence(
                        EvidenceKind.TEST,
                        "apps/tifft/tests/integration/domains/test_fiber_rupture.py",
                    ),
                    maturity=SupportMaturity.EXPERIMENTAL,
                ),
            ),
            description=(
                "PFParams.model values: the phase-field family of ONE pure material's "
                "PF_model.params (composite boxels have their own catalog)."
            ),
        ),
        _catalog(
            "tifft.composite.pf-families",
            "TiFFT composite-boxel phase-field families",
            (
                _entry(
                    "canonical",
                    "Canonical interface surface",
                    "Purely energetic interface (Gc, ell) on every composite boxel with the "
                    "stated xi, a1, a2 (required; AT1: xi=1, c_alpha=8/3). The default when "
                    "composite_boxel.pf is given.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#CompositeBoxelPFParams"),
                    maturity=SupportMaturity.STABLE,
                ),
                _entry(
                    "at2_miehe",
                    "AT2 / Miehe",
                    "Rejected for composite boxels: alpha'(0)=0 leaves no nucleation "
                    "threshold to calibrate. Pure voxels may still select it.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#CompositeBoxelConfig"),
                    available=False,
                    unavailable_reason="fail-closed on composite boxels (xi=0 has no strength gate)",
                ),
                _entry(
                    "wu_pfczm",
                    "Wu PF-CZM on the composite population",
                    "xi=2, c_alpha=pi, strength-gated at psi = ft^2/(2E); requires ft and "
                    "the calibration modulus E on composite_boxel.pf.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#CompositeBoxelPFParams"),
                    _evidence(
                        EvidenceKind.TEST,
                        "apps/tifft/tests/integration/domains/test_combo_wu_mixed_family.py",
                    ),
                ),
                _entry(
                    "smeared_cohesive",
                    "Smeared mixed-mode cohesive interface",
                    "The ticonstit mixed-mode cohesive law as the interface degradation of "
                    "each composite PAIR boxel: closed-form series condensation "
                    "C_box(phi, contact), nucleation at |t_Gamma| = f_t(B), per-boxel "
                    "eta_Gamma from the per-axis spacing, transactional mode-mix history. "
                    "Requires sigma_n and E; sigma_s, G_IIc, bk_eta, beta default to the "
                    "neutral triple + beta=100. Multiphase junctions run wu_pfczm at "
                    "ft=sigma_n. Requires the heterogeneous PF assembly; fenced from "
                    "anisotropic ell.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#CompositeBoxelPFParams"),
                    _evidence(
                        EvidenceKind.TEST,
                        "apps/tifft/tests/integration/domains/test_combo_smeared_cohesive.py",
                    ),
                    maturity=SupportMaturity.EXPERIMENTAL,
                ),
            ),
            description=(
                "CompositeBoxelPFParams.model values: the COMPOSITE population's phase-field "
                "family, chosen independently of the pure voxels' PF_model."
            ),
        ),
        _catalog(
            "tifft.pf.mechanical-degradations",
            "TiFFT mechanical degradation splits",
            (
                _entry(
                    "isotropic",
                    "Isotropic",
                    "Default. One scalar g(phi) multiplies the whole stiffness.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#PFModelParams"),
                    maturity=SupportMaturity.STABLE,
                ),
                _entry(
                    "spectral",
                    "Miehe spectral split",
                    "Full tension/compression split of this phase's stress and tangent.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#PFModelParams"),
                ),
                _entry(
                    "modal_amor",
                    "Modal Amor split",
                    "Stiffness-eigenmode split; accepts an anisotropic stiffness and must "
                    "be paired with pf_type='modal_amor'. On composite-boxel decks it is "
                    "fail-closed unless combo_scalar_fallback discloses the scalar "
                    "fallback, and it is rejected on oriented materials.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#PFModelParams"),
                    _evidence(
                        EvidenceKind.DOCUMENT,
                        "apps/tifft/src/tifft/Sim_managers/factories/material_factory.py",
                    ),
                    _evidence(
                        EvidenceKind.TEST,
                        "apps/tifft/tests/unit/config/test_modal_amor_pf_schema.py",
                    ),
                    maturity=SupportMaturity.EXPERIMENTAL,
                ),
            ),
            description=(
                "PFModelParams.mechanical_degradation values; on composite boxels only "
                "PURE voxels take a split, by design."
            ),
        ),
        _catalog(
            "tifft.output.formats",
            "TiFFT output formats",
            (
                *(
                    _entry(
                        value,
                        value.upper(),
                        "Schema-supported output format.",
                        _evidence(EvidenceKind.DOCUMENT, f"{schema}#OutputConfig"),
                        maturity=SupportMaturity.STABLE if value == "vti" else SupportMaturity.BETA,
                    )
                    for value in ("vti", "vtu", "npz")
                ),
                _entry(
                    "fastdump",
                    "Fast dump",
                    "Streams one raw binary file per field per step through the tiprpo "
                    "VoxelFieldDumper and a self-describing meta.json sidecar. Fields keep "
                    "their native dtypes and there is no post-convert step, so a single "
                    "field can be fetched without reading a whole snapshot.",
                    _evidence(EvidenceKind.DOCUMENT, f"{schema}#OutputConfig"),
                    _evidence(
                        EvidenceKind.TEST,
                        "apps/tifft/tests/unit/factories/test_output_factory.py",
                    ),
                ),
            ),
            description="Output format choices are validated by OutputConfig.",
        ),
        _catalog(
            "tifft.output.fields",
            "TiFFT output fields",
            tuple(
                _entry(
                    value,
                    value,
                    description,
                    _evidence(EvidenceKind.DEMO, evidence),
                )
                for value, description, evidence in (
                    (
                        "stress",
                        "Small-strain stress tensor field.",
                        "examples/fft/demos/03_linear_elasticity_homogenization/config.yaml",
                    ),
                    (
                        "strain",
                        "Small-strain strain tensor field.",
                        "examples/fft/demos/03_linear_elasticity_homogenization/config.yaml",
                    ),
                    (
                        "damage",
                        "Phase-field damage scalar.",
                        "examples/fft/demos/01_elastic_pff_random_spheres/config.yaml",
                    ),
                    (
                        "phase_indicator",
                        "Per-voxel material phase id.",
                        "examples/fft/demos/03_linear_elasticity_homogenization/config.yaml",
                    ),
                    (
                        "P",
                        "Finite-strain first Piola-Kirchhoff tensor.",
                        "examples/fft/demos/05_hyperelasticity_homogenization/config.yaml",
                    ),
                    (
                        "F",
                        "Finite-strain deformation-gradient tensor.",
                        "examples/fft/demos/05_hyperelasticity_homogenization/config.yaml",
                    ),
                )
            ),
            description="Fields exposed by current source-backed demo output configurations.",
        ),
    )


#: Folder and file of a demo -> the title that a user picks it by.
DEMO_TITLES: dict[str, str] = {
    "01_elastic_pff_random_spheres/config.yaml": (
        "Penny crack held fixed in a matrix with random spheres"
    ),
    "01_elastic_pff_random_spheres/config_wu_pfczm_24.yaml": (
        "Wu cohesive crack law in a matrix with random spheres"
    ),
    "02_constrained_damage/config.yaml": "Crack growth through a matrix with random spheres",
    "03_linear_elasticity_homogenization/config.yaml": (
        "Stiff cube in an elastic matrix under shear"
    ),
    "04_linear_elasticity_spheres/config.yaml": (
        "Stiff random spheres in an elastic matrix under shear"
    ),
    "05_hyperelasticity_homogenization/config.yaml": (
        "Stiff cube in a hyperelastic matrix under large shear"
    ),
    "06_woven_fibre_orientation/config.yaml": "Woven ply with hyperelastic fiber tows under shear",
    "06_woven_fibre_orientation/config_hill.yaml": "Woven ply with plastic Hill tows under shear",
    "07_anisotropic_plasticity/config.yaml": "Two plastic phases with Hill48 anisotropy",
    "07_seeded_damage_npz/config.yaml": "Crack growth from a notch read from a file",
}


def _title(path: Path) -> str:
    """The title in ``DEMO_TITLES``; else the heading of the README, else the folder name."""
    title = DEMO_TITLES.get(f"{path.parent.name}/{path.name}")
    if title is not None:
        return title
    readme = path.parent / "README.md"
    if readme.is_file():
        match = _DEMO_HEADING.search(readme.read_text(encoding="utf-8"))
        if match:
            return match.group(1)
    return path.parent.name.replace("_", " ").title()


def _portable(path: Path, repository_root: Path) -> str:
    return path.resolve().relative_to(repository_root.resolve()).as_posix()


def _test_evidence(
    repository_root: Path | None, source_path: Path, relative: str
) -> tuple[EvidenceRef, ...]:
    """Discover tests mentioning a demo path/name instead of maintaining an allowlist."""
    if repository_root is None:
        return ()
    demo_name = source_path.parent.name
    matches: list[EvidenceRef] = []
    tests_root = repository_root / "apps/tifft/tests"
    if not tests_root.is_dir():
        return ()
    for test_path in sorted(tests_root.rglob("test_*.py")):
        text = test_path.read_text(encoding="utf-8")
        if relative in text or demo_name in text:
            matches.append(_evidence(EvidenceKind.TEST, _portable(test_path, repository_root)))
    return tuple(matches)


def _classification(
    document: dict[str, Any],
    source_path: Path,
    repository_root: Path | None,
    relative: str,
) -> tuple[
    tuple[str, ...],
    tuple[EvidenceRef, ...],
    SupportMaturity,
    str,
    bool,
    tuple[str, ...],
]:
    categories: list[str] = []
    notes: list[str] = []
    try:
        ConfigLoader.from_dict(document, source=relative)
    except Exception as exception:
        validation_status = "broken"
        notes.append(f"Authoritative configuration evaluation rejected this template: {exception}")
    else:
        validation_status = "valid"
        # The wheel ships the case files, not the demo drivers. A checkout still
        # looks for run.py; a packaged tree treats a valid demo as runnable.
        driver = source_path.parent / "run.py"
        packaged = "demo_templates" in source_path.parts
        if driver.is_file() or packaged:
            categories.append("runnable")
        else:
            categories.append("scaffolded")
            notes.append("No runnable demo driver accompanies this configuration.")
    if source_path.name != "config.yaml":
        categories.append("specialized")
    tests = _test_evidence(repository_root, source_path, relative)
    if tests:
        categories.append("regression_backed")
    maturity = (
        SupportMaturity.STABLE
        if "regression_backed" in categories
        else SupportMaturity.BETA
        if "runnable" in categories
        else SupportMaturity.EXPERIMENTAL
    )
    runnable = validation_status == "valid" and "runnable" in categories
    return tuple(categories), tests, maturity, validation_status, runnable, tuple(notes)


def build_templates(*, repository_root: str | Path) -> tuple[Template, ...]:
    """Discover every TiFFT ``config*.yaml`` demo source without an allowlist."""
    tree = demo_tree(repository_root)
    templates: list[Template] = []
    for source_path in sorted(tree.demos_dir.glob("*/config*.yaml")):
        loaded = yaml.safe_load(source_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            loaded = {}
        relative = tree.logical_path(source_path)
        categories, tests, maturity, status, runnable, diagnostics = _classification(
            loaded, source_path, tree.checkout, relative
        )
        templates.append(
            Template(
                id=f"tifft.demo.{source_path.parent.name}.{source_path.stem}",
                title=_title(source_path),
                description=about_case(source_path) or f"Demonstration case {relative}.",
                applies_to=_compatibility(),
                body=DocumentBody(document=loaded),
                evidence=(
                    _evidence(
                        EvidenceKind.DEMO, relative, "Discovered from the current demo tree."
                    ),
                    *tests,
                ),
                classification=categories,
                maturity=maturity.value,
                validation_status=status,
                runnable=runnable,
                diagnostics=diagnostics,
                source_path=relative,
                source_file=str(source_path),
            )
        )
    return tuple(templates)


def build_workflows(*, repository_root: str | Path) -> tuple[Workflow, ...]:
    """Project every discovered template into the one generic guided view."""
    workflows: list[Workflow] = []
    for template in build_templates(repository_root=repository_root):
        extra = template.model_extra or {}
        categories = tuple(str(item) for item in extra.get("classification", ()))
        # A demo backed by tests can still select an option that the schema marks experimental.
        maturity = (
            SupportMaturity.EXPERIMENTAL.value
            if template.body.document.get(OPT_IN_FIELD) is True
            else extra.get("maturity", SupportMaturity.EXPERIMENTAL.value)
        )
        workflows.append(
            Workflow(
                id=f"{template.id}.guided",
                title=template.title,
                description=template.description,
                applies_to=_compatibility(),
                seed=template.body,
                evidence=template.evidence,
                **seed_groups(template.id, template.body.document),
                steps=(
                    WorkflowStep(
                        id="guided-setup",
                        title="Configure TiFFT case",
                        description="Use the provider-supplied Grid through Output/Run page sequence.",
                        view_id="tifft-guided",
                    ),
                ),
                maturity=maturity,
                gate="source_evidence",
                gate_satisfied=template.runnable,
                notes=template.diagnostics,
                classification=categories,
                template_id=template.id,
            )
        )
    return tuple(workflows)


__all__ = ["DEMO_TITLES", "build_catalogs", "build_templates", "build_workflows"]
