"""Voxel-domain manager: :class:`MaterialDomainManager`, :class:`VoxelDomain`, :class:`DofMap`.

Voxels are never permuted (FFT needs natural lattice order); a domain is a list of
C-order flat indices. DOF maps use ``-1`` for inactive voxels, so kernels must guard
``voxel_to_dof[I] >= 0``. ``PHYS_*`` bit values match tifem and are public contract.
"""

# No ``from __future__ import annotations``: ``@ti.func`` methods need live ``ti.template()``.

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import taichi as ti

from ticonstit.CompositeCohesive import (
    a1_latch_mode_code,
    acoustic_tensor_from_apply_C_ti,
    cohesive_penalty_stiffness_ti,
)
from ticonstit.CompositeCohesiveTwoPlane import cross_acoustic_tensor_from_apply_C_ti
from ticonstit.PFF.normalize_pf_params import normalize_pf_params
from ticonstit.PFF.UniPF_Frac import compute_c_alpha
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    CoupledPFParams,
    ElasticAnisotropicParams,
    ElasticParams,
    MaterialConfig,
    PFParams,
)

# Same bit values as tifem's DomainManager; kernels encode them as literals.
PHYS_ELASTIC = 0x01
PHYS_PLASTIC = 0x02
PHYS_EOS = 0x04
PHYS_SPALL = 0x08
PHYS_ASB = 0x10
PHYS_PFF = 0x20


@dataclass(frozen=True)
class CompositePairDomainData:
    """Compact pair-domain storage (one slot per ``voxel_indices`` entry).

    ``C_eff_p2`` (Voigt Pattern-2) and ``K_eff = (1/9) I:C_eff:I`` are ``None`` for
    the finite family, which stores ``normal_xyz`` unit-normalized; the linear
    family keeps raw normals.
    """

    c_plus: ti.Field
    normal_xyz: ti.Field
    C_eff_p2: ti.Field | None
    K_eff: ti.Field | None = None


@dataclass(frozen=True)
class CompositeCohesiveDomainData:
    """Per-pair-boxel state of the smeared-cohesive family (``composite_pair`` only).

    ``eta_Gamma`` [1/length], ``K_n``/``K_s`` [traction/jump], ``acoustic_eff =
    n·C_eff·n``. ``*_new`` are trial history, promoted at load-step commit;
    ``contact_state`` freezes tension/contact for the next solve. ``gc_scale =
    Gc_pf/Gc`` and ``a1`` (Wu) are rewritten with the trial history.
    """

    eta_Gamma: ti.Field
    K_n: ti.Field
    K_s: ti.Field
    acoustic_eff: ti.Field  # Matrix field (n,) of 3x3
    normal_unit: ti.Field  # Vector field (n,) of 3
    B_hist: ti.Field
    B_hist_new: ti.Field
    H_env: ti.Field
    H_env_new: ti.Field
    contact_state: ti.Field  # i32
    contact_state_accepted: ti.Field  # i32
    gc_scale: ti.Field
    a1: ti.Field
    a1_accepted: ti.Field
    drive_derivative: ti.Field
    phase_mass_anchor: ti.Field
    params: dict[str, float]
    # 0: a1 tracks a1*(B); 1 (initiated/seeded): a1 = max(a1, a1*(B_hist)), w(phi) never grows.
    a1_locked: ti.Field  # i32
    a1_locked_accepted: ti.Field  # i32
    phase_mass_reduced: bool = True
    # ``A1_LATCH_*`` code (0 live, 1 monotone); baked into kernels, never mutate it live.
    a1_latch_mode: int = 0

    @property
    def transaction_fields(self) -> tuple[tuple[str, ti.Field], ...]:
        """The fields a load-step transaction must snapshot and restore."""
        return (
            ("B_hist", self.B_hist),
            ("B_hist_new", self.B_hist_new),
            ("H_env", self.H_env),
            ("H_env_new", self.H_env_new),
            ("contact_state", self.contact_state),
            ("contact_state_accepted", self.contact_state_accepted),
            ("gc_scale", self.gc_scale),
            ("a1", self.a1),
            ("a1_accepted", self.a1_accepted),
            ("drive_derivative", self.drive_derivative),
            ("phase_mass_anchor", self.phase_mass_anchor),
            ("a1_locked", self.a1_locked),
            ("a1_locked_accepted", self.a1_locked_accepted),
        )


@ti.data_oriented
class YarnFiberPlaneData:
    """Pure-yarn slice of a fiber family's rupture channel.

    State lives on the family channel; kernels read ``fib.damage[fib.dof[k]]``.
    Geometry is this domain's: axis ``a`` (plane normal), ``A_FF``, ``A_TF = n·C·a``,
    ``eta_F``, ``K_n,F``/``K_s,F``, rebuilt per voxel only when ``normal_varies``.
    """

    def __init__(
        self,
        *,
        state: Any,
        dof: ti.Field,
        cross_acoustic_ref: np.ndarray,
        normal_varies: bool = False,
    ) -> None:
        self.state = state
        self.dof = dof
        self.name = str(state.name)
        self.formulation = str(getattr(state, "formulation", "cohesive_plane"))
        self.is_axial_pf = self.formulation == "wu_nguyen_axial"
        a = np.asarray(state.axis_unit, dtype=np.float64).reshape(3)
        self.axis_unit = a
        self._axis_const = ti.Vector([float(a[0]), float(a[1]), float(a[2])], state.a1.dtype)
        self.eta_F = float(state.eta_F)
        self.beta = float(state.beta)
        self.K_n_ref = float(state.K_n_ref)
        self.K_s_ref = float(state.K_s_ref)
        self.acoustic_ref = np.asarray(state.acoustic_ref, dtype=np.float64)
        self.cross_acoustic_ref = np.asarray(cross_acoustic_ref, dtype=np.float64)
        self.kappa_Gamma = float(state.kappa_Gamma)
        self.X_t = float(state.X_t)
        self.G_Ic = float(state.G_Ic)
        self.ell = float(state.ell)
        self.c_alpha = float(state.c_alpha)
        self.sigma_s_gate = float(state.sigma_s_gate)
        self.pf = state.pf
        self.params = dict(state.params)
        self.drive_envelope = str(state.drive_envelope)
        self.drive_envelope_step = bool(state.drive_envelope_step)
        # Channel fields, shared with every other slice of the family.
        for fname in (
            "damage",
            "damage_prev",
            "history",
            "history_prev",
            "H_step_env",
            "B_hist",
            "B_hist_new",
            "H_env",
            "H_env_new",
            "contact_state",
            "contact_state_accepted",
            "gc_scale",
            "a1",
            "a1_accepted",
            "drive_derivative",
            "phase_mass_anchor",
            "a1_locked",
            "a1_locked_accepted",
            "damage_full",
        ):
            setattr(self, fname, getattr(state, fname))
        if self.is_axial_pf:
            self.axial_active = state.axial_active
            self.axial_active_accepted = state.axial_active_accepted
        self.normal_varies = bool(normal_varies)
        A = self.acoustic_ref
        X = self.cross_acoustic_ref
        self._A_FF_const = ti.Matrix(
            [[float(A[i, j]) for j in range(3)] for i in range(3)], self.state.a1.dtype
        )
        self._A_TF_const = ti.Matrix(
            [[float(X[i, j]) for j in range(3)] for i in range(3)], self.state.a1.dtype
        )
        self._K_n_const = float(state.K_n_ref)
        self._K_s_const = float(state.K_s_ref)
        self.grad = state.grad
        self.coverage = dict(state.coverage)

    @property
    def n_voxels(self) -> int:
        return int(self.dof.shape[0])

    @ti.func
    def axis_at(self, I):
        """Fiber axis (rupture-plane normal) at voxel ``I``."""
        return self._axis_const

    @ti.func
    def eta_at(self, I):
        return self.eta_F

    @ti.func
    def plane_at(self, I, n, apply_C: ti.template()):
        """``(a, eta_F, A_FF, A_TF, K_n,F, K_s,F)`` at ``I``; ``n`` is the transverse normal."""
        a = self.axis_at(I)
        eta = self.eta_at(I)
        A_FF = self._A_FF_const
        A_TF = self._A_TF_const
        K_n = self._K_n_const
        K_s = self._K_s_const
        if ti.static(self.normal_varies):
            A_FF = acoustic_tensor_from_apply_C_ti(apply_C, a)
            A_TF = cross_acoustic_tensor_from_apply_C_ti(apply_C, n, a)
            K_n, K_s = cohesive_penalty_stiffness_ti(A_FF, a, eta, self.beta)
        return a, eta, A_FF, A_TF, K_n, K_s

    @ti.func
    def degradation_at(self, k):
        """``w_F`` at record slot ``k`` (channel dof ``dof[k]``)."""
        return self.state.degradation_at_dof(self.dof[k])

    @ti.func
    def degradation_at_accepted(self, k):
        """``w_F`` at ``k`` using the accepted history coefficient."""
        return self.state.degradation_at_accepted_dof(self.dof[k])

    @ti.func
    def axial_active_at(self, k):
        """Frozen tensile-branch flag of the penalty-free axial route."""
        active = 0
        if ti.static(self.is_axial_pf):
            active = self.state.axial_active[self.dof[k]]
        return active

    @ti.func
    def axial_active_at_accepted(self, k):
        active = 0
        if ti.static(self.is_axial_pf):
            active = self.state.axial_active_accepted[self.dof[k]]
        return active

    @property
    def transaction_fields(self) -> tuple[tuple[str, ti.Field], ...]:
        return self.state.transaction_fields

    def commit_trial_history(self) -> None:
        self.state.commit_trial_history()

    def snapshot_prev(self) -> None:
        self.state.snapshot_prev()


@ti.data_oriented
class YarnCohesiveDomainData:
    """Per-voxel state of the yarn transverse cohesive plane on one pure PFF domain.

    History fields have :class:`CompositeCohesiveDomainData` semantics. Kernels get
    ``n`` and ``eta_Gamma = 1/crack_spacing`` from :meth:`normal_at` / :meth:`eta_at`;
    ``*_ref`` are the host fixed-normal reference. Provider constants are baked at
    first launch, so mutating ``eta_Gamma``/``beta``/``normal_unit`` live has no effect.
    """

    def __init__(
        self,
        *,
        normal_unit: np.ndarray,
        eta_Gamma: float,
        beta: float,
        K_n_ref: float,
        K_s_ref: float,
        acoustic_ref: np.ndarray,
        params: dict[str, float],
        B_hist: ti.Field,
        B_hist_new: ti.Field,
        H_env: ti.Field,
        H_env_new: ti.Field,
        contact_state: ti.Field,
        contact_state_accepted: ti.Field,
        gc_scale: ti.Field,
        a1: ti.Field,
        a1_accepted: ti.Field,
        drive_derivative: ti.Field,
        phase_mass_anchor: ti.Field,
        a1_locked: ti.Field,
        a1_locked_accepted: ti.Field,
        normal_varies: bool = False,
        fiber: Any = None,
        a1_latch: str = "live",
        cohesive_phase_mass: str = "reduced",
    ) -> None:
        # Baked into the History kernel as ``ti.template()``: never mutate on a live record.
        self.a1_latch = str(a1_latch)
        self.a1_latch_mode = a1_latch_mode_code(a1_latch)
        # Kernels branch on ``ti.static(has_fiber)``: no fiber, single-plane bodies only.
        self.fiber = fiber
        self.has_fiber = fiber is not None
        n = np.asarray(normal_unit, dtype=np.float64).reshape(3)
        self.normal_unit = n
        self._normal_const = ti.Vector([float(n[0]), float(n[1]), float(n[2])], a1.dtype)
        self.eta_Gamma = float(eta_Gamma)
        self.beta = float(beta)
        self.K_n_ref = float(K_n_ref)
        self.K_s_ref = float(K_s_ref)
        self.acoustic_ref = np.asarray(acoustic_ref, dtype=np.float64)
        self.params = dict(params)
        # Compile-time switch of plane_at: constants vs per-voxel rebuild from normal_at(I).
        self.normal_varies = bool(normal_varies)
        A = self.acoustic_ref
        self._A_const = ti.Matrix([[float(A[i, j]) for j in range(3)] for i in range(3)], a1.dtype)
        self._K_n_const = float(K_n_ref)
        self._K_s_const = float(K_s_ref)
        self.B_hist = B_hist
        self.B_hist_new = B_hist_new
        self.H_env = H_env
        self.H_env_new = H_env_new
        self.contact_state = contact_state
        self.contact_state_accepted = contact_state_accepted
        self.gc_scale = gc_scale
        self.a1 = a1
        self.a1_accepted = a1_accepted
        self.drive_derivative = drive_derivative
        self.phase_mass_anchor = phase_mass_anchor
        self.phase_mass_reduced = str(cohesive_phase_mass) == "reduced"
        self.a1_locked = a1_locked
        self.a1_locked_accepted = a1_locked_accepted

    @ti.func
    def normal_at(self, I):
        """Unit crack-plane normal at lattice index ``I`` (constant per material)."""
        return self._normal_const

    @ti.func
    def eta_at(self, I):
        """Smeared crack density ``eta_Gamma = 1/crack_spacing`` [1/length] at ``I``."""
        return self.eta_Gamma

    def set_plane_constants(self, acoustic: np.ndarray, K_n: float, K_s: float) -> None:
        """Bake fixed-normal ``(A_L, K_n, K_s)``; must run before the first kernel launch."""
        A = np.asarray(acoustic, dtype=np.float64).reshape(3, 3)
        self._A_const = ti.Matrix(
            [[float(A[i, j]) for j in range(3)] for i in range(3)], self.a1.dtype
        )
        self._K_n_const = float(K_n)
        self._K_s_const = float(K_s)

    @ti.func
    def plane_at(self, I, apply_C: ti.template()):
        """``(n, eta, A_L, K_n, K_s)`` at ``I``; ``apply_C`` is the material's stiffness action."""
        n = self.normal_at(I)
        eta = self.eta_at(I)
        A_L = self._A_const
        K_n = self._K_n_const
        K_s = self._K_s_const
        if ti.static(self.normal_varies):
            A_L = acoustic_tensor_from_apply_C_ti(apply_C, n)
            K_n, K_s = cohesive_penalty_stiffness_ti(A_L, n, eta, self.beta)
        return n, eta, A_L, K_n, K_s

    @property
    def transaction_fields(self) -> tuple[tuple[str, ti.Field], ...]:
        """Fields a load-step transaction snapshots, fiber-plane ones prefixed ``fiber.``."""
        own = (
            ("B_hist", self.B_hist),
            ("B_hist_new", self.B_hist_new),
            ("H_env", self.H_env),
            ("H_env_new", self.H_env_new),
            ("contact_state", self.contact_state),
            ("contact_state_accepted", self.contact_state_accepted),
            ("gc_scale", self.gc_scale),
            ("a1", self.a1),
            ("a1_accepted", self.a1_accepted),
            ("drive_derivative", self.drive_derivative),
            ("phase_mass_anchor", self.phase_mass_anchor),
            ("a1_locked", self.a1_locked),
            ("a1_locked_accepted", self.a1_locked_accepted),
        )
        if self.fiber is None:
            return own
        return own + tuple((f"fiber.{name}", f) for name, f in self.fiber.transaction_fields)

    def commit_trial_history(self) -> None:
        """Promote the trial mode-mix pair(s) to the committed one(s) at load-step accept."""
        self.B_hist.copy_from(self.B_hist_new)
        self.H_env.copy_from(self.H_env_new)
        self.contact_state_accepted.copy_from(self.contact_state)
        self.a1_accepted.copy_from(self.a1)
        self.a1_locked_accepted.copy_from(self.a1_locked)
        if self.fiber is not None:
            self.fiber.commit_trial_history()


@dataclass(frozen=True)
class CompositeMixtureDomainData:
    """Compact multiphase-fallback storage (one slot per ``voxel_indices`` entry).

    ``C_eff_p2`` and ``K_eff = (1/9) I:C_eff:I`` are ``None`` for the finite
    (Taylor, ``P̄_T = Σ c_p P^(p)(F̄)``) family. ``phase_fractions`` rows sum to 1.
    """

    phase_fractions: ti.Field
    C_eff_p2: ti.Field | None
    K_eff: ti.Field | None = None


@dataclass(frozen=True)
class CompositePairFiniteCache:
    """Compact finite-strain pair cache in ``voxel_indices`` order.

    Field order follows ``PAIR_DOMAIN_FIELDS`` minus the geometry pair. ``a_cache`` is a
    warm start, not history. ``P_cache``/``K4_cache`` are written per residual and
    replayed by Krylov tangent actions. One ``FieldsBuilder`` per domain: Taichi caps
    SNode trees, see lesson L078.
    """

    a_cache: ti.Field  # (n, 3)
    P_cache: ti.Field  # (n, 3, 3)
    K4_cache: ti.Field  # (n, 9, 9) — flat-81 R4, rows 3i+J, cols 3k+L
    local_iterations: ti.Field  # (n,) i32
    local_converged: ti.Field  # (n,) i32
    backprojection_count: ti.Field  # (n,) i32
    failure_reason: ti.Field  # (n,) i32


@dataclass(frozen=True)
class CompositeMultiphaseFiniteCache:
    """Compact finite-strain Taylor-fallback cache (``P̄_T``, ``A_T`` served to Krylov actions)."""

    P_cache: ti.Field  # (n, 3, 3)
    K4_cache: ti.Field  # (n, 9, 9)


@dataclass(frozen=True)
class VoxelDomain:
    """Metadata for one voxel domain (one per unique mat_id, ascending).

    Attributes:
        voxel_indices: ``i32`` flat lattice indices, ``i * ny * nz + j * nz + k``.
        pf_assembly: ``"hom"`` if every PFF domain shares ``(Gc, lc)`` and none has crack
            planes (``yarn_cohesive``), ``"het"`` if not, ``"none"`` for non-PFF domains.
        composite_pf: Homogenized-boxel PF carrier duck-typing ``has_spall`` /
            ``PF_Spall``; ``None`` keeps the boxel damage-free.
    """

    domain_id: int
    mat_id: int
    phys_flags: int
    n_voxels: int
    voxel_indices: ti.Field
    pf_assembly: Literal["hom", "het", "none"] = "none"
    constitutive_kind: Literal["standard", "composite_pair", "composite_multiphase"] = "standard"
    composite_data: CompositePairDomainData | CompositeMixtureDomainData | None = None
    composite_finite_cache: CompositePairFiniteCache | CompositeMultiphaseFiniteCache | None = None
    composite_pf: Any = None
    composite_cohesive: CompositeCohesiveDomainData | None = None
    local_czm: Any = None
    yarn_cohesive: YarnCohesiveDomainData | None = None
    composite_fiber: Any = None


@dataclass(frozen=True)
class DofMap:
    """Compact DOF map: ``voxel_to_dof`` is ``i32 (nx, ny, nz)``, ``-1`` for inactive voxels."""

    ndof: int
    voxel_to_dof: ti.Field


@dataclass(frozen=True)
class GlobalMaterialFacts:
    """What the whole grid contains, the same on every rank.

    A slab can lack a material. A choice of branch, solver or collective made from the local
    domains then differs between the ranks, so such choices read this record.

    Attributes:
        mat_ids: materials with at least one voxel, ascending.
        voxel_counts: their voxels in the whole grid.
        pf_assembly: the tag every PFF domain gets (see :class:`VoxelDomain`).
        pff_ndof: PFF voxels of the whole grid.
        plastic_ndof: plastic voxels of the whole grid.
    """

    mat_ids: tuple[int, ...]
    voxel_counts: tuple[int, ...]
    pf_assembly: Literal["hom", "het", "none"]
    pff_ndof: int
    plastic_ndof: int


def _elastic_to_K_G_Lame_rho(
    elastic: ElasticParams | BulkShearElasticParams | ElasticAnisotropicParams | None,
) -> tuple[float, float, float, float]:
    """``(K, G, Lame, rho)`` of an elastic block; missing ``rho`` is ``0.0``.

    Anisotropic ``(K, G)`` is the isotropic projection, used only by the scalar
    PF-drive/diagnostic layer; mechanics uses the full ``C_voigt``.
    """
    if elastic is None:
        return 0.0, 0.0, 0.0, 0.0
    if isinstance(elastic, BulkShearElasticParams):
        K = float(elastic.K)
        G = float(elastic.G)
        rho = float(elastic.rho) if elastic.rho is not None else 0.0
    elif isinstance(elastic, ElasticParams):
        E = float(elastic.E)
        nu = float(elastic.nu)
        rho = float(elastic.rho)
        K = E / (3.0 * (1.0 - 2.0 * nu))
        G = E / (2.0 * (1.0 + nu))
    elif isinstance(elastic, ElasticAnisotropicParams):
        import numpy as np

        from ticonstit.utils.elastic_tensor import (
            isotropic_projection_KG,
            voigt_pattern1_to_tensor4,
        )

        C4 = voigt_pattern1_to_tensor4(np.asarray(elastic.C_voigt, dtype=float))
        K, G = isotropic_projection_KG(C4)
        rho = float(elastic.rho) if elastic.rho is not None else 0.0
    else:
        raise TypeError(
            f"Unsupported elastic block type: {type(elastic).__name__}; expected "
            "ElasticParams, BulkShearElasticParams, or ElasticAnisotropicParams."
        )
    Lame = K - (2.0 / 3.0) * G
    return K, G, Lame, rho


def _pf_params_for_material(mat: MaterialConfig) -> PFParams | None:
    """The material's :class:`PFParams` (``spall`` block if coupled), or ``None``."""
    if mat.PF_model is None or mat.PF_model.params is None:
        return None
    params = mat.PF_model.params
    if isinstance(params, CoupledPFParams):
        return params.spall
    return params


def _youngs_modulus_for_pf(
    elastic: ElasticParams | BulkShearElasticParams | ElasticAnisotropicParams | None,
) -> float | None:
    """Return scalar Young's modulus when the elastic block defines one."""
    if isinstance(elastic, ElasticParams):
        return float(elastic.E)
    if isinstance(elastic, BulkShearElasticParams):
        K = float(elastic.K)
        G = float(elastic.G)
        return 9.0 * K * G / (3.0 * K + G)
    if isinstance(elastic, ElasticAnisotropicParams):
        # Calibration-only E; None unless supplied (Wu PF-CZM then fails closed upstream).
        return float(elastic.E) if elastic.E is not None else None
    return None


def _compute_phys_bitmask(mat: MaterialConfig) -> int:
    """``PHYS_*`` bitmask of one material (``PHYS_EOS`` is never set)."""
    flags = PHYS_ELASTIC

    if mat.PF_model is not None:
        flags |= PHYS_PFF
        pf_type = mat.PF_model.pf_type
        if pf_type in ("spall", "coupled"):
            flags |= PHYS_SPALL
        if pf_type in ("asb", "coupled"):
            flags |= PHYS_ASB

    # History-dependent laws need the per-voxel history allocated under PHYS_PLASTIC;
    # the type match is case-insensitive so config casing cannot drop the flag.
    if mat.Plastic is not None or str(mat.type).strip().lower() == "logstrainhill":
        flags |= PHYS_PLASTIC

    return flags


class MaterialDomainManager:
    """Partition the voxel lattice by material, build DOF maps, iterate domains.

    On x slabs (``x_range``) the fields, voxel lists and DOF maps cover the planes of one rank
    and use its flat indices. Material ids stay those of the ``materials`` list on every rank,
    while ``domain_id`` is the position in the local ``domains``: a rank has no domain for a
    material it does not hold.
    """

    PHYS_ELASTIC = PHYS_ELASTIC
    PHYS_PLASTIC = PHYS_PLASTIC
    PHYS_EOS = PHYS_EOS
    PHYS_SPALL = PHYS_SPALL
    PHYS_ASB = PHYS_ASB
    PHYS_PFF = PHYS_PFF

    def __init__(
        self,
        phases: np.ndarray,
        materials: list[MaterialConfig],
        ti_type: Any = ti.f64,
        *,
        x_range: tuple[int, int] | None = None,
    ) -> None:
        """Allocate and upload per-material parameter and per-voxel id fields.

        Args:
            phases: ``(nx, ny, nz)`` per-voxel material ids, each a list index into
                ``materials`` (the material slot). Always the whole grid.
            x_range: the x planes ``[begin, end)`` to keep; ``None`` keeps all.
        """
        if phases.ndim != 3:
            raise ValueError(f"phases must be a 3D (nx, ny, nz) array; got shape {phases.shape}")

        n_materials = len(materials)
        if n_materials == 0:
            raise ValueError("materials list must contain at least one entry")

        # Fail early: an unregistered phase id would otherwise IndexError deep inside.
        if phases.size > 0:
            phases_max = int(phases.max())
            phases_min = int(phases.min())
            if phases_min < 0 or phases_max >= n_materials:
                raise ValueError(
                    f"MaterialDomainManager: phases array references material id "
                    f"{phases_max} but only {n_materials} materials are registered "
                    f"(valid ids 0..{n_materials - 1}). "
                    f"Common cause: ``random_spheres(nphases=N)`` was called with "
                    f"N > len(materials). Register a MaterialConfig for every phase "
                    f"id the microstructure factory emits, or pass a phases array "
                    f"that only references registered ids."
                )

        whole = phases.astype(np.int32)
        if x_range is None:
            self._phases_np = whole
        else:
            begin, end = x_range
            if not 0 <= begin < end <= phases.shape[0]:
                raise ValueError(
                    f"x_range must be a non-empty range inside [0, {phases.shape[0]}); "
                    f"got {x_range!r}"
                )
            self._phases_np = whole[begin:end].copy()  # a view would keep the whole grid
        self._materials = list(materials)
        self._ti_type = ti_type
        self._shape = tuple(int(s) for s in self._phases_np.shape)

        self.mat_id_ti = ti.field(ti.i32, shape=self._shape)
        self.phys_id_ti = ti.field(ti.i32, shape=self._shape)

        self.K_by_mat = ti.field(ti_type, shape=(n_materials,))
        self.mu_by_mat = ti.field(ti_type, shape=(n_materials,))
        self.Lame_by_mat = ti.field(ti_type, shape=(n_materials,))
        self.rho_by_mat = ti.field(ti_type, shape=(n_materials,))
        self.Gc_by_mat = ti.field(ti_type, shape=(n_materials,))
        self.lc_by_mat = ti.field(ti_type, shape=(n_materials,))
        self.xi_by_mat = ti.field(ti_type, shape=(n_materials,))
        self.m_by_mat = ti.field(ti_type, shape=(n_materials,))
        self.kappa_by_mat = ti.field(ti_type, shape=(n_materials,))
        self.a1_by_mat = ti.field(ti_type, shape=(n_materials,))
        self.a2_by_mat = ti.field(ti_type, shape=(n_materials,))
        self.a3_by_mat = ti.field(ti_type, shape=(n_materials,))
        self.eta_d_by_mat = ti.field(ti_type, shape=(n_materials,))
        self.c_alpha_by_mat = ti.field(ti_type, shape=(n_materials,))

        self._phys_id_np = np.zeros(self._shape, dtype=np.int32)
        self._K_np = np.zeros(n_materials)
        self._mu_np = np.zeros(n_materials)
        self._Lame_np = np.zeros(n_materials)
        self._rho_np = np.zeros(n_materials)
        self._Gc_np = np.zeros(n_materials)
        self._lc_np = np.zeros(n_materials)
        self._xi_np = np.zeros(n_materials)
        self._m_np = np.zeros(n_materials)
        self._kappa_np = np.zeros(n_materials)
        self._a1_np = np.zeros(n_materials)
        self._a2_np = np.zeros(n_materials)
        self._a3_np = np.zeros(n_materials)
        self._eta_d_np = np.zeros(n_materials)
        self._c_alpha_np = np.zeros(n_materials)

        for p, mat in enumerate(materials):
            K, G, Lame, rho = _elastic_to_K_G_Lame_rho(mat.Elastic)
            self._K_np[p] = K
            self._mu_np[p] = G
            self._Lame_np[p] = Lame
            self._rho_np[p] = rho

            pf = _pf_params_for_material(mat)
            if pf is not None:
                from tifft.Sim_managers.config.schema import (
                    pf_params_for_builder,
                    yarn_reference_modulus,
                )

                elastic_E = _youngs_modulus_for_pf(mat.Elastic)
                yarn = getattr(pf, "yarn_cohesive", None)
                if elastic_E is None and yarn is not None:
                    # Same calibration-only reference modulus MaterialFactory uses.
                    elastic_E = yarn_reference_modulus(mat.Elastic, yarn.normal)
                normalized = normalize_pf_params(
                    pf_params_for_builder(pf),
                    elastic_E=elastic_E,
                    elastic_K=K if K > 0.0 else None,
                )
                self._Gc_np[p] = float(normalized["Gc"])
                self._lc_np[p] = float(normalized["ell"])
                self._xi_np[p] = float(normalized["xi"])
                self._m_np[p] = float(normalized["m"])
                self._kappa_np[p] = float(normalized["kappa"])
                self._a1_np[p] = float(normalized["a1"])
                self._a2_np[p] = float(normalized["a2"])
                self._a3_np[p] = float(normalized["a3"])
                self._eta_d_np[p] = float(normalized["eta_d"])
                if not any(abs(self._xi_np[p] - allowed) <= 1e-12 for allowed in (0.0, 1.0, 2.0)):
                    raise NotImplementedError(
                        "MaterialDomainManager: only xi in {0.0, 1.0, 2.0} is "
                        "implemented; got "
                        f"xi={self._xi_np[p]!r} for material index {p}. "
                        "Use a validated PFParams configuration."
                    )
                if pf.model == "canonical" and pf.c_alpha > 0.0:
                    self._c_alpha_np[p] = float(pf.c_alpha)
                elif pf.model == "at2_miehe":
                    self._c_alpha_np[p] = float(normalized["c_alpha"])
                else:
                    self._c_alpha_np[p] = compute_c_alpha(self._xi_np[p])
                assert self._c_alpha_np[p] > 0, (
                    f"c_alpha_by_mat[{p}] must be > 0 for PFF material; got {self._c_alpha_np[p]}"
                )

        self.facts = self._global_facts(whole)
        self._phys_id_np = self._compute_phys_id_np(self._phases_np)

        self._setup_orient()

        self.mat_id_ti.from_numpy(self._phases_np)
        self.phys_id_ti.from_numpy(self._phys_id_np)
        upload_dtype = np.float32 if ti_type == ti.f32 else np.float64
        self.K_by_mat.from_numpy(self._K_np.astype(upload_dtype, copy=False))
        self.mu_by_mat.from_numpy(self._mu_np.astype(upload_dtype, copy=False))
        self.Lame_by_mat.from_numpy(self._Lame_np.astype(upload_dtype, copy=False))
        self.rho_by_mat.from_numpy(self._rho_np.astype(upload_dtype, copy=False))
        self.Gc_by_mat.from_numpy(self._Gc_np.astype(upload_dtype, copy=False))
        self.lc_by_mat.from_numpy(self._lc_np.astype(upload_dtype, copy=False))
        self.xi_by_mat.from_numpy(self._xi_np.astype(upload_dtype, copy=False))
        self.m_by_mat.from_numpy(self._m_np.astype(upload_dtype, copy=False))
        self.kappa_by_mat.from_numpy(self._kappa_np.astype(upload_dtype, copy=False))
        self.a1_by_mat.from_numpy(self._a1_np.astype(upload_dtype, copy=False))
        self.a2_by_mat.from_numpy(self._a2_np.astype(upload_dtype, copy=False))
        self.a3_by_mat.from_numpy(self._a3_np.astype(upload_dtype, copy=False))
        self.eta_d_by_mat.from_numpy(self._eta_d_np.astype(upload_dtype, copy=False))
        self.c_alpha_by_mat.from_numpy(self._c_alpha_np.astype(upload_dtype, copy=False))

        self.domains: list[VoxelDomain] = []
        self.pff_dof_map: DofMap | None = None
        self.plastic_dof_map: DofMap | None = None

    def _global_facts(self, phases: np.ndarray) -> GlobalMaterialFacts:
        counts = np.bincount(phases.ravel(), minlength=len(self._materials))
        present = [int(m) for m in np.flatnonzero(counts)]

        def having(flag: int) -> list[int]:
            return [m for m in present if _compute_phys_bitmask(self._materials[m]) & flag]

        pff = having(PHYS_PFF)
        pf_assembly: Literal["hom", "het", "none"] = "none"
        if pff:
            same = all(
                self._Gc_np[m] == self._Gc_np[pff[0]] and self._lc_np[m] == self._lc_np[pff[0]]
                for m in pff
            )
            # A crack plane scales the gradient term of each voxel, which one constant k0 cannot.
            same = same and not any(
                getattr(_pf_params_for_material(self._materials[m]), "yarn_cohesive", None)
                for m in pff
            )
            pf_assembly = "hom" if same else "het"
        return GlobalMaterialFacts(
            mat_ids=tuple(present),
            voxel_counts=tuple(int(counts[m]) for m in present),
            pf_assembly=pf_assembly,
            pff_ndof=int(sum(counts[m] for m in pff)),
            plastic_ndof=int(sum(counts[m] for m in having(PHYS_PLASTIC))),
        )

    def _compute_phys_id_np(self, phases: np.ndarray) -> np.ndarray:
        flags_by_mat = np.array([_compute_phys_bitmask(m) for m in self._materials], dtype=np.int32)
        return flags_by_mat[phases]

    def _setup_orient(self) -> None:
        """Upload ``R_palette`` (material->global ``R``) and per-voxel ``orient_id``.

        ``orient_id`` is a per-phase index; entry 0 is always the identity, so an
        unoriented phase is a no-op. Laws stay in their material frame.
        """
        R_list: list[np.ndarray] = [np.eye(3, dtype=np.float64)]
        orient_id_by_mat = np.zeros(len(self._materials), dtype=np.int32)

        def _global_orient_id(R: np.ndarray) -> int:
            for global_idx, existing in enumerate(R_list):
                if np.allclose(existing, R, rtol=1e-12, atol=1e-12):
                    return global_idx
            R_list.append(np.asarray(R, dtype=np.float64).copy())
            return len(R_list) - 1

        for mat_slot, mat in enumerate(self._materials):
            orient = getattr(mat, "orientation", None)
            if orient is None:
                continue  # phase stays at the identity (orient_id 0)
            R_matrices = orient.get_R_matrices()

            # An assignment naming this mat_id pins the entry; default is entry 0.
            local_idx = 0
            for a in orient.assignments:
                if mat.id in a.mat_ids:
                    local_idx = a.orient_id
                    break
            if local_idx < 0 or local_idx >= len(R_matrices):
                raise ValueError(
                    f"MaterialDomainManager: material slot {mat_slot} "
                    f"(id={mat.id}) requested local orient_id={local_idx} "
                    f"but its palette has only {len(R_matrices)} entries."
                )
            orient_id_by_mat[mat_slot] = _global_orient_id(
                np.asarray(R_matrices[local_idx], dtype=np.float64)
            )

        self._R_palette_np = np.stack(R_list, axis=0)  # (n_orient, 3, 3)
        self._orient_id_by_mat_np = orient_id_by_mat
        n_orient = self._R_palette_np.shape[0]

        # phases hold material slots, the same key as orient_id_by_mat.
        self._orient_id_np = orient_id_by_mat[self._phases_np].astype(np.int32)

        # f64 where the backend supports it; Metal needs f32 for field and upload.
        from tisolvers.utils.backend import resolve_reduce_dtype

        orient_dtype = resolve_reduce_dtype(self._ti_type)
        orient_np_dtype = np.float32 if orient_dtype == ti.f32 else np.float64
        self.R_palette = ti.Matrix.field(3, 3, orient_dtype, shape=(n_orient,))
        self.orient_id = ti.field(ti.i32, shape=self._shape)
        self.R_palette.from_numpy(self._R_palette_np.astype(orient_np_dtype, copy=False))
        self.orient_id.from_numpy(self._orient_id_np)

    def build_domains(self) -> None:
        """Partition voxels into one :class:`VoxelDomain` per mat_id, ascending."""
        flat_phases = self._phases_np.flatten()
        unique_mat_ids = sorted(int(m) for m in np.unique(flat_phases))

        domains: list[VoxelDomain] = []
        for did, mat_id in enumerate(unique_mat_ids):
            voxel_indices_np = np.where(flat_phases == mat_id)[0].astype(np.int32)
            n_voxels = int(voxel_indices_np.shape[0])

            builder = ti.FieldsBuilder()
            voxel_indices_ti = ti.field(ti.i32)
            builder.dense(ti.i, n_voxels).place(voxel_indices_ti)
            builder.finalize()
            voxel_indices_ti.from_numpy(voxel_indices_np)

            phys_flags = _compute_phys_bitmask(self._materials[mat_id])
            pf_assembly = self.facts.pf_assembly if phys_flags & PHYS_PFF != 0 else "none"

            domains.append(
                VoxelDomain(
                    domain_id=did,
                    mat_id=mat_id,
                    phys_flags=phys_flags,
                    n_voxels=n_voxels,
                    voxel_indices=voxel_indices_ti,
                    pf_assembly=pf_assembly,
                )
            )

        self.domains = domains

    def _build_dof_map_for_flag(self, flag: int) -> DofMap:
        is_flagged = np.array(
            [(_compute_phys_bitmask(m) & flag) != 0 for m in self._materials],
            dtype=bool,
        )
        flat_phases = self._phases_np.flatten()
        voxel_is_flagged = is_flagged[flat_phases]
        ndof = int(voxel_is_flagged.sum())

        builder = ti.FieldsBuilder()
        voxel_to_dof_ti = ti.field(ti.i32)
        builder.dense(ti.ijk, self._shape).place(voxel_to_dof_ti)
        builder.finalize()

        voxel_to_dof_flat = np.full(flat_phases.shape, -1, dtype=np.int32)
        if ndof > 0:
            voxel_to_dof_flat[voxel_is_flagged] = np.arange(ndof, dtype=np.int32)
        voxel_to_dof_ti.from_numpy(voxel_to_dof_flat.reshape(self._shape))

        return DofMap(ndof=ndof, voxel_to_dof=voxel_to_dof_ti)

    def build_pff_dof_map(self) -> DofMap:
        """Build (and cache) the compact DOF map for PFF voxels."""
        dof_map = self._build_dof_map_for_flag(PHYS_PFF)
        self.pff_dof_map = dof_map
        return dof_map

    def build_plastic_dof_map(self) -> DofMap:
        """Build (and cache) the compact DOF map for plastic voxels."""
        dof_map = self._build_dof_map_for_flag(PHYS_PLASTIC)
        self.plastic_dof_map = dof_map
        return dof_map

    def iterate_domain(
        self,
        domain_id: int,
        kernel: Callable[..., None],
        *args: object,
    ) -> None:
        """Call ``kernel(domain.voxel_indices, *args)``; arg 0 must be ``ti.template()``."""
        domain = self.domains[domain_id]
        kernel(domain.voxel_indices, *args)
