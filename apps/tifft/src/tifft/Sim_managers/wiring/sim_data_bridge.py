"""Construct MaterialDomainManager -> SimData -> SimManager in ``ti.FieldsBuilder`` order.

Entry point: :class:`SimDataBridge`. Steps run strictly in order (domains, DOF maps, SimData,
SimManager); bridge fields (``damage_full``, ``damage_prev``, finite-strain ``F``/``P``) go on a
fifth builder afterwards. ``sd.Mech_LHS`` is replaced by a two-arg ``(y, x)`` adapter matching
the tisolvers operator contract.
"""

# No ``from __future__ import annotations``: ``@ti.kernel`` rejects stringified annotations.

from collections.abc import Callable
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover — typing-only.
    DataType = Any
    Field = Any
    SNode = Any
else:
    DataType = Any
    Field = Any
    SNode = Any

import math

import numpy as np
import taichi as ti

from ticonstit.AxialFiberPhaseField import (
    axial_acoustic_ti,
    axial_response_ti,
    axial_tensile_energy_ti,
)
from ticonstit.CompositeCohesive import (
    a1_latch_mode_code,
    cohesive_a1,
    decide_contact_and_jump_ti,
    effective_penalty_stiffness,
    interface_traction_split_ti,
    latched_cohesive_a1,
    mixed_mode_fracture_energy,
    mixed_mode_strength,
    mode_mix_from_split,
    nucleation_drive,
    update_mode_mix_history,
)
from ticonstit.CompositeCohesive import (
    gc_scale as gc_scale_of,
)
from ticonstit.CompositeCohesiveDerivative import (
    cohesive_drive_derivative_ti,
    two_plane_drive_derivative_ti,
    two_plane_fiber_drive_derivative_ti,
)
from ticonstit.CompositeCohesiveTwoPlane import decide_two_plane_contact_ti
from ticonstit.PFF.UniPF_Frac import degradation_host, fracture_density_host
from ticonstit.Stress_models.ElasticIsotropic import hooke_stress_host
from ticonstit.utils.math_utils import from_voigt, to_voigt
from tifft.domains import MaterialDomainManager
from tifft.domains.irreversibility import (
    IRREVERSIBILITY_BOUNDS,
    IRREVERSIBILITY_HISTORY,
    IRREVERSIBILITY_HYBRID_HISTORY,
    IRREVERSIBILITY_MODE_CODE,
)
from tifft.domains.material_domain_manager import (
    PHYS_PFF,
    PHYS_PLASTIC,
    _compute_phys_bitmask,
)
from tifft.SimManager.SimData import SimData, _compact_field_size
from tifft.SimManager.SimManager import SimManager
from tisolvers.utils.snode_trees import finalize_tree

LoadingFn = Callable[[int], np.ndarray]

_IRREVERSIBILITY_BOUNDS = IRREVERSIBILITY_BOUNDS
_IRREVERSIBILITY_HISTORY = IRREVERSIBILITY_HISTORY
_IRREVERSIBILITY_HYBRID_HISTORY = IRREVERSIBILITY_HYBRID_HISTORY
_IRREVERSIBILITY_MODE_CODE = dict(IRREVERSIBILITY_MODE_CODE)

# Sentinel initialising the per-RHS ``atomic_min`` of the unfloored tangent mass ``K_raw``.
_K_RAW_MIN_INIT = 1.0e300
# ``_visc_scratch`` layout: [0] min K_raw of the last RHS build, [1] floor-hit count, [2..4]
# channel-0 relaxation reductions (max |d - d_n|, sum (d - d_n)^2, sum d^2).
_VISC_SCRATCH_SIZE = 5


@ti.kernel
def _coupled_change_metrics(
    contact: ti.template(),
    a1: ti.template(),
    gc: ti.template(),
    old_contact: ti.template(),
    old_a1: ti.template(),
    old_gc: ti.template(),
    out: ti.template(),
    row: ti.i32,
):
    """Packed per-record reductions; compare and remark without scalar readbacks."""
    for i in range(contact.shape[0]):
        out[row, 0] += ti.cast(contact[i] != old_contact[i], out.dtype)
        out[row, 1] += ti.cast(a1[i] != old_a1[i], out.dtype)
        out[row, 2] += ti.cast(gc[i] != old_gc[i], out.dtype)
        for j in ti.static(range(2)):
            current, previous = a1[i], old_a1[i]
            if ti.static(j == 1):
                current, previous = gc[i], old_gc[i]
            bad = ti.math.isnan(current) or ti.math.isinf(current)
            bad = bad or ti.math.isnan(previous) or ti.math.isinf(previous)
            out[row, 3] += ti.cast(bad, out.dtype)
            if not bad:
                delta = ti.abs(current - previous)
                ti.atomic_max(out[row, 4 + 3 * j], delta)
                ti.atomic_max(
                    out[row, 5 + 3 * j], delta / ti.max(ti.abs(current), ti.abs(previous), 1e-30)
                )
                out[row, 6 + 3 * j] += delta * delta
        old_contact[i] = contact[i]
        old_a1[i] = a1[i]
        old_gc[i] = gc[i]


@ti.kernel
def _coupled_branch_change_metrics(
    branch: ti.template(), old_branch: ti.template(), out: ti.template(), row: ti.i32
):
    """Count axial tensile/compressive branch flips and advance its shadow."""
    for i in range(branch.shape[0]):
        out[row, 10] += ti.cast(branch[i] != old_branch[i], out.dtype)
        old_branch[i] = branch[i]


class _CountedFFT:
    """Count public FFT launches without wrapping the inner ``fft3d`` of tensor FFTs."""

    def __init__(self, inner: Any, counter: dict[str, int]) -> None:
        self._inner = inner
        self._counter = counter

    def fft_tensor(self, *args: Any, **kwargs: Any) -> Any:
        self._counter["ffts"] += 1
        return self._inner.fft_tensor(*args, **kwargs)

    def ifft_tensor(self, *args: Any, **kwargs: Any) -> Any:
        self._counter["ffts"] += 1
        return self._inner.ifft_tensor(*args, **kwargs)

    def fft3d(self, *args: Any, **kwargs: Any) -> Any:
        self._counter["ffts"] += 1
        return self._inner.fft3d(*args, **kwargs)

    def ifft3d(self, *args: Any, **kwargs: Any) -> Any:
        self._counter["ffts"] += 1
        return self._inner.ifft3d(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


@ti.kernel
def _anderson_bounds_violations(
    damage: ti.template(),
    lower: ti.template(),
    out: ti.template(),
):
    """Count compact-channel dofs outside ``[d_L, 1]`` or nonfinite. Scalar out."""
    for I in ti.grouped(damage):
        d = damage[I]
        lb = lower[I]
        bad = ti.math.isnan(d) or ti.math.isinf(d)
        bad = bad or ti.math.isnan(lb) or ti.math.isinf(lb)
        bad = bad or (d < lb) or (d > 1.0)
        ti.atomic_add(out[None], ti.cast(bad, ti.i32))


@ti.kernel
def _anderson_nonzero_count(field: ti.template(), out: ti.template()):
    """Count nonzero entries of an integer latch/contact field. Scalar out."""
    for I in ti.grouped(field):
        ti.atomic_add(out[None], ti.cast(field[I] != 0, ti.i32))


# Module-level, not methods: template + ndarray kernel args break inside ``@ti.data_oriented``.
@ti.kernel
def _copy_field_to_torch_kernel(dst: ti.types.ndarray(element_dim=2), src: ti.template()):
    """Copy a ``ti.Matrix.field`` into a torch ``(*dims, 3, 3)`` ndarray."""
    for I in ti.grouped(src):
        dst[I] = src[I]


@ti.kernel
def _copy_torch_to_field_kernel(dst: ti.template(), src: ti.types.ndarray(element_dim=2)):
    """Copy a torch ``(*dims, 3, 3)`` ndarray into a ``ti.Matrix.field``."""
    for I in ti.grouped(dst):
        dst[I] = src[I]


@ti.data_oriented
class SimDataBridge:
    """Construct the tifft production stack in lifecycle order and expose its callables.

    Args:
        materials: Material id -> ticonstit ``constitutive_model`` (from ``MaterialFactory``).
        microstructure_phases: ``(nx, ny, nz)`` int32 material id per voxel.
        mech_solver_bundle: Its solver runs the linear route and Newton's inner Krylov solve.
        damage_enabled: Selects the SimData solver tag ``"Implicit_Stag"`` (else ``"Basic"``).
        n_steps: Load steps; sizes SimData's per-step output buffers.
        composite_pf: Homogenized-boxel PF parameters for composite boxels (small strain only).
            Next to ``composite_interface`` it needs ``bulk_coupling='constituent_degradation'``
            and then degrades only the multiphase boxels.
        slab: Cut the run into x slabs (:class:`tifft.domains.slab_state.SlabState`); the
            constructor is then a collective. ``grid`` and ``microstructure_phases`` still
            describe the whole grid, every field holds this rank's slab, and only the parts of the
            phases that belong to it are kept. For undamaged materials, or elastic ones with an
            isotropically degrading phase field; the caller admits the run first and passes no
            ``fft_backend``.
        keep_output: Leave the files in ``output_folder``, for a run that continues them. By
            default a serial run empties the folder here.
    """

    _slab: Any = None
    _keep_output: bool = False

    def __init__(
        self,
        grid: Any,
        materials: dict[int, Any],
        material_configs: list[Any],
        microstructure_phases: np.ndarray,
        gops: Any,
        mech_solver_bundle: Any,
        fft_backend: Any,
        ti_type: DataType,
        mech_solver_cfg: Any,
        damage_enabled: bool,
        *,
        sim_name: str = "tifft_run",
        output_folder: str | None = None,
        loading_fn: LoadingFn | None = None,
        output_field_names: list[str] | None = None,
        n_steps: int = 1,
        initial_damage_cfg: Any = None,
        torch_device: str | None = None,
        formulation: str = "small_strain",
        composite_bundle: Any = None,
        composite_pf: Any = None,
        composite_interface: Any = None,
        local_czm_geometry: dict[str, np.ndarray] | None = None,
        irreversibility_mode: str | None = None,
        irreversibility_via_bounds: bool | None = None,
        history_threshold: float = 0.95,
        lipschitz_safety: float = 1.05,
        a1_latch: str = "live",
        snapback_fence: str = "reject",
        cohesive_phase_mass: str = "reduced",
        stub_dead_staging_fields: bool = False,
        cache_cohesive_jump_inverses: bool = False,
        slab: Any = None,
        keep_output: bool = False,
    ) -> None:
        self._grid = grid
        self._slab = slab
        self._keep_output = bool(keep_output)
        self._materials = dict(materials) if materials is not None else {}
        self._material_configs = list(material_configs)
        self._microstructure_phases = np.asarray(microstructure_phases, dtype=np.int32)
        self._gops = gops
        self._mech_solver_bundle = mech_solver_bundle
        self._fft_backend = fft_backend
        self._ti_type = ti_type
        self._mech_solver_cfg = mech_solver_cfg
        self._damage_enabled = bool(damage_enabled)
        # Expects a resolved irreversibility mode; the legacy bool flag must agree with it.
        if irreversibility_mode is None:
            resolved_mode = "bounds" if bool(irreversibility_via_bounds) else "history"
        else:
            resolved_mode = str(irreversibility_mode)
            if resolved_mode not in _IRREVERSIBILITY_MODE_CODE:
                raise ValueError(
                    "SimDataBridge: irreversibility_mode must be a resolved "
                    "mode in {'bounds', 'history', 'hybrid_history'}; got "
                    f"{resolved_mode!r}. Resolve 'auto' from DamageSolverConfig "
                    "before constructing the bridge."
                )
            if irreversibility_via_bounds is not None and bool(irreversibility_via_bounds) != (
                resolved_mode == "bounds"
            ):
                raise ValueError(
                    "SimDataBridge: conflicting irreversibility_mode and "
                    "irreversibility_via_bounds compatibility flag."
                )
        if not 0.0 <= float(history_threshold) <= 1.0:
            raise ValueError(
                f"SimDataBridge: history_threshold must lie in [0, 1]; got {history_threshold}."
            )
        self._irreversibility_mode = resolved_mode
        # a1 latch is a numerical stagger policy: 'live' latches initiated planes only; 'monotone'
        # also applies the running max un-initiated, so a stagger's coefficient never falls with the
        # iterate.
        self._a1_latch = str(a1_latch)
        a1_latch_mode_code(self._a1_latch)
        from tifft.domains.snapback_fence import validate_snapback_fence_policy

        self._snapback_fence = validate_snapback_fence_policy(snapback_fence)
        self._cohesive_phase_mass = str(cohesive_phase_mass)
        if self._cohesive_phase_mass not in ("frozen", "reduced"):
            raise ValueError(
                "SimDataBridge: cohesive_phase_mass must be 'frozen' or 'reduced'; "
                f"got {cohesive_phase_mass!r}."
            )
        self._history_threshold = float(history_threshold)
        self._lipschitz_safety = float(lipschitz_safety)
        # Opt-in: stub the dead staging fields ``Dstrain``/``Ddamage``/``Stag_strain`` (~660 MiB on
        # a 256x256x66 grid); off by default because tests pin their full-grid shape.
        self._stub_dead_staging_fields = bool(stub_dead_staging_fields)
        self._cache_cohesive_jump_inverses = bool(cache_cohesive_jump_inverses)
        self._sim_name = sim_name
        self._output_folder = output_folder if output_folder is not None else "Output"
        self._loading_fn = loading_fn
        self._output_field_names = (
            list(output_field_names)
            if output_field_names is not None
            else ["stress", "strain", "damage_full"]
        )
        if int(n_steps) < 1:
            raise ValueError(f"SimDataBridge: n_steps must be >= 1; got {n_steps}.")
        self._n_steps = int(n_steps)
        self._initial_damage_cfg = initial_damage_cfg
        # Torch device for res1/res2; None lets SimData resolve it.
        self._torch_device = torch_device
        # finite_strain additionally allocates per-voxel ``F``/``P`` and the PK1 snapshot machinery.
        if formulation not in ("small_strain", "finite_strain"):
            raise ValueError(
                f"SimDataBridge: unknown formulation {formulation!r}; expected "
                "'small_strain' or 'finite_strain'."
            )
        self._formulation = formulation
        self._composite_bundle = composite_bundle
        self._composite_interface = composite_interface
        self._local_czm_geometry = local_czm_geometry
        if composite_interface is not None:
            if composite_bundle is None:
                raise ValueError("SimDataBridge: composite_interface requires a composite_bundle")
            if formulation != "small_strain":
                raise ValueError(
                    "SimDataBridge: composite_interface is small-strain only; "
                    f"got formulation={formulation!r}."
                )
            # Pair-boxel stress comes from the local E2 solve, so bulk damage is inert there unless
            # each constituent is degraded inside it (``constituent_degradation``, needs
            # ``residual='nonlinear'``).
            from tifft.domains.local_czm_fields import (
                resolve_interface_bulk_coupling,
                resolve_interface_residual_mode,
            )

            bulk_coupling = resolve_interface_bulk_coupling(composite_interface)
            residual_mode = resolve_interface_residual_mode(composite_interface)
            if self._damage_enabled and bulk_coupling != "constituent_degradation":
                raise ValueError(
                    "SimDataBridge: composite_interface is the interface-only "
                    "local CZM and requires damage_enabled=False, unless the deck "
                    "declares composite_boxel.interface.bulk_coupling="
                    "'constituent_degradation'. Without it a pair boxel's stress is "
                    "the undegraded constituent mixture, so the bulk damage field "
                    "would be silently inert there."
                )
            if self._damage_enabled and residual_mode != "nonlinear":
                raise ValueError(
                    "SimDataBridge: bulk_coupling='constituent_degradation' requires "
                    f"composite_boxel.interface.residual='nonlinear'; got {residual_mode!r}."
                )
            if not self._damage_enabled and bulk_coupling != "none":
                raise ValueError(
                    "SimDataBridge: composite_boxel.interface.bulk_coupling="
                    f"{bulk_coupling!r} declares a bulk phase field, but "
                    "damage_enabled=False, so no bulk damage exists to couple."
                )
            # The homogenized carrier serves only domains without a ``local_czm`` record (multiphase
            # boxels); under interface-only coupling it would be silently active on those alone.
            if composite_pf is not None and bulk_coupling != "constituent_degradation":
                raise ValueError(
                    "SimDataBridge: composite_pf alongside composite_interface "
                    "requires composite_boxel.interface.bulk_coupling="
                    "'constituent_degradation' (pair boxels degraded inside the "
                    "local surface-jump solve, the carrier serving the multiphase boxels only); "
                    f"got bulk_coupling={bulk_coupling!r}, under which the carrier "
                    "would be inert on the pair boxels."
                )
        # ComBo-PF gates are host-side and fail closed before any Taichi allocation.
        self._composite_pf_model: Any = None
        if composite_pf is not None:
            if composite_bundle is None:
                raise ValueError(
                    "SimDataBridge: composite_pf requires a composite_bundle; "
                    "the homogenized-boxel phase field only exists for ComBo "
                    "(pair / multiphase) boxels."
                )
            if formulation != "small_strain":
                raise ValueError(
                    "SimDataBridge: composite_pf is small-strain only; got "
                    f"formulation={formulation!r}. Finite-strain composite "
                    "boxels degrade a cached PK1/K4 laminate solve, which the "
                    "homogenized-boxel phase field does not model — that "
                    "combination is deliberately out of scope."
                )
            if not self._damage_enabled:
                raise ValueError(
                    "SimDataBridge: composite_pf requires damage_enabled=True; "
                    "with damage disabled the SimData solver tag is 'Basic' "
                    "and no damage dof is ever solved, so the composite PF "
                    "parameters would be silently inert."
                )
            from tifft.domains.composite_boxel_pf import build_composite_pf_model

            self._composite_pf_cfg = composite_pf
            self._composite_pf_model = build_composite_pf_model(composite_pf, self._ti_type)
        else:
            self._composite_pf_cfg = None

        # Lifecycle flags; each step asserts its predecessor and raises RuntimeError out of order.
        self._step1_done = False
        # Secondary damage channels (fiber-rupture planes); filled in step 1.
        self._fiber_channels: list[Any] = []
        self._step2_done = False
        self._step3_done = False
        self._step4_done = False

        self._dm: MaterialDomainManager | None = None
        self._sim_data: SimData | None = None
        self._sim_manager: SimManager | None = None
        self._damage_full: Field | None = None
        self._damage_prev: Field | None = None
        self._damage_prev_full: Field | None = None
        self._history_prev: Field | None = None
        # True only while a load-step transaction holds accepted ``H_n``/``phi_n``.
        self._irreversibility_snapshot_active: bool = False
        self._bridge_snode: SNode | None = None
        # Duvaut–Lions viscosity; a ``None`` config keeps every viscous kernel branch uncompiled.
        # ``_visc_L_path``: load-path Frobenius arc length; ``_visc_h``: substep fraction.
        self._viscosity_cfg: Any | None = None
        self._visc_L_path: float | None = None
        self._visc_h: float = 1.0
        self._visc_dt: float | None = None
        # Reference pseudo-time at which ``tau = mu / a0``, i.e. ``mu = tau a0 dt_ref / dt``.
        self._visc_dt_ref: float | None = None
        self._visc_mu_primary: float = 0.0
        self._visc_a0_primary: float | None = None
        self._visc_tau_primary: float = 0.0  # effective tau of channel 0
        self._visc_tau_auto: bool = False
        self._visc_tau_margin: float = 0.0
        self._visc_tau_geo_primary: float = 0.0
        self._visc_anchor_iterate: bool = False
        self._visc_rhs_reduced: bool = False
        self._visc_scratch: Field | None = None
        # Channel-0 true-energy minimiser state.
        self._min_phi: Any = None
        self._min_g: Any = None
        self._min_loss: Any = None
        self._min_scratch: Any = None
        self._min_walk: list[Any] | None = None
        self._min_tags: list[str] | None = None
        # Coupled-state consistency shadows (lazy).
        self._coupled_shadows: list[tuple[str, Any, Any, Any, Any, Any, Any]] | None = None
        self._coupled_out: Field | None = None
        # Channel-0 residual scale a0, cached per history generation (mode-mix updates change
        # gc_scale).
        self._pf_a0_cache: float | None = None
        self._pf_a0_generation = 0
        self._pf_a0_cache_generation = -1
        # finite_strain only: per-voxel ``F`` and PK1 ``P`` (3x3, non-symmetric).
        self._F: Field | None = None
        self._P: Field | None = None
        # Host snapshot for the active damage load step; None outside the transaction window.
        self._load_step_transaction_snapshot: dict[str, Any] | None = None
        # Candidate checkpoint, independent of the load-step transaction.
        self._candidate_checkpoint_snapshot: dict[str, Any] | None = None
        self._candidate_checkpoint_buffers: dict[str, Any] | None = None
        # Named device checkpoint slots, each with its own buffers so several can be open at once.
        self._named_checkpoint_buffers: dict[str, dict[str, Any]] = {}
        self._named_checkpoint_snapshots: dict[str, dict[str, Any] | None] = {}
        # Lazy narrowing policy for the default candidate slot.
        self._candidate_checkpoint_inventory_policy: Callable[[Any], list[Any]] | None = None
        self._anderson_observe_buffers: list[Any] | None = None
        self._anderson_memory_report: dict[str, int] | None = None
        self._anderson_reduce_bad: Field | None = None
        self._anderson_reduce_count: Field | None = None
        self._anderson_work: dict[str, int] = {
            "phase_operator_applications": 0,
            "ffts": 0,
        }
        self._anderson_fft_wrapped: bool = False
        # Set by a converged non-trivial solve in the transaction; gates the deferred plastic commit
        # (committing never-written state gives be_t = 0). see lesson L137
        self._deferred_plastic_commit_pending: bool = False
        # Mirrors SimData's ``has_orientation``; read via ``ti.static`` in ``_snapshot_P_domain``,
        # so it must be fixed before that kernel first compiles.
        self._has_orientation: bool = False

        if slab is not None:
            self._build_on_slab(slab)
            return
        self._build_step_1_domain_manager()
        self._build_step_2_dof_maps()
        self._build_step_3_sim_data()
        self._build_step_4_sim_manager()
        # Replace one-arg ``sd.Mech_LHS`` with the two-arg ``(y, x)`` tisolvers adapter.
        self._install_mech_lhs_adapter()
        # Bridge fields after step 4 so the SimData/SimManager SNode trees are sealed first.
        self._build_bridge_fields()

    @property
    def _voxel_dims(self) -> tuple[int, int, int]:
        """Extents of the voxel fields of this process."""
        return self._grid.dims if self._slab is None else self._slab.local_dims

    def _build_on_slab(self, slab: Any) -> None:
        """The construction steps on x slabs. Collective.

        A step that fails on one rank raises on every rank. Of the attachments of step 1, those of
        composite voxels have no slab form.
        """
        seeded = self._damage_enabled and self._initial_damage_cfg is not None
        if self._composite_bundle is not None or seeded:
            raise NotImplementedError(
                "composite voxels and initial damage are not available on x slabs"
            )
        self._dm = slab.domain_manager(
            self._microstructure_phases, self._material_configs, self._ti_type
        )
        # A copy: a view would keep the whole grid.
        self._microstructure_phases = self._microstructure_phases[
            slice(*slab.geometry.x_range)
        ].copy()
        self._attach_yarn_planes()
        self._step1_done = self._step2_done = True

        def rest() -> None:
            self._build_fiber_channels()
            self._build_step_3_sim_data()
            self._build_step_4_sim_manager()
            self._install_mech_lhs_adapter()
            self._build_bridge_fields()

        slab.build("the voxel state", rest)

    def _build_step_1_domain_manager(self) -> None:
        """Step 1: MaterialDomainManager, voxel domains and composite/cohesive/fiber attachments."""
        material_configs = self._material_configs
        if self._composite_bundle is not None:
            from tifft.domains.composite_boxel_fields import (
                pad_material_configs_for_composite,
            )

            material_configs = pad_material_configs_for_composite(
                self._material_configs,
                self._microstructure_phases,
                composite_pf=self._composite_pf_cfg,
            )
        dm = MaterialDomainManager(
            phases=self._microstructure_phases,
            materials=material_configs,
            ti_type=self._ti_type,
        )
        if not hasattr(dm, "mat_id_ti") or dm.mat_id_ti is None:
            raise RuntimeError(
                "SimDataBridge step 1: MaterialDomainManager.__init__ did not allocate mat_id_ti."
            )
        dm.build_domains()
        if not dm.domains:
            raise RuntimeError(
                "SimDataBridge step 1: MaterialDomainManager.build_domains() "
                "produced an empty domain list — at least one domain per "
                "unique mat_id is required."
            )
        if self._composite_bundle is not None:
            from ticonstit.CompositeBoxel import COMPOSITE_PAIR_FAMILY_FINITE
            from tifft.domains.composite_boxel_fields import (
                attach_composite_compact_fields,
                attach_composite_finite_caches,
                descriptors_from_models,
                physical_c4s_from_models,
            )

            pair_descriptors, mixture = descriptors_from_models(self._materials)
            attach_composite_compact_fields(
                dm,
                self._composite_bundle,
                physical_c4s_from_models(self._materials),
                pair_descriptors,
                self._ti_type,
                mixture_descriptor=mixture,
            )
            # Finite caches keyed on the descriptor's ``constitutive_family``; allocated before
            # SimData.
            if any(
                getattr(desc, "constitutive_family", "") == COMPOSITE_PAIR_FAMILY_FINITE
                for desc in pair_descriptors.values()
            ):
                attach_composite_finite_caches(dm, self._ti_type)
            if self._composite_interface is not None:
                from tifft.domains.local_czm_fields import (
                    attach_local_czm_fields,
                    constituent_splits_from_material_configs,
                )

                attach_local_czm_fields(
                    dm,
                    self._composite_bundle,
                    physical_c4s_from_models(self._materials),
                    pair_descriptors,
                    self._composite_interface,
                    tuple(float(v) for v in self._grid.spacing),
                    self._ti_type,
                    geometry=self._local_czm_geometry,
                    # Modal-Amor phases take their split inside the pair solve from the same deck
                    # entry.
                    constituent_splits=constituent_splits_from_material_configs(
                        self._material_configs
                    ),
                )
            if self._composite_pf_model is not None:
                # Must follow the compact-field attach: composite domains are found by
                # ``constitutive_kind``.
                from tifft.domains.composite_boxel_fields import (
                    attach_composite_pf_adapters,
                )

                attach_composite_pf_adapters(dm, self._composite_pf_model)
                if getattr(self._composite_pf_model, "family", None) == "smeared_cohesive":
                    # Per-pair-boxel geometry (eta_Gamma from per-axis spacing), penalty stiffnesses
                    # and mode-mix history; multiphase domains keep the scalar carrier.
                    from tifft.domains.composite_boxel_fields import (
                        attach_composite_cohesive_fields,
                    )

                    attach_composite_cohesive_fields(
                        dm,
                        self._composite_bundle,
                        physical_c4s_from_models(self._materials),
                        pair_descriptors,
                        tuple(float(v) for v in self._grid.spacing),
                        self._composite_pf_model,
                        self._ti_type,
                        a1_latch=self._a1_latch,
                        snapback_fence_policy=self._snapback_fence,
                        cohesive_phase_mass=self._cohesive_phase_mass,
                    )
                self._assert_composite_pf_registered(dm)
        self._dm = dm
        self._attach_yarn_planes()
        # Pair boxels whose constituent is in a fiber family join that family's channel.
        families = getattr(dm, "fiber_families", {})
        if families and self._composite_bundle is not None:
            from tifft.domains.composite_boxel_fields import physical_c4s_from_models
            from tifft.domains.composite_fiber_fields import attach_composite_fiber_slices

            attach_composite_fiber_slices(
                dm, self._materials, physical_c4s_from_models(self._materials), families
            )
        self._build_fiber_channels()
        self._step1_done = True

    def _attach_yarn_planes(self) -> None:
        """Yarn transverse cohesive plane on pure PFF domains with ``yarn_cohesive``; no-op
        otherwise. Collective on x slabs.
        """
        from tifft.domains.yarn_cohesive_fields import attach_yarn_cohesive_fields

        attach_yarn_cohesive_fields(
            self._dm,
            self._materials,
            self._material_configs,
            tuple(float(v) for v in self._grid.spacing),
            self._ti_type,
            formulation=self._formulation,
            a1_latch=self._a1_latch,
            snapback_fence_policy=self._snapback_fence,
            cohesive_phase_mass=self._cohesive_phase_mass,
            slab=self._slab,
        )

    def _build_fiber_channels(self) -> None:
        """One damage channel per yarn material with a ``fiber_rupture`` block."""
        from tifft.Sim_managers.wiring.damage_channels import FiberDamageChannel

        families = getattr(self._dm, "fiber_families", {})
        self._fiber_channels = [
            FiberDamageChannel(state) for _mat_id, state in sorted(families.items())
        ]

    def _assert_composite_pf_registered(self, dm: MaterialDomainManager) -> None:
        """Assert composite domains carry the carrier's exact ``(Gc, ell, xi, c_alpha)``."""
        from tifft.domains import PHYS_PFF

        storage_float = np.float32 if self._ti_type == ti.f32 else float
        want_Gc = storage_float(self._composite_pf_model.Gc)
        want_ell = storage_float(self._composite_pf_model.ell)
        want_xi = storage_float(self._composite_pf_model.PF_Spall.Params.xi)
        want_c_alpha = storage_float(self._composite_pf_model.PF_Spall.Params.c_alpha)
        want_a1 = storage_float(self._composite_pf_model.PF_Spall.Params.a1)
        smeared = getattr(self._composite_pf_model, "family", None) == "smeared_cohesive"
        for domain in dm.domains:
            if domain.constitutive_kind not in (
                "composite_pair",
                "composite_multiphase",
            ):
                continue
            if smeared:
                # Smeared family: multiphase a1_ref is in channel A; pair boxels need their cohesive
                # record.
                got_a1 = float(dm.a1_by_mat[domain.mat_id])
                if got_a1 != want_a1:
                    raise RuntimeError(
                        "SimDataBridge: smeared_cohesive a1_ref mismatch for "
                        f"mat_id={domain.mat_id}: MaterialDomainManager holds "
                        f"{got_a1!r} but the carrier holds {want_a1!r}."
                    )
                if (
                    domain.constitutive_kind == "composite_pair"
                    and getattr(domain, "composite_cohesive", None) is None
                ):
                    raise RuntimeError(
                        "SimDataBridge: smeared_cohesive composite pair domain "
                        f"mat_id={domain.mat_id} has no cohesive record; "
                        "attach_composite_cohesive_fields must run after the PF "
                        "adapters are attached."
                    )
            if not (domain.phys_flags & PHYS_PFF):
                raise RuntimeError(
                    "SimDataBridge: composite domain mat_id="
                    f"{domain.mat_id} is not PHYS_PFF-flagged even though "
                    "composite_pf was supplied; pad_material_configs_for_"
                    "composite must stamp a PF_model on the runtime slots."
                )
            got_Gc = float(dm.Gc_by_mat[domain.mat_id])
            got_ell = float(dm.lc_by_mat[domain.mat_id])
            if got_Gc != want_Gc or got_ell != want_ell:
                raise RuntimeError(
                    "SimDataBridge: composite PF parameter mismatch for "
                    f"mat_id={domain.mat_id}: MaterialDomainManager holds "
                    f"(Gc={got_Gc!r}, lc={got_ell!r}) but the UniPF_Frac "
                    f"carrier holds (Gc={want_Gc!r}, ell={want_ell!r})."
                )
            c_alpha = float(dm.c_alpha_by_mat[domain.mat_id])
            if not c_alpha > 0.0:
                raise RuntimeError(
                    "SimDataBridge: composite PF domain mat_id="
                    f"{domain.mat_id} has c_alpha={c_alpha!r}; the PF LHS "
                    "coefficients (a0, k0) divide by it."
                )
            if c_alpha != want_c_alpha:
                raise RuntimeError(
                    "SimDataBridge: composite PF c_alpha mismatch for "
                    f"mat_id={domain.mat_id}: MaterialDomainManager holds "
                    f"{c_alpha!r} (the Make_LHS_pf_Het gradient scale "
                    "2/c_alpha) but the UniPF_Frac carrier holds "
                    f"{want_c_alpha!r} (the K_mass denominator). The LHS "
                    "gradient and mass terms of the same equation would be "
                    "scaled inconsistently."
                )
            xi = float(dm.xi_by_mat[domain.mat_id])
            if xi != want_xi:
                raise RuntimeError(
                    "SimDataBridge: composite PF xi mismatch for "
                    f"mat_id={domain.mat_id}: MaterialDomainManager holds "
                    f"{xi!r} but the UniPF_Frac carrier holds {want_xi!r}; "
                    "the composite population's crack-density family is "
                    "registered in two places and they disagree."
                )

    def _build_step_2_dof_maps(self) -> None:
        """Step 2: PFF + plastic DOF maps on dedicated FieldsBuilders."""
        if not self._step1_done:
            raise RuntimeError(
                "SimDataBridge step 2: cannot build DOF maps before "
                "MaterialDomainManager is constructed (step 1)."
            )
        assert self._dm is not None
        pff_map = self._dm.build_pff_dof_map()
        plastic_map = self._dm.build_plastic_dof_map()
        if pff_map.voxel_to_dof is None or plastic_map.voxel_to_dof is None:
            raise RuntimeError(
                "SimDataBridge step 2: build_*_dof_map() returned a DofMap "
                "without a voxel_to_dof field."
            )
        self._step2_done = True

    def _build_step_3_sim_data(self) -> None:
        """Step 3: SimData on its dedicated ti.FieldsBuilder."""
        if not self._step2_done:
            raise RuntimeError(
                "SimDataBridge step 3: cannot construct SimData before "
                "MaterialDomainManager DOF maps are built (step 2)."
            )
        assert self._dm is not None
        solver_tag = "Implicit_Stag" if self._damage_enabled else "Basic"
        # SimData takes a scalar dx; the FFT needs a uniform grid, so spacing[0] stands for all
        # axes.
        dx = float(self._grid.spacing[0])
        dims = self._grid.dims
        sim_data = SimData(
            # Sizes SimData.Output's per-step buffers.
            steps=self._n_steps,
            dx=dx,
            ndim=3,
            dims=dims,
            Solver=solver_tag,
            domain_manager=self._dm,
            materials=self._materials,
            GOps=self._gops,
            output_folder=self._output_folder,
            sim_name=self._sim_name,
            delete_files=None if self._keep_output else True,
            default_fp=self._ti_type,
            fft_backend=self._fft_backend,
            # res1/res2 on the FFT backend's device.
            torch_device=self._torch_device,
            pf_lipschitz_safety=self._lipschitz_safety,
            stub_dead_staging_fields=self._stub_dead_staging_fields,
            cache_cohesive_jump_inverses=self._cache_cohesive_jump_inverses,
            slab=self._slab,
        )
        # No public 'finalized' flag; an allocated ``stress`` stands in for it.
        if not hasattr(sim_data, "stress") or sim_data.stress is None:
            raise RuntimeError(
                "SimDataBridge step 3: SimData.__init__ did not allocate the ``stress`` field."
            )
        self._sim_data = sim_data
        sim_data.composite_jacobian_policy = str(
            getattr(self._mech_solver_cfg, "composite_jacobian_policy", "exact")
        )
        sim_data.composite_jacobian_floor = getattr(
            self._mech_solver_cfg, "composite_jacobian_floor", None
        )
        # Mirror SimData's orientation gate for the finite-strain output snapshot.
        self._has_orientation = bool(getattr(sim_data, "has_orientation", False))

        if self._damage_enabled and self._initial_damage_cfg is not None:
            from tifft.Sim_managers.initial_damage import apply_initial_damage

            apply_initial_damage(
                self._initial_damage_cfg,
                sim_data,
                domain_manager=self._dm,
                grid_dims=tuple(int(v) for v in self._grid.dims),
                grid_spacing=tuple(float(v) for v in self._grid.spacing),
                grid_origin=tuple(float(v) for v in getattr(self._grid, "origin", (0.0, 0.0, 0.0))),
            )
            # A physical seed is an initiated crack: lock each seeded smeared-cohesive plane's a1 at
            # its seed calibration (the numerical first-stagger floor never locks).
            self.lock_cohesive_a1_where_damaged()

        self._step3_done = True

    def _build_step_4_sim_manager(self) -> None:
        """Step 4: SimManager + dedicated _correction FieldsBuilder."""
        if not self._step3_done:
            raise RuntimeError(
                "SimDataBridge step 4: cannot construct SimManager before "
                "SimData is finalized (step 3)."
            )
        assert self._sim_data is not None
        mechanical_mode = self._resolve_mechanical_mode()
        nk_krylov_maxiter = getattr(self._mech_solver_cfg, "nk_krylov_maxiter", None)
        sim_manager = SimManager(
            self._sim_data,
            solver=self._mech_solver_bundle.solver,
            tol_newton=float(self._mech_solver_cfg.rtol),
            max_newton=int(self._mech_solver_cfg.newton_maxiter),
            max_cg=int(self._mech_solver_cfg.krylov_maxiter),
            mechanical_mode=mechanical_mode,
            linear_solve_kwargs=self._mech_solver_bundle.solve_kwargs,
            nk_line_search=bool(getattr(self._mech_solver_cfg, "nk_line_search", True)),
            nk_armijo_c1=float(getattr(self._mech_solver_cfg, "nk_armijo_c1", 1e-4)),
            nk_armijo_rho=float(getattr(self._mech_solver_cfg, "nk_armijo_rho", 0.5)),
            nk_armijo_c1_adapt=bool(getattr(self._mech_solver_cfg, "nk_armijo_c1_adapt", False)),
            nk_eta_choice=str(getattr(self._mech_solver_cfg, "nk_eta_choice", "constant")),
            nk_eta_constant=float(getattr(self._mech_solver_cfg, "nk_eta_constant", 1e-8)),
            nk_krylov_maxiter=(None if nk_krylov_maxiter is None else int(nk_krylov_maxiter)),
            nk_inner=getattr(self._mech_solver_bundle, "newton_inner", None),
        )
        # SimManager must expose ``_correction_snode`` (its own FieldsBuilder).
        if not hasattr(sim_manager, "_correction_snode"):
            raise RuntimeError(
                "SimDataBridge step 4: SimManager.__init__ did not expose "
                "``_correction_snode``. The bridge cannot "
                "verify the FieldsBuilder lifecycle without it."
            )
        self._sim_manager = sim_manager
        self._mechanical_fixed_point = None
        if mechanical_mode == "fixed_point":
            self._install_mechanical_fixed_point(sim_manager)
        if getattr(self._mech_solver_cfg, "preconditioner", "none") == "diagonal":
            if (
                mechanical_mode != "linear"
                or getattr(self._mech_solver_cfg, "linear_solver", "cg") != "cg"
                or getattr(self._mech_solver_cfg, "formulation", "strain_galerkin")
                != "strain_galerkin"
            ):
                raise ValueError("Projected diagonal requires linear strain-Galerkin CG")
            from tifft.Sim_managers.wiring.strain_diagonal import StrainDiagonalAssembly

            assembly = StrainDiagonalAssembly(self._sim_data)
            sim_manager.mechanical_preconditioner = assembly.preconditioner
        elif getattr(self._mech_solver_cfg, "preconditioner", "none") == "reference_green":
            # Not gated on linear mode like the diagonal: Gamma0 depends only on the frequency grid
            # and a pinned reference, so it is the same operator at every Newton linearization.
            if (
                getattr(self._mech_solver_cfg, "formulation", "strain_galerkin")
                != "strain_galerkin"
            ):
                raise ValueError("reference_green is a strain_galerkin preconditioner")
            from tifft.Sim_managers.wiring import reference_green

            if self._slab is None:
                preconditioner = reference_green.ReferenceGreenPreconditioner
            else:
                preconditioner = reference_green.SlabReferenceGreenPreconditioner
            # Reference derived once from six probes, then pinned; a Poisson sweep found no better
            # choice.
            sim_manager.mechanical_preconditioner = preconditioner(
                self._sim_data, pin_reference=True
            )
        self._step4_done = True

    def _install_mechanical_fixed_point(self, sim_manager) -> None:
        """Drive every mechanical solve by safeguarded Anderson on the reference-medium map.

        ``SimManager.step`` keeps the snapshot, macro-increment and restore logic; this replaces
        only its Krylov solve. The residual gate is ``solver.mechanical.fixed_point.tolerance``
        on ``||G:sigma|| / max(||sigma||, scale_floor)``.
        """
        from tifft.Sim_managers.config.schema import MechanicalFixedPointConfig
        from tifft.Sim_managers.wiring.mechanical_fixed_point import MechanicalFixedPointMap
        from tisolvers.nonlinear.safeguarded_anderson import (
            SafeguardedAndersonConfig,
            SafeguardedAndersonFixedPoint,
        )

        cfg = getattr(self._mech_solver_cfg, "fixed_point", None) or MechanicalFixedPointConfig()
        sd = self._sim_data
        fp_map = MechanicalFixedPointMap(
            self,
            tolerance=float(cfg.tolerance),
            scale_floor=float(cfg.scale_floor),
            reference_poisson=cfg.reference_poisson,
        )
        solver = SafeguardedAndersonFixedPoint(
            tuple(int(v) for v in sd.dims),
            int(sd.ndim),
            dtype=sd.default_fp,
            config=SafeguardedAndersonConfig(**cfg.anderson.model_dump()),
            name="tifft_mech_fp",
        )
        sim_manager.fixed_point_solve = lambda: fp_map.solve_in_step(solver)
        self._mechanical_fixed_point = (fp_map, solver)

    @property
    def composite_bundle(self) -> Any:
        """The composite-boxel bundle the lattice was built from, or ``None``."""
        return self._composite_bundle

    def local_czm_domains(self) -> list[Any]:
        """Material domains that carry a local-CZM pair record (empty before step 1)."""
        if self._dm is None:
            return []
        return [d for d in self._dm.domains if getattr(d, "local_czm", None) is not None]

    @property
    def mechanical_fixed_point(self):
        """The ``MechanicalFixedPointMap`` driving mechanics, or ``None`` on the Krylov route."""
        pair = getattr(self, "_mechanical_fixed_point", None)
        return None if pair is None else pair[0]

    def _resolve_mechanical_mode(self) -> str:
        """Resolve ``auto|linear|newton``; linear only if every domain has a frozen small-strain
        tangent.

        Surrogate ``composite_jacobian_policy`` values (``floor``/``undamaged``) force Newton, and
        so does ``type='newton_krylov'`` (the schema refuses it together with ``linear``).

        On x slabs every material of the config counts, also one without a voxel: a slab can lack
        a material, and all ranks have to take the same mode.
        """
        assert self._dm is not None
        domains = self._dm.domains if self._slab is None else self._configured_materials()
        requested = str(getattr(self._mech_solver_cfg, "nonlinear_mode", "auto"))
        if requested == "auto" and getattr(self._mech_solver_cfg, "type", None) == "newton_krylov":
            requested = "newton"
        reasons: list[str] = []
        jacobian_policy = str(getattr(self._mech_solver_cfg, "composite_jacobian_policy", "exact"))
        if jacobian_policy in ("floor", "undamaged"):
            reasons.append(
                f"composite_jacobian_policy={jacobian_policy!r} is a solver-only "
                "surrogate Jacobian and is not the residual's linear map"
            )
        if self._formulation != "small_strain":
            reasons.append(f"formulation={self._formulation!r} is not small_strain")

        config_by_id = {int(cfg.id): cfg for cfg in self._material_configs}
        for domain in domains:
            kind = getattr(domain, "constitutive_kind", "standard")
            if domain.phys_flags & PHYS_PLASTIC:
                reasons.append(f"material {domain.mat_id} carries plastic/history state")
                continue
            if kind in ("composite_pair", "composite_multiphase"):
                local_czm = getattr(domain, "local_czm", None)
                if local_czm is not None:
                    # ``condensed_linear`` is strain-independent at frozen z = 0; ``nonlinear``
                    # forces Newton.
                    if str(getattr(local_czm, "residual_mode", "nonlinear")) == "nonlinear":
                        reasons.append(
                            f"composite domain {domain.mat_id} carries a local CZM "
                            "interface with residual='nonlinear' (strain-dependent "
                            "surface-jump solve)"
                        )
                    continue
                data = getattr(domain, "composite_data", None)
                if data is None or getattr(data, "C_eff_p2", None) is None:
                    reasons.append(f"composite domain {domain.mat_id} has no frozen linear C_eff")
                if self._has_full_spectral_mechanical_split(
                    domain, getattr(domain, "composite_pf", None)
                ):
                    reasons.append(
                        f"composite domain {domain.mat_id} uses a full spectral mechanical split"
                    )
                continue
            if kind != "standard":
                reasons.append(
                    f"material {domain.mat_id} has unsupported constitutive kind {kind!r}"
                )
                continue

            cfg = config_by_id.get(int(domain.mat_id))
            if cfg is None or str(cfg.type).strip().lower() != "elastic":
                material_type = None if cfg is None else cfg.type
                reasons.append(
                    f"material {domain.mat_id} type={material_type!r} is not stateless Elastic"
                )
                continue
            model = self._materials.get(domain.mat_id)
            stress_model = getattr(model, "StressModel", None)
            elastic = getattr(stress_model, "elastic", None)
            if stress_model is None or elastic is None:
                reasons.append(f"material {domain.mat_id} has no small-strain elastic law")
            elif getattr(model, "requires_history", False) or getattr(
                elastic, "requires_history", False
            ):
                reasons.append(f"material {domain.mat_id} has constitutive history")
            if self._has_full_spectral_mechanical_split(
                cfg,
                getattr(cfg, "PF_model", None),
                model,
                stress_model,
            ):
                reasons.append(f"material {domain.mat_id} uses a full spectral mechanical split")

        # Damage is frozen across the mechanics call, so g(phi) is a constant coefficient here.
        eligible = not reasons
        self._linear_mechanics_eligible = eligible
        self._linear_mechanics_ineligibility_reasons = tuple(dict.fromkeys(reasons))
        if requested == "newton":
            return "newton"
        if requested == "anderson_fixed_point":
            # MechanicalFixedPointMap refuses finite strain and bulk plasticity when it is built.
            return "fixed_point"
        if requested == "linear":
            if not eligible:
                detail = "; ".join(self._linear_mechanics_ineligibility_reasons)
                raise ValueError(
                    "solver.mechanical.nonlinear_mode='linear' is ineligible: " + detail
                )
            return "linear"
        if requested != "auto":  # schema normally makes this unreachable.
            raise ValueError(f"unknown mechanical nonlinear_mode {requested!r}")
        return "linear" if eligible else "newton"

    def _configured_materials(self) -> list[Any]:
        """The physics of every configured material, as domains without voxels."""
        return [
            SimpleNamespace(mat_id=int(config.id), phys_flags=_compute_phys_bitmask(config))
            for config in self._material_configs
        ]

    def _any_yarn_scale_moves(self) -> bool:
        """Whether some configured yarn has ``G_IIc != G_Ic``, so that its ``gc_scale`` varies."""
        params = (getattr(c.PF_model, "params", None) for c in self._material_configs)
        yarns = [(p, getattr(p, "yarn_cohesive", None)) for p in params]
        return any(
            yarn is not None and yarn.G_IIc is not None and float(yarn.G_IIc) != float(p.Gc)
            for p, yarn in yarns
        )

    # Modes that can solve at pinned accepted history (only the transaction commit promotes it).
    _FROZEN_HISTORY_MECHANICAL_MODES = frozenset({"linear", "newton", "fixed_point"})

    def can_reequilibrate_with_frozen_history(self) -> dict[str, Any]:
        """Report whether ``mech_step(refresh_history=False)`` may run with accepted anchors pinned.

        This is about history, not tangent linearity: a nonlinear local CZM, missing frozen
        ``C_eff``,
        spectral splits and surrogate Jacobians are allowed. Required (fail-closed): small strain,
        an
        active load-step transaction (the only place anchors are promoted), a mode in
        ``_FROZEN_HISTORY_MECHANICAL_MODES``, no bulk plasticity, every domain stateless Elastic or
        composite. Anything unclassifiable, including an exception in the walk, is a refusal reason.

        Returns:
            dict with ``permitted``, ``reasons`` (empty iff permitted), ``mechanical_mode``,
            ``formulation`` and ``active_load_step_transaction``.
        """
        reasons: list[str] = []
        mechanical_mode: str | None = None
        formulation: str | None = None
        in_transaction: bool | None = None
        try:
            formulation = getattr(self, "_formulation", None)
            if formulation != "small_strain":
                reasons.append(f"formulation={formulation!r} is not small_strain")
            in_transaction = getattr(self, "_load_step_transaction_snapshot", None) is not None
            if not in_transaction:
                reasons.append(
                    "no active load-step transaction: the accepted anchors "
                    "(z_accepted, B_hist/H_env, contact/a1 accepted, deferred "
                    "plastic commit) are only pinned inside one"
                )
            sim_manager = getattr(self, "_sim_manager", None)
            if sim_manager is None:
                reasons.append(
                    "SimManager is not constructed (bridge lifecycle did not reach step 4)"
                )
            else:
                mechanical_mode = str(sim_manager.mechanical_mode)
                if mechanical_mode not in self._FROZEN_HISTORY_MECHANICAL_MODES:
                    reasons.append(
                        f"mechanical_mode={mechanical_mode!r} is not one of "
                        f"{sorted(self._FROZEN_HISTORY_MECHANICAL_MODES)}"
                    )
            sim_data = getattr(self, "_sim_data", None)
            if sim_data is None:
                reasons.append("SimData is not constructed")
            else:
                if getattr(sim_data, "has_plastic_small_strain", False):
                    reasons.append(
                        "SimData allocates small-strain plastic history (has_plastic_small_strain)"
                    )
                if getattr(sim_data, "has_plastic_finite_strain", False):
                    reasons.append(
                        "SimData allocates finite-strain plastic history "
                        "(has_plastic_finite_strain)"
                    )
            dm = getattr(self, "_dm", None)
            if dm is None:
                reasons.append("no MaterialDomainManager: the bulk models cannot be classified")
            else:
                config_by_id = {int(cfg.id): cfg for cfg in self._material_configs}
                for domain in dm.domains:
                    reasons.extend(self._frozen_history_domain_reasons(domain, config_by_id))
        except Exception as exc:  # fail closed on anything unclassifiable
            reasons.append(
                f"capability walk raised {type(exc).__name__}: {exc}; "
                "an unclassifiable configuration is refused"
            )
        reasons = list(dict.fromkeys(reasons))
        return {
            "permitted": not reasons,
            "reasons": tuple(reasons),
            "mechanical_mode": mechanical_mode,
            "formulation": formulation,
            "active_load_step_transaction": in_transaction,
        }

    def _frozen_history_domain_reasons(self, domain: Any, config_by_id: dict) -> list[str]:
        """Per-domain half of :meth:`can_reequilibrate_with_frozen_history`."""
        mat_id = getattr(domain, "mat_id", "<unknown>")
        if domain.phys_flags & PHYS_PLASTIC:
            return [f"material {mat_id} carries plastic/history bulk state (PHYS_PLASTIC)"]
        kind = getattr(domain, "constitutive_kind", "standard")
        if kind in ("composite_pair", "composite_multiphase"):
            # Accepted anchors are promoted only at transaction commit; current E2 state is
            # candidate.
            return []
        if kind != "standard":
            return [f"material {mat_id} has unsupported constitutive kind {kind!r}"]
        cfg = config_by_id.get(int(mat_id))
        if cfg is None:
            return [f"material {mat_id} has no material config to classify"]
        if str(cfg.type).strip().lower() != "elastic":
            return [f"material {mat_id} type={cfg.type!r} is not stateless Elastic"]
        model = self._materials.get(mat_id)
        if model is None:
            return [f"material {mat_id} has no constitutive model to classify"]
        stress_model = getattr(model, "StressModel", None)
        elastic = getattr(stress_model, "elastic", None)
        if stress_model is None or elastic is None:
            return [f"material {mat_id} has no small-strain elastic law"]
        if getattr(model, "requires_history", False) or getattr(elastic, "requires_history", False):
            return [f"material {mat_id} has constitutive history"]
        return []

    @staticmethod
    def _has_full_spectral_mechanical_split(*objects: Any) -> bool:
        """Recognize explicit future full-Miehe mechanical-split markers."""
        split_names = {
            "full_miehe",
            "miehe",
            "miehe_spectral",
            "spectral",
            "spectral_miehe",
        }
        for obj in objects:
            if obj is None:
                continue
            if callable(getattr(obj, "eval_spectral_pf", None)):
                return True
            if bool(getattr(obj, "uses_spectral_mechanical_split", False)):
                return True
            for name in ("mechanical_split", "mechanical_degradation", "stress_split"):
                value = getattr(obj, name, None)
                if value is not None and str(value).strip().lower() in split_names:
                    return True
        return False

    def _build_bridge_fields(self) -> None:
        """Allocate the bridge-owned fields on a fifth builder (after step 4).

        ``damage_full``/``damage_prev_full`` are full-lattice because FISTA's copies are
        shape-strict;
        ``damage_prev`` is the compact mirror of ``SimData.damage`` pinned at load-step start.
        """
        if not self._step4_done:
            raise RuntimeError(
                "SimDataBridge bridge-fields stage: cannot allocate "
                "damage_full / damage_prev before SimManager is finalized "
                "(step 4)."
            )
        assert self._dm is not None
        assert self._sim_data is not None
        builder = ti.FieldsBuilder()
        damage_full = ti.field(self._ti_type)
        damage_prev_full = ti.field(self._ti_type)
        damage_prev = ti.field(self._ti_type)
        history_prev = ti.field(self._ti_type)
        builder.dense(ti.ijk, self._voxel_dims).place(damage_full)
        builder.dense(ti.ijk, self._voxel_dims).place(damage_prev_full)
        ndof = self._dm.pff_dof_map.ndof if self._dm.pff_dof_map is not None else 0
        compact_size = _compact_field_size(ndof)
        builder.dense(ti.i, compact_size).place(damage_prev, history_prev)
        # finite_strain only: per-voxel 3x3 ``F`` (settable) and ``P`` (snapshot target).
        F_field: Field | None = None
        P_field: Field | None = None
        if self._formulation == "finite_strain":
            F_field = ti.Matrix.field(3, 3, self._ti_type)
            P_field = ti.Matrix.field(3, 3, self._ti_type)
            builder.dense(ti.ijk, self._voxel_dims).place(F_field)
            builder.dense(ti.ijk, self._voxel_dims).place(P_field)
        # Viscous scratch exists on every bridge (a template arg of the PF RHS kernels) and must
        # never be root-placed mid-session (arm64 SNode). see lesson L235
        visc_scratch = ti.field(self._ti_type)
        builder.dense(ti.i, _VISC_SCRATCH_SIZE).place(visc_scratch)
        self._bridge_snode = finalize_tree(builder)
        damage_full.fill(0.0)
        damage_prev_full.fill(0.0)
        damage_prev.fill(0.0)
        history_prev.fill(0.0)
        visc_scratch.fill(0.0)
        self._damage_full = damage_full
        self._damage_prev_full = damage_prev_full
        self._damage_prev = damage_prev
        self._history_prev = history_prev
        self._visc_scratch = visc_scratch
        if self._formulation == "finite_strain":
            assert F_field is not None and P_field is not None
            # Rest state F = I, P = 0.
            self._init_finite_strain_fields(F_field, P_field)
            self._F = F_field
            self._P = P_field

    def loading_fn(self, step_idx: int) -> np.ndarray:
        """Return the macroscopic strain tensor for ``step_idx`` from the construction-time
        loading_fn.
        """
        if self._loading_fn is None:
            raise RuntimeError(
                "SimDataBridge.loading_fn: no loading_fn supplied at "
                "construction time. UnifiedSimManager wires "
                "_default_loading_fn into the bridge — research overrides "
                "may pass their own callable. Until one is supplied the "
                "bridge has no source-of-truth for macroscopic strain."
            )
        return self._loading_fn(step_idx)

    def mech_step(
        self,
        step_idx: int,
        applied_strain: np.ndarray,
        dt: float,
        *,
        reequilibrate: bool = False,
        refresh_history: bool = True,
    ) -> dict:
        """Drive one resolved linear/Newton step and return its diagnostics dict.

        ``refresh_history=False`` (see :meth:`can_reequilibrate_with_frozen_history`) skips
        :meth:`update_history_for_domain`, keeping history pinned to the accepted anchor. Inside a
        load-step transaction the plastic start-of-increment commit is deferred to
        :meth:`commit_load_step_transaction`: committing per stagger would re-apply ``dt`` each
        time.
        see lesson L136

        Returns:
            dict with ``mechanical_mode``, ``operator_applications``, Krylov/Newton counts and the
            true projected-stress residuals (``residual`` aliases ``final_true_residual``).
        """
        if self._sim_manager is None:
            raise RuntimeError(
                "SimDataBridge.mech_step: SimManager is not constructed. "
                "Bridge lifecycle did not reach step 4."
            )
        # Generation tag read by ``MechanicalSensitivity`` to detect a nonlinear step between
        # applications.
        self._mech_generation = int(getattr(self, "_mech_generation", 0)) + 1
        if not refresh_history:
            capability = self.can_reequilibrate_with_frozen_history()
            refusals = list(capability["reasons"])
            if not reequilibrate:
                refusals.insert(
                    0,
                    "reequilibrate=False: a frozen-history call must be a "
                    "fixed-load re-equilibration, not a load increment",
                )
            if refusals:
                raise ValueError(
                    "Frozen-history mechanics refused: " + "; ".join(refusals) + ". "
                    "It requires a small-strain fixed-load re-equilibration, in a "
                    "mechanical mode capable of running at pinned accepted history "
                    "(linear or newton), inside a load-step transaction, with no "
                    "history-evolving bulk model."
                )
        applied_strain_arr = np.asarray(applied_strain, dtype=np.float64)
        commit_plastic_state = self._load_step_transaction_snapshot is None
        converged = self._sim_manager.step(
            applied_strain_arr,
            dt,
            reequilibrate=reequilibrate,
            commit_plastic_state=commit_plastic_state,
        )
        mechanical_diagnostics = self._mechanical_diagnostics(applied_strain_arr)
        # Only a converged non-trivial solve leaves candidate state for the deferred commit.
        # see lesson L137
        if not commit_plastic_state:
            trivial_noop = float(np.linalg.norm(applied_strain_arr)) < 1.0e-30 and not reequilibrate
            if converged and not trivial_noop:
                self._deferred_plastic_commit_pending = True
        # finite_strain: ``sd.strain`` holds the converged F; sync it and snapshot PK1 ``P``. The
        # small-strain Cauchy snapshot does not apply (P is the work conjugate of F).
        if self._formulation == "finite_strain":
            applied_strain_norm = float(np.linalg.norm(applied_strain_arr))
            # A zero increment is an accepted no-op: no snapshot/rollover of rejected-trial state.
            # see lesson L132
            if applied_strain_norm < 1.0e-30 and not reequilibrate:
                return mechanical_diagnostics
            if not converged:
                # SimManager restored pre-step F; a rejected update must not reach output or
                # rollover.
                return mechanical_diagnostics
            self._sync_F_from_sim_data()
            # Plastic end-of-increment handling only for a converged solve with plastic history
            # allocated.
            sd = self._sim_data
            plastic_converged = (
                converged and sd is not None and getattr(sd, "has_plastic_finite_strain", False)
            )
            # SimManager already refreshed the final-iterate constitutive cache; no second return
            # map.
            self.snapshot_P_all_domains()
            if plastic_converged and commit_plastic_state:
                # be_t <- be_new, ep_t <- ep_new, F_t <- F once per converged load step, never
                # per iterate; deferred to the transaction commit when one is open.
                # see lesson L136
                sd.rollover_history()
            return mechanical_diagnostics
        if not converged:
            # A rejected attempt must not leak derived stress/history state.
            return mechanical_diagnostics
        self.refresh_converged_small_strain_state(refresh_history=refresh_history)
        return mechanical_diagnostics

    def refresh_converged_small_strain_state(self, *, refresh_history: bool = True) -> None:
        """Post-convergence half of a small-strain :meth:`mech_step`: stress snapshot + history.

        Shared by solves that bypass ``SimManager.step`` (Anderson single sweep, fixed-state
        refresh).
        """
        # ``Mech_RHS`` never writes ``sd.stress``; snapshot it for every domain (idempotent).
        self.snapshot_stress_all_domains()
        # History update for PFF domains; idempotent within a load step (``max(H_old, psi)``). On
        # slabs a rank without such a domain takes part: the update marks the residual scale as out
        # of date, and its next reader is a collective.
        if (
            refresh_history
            and self._damage_enabled
            and self._dm is not None
            and self._pf_assembly_tags()
        ):
            self.update_history_for_domain()
            # ``damage_prev`` is pinned per load step (:meth:`snapshot_damage_prev_for_load_step`),
            # not here: pinning per solve would clamp FISTA's lower bound to the current damage.

    def _mechanical_diagnostics(self, applied_strain: np.ndarray) -> dict[str, Any]:
        """Collect SimManager's last-solve diagnostics into a dict."""
        assert self._sim_manager is not None
        final_residual = float(getattr(self._sim_manager, "_last_final_true_residual", 0.0))
        return {
            "converged": bool(getattr(self._sim_manager, "_converged", False)),
            "mechanical_mode": str(
                getattr(
                    self._sim_manager,
                    "_last_mechanical_mode",
                    self._sim_manager.mechanical_mode,
                )
            ),
            "operator_applications": int(
                getattr(self._sim_manager, "_last_operator_applications", 0)
            ),
            "krylov_iterations": int(getattr(self._sim_manager, "_last_krylov_iters", 0)),
            "newton_iterations": int(getattr(self._sim_manager, "_last_newton_iters", 0)),
            "initial_true_residual": float(
                getattr(self._sim_manager, "_last_initial_true_residual", 0.0)
            ),
            "final_true_residual": final_residual,
            "relative_true_residual": float(
                getattr(self._sim_manager, "_last_relative_true_residual", 0.0)
            ),
            "residual_threshold": float(
                getattr(self._sim_manager, "_last_residual_threshold", 0.0)
            ),
            "residual_reference_scale": float(
                getattr(self._sim_manager, "_last_residual_reference_scale", 0.0)
            ),
            "residual_reference_source": str(
                getattr(self._sim_manager, "_last_residual_reference_source", "unknown")
            ),
            "krylov_info": int(getattr(self._sim_manager, "_last_krylov_info", 0)),
            "gmres_work": getattr(self._sim_manager, "_last_gmres_work", None),
            "residual": final_residual,
            "applied_strain_norm": float(np.linalg.norm(applied_strain)),
        }

    def mechanical_certificate(self) -> dict[str, Any]:
        """Observe projected equilibrium at the current small-strain elastic state (no history
        updates).

        Restores the FFT/residual scratch on device and reuses the last solve's L2 threshold.
        On x slabs this is a collective with the same result on every rank.
        see lesson L243
        """
        sd, manager = self.sim_data, self.sim_manager
        # The flag of SimData speaks for the whole grid; the domains of a slab do not.
        plastic = (
            any(d.phys_flags & PHYS_PLASTIC for d in self.domain_manager.domains)
            if self._slab is None
            else sd.has_plastic_small_strain
        )
        if self._formulation != "small_strain" or plastic:
            return {
                "converged": False,
                "evaluated": False,
                "reason": "common-state certificate supports small-strain elastic damage",
            }
        saved = getattr(self, "_certificate_scratch", None)
        if saved is None:

            def place() -> Any:
                builder = ti.FieldsBuilder()
                field = ti.Matrix.field(sd.ndim, sd.ndim, dtype=sd.default_fp)
                builder.dense(ti.axes(*range(sd.ndim)), sd.b_mech.shape).place(field)
                builder.finalize()
                return field

            residual = (
                place()
                if self._slab is None
                else self._slab.build("the scratch of the certificate", place)
            )
            # On x slabs there is no Torch scratch to restore.
            torch_scratch = () if self._slab is not None else (sd.res1, sd.res2)
            saved = (residual, [(live, live.detach().clone()) for live in torch_scratch])
            self._certificate_scratch = saved
        residual, copies = saved
        residual.copy_from(sd.b_mech)
        for live, copy in copies:
            copy.copy_(live)
        try:
            sd.Mech_RHS()
            value = float(manager._field_norm(sd.b_mech))
        finally:
            sd.b_mech.copy_from(residual)
            for live, copy in copies:
                live.copy_(copy)
        threshold = float(getattr(manager, "_last_residual_threshold", float("nan")))
        reference_scale = float(getattr(manager, "_last_residual_reference_scale", float("nan")))
        reference_source = str(getattr(manager, "_last_residual_reference_source", "unknown"))
        return {
            "evaluated": True,
            "converged": bool(
                np.isfinite(value)
                and np.isfinite(threshold)
                and threshold >= 0.0
                and value <= threshold
            ),
            "final_true_residual": value,
            "residual_threshold": threshold,
            "residual_reference_scale": reference_scale,
            "residual_reference_source": reference_source,
            "relative_true_residual": manager._relative_residual(
                value, float(getattr(manager, "_last_initial_true_residual", float("nan")))
            ),
        }

    def mechanical_sensitivity(self) -> "MechanicalSensitivity":
        """Return the current Newton base tangent as a reusable linear operator.

        Serves ``v -> A v`` and ``A w = r``. Reuses ``SimData.Mech_LHS`` (tangent cached per Newton
        iterate) and restores the FFT scratch and
        operator registration afterwards. Do not interleave its solves with a nonlinear step.
        """
        sens = getattr(self, "_mech_sensitivity", None)
        if sens is None:
            sens = MechanicalSensitivity(self)
            self._mech_sensitivity = sens
        return sens

    def mech_reequilibrate(self, step_idx: int, dt: float, *, refresh_history: bool = True) -> dict:
        """Re-run mechanics at the fixed macro load (zero increment, ``reequilibrate=True``).

        see lesson L134
        """
        kwargs = {} if refresh_history else {"refresh_history": False}
        return self.mech_step(
            step_idx,
            np.zeros((self._sim_data.ndim, self._sim_data.ndim), dtype=np.float64),
            dt,
            reequilibrate=True,
            **kwargs,
        )

    # SimData fields outside the load-step transaction (see lesson L136):
    # ``Xis``/``Xis_imag`` are written once at construction, ``A_avg`` is recomputed before every
    # use, and ``G_over_L``/``G_times_L`` are written only by ``get_Coeff_avg``, which has no
    # caller; revisit that last pair if it gets one.
    _SIMDATA_TRANSACTION_EXCLUDED_FIELDS = frozenset(
        {"Xis", "Xis_imag", "A_avg", "G_over_L", "G_times_L"}
    )
    # Service objects of SimData without state of their own; on x slabs they refuse any use, the
    # question whether they are fields included.
    _SIMDATA_SERVICE_OBJECTS = frozenset({"fft", "Output"})

    def _load_step_state_fields(self) -> list[tuple[str, Any]]:
        """Return the unique Taichi fields owned by one PFF load transaction."""
        if self._sim_data is None or self._sim_manager is None:
            raise RuntimeError(
                "SimDataBridge load-step transaction requires a fully constructed "
                "SimData and SimManager."
            )
        sd = self._sim_data
        candidates = [
            ("bridge.damage_full", self._damage_full),
            ("bridge.damage_prev", self._damage_prev),
            ("bridge.damage_prev_full", self._damage_prev_full),
            ("bridge.history_prev", self._history_prev),
            ("bridge.F", self._F),
            ("bridge.P", self._P),
        ]
        # Enumerated from ``vars()`` so new SimData fields join the transaction; see
        # lesson L136.
        candidates.extend(
            (f"sim.{name}", value)
            for name, value in vars(sd).items()
            if name not in self._SIMDATA_TRANSACTION_EXCLUDED_FIELDS | self._SIMDATA_SERVICE_OBJECTS
        )
        # Pair-domain cohesive/fiber/local-CZM history lives on the domain record, not SimData.
        if self._dm is not None:
            for domain in self._dm.domains:
                for attr in (
                    "composite_cohesive",
                    "yarn_cohesive",
                    "composite_fiber",
                    "local_czm",
                ):
                    coh = getattr(domain, attr, None)
                    if coh is not None:
                        candidates.extend(
                            (f"{attr}.{domain.mat_id}.{name}", field)
                            for name, field in coh.transaction_fields
                        )
        # Every fiber channel rolls back, even when no pure-yarn record forwards it.
        for channel in self._fiber_channels:
            candidates.extend(
                (f"channel.{channel.name}.{name}", field)
                for name, field in channel.transaction_fields
            )
        # Manager/NK carriers are mutated by every solve; see lesson L135.
        candidates.extend(
            (f"manager.{name}", value) for name, value in vars(self._sim_manager).items()
        )
        nk = self._sim_manager._nk
        if nk is not None:
            candidates.extend((f"nk.{name}", value) for name, value in vars(nk).items())
        unique: list[tuple[str, Any]] = []
        seen: set[int] = set()
        for name, field in candidates:
            if field is None or not hasattr(field, "to_numpy"):
                continue
            identity = id(field)
            if identity in seen:
                continue
            seen.add(identity)
            unique.append((name, field))
        return unique

    def begin_load_step_transaction(self) -> None:
        """Snapshot the complete accepted PFF load-step state (before the irreversibility copy).

        The field sweep is one level deep over ``vars(sd)``, ``vars(manager)`` and ``vars(nk)``,
        keeping only objects with ``to_numpy``: Krylov solver workspace is never snapshotted.
        ``_finalized`` must stay excluded if the sweep ever recurses (a finalized
        ``ti.FieldsBuilder`` cannot be re-finalized). A nested transaction raises.
        """
        if self._load_step_transaction_snapshot is not None:
            raise RuntimeError(
                "SimDataBridge.begin_load_step_transaction: a load-step "
                "transaction is already active."
            )
        assert self._sim_data is not None
        assert self._sim_manager is not None
        self._irreversibility_snapshot_active = False
        # Nothing to commit yet; see lesson L137.
        self._deferred_plastic_commit_pending = False
        field_states = [
            (name, field, np.asarray(field.to_numpy()).copy())
            for name, field in self._load_step_state_fields()
        ]
        tensor_states = []
        for name in ("res1", "res2") if self._slab is None else ():
            tensor = getattr(self._sim_data, name, None)
            if tensor is not None and hasattr(tensor, "detach"):
                tensor_states.append((name, tensor, tensor.detach().clone()))
        manager_states = {
            name: (
                hasattr(self._sim_manager, name),
                getattr(self._sim_manager, name, None),
            )
            for name in (
                "_converged",
                "_last_mechanical_mode",
                "_last_operator_applications",
                "_last_krylov_iters",
                "_last_newton_iters",
                "_last_initial_true_residual",
                "_last_final_true_residual",
                "_last_relative_true_residual",
                "_last_residual_threshold",
                "_last_residual_reference_scale",
                "_last_residual_reference_source",
                "_last_krylov_info",
                "_last_residual",
                "_nk",
                "_nk_F",
            )
        }
        nk = self._sim_manager._nk
        nk_states = None
        if nk is not None:
            nk_states = {}
            for name in (
                "_step_idx",
                "x",
                "F",
                "_F_norm_old",
                "_eta_old",
                "_tol_current",
                "_F_history",
                "armijo_c1",
            ):
                existed = hasattr(nk, name)
                value = getattr(nk, name, None)
                nk_states[name] = (
                    existed,
                    list(value) if isinstance(value, list) else value,
                )
        self._load_step_transaction_snapshot = {
            "fields": field_states,
            "tensors": tensor_states,
            "manager": manager_states,
            "nk": (nk, nk_states),
        }

    def rollback_load_step_transaction(self) -> None:
        """Restore and close the active PFF load-step transaction.

        If ``_nk`` was first built inside this transaction it is reset to ``None``, orphaning one
        finalized SNode tree per process (bounded); keeping it would seed the next solve from a
        rejected trial. See lesson L136.
        """
        snapshot = self._load_step_transaction_snapshot
        if snapshot is None:
            raise RuntimeError(
                "SimDataBridge.rollback_load_step_transaction: no active load-step transaction."
            )
        assert self._sim_manager is not None
        for _name, field, values in snapshot["fields"]:
            if tuple(field.shape) == ():
                field[None] = np.asarray(values).item()
            else:
                field.from_numpy(values)
        for _name, tensor, values in snapshot["tensors"]:
            tensor.copy_(values)
        for name, (existed, value) in snapshot["manager"].items():
            if existed:
                setattr(self._sim_manager, name, value)
            elif hasattr(self._sim_manager, name):
                delattr(self._sim_manager, name)
        nk, nk_states = snapshot["nk"]
        if nk is not None and nk_states is not None:
            for name, (existed, value) in nk_states.items():
                if existed:
                    setattr(nk, name, list(value) if isinstance(value, list) else value)
                elif hasattr(nk, name):
                    delattr(nk, name)
        ti.sync()
        self._load_step_transaction_snapshot = None
        self._irreversibility_snapshot_active = False
        # Device rollback restored gc_scale, but the host cache may hold the rejected candidate.
        self._invalidate_pf_a0_cache()
        # Nothing was committed; see lesson L137.
        self._deferred_plastic_commit_pending = False

    def _commit_local_czm_accepted(self) -> None:
        """Promote candidate interface damage after an accepted load step."""
        if self._dm is None:
            return
        for domain in self._dm.domains:
            local = getattr(domain, "local_czm", None)
            if local is None:
                continue
            local.z_accepted.from_numpy(np.asarray(local.z.to_numpy()).copy())

    def commit_accepted_mechanical_step(self) -> None:
        """Accept the interface state of a converged load step run without a transaction.

        Without bulk damage no load-step transaction is opened, so
        :meth:`commit_load_step_transaction` never runs; the strategy calls this after each
        converged step instead. It promotes the local-CZM interface damage ``z`` to
        ``z_accepted``, the irreversibility bound of the next step; without it the interface
        heals on unloading. Plastic state is committed by the step itself and the cohesive and
        fiber histories only evolve with bulk damage, so nothing else is promoted. A no-op on
        decks without a local-CZM interface.
        """
        if self._load_step_transaction_snapshot is not None:
            raise RuntimeError(
                "SimDataBridge.commit_accepted_mechanical_step: a load-step transaction is "
                "open; commit it with commit_load_step_transaction."
            )
        self._commit_local_czm_accepted()
        ti.sync()

    def apply_bulk_degradation_to_local_czm(
        self, g_yarn_lattice: np.ndarray, g_matrix_lattice: np.ndarray
    ) -> int:
        """Install per-voxel constituent degradations ``g_a(d)`` on every pair boxel.

        The only route for bulk damage into a local-CZM pair boxel: degradation acts on the
        constituents inside the solve (``sigma_a = g_a C_a : eps_a``). Returns the number of
        interface voxels written; the caller refreshes the local jump state.
        """
        return self.apply_bulk_degradation_by_phase_to_local_czm(
            {1: g_yarn_lattice, 0: g_matrix_lattice}
        )

    def apply_bulk_degradation_by_phase_to_local_czm(
        self, degradation_by_phase: dict[int, np.ndarray]
    ) -> int:
        """Install constituent degradations by each pair record's phase ids (woven-safe)."""
        from tifft.domains.composite_boxel_fields import unravel_flat_indices
        from tifft.domains.local_czm_fields import set_local_czm_constituent_degradation

        if self._dm is None:
            raise RuntimeError(
                "SimDataBridge.apply_bulk_degradation_by_phase_to_local_czm: no domain manager"
            )
        shape = tuple(int(v) for v in self._dm._shape)
        lattices = {
            int(phase): np.ascontiguousarray(np.asarray(values, dtype=np.float64))
            for phase, values in degradation_by_phase.items()
        }
        bad = {phase: values.shape for phase, values in lattices.items() if values.shape != shape}
        if bad:
            raise ValueError(
                "apply_bulk_degradation_by_phase_to_local_czm: expected every lattice "
                f"field to have shape {shape}; got {bad}"
            )
        written = 0
        for domain in self._dm.domains:
            local = getattr(domain, "local_czm", None)
            if local is None:
                continue
            idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
            i, j, k = unravel_flat_indices(idx, shape)
            try:
                g_y = lattices[int(local.yarn_phase_id)]
                g_m = lattices[int(local.matrix_phase_id)]
            except KeyError as exc:
                raise ValueError(
                    "apply_bulk_degradation_by_phase_to_local_czm: missing degradation "
                    f"for phase {int(exc.args[0])} used by pair domain {domain.mat_id}"
                ) from exc
            set_local_czm_constituent_degradation(local, g_y[i, j, k], g_m[i, j, k])
            written += int(idx.size)
        if written == 0:
            raise RuntimeError(
                "apply_bulk_degradation_by_phase_to_local_czm: no local-CZM record exists"
            )
        return written

    def apply_bulk_degradation_slopes_by_phase_to_local_czm(
        self, slope_by_phase: dict[int, np.ndarray], *, enable: bool = True
    ) -> int:
        """Install ``dg_a/dd`` on each pair record by phase id; ``enable`` sets the solve policy."""
        from tifft.domains.composite_boxel_fields import unravel_flat_indices
        from tifft.domains.local_czm_fields import set_local_czm_degradation_slopes

        if self._dm is None:
            raise RuntimeError(
                "SimDataBridge.apply_bulk_degradation_slopes_by_phase_to_local_czm: "
                "no domain manager"
            )
        shape = tuple(int(v) for v in self._dm._shape)
        lattices = {
            int(phase): np.ascontiguousarray(np.asarray(values, dtype=np.float64))
            for phase, values in slope_by_phase.items()
        }
        bad = {phase: values.shape for phase, values in lattices.items() if values.shape != shape}
        if bad:
            raise ValueError(
                "apply_bulk_degradation_slopes_by_phase_to_local_czm: expected every "
                f"lattice field to have shape {shape}; got {bad}"
            )
        written = 0
        for domain in self._dm.domains:
            local = getattr(domain, "local_czm", None)
            if local is None:
                continue
            idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
            i, j, k = unravel_flat_indices(idx, shape)
            try:
                dg_y = lattices[int(local.yarn_phase_id)]
                dg_m = lattices[int(local.matrix_phase_id)]
            except KeyError as exc:
                raise ValueError(
                    "apply_bulk_degradation_slopes_by_phase_to_local_czm: missing slope "
                    f"for phase {int(exc.args[0])} used by pair domain {domain.mat_id}"
                ) from exc
            set_local_czm_degradation_slopes(local, dg_y[i, j, k], dg_m[i, j, k])
            local.device.drive_derivative = bool(enable)
            written += int(idx.size)
        return written

    def commit_load_step_transaction(self) -> None:
        """Accept and close the active PFF load-step transaction.

        Performs the single deferred plastic-state commit of the load step (staggers ran with
        ``commit_plastic_state=False``), gated on ``_deferred_plastic_commit_pending`` so a
        no-op transaction never commits unwritten carriers. A failing commit rolls back and
        closes the transaction. See lessons L136 and L137.
        """
        if self._load_step_transaction_snapshot is None:
            raise RuntimeError(
                "SimDataBridge.commit_load_step_transaction: no active load-step transaction."
            )
        sd = self._sim_data
        try:
            if sd is not None and self._deferred_plastic_commit_pending:
                if getattr(sd, "has_plastic_small_strain", False):
                    sd.commit_small_strain_state()
                if getattr(sd, "has_plastic_finite_strain", False):
                    sd.rollover_history()
                ti.sync()
            # Promote the last accepted trial mode-mix history, once per load step.
            if self._dm is not None:
                for domain in self._dm.domains:
                    for attr in ("composite_cohesive", "yarn_cohesive"):
                        coh = getattr(domain, attr, None)
                        if coh is not None:
                            coh.B_hist.copy_from(coh.B_hist_new)
                            coh.H_env.copy_from(coh.H_env_new)
                            coh.contact_state_accepted.copy_from(coh.contact_state)
                            coh.a1_accepted.copy_from(coh.a1)
                            coh.a1_locked_accepted.copy_from(coh.a1_locked)
                for channel in self._fiber_channels:
                    channel.record.commit_trial_history()
                self._commit_local_czm_accepted()
                ti.sync()
        except BaseException:
            # A failing commit must not leave a half-accepted step or an open transaction.
            self.rollback_load_step_transaction()
            self._deferred_plastic_commit_pending = False
            raise
        self._load_step_transaction_snapshot = None
        self._irreversibility_snapshot_active = False
        self._deferred_plastic_commit_pending = False

    # Candidate checkpoints: independent of the load-step transaction (damage_prev, load
    # increment and the load-step snapshot are left intact).
    _CANDIDATE_EXCLUDED_FIELD_NAMES = frozenset(
        {
            "_finalized",
            "_lhs_x_torch",
            "Ap",
            "p",
            "r",
            "dot_acc",
        }
    )

    def _candidate_state_fields(self) -> list[tuple[str, Any]]:
        """Mutable owners a rejected AA trial must restore (load-step inventory + shadows)."""
        unique: list[tuple[str, Any]] = []
        seen: set[int] = set()
        for name, field in self._load_step_state_fields():
            short = name.rsplit(".", 1)[-1]
            if short in self._CANDIDATE_EXCLUDED_FIELD_NAMES:
                continue
            identity = id(field)
            if identity in seen:
                continue
            seen.add(identity)
            unique.append((name, field))
        shadows = getattr(self, "_coupled_shadows", None)
        if shadows:
            # The axial shadow mark must roll back too; see lesson L276
            for family, _rec, sc, sa, sg, sb, _branch in shadows:
                for suffix, field in (
                    ("contact", sc),
                    ("a1", sa),
                    ("gc_scale", sg),
                    ("axial", sb),
                ):
                    if field is None:
                        continue
                    identity = id(field)
                    if identity in seen:
                        continue
                    seen.add(identity)
                    unique.append((f"shadow.{family}.{suffix}", field))
            out = getattr(self, "_coupled_out", None)
            if out is not None and id(out) not in seen:
                unique.append(("shadow.coupled_out", out))
        return unique

    def candidate_state_fields(self) -> list[tuple[str, Any]]:
        """Public alias of :meth:`_candidate_state_fields` for the Anderson strategy adapter."""
        return self._candidate_state_fields()

    @staticmethod
    def _unplaced_field_like(field: Any) -> Any:
        """New unplaced Taichi field matching ``field``'s dtype and vector layout."""
        dtype = field.dtype
        n = getattr(field, "n", None)
        m = getattr(field, "m", None)
        if n is not None and m is not None:
            n_i, m_i = int(n), int(m)
            if m_i == 1:
                return ti.Vector.field(n_i, dtype=dtype)
            return ti.Matrix.field(n_i, m_i, dtype=dtype)
        if n is not None:
            return ti.Vector.field(int(n), dtype=dtype)
        return ti.field(dtype=dtype)

    @staticmethod
    def _place_snapshot_field(builder: Any, snap: Any, shape: tuple[int, ...]) -> None:
        if not shape:
            builder.place(snap)
            return
        axes = ti.axes(*range(len(shape)))
        builder.dense(axes, shape).place(snap)

    @staticmethod
    def _field_nbytes(field: Any) -> int:
        n = 1
        for size in getattr(field, "shape", ()) or (1,):
            n *= max(int(size), 1)
        n *= int(getattr(field, "n", 1) or 1)
        n *= int(getattr(field, "m", 1) or 1)
        dtype = getattr(field, "dtype", None)
        name = str(dtype).lower() if dtype is not None else ""
        if "64" in name:
            width = 8
        elif "32" in name:
            width = 4
        else:
            width = 8
        return int(n) * width

    def _allocate_field_snapshots(
        self, inventory: list[tuple[str, Any]]
    ) -> list[tuple[str, Any, Any]]:
        """Preallocate device snapshot fields; one FieldsBuilder per small batch."""
        allocated: list[tuple[str, Any, Any]] = []
        batch: list[tuple[str, Any, Any, tuple[int, ...]]] = []

        def flush() -> None:
            if not batch:
                return
            builder = ti.FieldsBuilder()
            for _name, _live, snap, shape in batch:
                self._place_snapshot_field(builder, snap, shape)
            builder.finalize()
            allocated.extend((name, live, snap) for name, live, snap, _shape in batch)
            batch.clear()

        for name, live in inventory:
            shape = tuple(int(s) for s in getattr(live, "shape", ()))
            snap = self._unplaced_field_like(live)
            if not shape or (batch and batch[-1][3] != shape):
                flush()
            batch.append((name, live, snap, shape))
            if not shape or len(batch) >= 8:
                flush()
        flush()
        return allocated

    def allocate_candidate_checkpoint(
        self, *, inventory: list[tuple[str, Any]] | None = None
    ) -> dict[str, int]:
        """Preallocate device snapshots and report their byte counts (idempotent).

        ``inventory`` is an opt-in narrowing for memory-bound runs; the default is the full
        :meth:`_candidate_state_fields` sweep, because callers that restore with
        ``keep_open=True`` and read residual carriers without re-solving would otherwise get
        stale values. Passing ``inventory`` after allocation raises.
        """
        if self._candidate_checkpoint_buffers is not None:
            if inventory is not None:
                raise RuntimeError(
                    "SimDataBridge.allocate_candidate_checkpoint: a narrowed "
                    "inventory was requested but the candidate checkpoint buffers "
                    "are already allocated with the full inventory. Call this "
                    "before the first begin_candidate_checkpoint()."
                )
            return dict(self._anderson_memory_report or {})
        self._ensure_anderson_reduce_scalars()
        if inventory is None and self._candidate_checkpoint_inventory_policy is not None:
            inventory = list(self._candidate_checkpoint_inventory_policy(self))
        if inventory is None:
            inventory = self._candidate_state_fields()
        field_snaps = self._allocate_field_snapshots(inventory)
        tensor_snaps: list[tuple[str, Any, Any]] = []
        tensor_bytes = 0
        assert self._sim_data is not None
        for name in ("res1", "res2"):
            tensor = getattr(self._sim_data, name, None)
            if tensor is not None and hasattr(tensor, "detach"):
                clone = tensor.detach().clone()
                tensor_snaps.append((name, tensor, clone))
                tensor_bytes += int(clone.numel() * clone.element_size())
        observe = self._allocate_anderson_observe_buffers()
        field_bytes = sum(self._field_nbytes(snap) for _n, _live, snap in field_snaps)
        observe_bytes = sum(self._field_nbytes(buf) for buf in observe)
        report = {
            "device_field_bytes": int(field_bytes),
            "fft_tensor_bytes": int(tensor_bytes),
            "observe_buffer_bytes": int(observe_bytes),
            "host_metadata_bytes": 0,
            "total_bytes": int(field_bytes + tensor_bytes + observe_bytes),
        }
        self._candidate_checkpoint_buffers = {
            "fields": field_snaps,
            "tensors": tensor_snaps,
        }
        self._anderson_memory_report = report
        return dict(report)

    def _allocate_anderson_observe_buffers(self) -> list[Any]:
        if self._anderson_observe_buffers is not None:
            return self._anderson_observe_buffers
        lives = self.anderson_damage_fields()
        if not lives:
            self._anderson_observe_buffers = []
            return self._anderson_observe_buffers
        snaps = self._allocate_field_snapshots(
            [(f"observe.{i}", field) for i, field in enumerate(lives)]
        )
        self._anderson_observe_buffers = [snap for _n, _live, snap in snaps]
        return self._anderson_observe_buffers

    def anderson_damage_fields(self) -> list[Any]:
        """Compact damage fields offered to the mixer, primary then fibers."""
        fields: list[Any] = []
        sd = self._sim_data
        if sd is not None and getattr(sd, "damage", None) is not None:
            fields.append(sd.damage)
        for channel in self._fiber_channels:
            fields.append(channel.record.damage)
        return fields

    def anderson_lower_bound_fields(self) -> list[Any]:
        """Load-step irreversibility lower bounds matching ``anderson_damage_fields``."""
        fields: list[Any] = []
        if self._damage_prev is not None:
            fields.append(self._damage_prev)
        for channel in self._fiber_channels:
            fields.append(channel.record.damage_prev)
        return fields

    def anderson_channel_layouts(self) -> tuple[list[Any], list[int]]:
        """``(layouts, channel_sizes)`` for ``AndersonMixer`` construction."""
        from tisolvers.utils.layout import Layout

        layouts: list[Any] = []
        sizes: list[int] = []
        for field in self.anderson_damage_fields():
            n = int(np.prod(field.shape)) if getattr(field, "shape", None) else 1
            n = max(n, 1)
            layouts.append(Layout.scalar(ndim=1, dims=(n,)))
            sizes.append(n)
        return layouts, sizes

    def snapshot_anderson_damage(self) -> list[Any]:
        """Copy live compact damage into mixer-observe buffers (d_k before Picard)."""
        lives = self.anderson_damage_fields()
        bufs = self._allocate_anderson_observe_buffers()
        if len(bufs) != len(lives):
            raise RuntimeError(
                "SimDataBridge.snapshot_anderson_damage: observe-buffer count "
                f"{len(bufs)} != damage-channel count {len(lives)}."
            )
        for buf, live in zip(bufs, lives, strict=True):
            buf.copy_from(live)
        return bufs

    def install_anderson_damage(self, fields: Any) -> None:
        """Copy mixer candidate buffers onto compact damage and scatter mirrors."""
        lives = self.anderson_damage_fields()
        if len(fields) != len(lives):
            raise RuntimeError(
                "SimDataBridge.install_anderson_damage: candidate count "
                f"{len(fields)} != damage-channel count {len(lives)}."
            )
        for live, src in zip(lives, fields, strict=True):
            live.copy_from(src)
        self._scatter_installed_damage()

    def _scatter_installed_damage(self) -> None:
        """Synchronize compact damage to solver-facing full-lattice mirrors."""
        if self._damage_full is not None:
            self._scatter_damage_to_full()
        for channel in self._fiber_channels:
            channel.scatter_to_full()

    def _candidate_host_metadata(self) -> dict[str, Any]:
        assert self._sim_manager is not None
        manager_states = {
            name: (
                hasattr(self._sim_manager, name),
                getattr(self._sim_manager, name, None),
            )
            for name in (
                "_converged",
                "_last_mechanical_mode",
                "_last_operator_applications",
                "_last_krylov_iters",
                "_last_newton_iters",
                "_last_initial_true_residual",
                "_last_final_true_residual",
                "_last_relative_true_residual",
                "_last_residual_threshold",
                "_last_residual_reference_scale",
                "_last_residual_reference_source",
                "_last_krylov_info",
                "_last_residual",
                "_nk",
                "_nk_F",
            )
        }
        nk = self._sim_manager._nk
        nk_states = None
        if nk is not None:
            nk_states = {}
            for name in (
                "_step_idx",
                "x",
                "F",
                "_F_norm_old",
                "_eta_old",
                "_tol_current",
                "_F_history",
                "armijo_c1",
            ):
                existed = hasattr(nk, name)
                value = getattr(nk, name, None)
                nk_states[name] = (
                    existed,
                    list(value) if isinstance(value, list) else value,
                )
        diag_queue = None
        if self._solver_diag_history_updates is not None:
            diag_queue = list(self._solver_diag_history_updates)
        return {
            "manager": manager_states,
            "nk": (nk, nk_states),
            "deferred_plastic_commit_pending": bool(self._deferred_plastic_commit_pending),
            "solver_diag_history_updates": diag_queue,
        }

    def _restore_candidate_host_metadata(self, meta: dict[str, Any]) -> None:
        assert self._sim_manager is not None
        for name, (existed, value) in meta["manager"].items():
            if existed:
                setattr(self._sim_manager, name, value)
            elif hasattr(self._sim_manager, name):
                delattr(self._sim_manager, name)
        nk, nk_states = meta["nk"]
        if nk is not None and nk_states is not None:
            for name, (existed, value) in nk_states.items():
                if existed:
                    setattr(nk, name, list(value) if isinstance(value, list) else value)
                elif hasattr(nk, name):
                    delattr(nk, name)
        self._deferred_plastic_commit_pending = bool(meta["deferred_plastic_commit_pending"])
        if meta["solver_diag_history_updates"] is not None:
            if self._solver_diag_history_updates is None:
                self._solver_diag_history_updates = []
            self._solver_diag_history_updates.clear()
            self._solver_diag_history_updates.extend(meta["solver_diag_history_updates"])

    def set_candidate_checkpoint_inventory_policy(
        self, provider: Callable[[Any], list[tuple[str, Any]]] | None
    ) -> None:
        """Declare a narrowed inventory used only if the default slot is ever allocated.

        Lazy: allocates nothing. ``provider(bridge)`` returns the inventory in
        :meth:`candidate_state_fields` form; ``None`` clears it. Raises if buffers already exist.
        """
        if self._candidate_checkpoint_buffers is not None:
            raise RuntimeError(
                "SimDataBridge.set_candidate_checkpoint_inventory_policy: the "
                "candidate checkpoint buffers are already allocated, so this "
                "policy would have no effect. Set it before the first "
                "allocate_candidate_checkpoint()/begin_candidate_checkpoint()."
            )
        self._candidate_checkpoint_inventory_policy = provider

    def begin_candidate_checkpoint(self) -> None:
        """Snapshot the complete Picard fallback while a load transaction is active."""
        if self._candidate_checkpoint_snapshot is not None:
            raise RuntimeError(
                "SimDataBridge.begin_candidate_checkpoint: a candidate checkpoint "
                "is already active."
            )
        if self._candidate_checkpoint_buffers is None:
            self.allocate_candidate_checkpoint()
        assert self._candidate_checkpoint_buffers is not None
        for _name, live, snap in self._candidate_checkpoint_buffers["fields"]:
            snap.copy_from(live)
        for _name, tensor, snap in self._candidate_checkpoint_buffers["tensors"]:
            snap.copy_(tensor)
        self._candidate_checkpoint_snapshot = {
            "host": self._candidate_host_metadata(),
        }

    def restore_candidate_checkpoint(self, *, keep_open: bool = False) -> None:
        """Restore Picard; ``keep_open`` retains the snapshot for repeated residual replay."""
        snapshot = self._candidate_checkpoint_snapshot
        if snapshot is None or self._candidate_checkpoint_buffers is None:
            raise RuntimeError(
                "SimDataBridge.restore_candidate_checkpoint: no active candidate checkpoint."
            )
        for _name, live, snap in self._candidate_checkpoint_buffers["fields"]:
            live.copy_from(snap)
        for _name, tensor, snap in self._candidate_checkpoint_buffers["tensors"]:
            tensor.copy_(snap)
        self._restore_candidate_host_metadata(snapshot["host"])
        ti.sync()
        # Restoring can reverse a mode-mix gc_scale update made after a0 was cached.
        self._invalidate_pf_a0_cache()
        if not keep_open:
            self._candidate_checkpoint_snapshot = None

    def discard_candidate_checkpoint(self) -> None:
        """Drop the Picard snapshot without restoring (accepted AA trial)."""
        if self._candidate_checkpoint_snapshot is None:
            raise RuntimeError(
                "SimDataBridge.discard_candidate_checkpoint: no active candidate checkpoint."
            )
        self._candidate_checkpoint_snapshot = None

    def abandon_candidate_checkpoint(self) -> None:
        """Restore Picard if a trial checkpoint is open; no-op otherwise."""
        if self._candidate_checkpoint_snapshot is None:
            return
        self.restore_candidate_checkpoint()

    # Named device checkpoint slots: the default-slot mechanism (device copies, never
    # ``to_numpy``), keyed by caller-chosen name so several can be live at once.

    def _named_checkpoint_memory_report(self, slot: str) -> dict[str, int]:
        return dict(self._named_checkpoint_buffers[slot]["report"])

    def allocate_named_checkpoint(
        self, slot: str, *, inventory: list[tuple[str, Any]] | None = None
    ) -> dict[str, int]:
        """Preallocate one named device checkpoint slot and report its bytes (idempotent per slot).

        ``inventory`` may narrow the field list; default is the full candidate inventory.
        """
        if slot in self._named_checkpoint_buffers:
            return self._named_checkpoint_memory_report(slot)
        self._ensure_anderson_reduce_scalars()
        fields_inventory = inventory if inventory is not None else self._candidate_state_fields()
        field_snaps = self._allocate_field_snapshots(fields_inventory)
        tensor_snaps: list[tuple[str, Any, Any]] = []
        tensor_bytes = 0
        assert self._sim_data is not None
        for name in ("res1", "res2"):
            tensor = getattr(self._sim_data, name, None)
            if tensor is not None and hasattr(tensor, "detach"):
                clone = tensor.detach().clone()
                tensor_snaps.append((name, tensor, clone))
                tensor_bytes += int(clone.numel() * clone.element_size())
        field_bytes = sum(self._field_nbytes(snap) for _n, _live, snap in field_snaps)
        report = {
            "device_field_bytes": int(field_bytes),
            "fft_tensor_bytes": int(tensor_bytes),
            "host_metadata_bytes": 0,
            "total_bytes": int(field_bytes + tensor_bytes),
        }
        self._named_checkpoint_buffers[slot] = {
            "fields": field_snaps,
            "tensors": tensor_snaps,
            "report": report,
        }
        self._named_checkpoint_snapshots[slot] = None
        return dict(report)

    def begin_named_checkpoint(self, slot: str) -> None:
        """Snapshot the candidate state into a named slot; re-capturing a slot replaces it."""
        buffers = self._named_checkpoint_buffers.get(slot)
        if buffers is None:
            self.allocate_named_checkpoint(slot)
            buffers = self._named_checkpoint_buffers[slot]
        for _name, live, snap in buffers["fields"]:
            snap.copy_from(live)
        for _name, tensor, snap in buffers["tensors"]:
            snap.copy_(tensor)
        self._named_checkpoint_snapshots[slot] = {"host": self._candidate_host_metadata()}

    def restore_named_checkpoint(self, slot: str, *, keep_open: bool = False) -> None:
        """Restore a named slot in place; ``keep_open`` retains the snapshot."""
        snapshot = self._named_checkpoint_snapshots.get(slot)
        buffers = self._named_checkpoint_buffers.get(slot)
        if snapshot is None or buffers is None:
            raise RuntimeError(
                f"SimDataBridge.restore_named_checkpoint: no active checkpoint for slot {slot!r}."
            )
        for _name, live, snap in buffers["fields"]:
            live.copy_from(snap)
        for _name, tensor, snap in buffers["tensors"]:
            tensor.copy_(snap)
        self._restore_candidate_host_metadata(snapshot["host"])
        ti.sync()
        # Restoring can reverse a mode-mix gc_scale update made after a0 was cached.
        self._invalidate_pf_a0_cache()
        if not keep_open:
            self._named_checkpoint_snapshots[slot] = None

    def discard_named_checkpoint(self, slot: str) -> None:
        """Drop a NAMED slot's snapshot without restoring it."""
        if self._named_checkpoint_snapshots.get(slot) is None:
            raise RuntimeError(
                f"SimDataBridge.discard_named_checkpoint: no active checkpoint for slot {slot!r}."
            )
        self._named_checkpoint_snapshots[slot] = None

    def named_checkpoint_memory_bytes(self, slot: str) -> dict[str, int]:
        """Byte report for one named slot; allocates it (default inventory) if needed."""
        if slot not in self._named_checkpoint_buffers:
            return self.allocate_named_checkpoint(slot)
        return self._named_checkpoint_memory_report(slot)

    def enable_anderson_work_accounting(self) -> None:
        """Wrap the live FFT backend so Anderson can count transform launches."""
        sd = self._sim_data
        if sd is None or self._anderson_fft_wrapped:
            return
        inner = getattr(sd, "fft", None)
        if inner is None or isinstance(inner, _CountedFFT):
            self._anderson_fft_wrapped = True
            return
        sd.fft = _CountedFFT(inner, self._anderson_work)
        self._anderson_fft_wrapped = True

    def anderson_work_snapshot(self) -> dict[str, int]:
        """Phase-operator applications and FFT launches since construction."""
        phase = int(self._anderson_work.get("phase_operator_applications", 0) or 0)
        for channel in self._fiber_channels:
            phase += int(getattr(channel, "_phase_op_count", 0) or 0)
        return {
            "phase_operator_applications": phase,
            "ffts": int(self._anderson_work.get("ffts", 0) or 0),
        }

    def candidate_checkpoint_memory_bytes(self) -> dict[str, int]:
        if self._anderson_memory_report is None:
            return self.allocate_candidate_checkpoint()
        return dict(self._anderson_memory_report)

    def _ensure_anderson_reduce_scalars(self) -> None:
        """Lazily allocate the 0-D i32 reducers for bounds/latch probes (own FieldsBuilder)."""
        if self._anderson_reduce_bad is not None:
            return
        builder = ti.FieldsBuilder()
        bad = ti.field(ti.i32)
        count = ti.field(ti.i32)
        builder.place(bad, count)
        builder.finalize()
        bad[None] = 0
        count[None] = 0
        self._anderson_reduce_bad = bad
        self._anderson_reduce_count = count

    def _channel_bounds_ok(self) -> bool:
        """``d_L <= d <= 1`` on every compact damage channel."""
        damages = self.anderson_damage_fields()
        lowers = self.anderson_lower_bound_fields()
        if len(damages) != len(lowers):
            return False
        self._ensure_anderson_reduce_scalars()
        assert self._anderson_reduce_bad is not None
        for damage, lower in zip(damages, lowers, strict=True):
            if tuple(damage.shape) != tuple(lower.shape):
                return False
            if int(np.prod(damage.shape)) == 0:
                continue
            self._anderson_reduce_bad[None] = 0
            _anderson_bounds_violations(damage, lower, self._anderson_reduce_bad)
            if int(self._anderson_reduce_bad[None]) > 0:
                return False
        return True

    def _initiation_latch_count(self) -> int:
        self._ensure_anderson_reduce_scalars()
        assert self._anderson_reduce_count is not None
        total = 0
        latches: list[Any] = []
        if self._dm is not None:
            for domain in self._dm.domains:
                for attr in ("composite_cohesive", "yarn_cohesive"):
                    rec = getattr(domain, attr, None)
                    locked = getattr(rec, "a1_locked", None) if rec is not None else None
                    if locked is not None:
                        latches.append(locked)
        for channel in self._fiber_channels:
            locked = getattr(channel.record, "a1_locked", None)
            if locked is not None:
                latches.append(locked)
        for locked in latches:
            if int(np.prod(locked.shape)) == 0:
                continue
            self._anderson_reduce_count[None] = 0
            _anderson_nonzero_count(locked, self._anderson_reduce_count)
            total += int(self._anderson_reduce_count[None])
        return total

    def evaluate_at_damage(
        self,
        step_idx: int,
        dt: float,
        *,
        apply_load: bool,
        applied_strain: Any | None = None,
        pff_subsolver: Any | None = None,
    ) -> dict[str, Any]:
        """Evaluate mechanics, history and every channel's KKT map at the installed damage.

        Does not change damage; rebuilds the nonlinear residual (no frozen-QP certificate reuse).
        """
        self._scatter_installed_damage()
        self.refresh_composite_fiber_stiffness()
        if apply_load:
            if applied_strain is None:
                raise ValueError("evaluate_at_damage(apply_load=True) requires applied_strain.")
            mech_diag = self.mech_step(step_idx, np.asarray(applied_strain), dt)
        else:
            mech_diag = self.mech_reequilibrate(step_idx, dt)
        mechanics_converged = bool(
            isinstance(mech_diag, dict) and mech_diag.get("converged", False)
        )
        self.refresh_composite_fiber_stiffness()
        channels: dict[str, Any] = {}
        k_inf = 0.0
        finite = True
        if pff_subsolver is not None and self._damage_full is not None:
            state = self.pff_state_provider(step_idx)
            primary = pff_subsolver.evaluate_kkt(**state)
            channels["primary"] = primary
            value = float(primary.get("kkt_over_a0", float("nan")))
            k_inf = value if math.isfinite(value) else float("nan")
            finite = (
                finite
                and math.isfinite(value)
                and math.isfinite(float(primary.get("kkt_rms_over_a0", 0.0)))
            )
        for channel in self._fiber_channels:
            fiber = channel.evaluate_kkt(step_idx)
            channels[channel.name] = fiber
            value = float(fiber.get("kkt_over_a0", float("nan")))
            if not math.isfinite(k_inf):
                pass
            elif not math.isfinite(value):
                k_inf = float("nan")
            else:
                k_inf = max(k_inf, value)
            finite = finite and math.isfinite(value)
        coupled = None
        contact_flips = 0
        nonfinite_count = 0
        a1_changes = 0
        gc_scale_changes = 0
        if self._coupled_shadows is not None:
            coupled = self.coupled_state_changes()
            contact_flips = int(coupled.get("contact_flips", 0))
            nonfinite_count = int(coupled.get("nonfinite_count", 0))
            a1_changes = int(coupled.get("a1_changes", 0))
            gc_scale_changes = int(coupled.get("gc_scale_changes", 0))
            finite = finite and nonfinite_count == 0
        certificate = self.mechanical_certificate()
        threshold = certificate.get("residual_threshold")
        bounds_ok = self._channel_bounds_ok()
        finite = (
            finite
            and bounds_ok
            and bool(
                np.isfinite(float(certificate.get("final_true_residual", float("nan"))))
                if certificate.get("evaluated", False)
                else mechanics_converged
            )
        )
        eligible = bool(
            mechanics_converged
            and certificate.get("evaluated", False)
            and certificate.get("converged", False)
            and bounds_ok
            and finite
            and contact_flips == 0
            and math.isfinite(float(k_inf))
        )
        return {
            "eligible": eligible,
            "k_inf": float(k_inf),
            "channels": channels,
            "mechanical": dict(certificate),
            "mechanical_residual_threshold": threshold,
            "coupled_state_changes": coupled,
            "contact_flips": contact_flips,
            "nonfinite_count": nonfinite_count,
            "a1_changes": a1_changes,
            "gc_scale_changes": gc_scale_changes,
            "bounds_ok": bounds_ok,
            "finite": finite,
            "mechanics_converged": mechanics_converged,
            "mech": dict(mech_diag) if isinstance(mech_diag, dict) else {},
            "initiation_locked": self._initiation_latch_count(),
            "apply_load": bool(apply_load),
        }

    # History drive snapshots (SPALL/ASB/COUPLED): H_new[I] = max(H_old[I], psi_drive). Voigt
    # order is ticonstit ``to_voigt`` ``[xx, yy, zz, xy, xz, yz]`` (ASB is shear-order
    # sensitive, so never hand-roll it). Serial voxel loops, no atomics: bit-reproducible.
    # The ASB drive reads the post-Newton stress, so it runs after ``mech_step`` converges.
    @ti.kernel
    def _snapshot_stress_domain_elastic(
        self,
        idx_list: ti.template(),
        elastic: ti.template(),
        degr_func: ti.template(),
        sim_data: ti.template(),
    ):
        """Write the post-Newton degraded elastic stress into ``sim_data.stress``.

        ``Mech_RHS`` never updates ``stress``, so it is recomputed here with the action that the
        FFT residual uses: the domain's degradation with its residual stiffness, and the local
        orientation of an oriented phase. Plastic domains use
        :meth:`_snapshot_stress_domain_plastic`.
        """
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            eps = sim_data.strain[I]
            # Staggered solver: the post-Newton iterate is ``strain_nr``, not ``strain``.
            if ti.static(sim_data.staggered):
                eps = sim_data.strain_nr[I]
            sim_data.stress[I] = sim_data._elastic_action(I, eps, elastic, degr_func)

    @ti.kernel
    def _snapshot_stress_domain_spectral(
        self,
        idx_list: ti.template(),
        spectral_eval: ti.template(),
        sim_data: ti.template(),
    ):
        """Write the post-Newton Miehe spectral stress ``g(d) sigma+ + sigma-`` into
        ``sim_data.stress``.
        """
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            eps = sim_data.strain[I]
            if ti.static(sim_data.staggered):
                eps = sim_data.strain_nr[I]
            d = sim_data._read_damage_at(I)
            sigma, _tangent, _psi_plus, _psi_minus = spectral_eval(eps, d)
            sim_data.stress[I] = sigma

    @ti.kernel
    def _snapshot_stress_domain_fiber_modal(
        self,
        idx_list: ti.template(),
        law: ti.template(),
        phi_fiber: ti.template(),
        sim_data: ti.template(),
    ):
        """Write the post-Newton fiber-modal tow stress into ``sim_data.stress``.

        Uses the same ``law.stress(eps, d, phi_F)`` as the residual; see
        lesson L383.
        """
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            eps = sim_data.strain[I]
            if ti.static(sim_data.staggered):
                eps = sim_data.strain_nr[I]
            d = sim_data._read_damage_at(I)
            sim_data.stress[I] = law.stress(eps, d, phi_fiber[I])

    @ti.kernel
    def _snapshot_stress_domain_composite_linear(
        self,
        idx_list: ti.template(),
        C_eff_p2: ti.template(),
        degr_func: ti.template(),
        sim_data: ti.template(),
    ):
        """Write compact ``g(d) * (C_eff_p2[k] : eps)`` into ``sim_data.stress``.

        Pair slots carry zero ``K``/``mu`` placeholders, so the stored Pattern-2 tangent is used.
        """
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            eps = sim_data.strain[I]
            if ti.static(sim_data.staggered):
                eps = sim_data.strain_nr[I]
            eps6 = to_voigt(sim_data._sym(eps))
            sig6 = ti.Vector.zero(self._ti_type, 6)
            for a in ti.static(range(6)):
                acc = 0.0
                for b in ti.static(range(6)):
                    acc += C_eff_p2[k, a, b] * eps6[b]
                sig6[a] = acc
            d = sim_data._read_damage_at(I)
            sim_data.stress[I] = sim_data._degrade_at(degr_func, d, I) * from_voigt(sig6)

    @ti.func
    def _history_damage_reference(
        self,
        I,
        sim_data: ti.template(),
        use_accepted_snapshot: ti.template(),
    ):
        """Irreversibility reference damage: accepted ``phi_n`` when snapshotted, else live.

        Deliberately not the damage the split-degradation drive ratio uses
        (see :meth:`_update_history_domain_modal_dev`).
        """
        phi_reference = sim_data._read_damage_at(I)
        if ti.static(use_accepted_snapshot):
            dof = sim_data.domain_manager.pff_dof_map.voxel_to_dof[I]
            phi_reference = self._damage_prev[dof]
        return phi_reference

    @ti.func
    def _resolved_history_value(
        self,
        I,
        psi: float,
        sim_data: ti.template(),
        mode_code: ti.template(),
        compose_with_existing: ti.template(),
        use_accepted_snapshot: ti.template(),
        history_threshold: float,
    ):
        """Apply the resolved irreversibility mode to one voxel drive.

        Uses accepted ``H_n``/``phi_n`` when snapshotted; a second COUPLED drive composes with the
        first; ``hybrid_history`` thresholds on accepted ``phi_n``.
        """
        H_reference = sim_data._read_history_at(I)
        phi_reference = self._history_damage_reference(I, sim_data, use_accepted_snapshot)
        if ti.static(use_accepted_snapshot):
            dof = sim_data.domain_manager.pff_dof_map.voxel_to_dof[I]
            H_reference = self._history_prev[dof]

        H_new = psi
        if ti.static(compose_with_existing):
            H_new = ti.max(sim_data._read_history_at(I), psi)
        elif ti.static(mode_code == _IRREVERSIBILITY_HISTORY):
            H_new = ti.max(H_reference, psi)
        elif ti.static(mode_code == _IRREVERSIBILITY_HYBRID_HISTORY):
            if phi_reference >= history_threshold:
                H_new = ti.max(H_reference, psi)
        return H_new

    @ti.func
    def _resolved_cohesive_drive_derivative(
        self,
        I,
        H_live,
        drive_derivative,
        sim_data: ti.template(),
        mode_code: ti.template(),
        compose_with_existing: ti.template(),
        use_accepted_snapshot: ti.template(),
        history_threshold,
    ):
        """Differentiate only the live branch selected by the history max."""
        H_reference = sim_data._read_history_at(I)
        phi_reference = self._history_damage_reference(I, sim_data, use_accepted_snapshot)
        if ti.static(use_accepted_snapshot):
            dof = sim_data.domain_manager.pff_dof_map.voxel_to_dof[I]
            H_reference = self._history_prev[dof]
        active = 1
        if ti.static(compose_with_existing):
            active = ti.cast(H_live > sim_data._read_history_at(I), ti.i32)
        elif ti.static(mode_code == _IRREVERSIBILITY_HISTORY):
            active = ti.cast(H_live > H_reference, ti.i32)
        elif ti.static(mode_code == _IRREVERSIBILITY_HYBRID_HISTORY):
            if phi_reference >= history_threshold:
                active = ti.cast(H_live > H_reference, ti.i32)
        return ti.select(active != 0, drive_derivative, 0.0)

    @ti.kernel
    def _update_history_domain_composite(
        self,
        idx_list: ti.template(),
        psi_drive_instant: ti.template(),
        K_eff: ti.template(),
        sim_data: ti.template(),
        strain: ti.template(),
        mode_code: ti.template(),
        compose_with_existing: ti.template(),
        use_accepted_snapshot: ti.template(),
        history_threshold: float,
    ):
        """Homogenized-boxel History update: tensile volumetric drive at per-boxel ``K_eff``.

        ``K_eff = (1/9) I : C_eff : I`` (trace only, no anisotropic split invented); the energy
        itself comes from the SPALL adapter (INV-IMP-4). The total energy is not used because its
        deviatoric part ran 7-15x hotter. The drive is undegraded (AT-family convention).
        """
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            eps_voigt = to_voigt(sim_data._sym(strain[I]))
            # SPALL signature (K, mu, eps_voigt, J); mu is unused.
            psi = psi_drive_instant(K_eff[k], 0.0, eps_voigt, 1.0)
            H_new = self._resolved_history_value(
                I,
                psi,
                sim_data,
                mode_code,
                compose_with_existing,
                use_accepted_snapshot,
                history_threshold,
            )
            sim_data._write_history_at(I, H_new)

    # Smeared-cohesive composite pair boxels.
    @ti.kernel
    def _snapshot_stress_domain_composite_cohesive(
        self,
        idx_list: ti.template(),
        C_eff_p2: ti.template(),
        coh_A: ti.template(),
        coh_n: ti.template(),
        coh_eta: ti.template(),
        coh_Kn: ti.template(),
        coh_Ks: ti.template(),
        coh_contact: ti.template(),
        coh_a1: ti.template(),
        degr_local: ti.template(),
        kappa_G: float,
        sim_data: ti.template(),
    ):
        """Write ``C_box(phi, contact) : eps`` into ``sim_data.stress`` (same condensation as the
        residual).
        """
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            eps = sim_data.strain[I]
            if ti.static(sim_data.staggered):
                eps = sim_data.strain_nr[I]
            d = sim_data._read_damage_at(I)
            w = degr_local(d, coh_a1[k], kappa_G, sim_data._pf_ratio_at(I))
            sig, _delta = sim_data._cohesive_boxel_response(
                C_eff_p2, coh_A, coh_n, coh_eta, coh_Kn, coh_Ks, coh_contact, k, w, eps
            )
            sim_data.stress[I] = sig

    @ti.kernel
    def _update_history_domain_composite_cohesive(
        self,
        idx_list: ti.template(),
        C_eff_p2: ti.template(),
        coh_A: ti.template(),
        coh_n: ti.template(),
        coh_eta: ti.template(),
        coh_Kn: ti.template(),
        coh_Ks: ti.template(),
        coh_contact: ti.template(),
        coh_B_hist: ti.template(),
        coh_B_hist_new: ti.template(),
        coh_H_env: ti.template(),
        coh_H_env_new: ti.template(),
        coh_drive_derivative: ti.template(),
        coh_mass_anchor: ti.template(),
        coh_gc_scale: ti.template(),
        coh_a1: ti.template(),
        coh_a1_accepted: ti.template(),
        coh_a1_locked: ti.template(),
        coh_a1_locked_accepted: ti.template(),
        a1_latch_mode: ti.template(),
        pf: ti.template(),
        kappa_G: float,
        sigma_n: float,
        sigma_s: float,
        G_Ic: float,
        G_IIc: float,
        bk_eta: float,
        ell: float,
        c_alpha: float,
        sim_data: ti.template(),
        strain: ti.template(),
        mode_code: ti.template(),
        compose_with_existing: ti.template(),
        use_accepted_snapshot: ti.template(),
        history_threshold: float,
    ):
        """Per-stagger contact switch, history drive, trial mode-mix history and coefficients.

        Per pair boxel, from the converged strain:
        1. Contact from the open-state jump (negative opening = contact for the next solve).
        2. ``H = eta psi0``, ``psi0 = 1/2 (K_n <delta_n>_+^2 + K_s |delta_t|^2)`` (undegraded).
        3. Trial ``(B_hist_new, H_env_new)`` from the accepted pair, never from trial order.
        4. ``a1 = 4 K_eff(B) G_c(B) / f_t(B)^2`` and ``gc_scale = c_alpha ell eta G_c(B) / G_Ic``.
        """
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            eps = strain[I]
            d = sim_data._read_damage_at(I)
            # Opening uses the trial a1; history/latch use accepted anchors
            # (lesson L273).
            ell_ratio = sim_data._pf_ratio_at(I)
            w = pf.degradation_local(d, coh_a1[k], kappa_G, ell_ratio)
            local_a1 = coh_a1[k] / ti.select(pf.Params.xi == 2.0, ell_ratio, 1.0)
            dw = (1.0 - kappa_G) * pf.domega_a1(d, local_a1)
            n = coh_n[k]
            sig_L = sim_data._contract_composite_C_eff_p2(C_eff_p2, k, eps)
            t_L = sig_L @ n
            # Contact from the open trial, so release is symmetric.
            contact, delta = decide_contact_and_jump_ti(
                n, coh_A[k], coh_eta[k], coh_Kn[k], coh_Ks[k], w, t_L
            )
            coh_contact[k] = contact
            t_n_pos, t_s, psi0 = interface_traction_split_ti(
                delta, n, coh_Kn[k], coh_Ks[k], w, contact
            )
            H_live = coh_eta[k] * psi0
            B_live = mode_mix_from_split(t_n_pos, t_s)
            # Initiation at live mixity: H_live >= eta f_t^2 / (2 K_eff).
            f_t = mixed_mode_strength(B_live, sigma_n, sigma_s)
            K_eff = effective_penalty_stiffness(B_live, coh_Kn[k], coh_Ks[k])
            H_th = nucleation_drive(coh_eta[k], K_eff, f_t)
            B_new, H_env_new = update_mode_mix_history(
                coh_B_hist[k], coh_H_env[k], B_live, H_live, H_th
            )
            coh_B_hist_new[k] = B_new
            coh_H_env_new[k] = H_env_new
            f_t2 = mixed_mode_strength(B_new, sigma_n, sigma_s)
            G_c2 = mixed_mode_fracture_energy(B_new, G_Ic, G_IIc, bk_eta)
            K_eff2 = effective_penalty_stiffness(B_new, coh_Kn[k], coh_Ks[k])
            coh_a1[k] = latched_cohesive_a1(
                coh_a1_accepted[k],
                coh_a1_locked_accepted[k],
                cohesive_a1(K_eff2, G_c2, f_t2),
                a1_latch_mode,
            )
            coh_a1_locked[k] = coh_a1_locked_accepted[k]
            if H_env_new > 0.0:
                coh_a1_locked[k] = 1
            coh_gc_scale[k] = gc_scale_of(coh_eta[k], ell, c_alpha, G_c2, G_Ic)
            H_new = self._resolved_history_value(
                I,
                H_live,
                sim_data,
                mode_code,
                compose_with_existing,
                use_accepted_snapshot,
                history_threshold,
            )
            # Kept after every consumer of ``delta``: preserves the state update bit-for-bit
            # (inlining).
            drive_derivative = cohesive_drive_derivative_ti(
                n,
                coh_A[k],
                coh_eta[k],
                coh_Kn[k],
                coh_Ks[k],
                w,
                dw,
                contact,
                t_L,
            )
            coh_drive_derivative[k] = self._resolved_cohesive_drive_derivative(
                I,
                H_live,
                drive_derivative,
                sim_data,
                mode_code,
                compose_with_existing,
                use_accepted_snapshot,
                history_threshold,
            )
            coh_mass_anchor[k] = d
            sim_data._write_history_at(I, H_new)

    @ti.kernel
    def _snapshot_stress_domain_yarn_cohesive(
        self,
        idx_list: ti.template(),
        elastic: ti.template(),
        coh: ti.template(),
        degr_local: ti.template(),
        kappa_G: float,
        sim_data: ti.template(),
    ):
        """Write the yarn ``C_box(phi, contact) : eps`` into ``sim_data.stress``."""
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            eps = sim_data.strain[I]
            if ti.static(sim_data.staggered):
                eps = sim_data.strain_nr[I]
            d = sim_data._read_damage_at(I)
            w = degr_local(d, coh.a1[k], kappa_G, sim_data._pf_ratio_at(I))
            w_F = sim_data._yarn_fiber_degradation(coh, k, 0.0)
            sig, _delta = sim_data._yarn_boxel_response(elastic, coh, k, I, w, w_F, eps)
            sim_data.stress[I] = sig

    @ti.kernel
    def _update_history_domain_yarn_cohesive(
        self,
        idx_list: ti.template(),
        elastic: ti.template(),
        coh: ti.template(),
        pf: ti.template(),
        kappa_G: float,
        sigma_n: float,
        sigma_s: float,
        G_Ic: float,
        G_IIc: float,
        bk_eta: float,
        ell: float,
        c_alpha: float,
        sim_data: ti.template(),
        strain: ti.template(),
        mode_code: ti.template(),
        compose_with_existing: ti.template(),
        use_accepted_snapshot: ti.template(),
        history_threshold: float,
    ):
        """Yarn twin of :meth:`_update_history_domain_composite_cohesive`.

        The plane's ``n``, ``A_L``, ``(K_n, K_s)`` are rebuilt on device from ``coh.plane_at``.
        """
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            eps = strain[I]
            d = sim_data._read_damage_at(I)
            # Current opening; accepted anchors below: lesson L273.
            ell_ratio = sim_data._pf_ratio_at(I)
            w = pf.degradation_local(d, coh.a1[k], kappa_G, ell_ratio)
            local_a1 = coh.a1[k] / ti.select(pf.Params.xi == 2.0, ell_ratio, 1.0)
            dw = (1.0 - kappa_G) * pf.domega_a1(d, local_a1)
            n, eta, A_L, K_n, K_s = coh.plane_at(I, elastic.apply_C)
            sig_L = elastic.apply_C(eps)
            t_L = sig_L @ n
            contact = 0
            delta = ti.Vector.zero(self._ti_type, 3)
            drive_derivative = 0.0
            if ti.static(coh.has_fiber):
                fib = coh.fiber
                dF = fib.dof[k]  # channel dof of this voxel (family union)
                w_F = fib.degradation_at_accepted(k)
                if ti.static(fib.is_axial_pf):
                    # Axial branch: the intact-C interface solve picks the sign of Q:eps_reg; on
                    # tension it is
                    # repeated with the rank-one degraded tangent, and the final regular strain is
                    # the drive.
                    a = fib.axis_at(I)
                    primary_acoustic = A_L
                    primary_traction = t_L
                    contact, delta = decide_contact_and_jump_ti(n, A_L, eta, K_n, K_s, w, t_L)
                    u = 0.5 * eta * (delta.outer_product(n) + n.outer_product(delta))
                    H_F = axial_tensile_energy_ti(elastic.apply_C, a, eps - u)
                    active_F = ti.cast(H_F > 0.0, ti.i32)
                    if active_F != 0:
                        sig_ax = axial_response_ti(elastic.apply_C, a, w_F, active_F, eps)
                        A_ax = axial_acoustic_ti(elastic.apply_C, a, n, A_L, w_F, active_F)
                        primary_acoustic = A_ax
                        primary_traction = sig_ax @ n
                        contact, delta = decide_contact_and_jump_ti(
                            n, primary_acoustic, eta, K_n, K_s, w, primary_traction
                        )
                        u = 0.5 * eta * (delta.outer_product(n) + n.outer_product(delta))
                        H_F = axial_tensile_energy_ti(elastic.apply_C, a, eps - u)
                    # A branch sign change forces another stagger via the coupled-state metric.
                    active_F = ti.cast(H_F > 0.0, ti.i32)
                    fib.state.axial_update_at_dof(
                        dF,
                        H_F,
                        1.0,
                        active_F,
                        mode_code,
                        use_accepted_snapshot,
                        history_threshold,
                    )
                    drive_derivative = cohesive_drive_derivative_ti(
                        n,
                        primary_acoustic,
                        eta,
                        K_n,
                        K_s,
                        w,
                        dw,
                        contact,
                        primary_traction,
                    )
                else:
                    # Two-plane route: four-state contact enumeration plus fiber-plane history
                    # update.
                    a, eta_F, A_FF, A_TF, K_nF, K_sF = fib.plane_at(I, n, elastic.apply_C)
                    t_F = sig_L @ a
                    contact, c_F, delta, d_F = decide_two_plane_contact_ti(
                        n, a, A_L, A_FF, A_TF, eta, eta_F,
                        K_n, K_s, w, K_nF, K_sF, w_F, t_L, t_F,
                    )  # fmt: skip
                    drive_derivative = two_plane_drive_derivative_ti(
                        n, a, A_L, A_FF, A_TF, eta, eta_F,
                        K_n, K_s, w, dw, contact, K_nF, K_sF, w_F, c_F,
                        t_L, t_F,
                    )  # fmt: skip
                    drive_derivative_F = two_plane_fiber_drive_derivative_ti(
                        n, a, A_L, A_FF, A_TF, eta, eta_F,
                        K_n, K_s, w, contact, K_nF, K_sF, w_F,
                        fib.state.degradation_derivative_at_accepted_dof(dF), c_F,
                        t_L, t_F,
                    )  # fmt: skip
                    fib.state.plane_update_at_dof(
                        dF, d_F, c_F, w_F, K_nF, K_sF, eta_F, drive_derivative_F,
                        mode_code, use_accepted_snapshot, history_threshold,
                    )  # fmt: skip
            else:
                contact, delta = decide_contact_and_jump_ti(n, A_L, eta, K_n, K_s, w, t_L)
                drive_derivative = cohesive_drive_derivative_ti(
                    n, A_L, eta, K_n, K_s, w, dw, contact, t_L
                )
            coh.contact_state[k] = contact
            t_n_pos, t_s, psi0 = interface_traction_split_ti(delta, n, K_n, K_s, w, contact)
            H_live = eta * psi0
            B_live = mode_mix_from_split(t_n_pos, t_s)
            f_t = mixed_mode_strength(B_live, sigma_n, sigma_s)
            K_eff = effective_penalty_stiffness(B_live, K_n, K_s)
            H_th = nucleation_drive(eta, K_eff, f_t)
            B_new, H_env_new = update_mode_mix_history(
                coh.B_hist[k], coh.H_env[k], B_live, H_live, H_th
            )
            coh.B_hist_new[k] = B_new
            coh.H_env_new[k] = H_env_new
            f_t2 = mixed_mode_strength(B_new, sigma_n, sigma_s)
            G_c2 = mixed_mode_fracture_energy(B_new, G_Ic, G_IIc, bk_eta)
            K_eff2 = effective_penalty_stiffness(B_new, K_n, K_s)
            coh.a1[k] = latched_cohesive_a1(
                coh.a1_accepted[k],
                coh.a1_locked_accepted[k],
                cohesive_a1(K_eff2, G_c2, f_t2),
                ti.static(coh.a1_latch_mode),
            )
            coh.a1_locked[k] = coh.a1_locked_accepted[k]
            if H_env_new > 0.0:
                coh.a1_locked[k] = 1
            coh.gc_scale[k] = gc_scale_of(eta, ell, c_alpha, G_c2, G_Ic)
            H_new = self._resolved_history_value(
                I,
                H_live,
                sim_data,
                mode_code,
                compose_with_existing,
                use_accepted_snapshot,
                history_threshold,
            )
            coh.drive_derivative[k] = self._resolved_cohesive_drive_derivative(
                I,
                H_live,
                drive_derivative,
                sim_data,
                mode_code,
                compose_with_existing,
                use_accepted_snapshot,
                history_threshold,
            )
            coh.phase_mass_anchor[k] = d
            sim_data._write_history_at(I, H_new)

    def _update_history_domain_yarn_dispatch(
        self, domain, coh, cm, sd, mode_code, use_accepted_snapshot
    ) -> None:
        """History/state update of one yarn cohesive domain."""
        pf = cm.PF_Spall
        p = coh.params
        elastic = cm.StressModel.elastic
        self._update_history_domain_yarn_cohesive(
            domain.voxel_indices,
            elastic,
            coh,
            pf,
            p["kappa_Gamma"],
            p["sigma_n"],
            p["sigma_s"],
            p["G_Ic"],
            p["G_IIc"],
            p["bk_eta"],
            p["ell"],
            p["c_alpha"],
            sd,
            sd.strain_nr if sd.staggered else sd.strain,
            mode_code,
            False,
            use_accepted_snapshot,
            self._history_threshold,
        )
        # the kernel rewrites contact flags and a1, which the stored jump inverses depend on
        sd.invalidate_cohesive_jump_inverses()

    @ti.kernel
    def _snapshot_stress_domain_plastic(
        self,
        idx_list: ti.template(),
        sim_data: ti.template(),
    ):
        """Scatter committed compact plastic stress to the full output field."""
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            dof = sim_data.domain_manager.plastic_dof_map.voxel_to_dof[I]
            sim_data.stress[I] = sim_data.stress_t[dof]

    @ti.kernel
    def _update_history_domain_fiber_modal(
        self,
        idx_list: ti.template(),
        law: ti.template(),
        sim_data: ti.template(),
        strain: ti.template(),
        mode_code: ti.template(),
        compose_with_existing: ti.template(),
        use_accepted_snapshot: ti.template(),
        history_threshold: float,
    ):
        """Fiber-modal tow History update: ``psi <- H_d`` (open complement of the axial split).

        The fibre-mode energy drives ``phi_F``, not ``d``; strain is symmetrised on read.
        See lesson L391.
        """
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            eps = strain[I]
            eps = 0.5 * (eps + eps.transpose())
            h_d, _h_f, _s = law.drives(eps)
            H_new = self._resolved_history_value(
                I,
                h_d,
                sim_data,
                mode_code,
                compose_with_existing,
                use_accepted_snapshot,
                history_threshold,
            )
            sim_data._write_history_at(I, H_new)

    @ti.kernel
    def _update_history_domain_spall(
        self,
        idx_list: ti.template(),
        psi_drive_instant: ti.template(),
        K: float,
        mu: float,
        sim_data: ti.template(),
        strain: ti.template(),
        mode_code: ti.template(),
        compose_with_existing: ti.template(),
        use_accepted_snapshot: ti.template(),
        history_threshold: float,
    ):
        """Per-domain SPALL History update with the raw tensile volumetric drive (``J = 1``)."""
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            eps_voigt = to_voigt(strain[I])
            # SPALL signature (K, mu, eps_voigt, J); mu is unused.
            psi = psi_drive_instant(K, mu, eps_voigt, 1.0)
            H_new = self._resolved_history_value(
                I,
                psi,
                sim_data,
                mode_code,
                compose_with_existing,
                use_accepted_snapshot,
                history_threshold,
            )
            sim_data._write_history_at(I, H_new)

    @ti.kernel
    def _update_history_domain_modal_dev(
        self,
        idx_list: ti.template(),
        psi_drive_instant_dev: ti.template(),
        K: float,
        mu: float,
        sim_data: ti.template(),
        strain: ti.template(),
        mode_code: ti.template(),
        compose_with_existing: ti.template(),
        use_accepted_snapshot: ti.template(),
        history_threshold: float,
    ):
        """History update for the split-degradation modal-Amor model.

        ``H`` holds the effective drive ``psi_traceful_open + (omega_dev'/omega')(phi)
        psi_traceless``, so the solver's single product ``omega'(phi) * H`` reproduces the
        two-function source; the ratio itself is composed in ticonstit (INV-IMP-4). The ratio reads
        the LIVE damage, not the accepted ``phi_n``: ``phi_n`` is frozen for the load step (a lag no
        stagger can reduce), the live field lags by one stagger, which the stagger tolerance bounds.
        ``phi_n`` still governs irreversibility in :meth:`_resolved_history_value`.
        """
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            eps_voigt = to_voigt(strain[I])
            phi_live = sim_data._read_damage_at(I)
            psi = psi_drive_instant_dev(K, mu, eps_voigt, 1.0, phi_live)
            H_new = self._resolved_history_value(
                I,
                psi,
                sim_data,
                mode_code,
                compose_with_existing,
                use_accepted_snapshot,
                history_threshold,
            )
            sim_data._write_history_at(I, H_new)

    @ti.kernel
    def _update_history_domain_asb(
        self,
        idx_list: ti.template(),
        psi_drive_instant_effective: ti.template(),
        degr_func: ti.template(),
        K: float,
        mu: float,
        sim_data: ti.template(),
        stress: ti.template(),
        mode_code: ti.template(),
        compose_with_existing: ti.template(),
        use_accepted_snapshot: ti.template(),
        history_threshold: float,
    ):
        """Per-domain ASB history update from the live post-Newton Cauchy stress.

        The snapshot's own ``g`` is passed so ticonstit reconstructs the undegraded drive (see
        lesson L337: a pre-degraded stress squares ``g`` into the drive).
        ``compose_with_existing=True`` (COUPLED) max-composes with this stagger's SPALL write.
        """
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            sig_voigt = to_voigt(stress[I])
            d = sim_data._read_damage_at(I)
            g = sim_data._degrade_at(degr_func, d, I)
            # ``K`` is unused by the ASB adapter (signature symmetry).
            psi = psi_drive_instant_effective(K, mu, sig_voigt, 1.0, g)
            H_new = self._resolved_history_value(
                I,
                psi,
                sim_data,
                mode_code,
                compose_with_existing,
                use_accepted_snapshot,
                history_threshold,
            )
            sim_data._write_history_at(I, H_new)

    @ti.kernel
    def _update_history_domain_asb_from_intact(
        self,
        idx_list: ti.template(),
        psi_drive_instant: ti.template(),
        elastic: ti.template(),
        K: float,
        mu: float,
        sim_data: ti.template(),
        strain: ti.template(),
        mode_code: ti.template(),
        compose_with_existing: ti.template(),
        use_accepted_snapshot: ti.template(),
        history_threshold: float,
    ):
        """ASB history for split mechanics, driven by the virgin elastic stress at the live strain.

        Spectral/modal mechanics apply no single invertible ``g``, so the split stress is not
        inverted.
        """
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            eps = strain[I]
            if ti.static(sim_data.staggered):
                eps = sim_data.strain_nr[I]
            sigma_effective = elastic.apply_C(eps)
            psi = psi_drive_instant(K, mu, to_voigt(sigma_effective), 1.0)
            H_new = self._resolved_history_value(
                I,
                psi,
                sim_data,
                mode_code,
                compose_with_existing,
                use_accepted_snapshot,
                history_threshold,
            )
            sim_data._write_history_at(I, H_new)

    @staticmethod
    def _cohesive_kernel_args(data, coh) -> tuple:
        """The positional field tuple the cohesive kernels share."""
        return (
            data.C_eff_p2,
            coh.acoustic_eff,
            coh.normal_unit,
            coh.eta_Gamma,
            coh.K_n,
            coh.K_s,
            coh.contact_state,
        )

    def _update_history_domain_cohesive_dispatch(
        self, domain, data, coh, sd, mode_code, use_accepted_snapshot
    ) -> None:
        """History/state update of one smeared-cohesive pair domain."""
        pf = domain.composite_pf.PF_Spall
        p = coh.params
        common = self._cohesive_kernel_args(data, coh)
        self._update_history_domain_composite_cohesive(
            domain.voxel_indices,
            *common,
            coh.B_hist,
            coh.B_hist_new,
            coh.H_env,
            coh.H_env_new,
            coh.drive_derivative,
            coh.phase_mass_anchor,
            coh.gc_scale,
            coh.a1,
            coh.a1_accepted,
            coh.a1_locked,
            coh.a1_locked_accepted,
            coh.a1_latch_mode,
            pf,
            p["kappa_Gamma"],
            p["sigma_n"],
            p["sigma_s"],
            p["G_Ic"],
            p["G_IIc"],
            p["bk_eta"],
            p["ell"],
            p["c_alpha"],
            sd,
            sd.strain_nr if sd.staggered else sd.strain,
            mode_code,
            False,
            use_accepted_snapshot,
            self._history_threshold,
        )
        # the kernel rewrites contact flags and a1, which the stored jump inverses depend on
        sd.invalidate_cohesive_jump_inverses()

    def snapshot_stress_all_domains(self) -> None:
        """Write the post-Newton Cauchy stress into ``sd.stress`` for every domain.

        ``Mech_RHS`` never updates ``sd.stress``, but output and the damage-off arm read it, so
        :meth:`mech_step` calls this after each converged step. Plastic domains scatter the
        committed ``stress_t`` (a failed increment's ``stress_new`` stays invisible); composite
        domains use the stored ``C_eff_p2``.
        """
        if self._sim_data is None or self._dm is None:
            raise RuntimeError(
                "SimDataBridge.snapshot_stress_all_domains: bridge not fully "
                "constructed; SimData and MaterialDomainManager required."
            )
        sd = self._sim_data
        dm = self._dm
        for domain in dm.domains:
            if domain.phys_flags & PHYS_PLASTIC:
                self._snapshot_stress_domain_plastic(domain.voxel_indices, sd)
                continue
            kind = getattr(domain, "constitutive_kind", "standard")
            if kind in ("composite_pair", "composite_multiphase"):
                data = getattr(domain, "composite_data", None)
                if data is None:
                    raise RuntimeError(
                        f"composite domain mat_id={domain.mat_id} kind={kind} "
                        "has no compact C_eff_p2; attach_composite_compact_fields "
                        "must run before snapshot_stress_all_domains"
                    )
                coh = sd._composite_cohesive_for(domain)
                if coh is not None:
                    pf = domain.composite_pf.PF_Spall
                    self._snapshot_stress_domain_composite_cohesive(
                        domain.voxel_indices,
                        *self._cohesive_kernel_args(data, coh),
                        coh.a1,
                        pf.degradation_local,
                        coh.params["kappa_Gamma"],
                        sd,
                    )
                    continue
                local = sd._local_czm_for(domain)
                if local is not None:
                    if str(getattr(local, "residual_mode", "nonlinear")) == "nonlinear":
                        # Cached residual sigma_bar; C_alg : eps differs once z > 0.
                        sd._snapshot_stress_domain_local_czm(
                            domain.voxel_indices, local.stress_cache, sd
                        )
                        continue
                    self._snapshot_stress_domain_composite_linear(
                        domain.voxel_indices,
                        local.C_alg_p2,
                        sd._identity_degradation,
                        sd,
                    )
                    continue
                self._snapshot_stress_domain_composite_linear(
                    domain.voxel_indices,
                    data.C_eff_p2,
                    sd._composite_degradation_func(domain),
                    sd,
                )
                continue
            cm = self._materials[domain.mat_id]
            yarn = sd._yarn_cohesive_for(domain)
            if yarn is not None:
                self._snapshot_stress_domain_yarn_cohesive(
                    domain.voxel_indices,
                    cm.StressModel.elastic,
                    yarn,
                    cm.PF_Spall.degradation_local,
                    yarn.params["kappa_Gamma"],
                    sd,
                )
                continue
            fiber_modal = getattr(cm, "fiber_modal", None)
            if fiber_modal is not None:
                # Same branch order as ``SimData.Calc_Stress``: fiber-modal wins over spectral.
                self._snapshot_stress_domain_fiber_modal(
                    domain.voxel_indices, fiber_modal, cm.fiber_modal_phi, sd
                )
            elif callable(getattr(cm, "eval_spectral_pf", None)):
                self._snapshot_stress_domain_spectral(
                    domain.voxel_indices,
                    cm.eval_spectral_pf,
                    sd,
                )
            else:
                self._snapshot_stress_domain_elastic(
                    domain.voxel_indices,
                    cm.StressModel.elastic,
                    sd._select_degradation_func(cm),
                    sd,
                )

    def update_history_for_domain(self) -> None:
        """Refresh the phase-field drive ``H`` on every PFF domain; call after ``mech_step``.

        Drive per material: SPALL from strain, ASB from stress, COUPLED both (the ASB launch
        max-composes over the SPALL write), composite boxels ``½ K_eff ⟨tr ε⟩₊²``. Irreversibility:
        ``bounds`` uses ``H = ψ`` (the box ``phi_n <= phi`` carries it); ``history`` uses ``H =
        max(H_n, ψ)``; ``hybrid_history`` keeps ``H_n`` only where the accepted ``phi_n >=
        history_threshold``. ``H_n`` / ``phi_n`` stay pinned for the whole load step. A ``History``
        pre-seeded by ``initial_damage`` is overwritten on the first call; seed notches through
        ``damage``. Repeating the call at an unchanged endpoint is idempotent (see
        lesson L267: cohesive history must not read rejected-trial state).
        """
        if self._sim_data is None or self._dm is None:
            raise RuntimeError(
                "SimDataBridge.update_history_for_domain: bridge not fully "
                "constructed; SimData and MaterialDomainManager required."
            )
        sd = self._sim_data
        dm = self._dm
        # Rebuild history-dependent tractions from the accepted substep, not prior trials.
        self.refresh_composite_fiber_stiffness(accepted_history=True)
        # Opt-in solver diagnostics: snapshot contact_state first to count the flips of this update.
        _diag_pre_contact = (
            self._solver_diag_contact_snapshot() if self._solver_diagnostics_enabled else None
        )
        # Mode/flags are compile-time kernel specialisations; only the threshold is per voxel.
        mode_code = _IRREVERSIBILITY_MODE_CODE[self._irreversibility_mode]
        use_accepted_snapshot = bool(self._irreversibility_snapshot_active)
        pf_a0_inputs_may_change = False
        for domain in dm.domains:
            if not (domain.phys_flags & PHYS_PFF):
                continue
            kind = getattr(domain, "constitutive_kind", "standard")
            if kind in ("composite_pair", "composite_multiphase"):
                # ComBo-PF: SPALL drive with per-boxel K_eff; ASB needs a per-constituent σ.
                data = getattr(domain, "composite_data", None)
                if data is None or data.C_eff_p2 is None:
                    raise RuntimeError(
                        "SimDataBridge.update_history_for_domain: composite "
                        f"domain mat_id={domain.mat_id} kind={kind} has no "
                        "linear C_eff_p2; homogenized-boxel PF is small-strain "
                        "only."
                    )
                if data.K_eff is None:
                    raise RuntimeError(
                        "SimDataBridge.update_history_for_domain: composite "
                        f"domain mat_id={domain.mat_id} kind={kind} has "
                        "C_eff_p2 but no compact K_eff. "
                        "attach_composite_compact_fields computes K_eff "
                        "alongside C_eff_p2; a domain carrying one without the "
                        "other was built by a stale or hand-rolled attach path."
                    )
                if self._composite_pf_model is None:
                    raise RuntimeError(
                        "SimDataBridge.update_history_for_domain: composite "
                        f"domain mat_id={domain.mat_id} is PFF-flagged but the "
                        "bridge carries no composite PF model; "
                        "``composite_pf`` must be supplied whenever composite "
                        "slots are stamped with a PF_model."
                    )
                # Constituent fiber planes, from the same converged strain.
                fiber_rec = getattr(domain, "composite_fiber", None)
                if fiber_rec is not None:
                    from tifft.domains.composite_fiber_fields import (
                        update_history_composite_fiber,
                    )

                    update_history_composite_fiber(
                        domain,
                        fiber_rec,
                        sd,
                        sd.strain_nr if sd.staggered else sd.strain,
                        mode_code,
                        use_accepted_snapshot,
                        self._history_threshold,
                    )
                local = sd._local_czm_for(domain)
                if local is not None:
                    sd._snapshot_stress_domain_local_czm(
                        domain.voxel_indices, local.stress_cache, sd
                    )
                    continue
                coh = sd._composite_cohesive_for(domain)
                if coh is not None:
                    # σ snapshot at the mechanics' contact state, then history off that strain.
                    self._update_history_domain_cohesive_dispatch(
                        domain, data, coh, sd, mode_code, use_accepted_snapshot
                    )
                    pf_a0_inputs_may_change |= float(coh.params["G_IIc"]) != float(
                        coh.params["G_Ic"]
                    )
                    continue
                degr = sd._composite_degradation_func(domain)
                self._snapshot_stress_domain_composite_linear(
                    domain.voxel_indices, data.C_eff_p2, degr, sd
                )
                self._update_history_domain_composite(
                    domain.voxel_indices,
                    self._composite_pf_model.PF_Spall.psi_drive_instant,
                    data.K_eff,
                    sd,
                    sd.strain_nr if sd.staggered else sd.strain,
                    mode_code,
                    False,
                    use_accepted_snapshot,
                    self._history_threshold,
                )
                continue
            # No post-CPP ``stress_final`` snapshot exists; the elastic one would feed the ASB drive
            # the wrong stress for a plastic update.
            if domain.phys_flags & PHYS_PLASTIC:
                raise NotImplementedError(
                    "SimDataBridge.update_history_for_domain: plastic+PFF "
                    f"coupling requires a post-CPP stress_final snapshot "
                    f"(mat_id={domain.mat_id}). Add a "
                    "plastic stress snapshot kernel and route it before "
                    "invoking the ASB ψ_drive kernel."
                )
            cm = self._materials[domain.mat_id]
            yarn = sd._yarn_cohesive_for(domain)
            if yarn is not None:
                # Yarn cohesive plane: its kernel replaces the strain-energy drive.
                self._update_history_domain_yarn_dispatch(
                    domain, yarn, cm, sd, mode_code, use_accepted_snapshot
                )
                pf_a0_inputs_may_change |= float(yarn.params["G_IIc"]) != float(yarn.params["G_Ic"])
                continue
            # Host palettes: the mirrored Taichi scalars would sync the device per domain.
            K = float(dm._K_np[domain.mat_id])
            mu = float(dm._mu_np[domain.mat_id])
            has_spall = bool(getattr(cm, "has_spall", False))
            has_asb = bool(getattr(cm, "has_asb", False))
            if not (has_spall or has_asb):
                raise ValueError(
                    "SimDataBridge.update_history_for_domain: PFF-flagged "
                    f"material id={domain.mat_id} has neither PF_Spall "
                    "nor PF_ASB. Check the source MaterialConfig.PF_model."
                )
            # ``Mech_RHS`` never writes ``sd.stress``; ASB and output need this snapshot.
            degr_func = sd._select_degradation_func(cm)
            fiber_modal = getattr(cm, "fiber_modal", None)
            if fiber_modal is not None:
                self._snapshot_stress_domain_fiber_modal(
                    domain.voxel_indices, fiber_modal, cm.fiber_modal_phi, sd
                )
            elif callable(getattr(cm, "eval_spectral_pf", None)):
                self._snapshot_stress_domain_spectral(
                    domain.voxel_indices,
                    cm.eval_spectral_pf,
                    sd,
                )
            else:
                self._snapshot_stress_domain_elastic(
                    domain.voxel_indices,
                    cm.StressModel.elastic,
                    degr_func,
                    sd,
                )
            if fiber_modal is not None:
                # Tow voxels: d is driven by H_d (open axial complement), not the fibre mode.
                # see lesson L391
                if has_asb or not has_spall or bool(getattr(cm, "has_dev_degradation", False)):
                    raise ValueError(
                        "SimDataBridge.update_history_for_domain: the fiber-modal tow "
                        f"law on material id={domain.mat_id} needs a SPALL-only drive "
                        "without dev_degradation; got "
                        f"has_spall={has_spall}, has_asb={has_asb}, "
                        f"has_dev_degradation={bool(getattr(cm, 'has_dev_degradation', False))}."
                    )
                self._update_history_domain_fiber_modal(
                    domain.voxel_indices,
                    fiber_modal,
                    sd,
                    sd.strain_nr if sd.staggered else sd.strain,
                    mode_code,
                    False,
                    use_accepted_snapshot,
                    self._history_threshold,
                )
            elif has_spall:
                # Compile-time choice: ticonstit's builder sets the split-degradation marker once.
                if bool(getattr(cm, "has_dev_degradation", False)):
                    self._update_history_domain_modal_dev(
                        domain.voxel_indices,
                        cm.PF_Spall.psi_drive_instant_dev,
                        K,
                        mu,
                        sd,
                        sd.strain,
                        mode_code,
                        False,
                        use_accepted_snapshot,
                        self._history_threshold,
                    )
                else:
                    self._update_history_domain_spall(
                        domain.voxel_indices,
                        cm.PF_Spall.psi_drive_instant,
                        K,
                        mu,
                        sd,
                        sd.strain,
                        mode_code,
                        False,
                        use_accepted_snapshot,
                        self._history_threshold,
                    )
            if has_asb:
                # COUPLED: SPALL already assigned this domain, so ASB must max-compose over it.
                if callable(getattr(cm, "eval_spectral_pf", None)):
                    self._update_history_domain_asb_from_intact(
                        domain.voxel_indices,
                        cm.PF_ASB.psi_drive_instant,
                        cm.StressModel.elastic,
                        K,
                        mu,
                        sd,
                        sd.strain,
                        mode_code,
                        has_spall,
                        use_accepted_snapshot,
                        self._history_threshold,
                    )
                else:
                    self._update_history_domain_asb(
                        domain.voxel_indices,
                        cm.PF_ASB.psi_drive_instant_effective,
                        degr_func,
                        K,
                        mu,
                        sd,
                        sd.stress,
                        mode_code,
                        has_spall,
                        use_accepted_snapshot,
                        self._history_threshold,
                    )
        # Mode-mix updates can change candidate a1; resync the composite operators before any read.
        self.refresh_composite_fiber_stiffness()
        # Cohesive stress must see the endpoint state just produced, not the prior trial.
        for domain in dm.domains:
            if not (domain.phys_flags & PHYS_PFF):
                continue
            data = getattr(domain, "composite_data", None)
            coh = sd._composite_cohesive_for(domain)
            if coh is not None:
                pf = domain.composite_pf.PF_Spall
                common = self._cohesive_kernel_args(data, coh)
                self._snapshot_stress_domain_composite_cohesive(
                    domain.voxel_indices,
                    *common,
                    coh.a1,
                    pf.degradation_local,
                    coh.params["kappa_Gamma"],
                    sd,
                )
                continue
            yarn = sd._yarn_cohesive_for(domain)
            if yarn is not None:
                cm = self._materials[domain.mat_id]
                self._snapshot_stress_domain_yarn_cohesive(
                    domain.voxel_indices,
                    cm.StressModel.elastic,
                    yarn,
                    cm.PF_Spall.degradation_local,
                    yarn.params["kappa_Gamma"],
                    sd,
                )
        if _diag_pre_contact is not None:
            self._solver_diag_record_history_update(_diag_pre_contact)
        if self._slab is not None:
            # The next reader reduces the scale over the ranks, so they have to agree that it is
            # out of date, also those without a yarn voxel or without any PFF voxel.
            pf_a0_inputs_may_change = self._any_yarn_scale_moves()
        if pf_a0_inputs_may_change:
            self._invalidate_pf_a0_cache()

    # Finite strain: per-voxel F and non-symmetric 1st Piola P (9 components); <P> = voxel mean.
    @ti.kernel
    def _init_finite_strain_fields(self, F_field: ti.template(), P_field: ti.template()):
        """Seed ``F = I`` and ``P = 0`` (rest state; avoids a singular ``F = 0``)."""
        I3 = ti.Matrix.identity(self._ti_type, 3)
        for I in ti.grouped(F_field):
            F_field[I] = I3
            P_field[I] = ti.Matrix.zero(self._ti_type, 3, 3)

    @ti.kernel
    def _copy_F_field(self, src: ti.template(), dst: ti.template()):
        """Copy a full-lattice 3×3 matrix field ``src`` → ``dst``."""
        for I in ti.grouped(dst):
            dst[I] = src[I]

    def _sync_F_from_sim_data(self) -> None:
        """Copy the converged Newton ``F`` (``SimData.strain``) into the bridge-owned ``_F``."""
        self._require_finite_strain("_sync_F_from_sim_data")
        if self._sim_data is None:
            raise RuntimeError(
                "SimDataBridge._sync_F_from_sim_data: SimData not constructed "
                "(bridge step 3 incomplete)."
            )
        assert self._F is not None
        self._copy_F_field(self._sim_data.strain, self._F)

    def restore_derived_state(self) -> None:
        """Fill the copies of the committed strain after a restart has loaded it."""
        sd = self.sim_data
        if sd.finite_strain:
            self._sync_F_from_sim_data()
            if sd.has_plastic_finite_strain:
                self._copy_F_field(sd.strain, sd.F_t)
        elif sd.staggered:
            self.sim_manager._sync_staggered_state()

    @ti.func
    def _unflatten_voxel(self, flat_idx: ti.i32):
        """Map a C-order flat voxel index (``x*ny*nz + y*nz + z``) to ``ti.Vector([x, y, z])``.

        Uses the bridge's own grid so the finite-strain snapshot does not depend on ``SimData``.
        An x slab has the ``ny`` and ``nz`` of the whole grid.
        """
        ny = ti.static(int(self._grid.dims[1]))
        nz = ti.static(int(self._grid.dims[2]))
        x = flat_idx // (ny * nz)
        y = (flat_idx // nz) % ny
        z = flat_idx % nz
        return ti.Vector([x, y, z])

    @ti.kernel
    def _snapshot_P_domain(
        self,
        idx_list: ti.template(),
        constit: ti.template(),
        F_field: ti.template(),
        P_field: ti.template(),
    ):
        """Per-domain finite-strain snapshot ``P[I] = eval_pk1(F[I])[0]`` (tangent discarded).

        With local orientation the rotation of ``SimData._calc_stress_domain_finite`` is applied
        (``F_mat = RᵀFR``, ``P = R P_mat Rᵀ``) so the output is the equilibrated stress; without
        orientation that arm is not compiled.
        """
        for k in range(idx_list.shape[0]):
            I = self._unflatten_voxel(idx_list[k])
            F = F_field[I]
            P = ti.Matrix.zero(self._ti_type, 3, 3)
            if ti.static(self._has_orientation):
                R = self._dm.R_palette[self._dm.orient_id[I]]
                F_mat = R.transpose() @ F @ R
                P_mat, _A_mat = constit.eval_pk1(F_mat)
                P = R @ P_mat @ R.transpose()
            else:
                P, _dPdF = constit.eval_pk1(F)
            P_field[I] = P

    @ti.kernel
    def _snapshot_P_domain_from_cache(
        self,
        idx_list: ti.template(),
        P_cache: ti.template(),
        P_field: ti.template(),
    ):
        """History-dependent (plastic) P snapshot: copy the converged ``P_cache``.

        Re-calling ``eval_pk1`` would re-run the return map; the cache from the last accepted Newton
        iterate is the converged stress.
        """
        for k in range(idx_list.shape[0]):
            I = self._unflatten_voxel(idx_list[k])
            P_field[I] = P_cache[I]

    @ti.kernel
    def _snapshot_P_domain_from_compact_cache(
        self,
        idx_list: ti.template(),
        p_cache: ti.template(),
        P_field: ti.template(),
    ):
        """Composite-pair P snapshot: compact ``p_cache[k, i, j]`` (slot order) → lattice.

        Copying avoids a second local laminate solve per residual state.
        """
        for k in range(idx_list.shape[0]):
            I = self._unflatten_voxel(idx_list[k])
            P = ti.Matrix.zero(self._ti_type, 3, 3)
            for i, j in ti.static(ti.ndrange(3, 3)):
                P[i, j] = p_cache[k, i, j]
            P_field[I] = P

    def snapshot_P_all_domains(self) -> None:
        """Snapshot ``P[I]`` for every domain from the current ``F[I]`` (finite strain only).

        ``F`` must be populated first (:meth:`set_deformation_gradient` or the converged Newton
        iterate).
        """
        self._require_finite_strain("snapshot_P_all_domains")
        dm = self._dm
        if dm is None:
            raise RuntimeError(
                "SimDataBridge.snapshot_P_all_domains: MaterialDomainManager "
                "not constructed (bridge step 1 incomplete)."
            )
        sd = self._sim_data
        for domain in dm.domains:
            # Composite domains are descriptors, not laws: snapshot their compact finite cache.
            kind = getattr(domain, "constitutive_kind", "standard")
            if kind in ("composite_pair", "composite_multiphase"):
                cache = getattr(domain, "composite_finite_cache", None)
                if cache is None:
                    raise RuntimeError(
                        "SimDataBridge.snapshot_P_all_domains: composite "
                        f"{kind} domain mat_id={domain.mat_id} has no finite "
                        "cache; attach_composite_finite_caches must run in "
                        "step 1."
                    )
                self._snapshot_P_domain_from_compact_cache(
                    domain.voxel_indices, cache.P_cache, self._P
                )
                continue
            constit = self._materials[domain.mat_id]
            # Plastic laws: copy the converged cache; ``eval_pk1`` would re-run the return map.
            if getattr(constit, "requires_history", False):
                if sd is None or not getattr(sd, "has_plastic_finite_strain", False):
                    raise RuntimeError(
                        "SimDataBridge.snapshot_P_all_domains: history-dependent "
                        f"material id={domain.mat_id} requires the plastic P "
                        "cache (sd.P_cache), but has_plastic_finite_strain is "
                        "False — SimData did not allocate the cache. Check the "
                        "finite_strain + PHYS_PLASTIC allocation gate."
                    )
                self._snapshot_P_domain_from_cache(domain.voxel_indices, sd.P_cache, self._P)
                continue
            if not hasattr(constit, "eval_pk1"):
                raise NotImplementedError(
                    "SimDataBridge.snapshot_P_all_domains: material "
                    f"id={domain.mat_id} does not expose eval_pk1; the "
                    "finite-strain P snapshot requires a constitutive model "
                    "with the (P, ∂P/∂F) interface (e.g. StVenantKirchhoff). "
                    "Check MaterialFactory.create(formulation='finite_strain')."
                )
            self._snapshot_P_domain(domain.voxel_indices, constit, self._F, self._P)

    def homogenize_P(self) -> np.ndarray:
        """Return the voxel-mean ``<P>`` (3×3) over the uniform lattice.

        Host-side mean (once-per-output diagnostic); call :meth:`snapshot_P_all_domains` first.
        On x slabs the mean is that of the whole grid and the call a collective.
        """
        self._require_finite_strain("homogenize_P")
        assert self._P is not None
        if self._slab is not None:
            return self.sim_data.Output.homogenize_tensor(self._P)
        P_np = self._P.to_numpy()  # (nx, ny, nz, 3, 3), ti.f64
        return P_np.mean(axis=(0, 1, 2))

    def homogenize_F(self) -> np.ndarray:
        """Return the voxel-mean ``<F>`` (3×3), same convention as :meth:`homogenize_P`."""
        self._require_finite_strain("homogenize_F")
        assert self._F is not None
        if self._slab is not None:
            return self.sim_data.Output.homogenize_tensor(self._F)
        F_np = self._F.to_numpy()  # (nx, ny, nz, 3, 3), ti.f64
        return F_np.mean(axis=(0, 1, 2))

    @ti.kernel
    def _set_F_uniform(self, F_field: ti.template(), F_in: ti.template()):
        """Write a single homogeneous ``F_in`` (3×3) into every voxel of ``F``."""
        Fmat = F_in[None]
        for I in ti.grouped(F_field):
            F_field[I] = Fmat

    def set_deformation_gradient(self, F: Any) -> None:
        """Set the per-voxel ``F`` from a ``(3, 3)`` (broadcast) or ``(nx, ny, nz, 3, 3)`` array.

        On x slabs the array holds the planes of this rank.
        """
        self._require_finite_strain("set_deformation_gradient")
        assert self._F is not None
        F_arr = np.ascontiguousarray(np.asarray(F, dtype=np.float64))
        dims = tuple(int(v) for v in self._voxel_dims)
        if F_arr.shape == (3, 3):
            f_in = ti.Matrix.field(3, 3, self._ti_type, shape=())
            f_in[None] = F_arr
            self._set_F_uniform(self._F, f_in)
        elif F_arr.shape == (*dims, 3, 3):
            self._F.from_numpy(F_arr)
        else:
            raise ValueError(
                "SimDataBridge.set_deformation_gradient: F must have shape "
                f"(3, 3) (homogeneous) or {(*dims, 3, 3)} (per-voxel); got "
                f"{F_arr.shape}."
            )

    def _require_finite_strain(self, method: str) -> None:
        """Raise unless the bridge was built for ``finite_strain`` with ``F`` / ``P`` allocated."""
        if self._formulation != "finite_strain":
            raise RuntimeError(
                f"SimDataBridge.{method}: requires formulation=='finite_strain' "
                f"(got {self._formulation!r}); the per-voxel F / P fields are "
                "only allocated on the finite-strain path."
            )
        if self._F is None or self._P is None:
            raise RuntimeError(
                f"SimDataBridge.{method}: finite-strain F / P fields not "
                "allocated; bridge field-stage incomplete."
            )

    def field_provider(self, step_idx: int) -> dict:
        """Return live SimData fields keyed by output-field names.

        Values are Taichi field objects with stable identity, not numpy arrays. The full-lattice
        scatter views (``damage_full`` etc.) are refreshed here, i.e. at output cadence only.
        """
        if self._sim_data is None or self._damage_full is None:
            raise RuntimeError(
                "SimDataBridge.field_provider: bridge not fully "
                "constructed. SimData and damage_full are required."
            )
        sd = self._sim_data
        self._scatter_damage_to_full()
        self._scatter_damage_prev_to_full()
        # ``damage`` is the full-lattice view: compact ``sd.damage`` is 1-D, writers need 3-D.
        live_fields: dict[str, Field] = {
            "stress": sd.stress,
            "strain": sd.strain,
            "damage": self._damage_full,
            "damage_full": self._damage_full,
            "damage_prev_full": self._damage_prev_full,
            "History": sd.History,
            "peeq": sd.peeq,
            "El_Temp": sd.El_Temp,
        }
        # Per-voxel material id (full lattice, int32).
        if self._dm is not None and getattr(self._dm, "mat_id_ti", None) is not None:
            live_fields["phase_indicator"] = self._dm.mat_id_ti
        # Fiber-rupture channels: one full-lattice carrier each, inactive voxels pinned to 0.
        for channel in self._fiber_channels:
            channel.scatter_to_full()
            live_fields[channel.output_field] = channel.record.damage_full
        # Finite strain only; ``P`` is as fresh as the caller's last :meth:`snapshot_P_all_domains`.
        if self._formulation == "finite_strain":
            if self._F is not None:
                live_fields["F"] = self._F
            if self._P is not None:
                live_fields["P"] = self._P
        # Scatter compact → full lattice at output cadence; no full-lattice 6×6 tangent.
        from tifft.domains.composite_boxel_output import (
            COMBO_OUTPUT_FIELD_NAMES,
            LOCAL_CZM_OUTPUT_FIELD_NAMES,
        )

        requested_combo = [
            name for name in self._output_field_names if name in COMBO_OUTPUT_FIELD_NAMES
        ]
        if requested_combo:
            from tifft.domains.composite_boxel_output import (
                combo_output_field_error,
                scatter_combo_output_fields,
            )

            if self._composite_bundle is None:
                raise combo_output_field_error(requested_combo[0], sorted(live_fields))
            scattered = scatter_combo_output_fields(
                self._composite_bundle,
                self._dm,
                names=requested_combo,
            )
            live_fields.update(scattered)
        requested_local = [
            name for name in self._output_field_names if name in LOCAL_CZM_OUTPUT_FIELD_NAMES
        ]
        if requested_local:
            from tifft.domains.composite_boxel_output import scatter_local_czm_output_fields

            if self._composite_bundle is None or self._dm is None:
                raise KeyError(
                    "local CZM output fields require a composite_boxel bundle "
                    f"with interface state; requested {requested_local}"
                )
            live_fields.update(
                scatter_local_czm_output_fields(
                    self._dm, self._composite_bundle, names=requested_local
                )
            )
        # Finite-strain combo diagnostics come from the compact pair caches, with ``J^±`` recomputed
        # against the live ``F̄`` — hence SimData, not the bundle.
        from tifft.domains.composite_boxel_finite_output import (
            FINITE_COMBO_DIAGNOSTIC_FIELDS,
        )

        requested_finite_combo = [
            name for name in self._output_field_names if name in FINITE_COMBO_DIAGNOSTIC_FIELDS
        ]
        if requested_finite_combo:
            from tifft.domains.composite_boxel_finite_output import (
                finite_combo_output_field_error,
                scatter_finite_combo_diagnostic_fields,
            )

            has_finite_composite = self._dm is not None and any(
                getattr(d, "constitutive_kind", "standard") != "standard" for d in self._dm.domains
            )
            if self._formulation != "finite_strain" or not has_finite_composite:
                raise finite_combo_output_field_error(
                    requested_finite_combo[0], sorted(live_fields)
                )
            live_fields.update(
                scatter_finite_combo_diagnostic_fields(
                    self._dm,
                    np.asarray(sd.strain.to_numpy(), dtype=np.float64),
                    names=requested_finite_combo,
                )
            )
        snapshot: dict[str, Any] = {}
        for name in self._output_field_names:
            if name not in live_fields:
                raise KeyError(
                    f"SimDataBridge.field_provider: output_field_names "
                    f"requested {name!r}, but only {sorted(live_fields)} "
                    "are available. Add the field to live_fields if it is "
                    "a real SimData attribute."
                )
            snapshot[name] = live_fields[name]
        return snapshot

    def pff_state_provider(self, step_idx: int) -> dict:
        """Return the PF state dict consumed by :class:`PFFSubSolver`.

        ``phi`` / ``phi_prev`` are full-lattice mirrors refreshed here: FISTA's workspace is
        full-lattice and its shape-strict copies would fail on the compact-DOF ``SimData.damage``.
        The stagger loop gathers the solved field back through :meth:`gather_damage_from_full`.
        """
        if self._sim_data is None or self._damage_full is None or self._damage_prev_full is None:
            raise RuntimeError(
                "SimDataBridge.pff_state_provider: bridge not fully "
                "constructed. SimData and damage_full / damage_prev_full "
                "are required."
            )
        # Sentinel-aware scatter: non-PFF voxels → 0, the lower bound FISTA's box honours.
        self._scatter_damage_to_full()
        self._scatter_damage_prev_to_full()
        return {
            "stress": self._sim_data.stress,
            "strain": self._sim_data.strain,
            "phi": self._damage_full,
            "phi_prev": self._damage_prev_full,
        }

    @staticmethod
    def _standard_phase_gradient(
        phi: np.ndarray,
        spacing: tuple[float, float, float],
        *,
        nyquist_plane: bool,
        fft_backend=None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the standard physical Fourier gradient of a real field.

        Wavenumbers and Nyquist treatment match :meth:`Frequencies.get_q` (``2*pi/(N_i*h_i)``,
        per-component Nyquist suppression; ``nyquist_plane`` zeroes whole planes). Host-side, and on
        anisotropic-ell decks it runs inside the solve path once per operator build.
        """
        dims = tuple(int(v) for v in phi.shape)
        wave_numbers: list[np.ndarray] = []
        nyquist_masks: list[np.ndarray] = []
        for axis, (size, step) in enumerate(zip(dims, spacing, strict=True)):
            q = 2.0 * np.pi * np.fft.fftfreq(size, d=step)
            mask_1d = np.zeros(size, dtype=bool)
            if size % 2 == 0:
                mask_1d[size // 2] = True
                q[size // 2] = 0.0
            shape = [1, 1, 1]
            shape[axis] = size
            wave_numbers.append(q.reshape(shape))
            nyquist_masks.append(mask_1d.reshape(shape))

        plane_mask = nyquist_masks[0] | nyquist_masks[1] | nyquist_masks[2]
        gradients: list[np.ndarray] = []
        direct = getattr(fft_backend, "host_precision_backend", None)
        if direct is not None:
            import torch

            fft = direct()
            phi_hat = fft.transform_complex(
                torch.as_tensor(phi, dtype=torch.float64, device=fft.device)
            )
            for q in wave_numbers:
                symbol = np.where(plane_mask, 0.0, q) if nyquist_plane else q
                derivative = phi_hat * (1j * torch.as_tensor(symbol, device=fft.device))
                gradients.append(fft.transform_complex(derivative, inverse=True).real.cpu().numpy())
        else:
            phi_hat = np.fft.fftn(phi)
            for q in wave_numbers:
                symbol = np.where(plane_mask, 0.0, q) if nyquist_plane else q
                gradients.append(np.fft.ifftn(1j * symbol * phi_hat).real)
        return gradients[0], gradients[1], gradients[2]

    def pff_energy_diagnostics_provider(self, step_idx: int) -> dict:
        """Evaluate the accepted homogeneous small-strain PF energy.

        ``E = ∫ 0.5 g(phi) eps:C:eps + gamma(phi, grad phi) dV`` for one standard elastic material
        with exactly one ``UniPF_Frac`` mechanism; any other configuration returns
        ``available=False``. On x slabs the sums cover the whole grid and the call is a collective.
        """
        del step_idx
        if self._sim_data is None or self._dm is None or self._damage_full is None:
            return {
                "available": False,
                "reason": "The bridge is not fully constructed.",
            }
        if self._formulation != "small_strain":
            return {
                "available": False,
                "reason": "Energy diagnostics currently support small-strain mechanics only.",
            }
        if str(getattr(self._gops, "laplacian_scheme", "Standard")) != "Standard":
            return {
                "available": False,
                "reason": "Energy diagnostics require the standard physical phase-field symbol.",
            }
        domains = list(self._dm.domains)
        expected_voxels = int(np.prod(self._grid.dims))
        # A slab of a grid with two materials can hold one of them only.
        homogeneous = (
            len(domains) == 1 and int(domains[0].n_voxels) == expected_voxels
            if self._slab is None
            else len(self._dm.facts.mat_ids) == 1
        )
        if not homogeneous:
            return {
                "available": False,
                "reason": "Energy diagnostics require one homogeneous material domain.",
            }
        domain = domains[0]
        if not (domain.phys_flags & PHYS_PFF):
            return {
                "available": False,
                "reason": "The homogeneous material has no active phase-field model.",
            }
        if domain.phys_flags & PHYS_PLASTIC:
            return {
                "available": False,
                "reason": "Plastic dissipation is not part of the homogeneous elastic PF energy.",
            }
        if domain.constitutive_kind != "standard":
            return {
                "available": False,
                "reason": "Composite-boxel phase-field energy requires a separate derivation.",
            }

        cm = self._materials[domain.mat_id]
        if callable(getattr(cm, "eval_spectral_pf", None)):
            return {
                "available": False,
                "reason": "Energy diagnostics do not yet support spectral (Miehe) "
                "mechanical degradation.",
            }
        has_spall = bool(getattr(cm, "has_spall", False))
        has_asb = bool(getattr(cm, "has_asb", False))
        if has_spall == has_asb:
            return {
                "available": False,
                "reason": "Energy diagnostics require exactly one phase-field mechanism.",
            }
        pf_model = cm.PF_Spall if has_spall else cm.PF_ASB
        elastic = getattr(cm.StressModel, "elastic", None)
        if elastic is None or not hasattr(elastic, "Lame") or not hasattr(elastic, "mu"):
            return {
                "available": False,
                "reason": "The active elastic law has no supported isotropic energy parameters.",
            }

        self._scatter_damage_to_full()
        sd = self._sim_data
        spacing = tuple(float(v) for v in self._grid.spacing)
        voxels = tuple(self._voxel_dims)
        if tuple(self._damage_full.shape) != voxels or tuple(sd.strain.shape) != voxels:
            return {
                "available": False,
                "reason": "The accepted damage/strain fields do not match the configured grid.",
            }

        params = pf_model.Params
        Gc = float(params.Gc)
        ell = float(params.ell)
        c_alpha = float(params.c_alpha)
        if not (Gc > 0.0 and ell > 0.0 and c_alpha > 0.0):
            return {
                "available": False,
                "reason": "Phase-field energy parameters Gc, ell, and c_alpha must be positive.",
            }

        voxel_volume = float(np.prod(spacing))
        if getattr(sd, "_phase_field_fft_enabled", False):
            grad = sd.standard_phase_gradient_field(
                self._damage_full, spacing, nyquist_plane=bool(self._gops.Freq.nyquist_plane)
            )
            sums = sd.reduce_native_phase_energy(self._damage_full, grad, elastic, pf_model)
            elastic_energy = voxel_volume * float(sums[0])
            fracture_energy = voxel_volume * float(sums[1])
            macro_stress = sums[2:].reshape(3, 3) / expected_voxels
        else:
            phi = np.asarray(self._damage_full.to_numpy(), dtype=np.float64)
            strain = np.asarray(sd.strain.to_numpy(), dtype=np.float64)
            # Pointwise constitutive algebra comes from ticonstit's host twins (INV-IMP-4).
            sym_strain = 0.5 * (strain + np.swapaxes(strain, -1, -2))
            undamaged_stress = hooke_stress_host(sym_strain, elastic.Lame, elastic.mu)
            degradation = degradation_host(
                phi, params.kappa, params.m, params.a1, params.a2, params.a3
            )
            stress = degradation[..., None, None] * undamaged_stress
            elastic_density = 0.5 * np.einsum("...ij,...ij->...", sym_strain, stress)

            grad_phi = self._standard_phase_gradient(
                phi,
                spacing,
                nyquist_plane=bool(self._gops.Freq.nyquist_plane),
                fft_backend=self._sim_data.fft,
            )
            grad_norm_sq = sum(component * component for component in grad_phi)
            # Anisotropic ell: integrate the solver's own ell(x) density, at the accepted phi.
            ell_for_density = ell
            if self._sim_data is not None and self._sim_data.pf_ell_ratio is not None:
                from ticonstit.PFF.aniso_ell import ell_field_from_gradient

                ell_for_density = ell_field_from_gradient(
                    grad_phi,
                    ell_axes=self._sim_data.pf_ell_axes,
                    ell_ref=self._sim_data.pf_ell_ref,
                )
            fracture_density = fracture_density_host(
                phi, grad_norm_sq, Gc, ell_for_density, c_alpha, params.xi
            )

            elastic_energy = voxel_volume * float(np.sum(elastic_density))
            fracture_energy = voxel_volume * float(np.sum(fracture_density))
            macro_stress = np.mean(stress, axis=(0, 1, 2))
        total_energy = elastic_energy + fracture_energy
        volume = voxel_volume * expected_voxels
        values = np.array(
            [elastic_energy, fracture_energy, total_energy, volume, *macro_stress.ravel()],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(values)):
            return {
                "available": False,
                "reason": "The homogeneous energy evaluation produced non-finite values.",
            }
        return {
            "elastic_energy": elastic_energy,
            "fracture_energy": fracture_energy,
            "total_energy": total_energy,
            "macro_stress": macro_stress,
            "volume": volume,
            "available": True,
            "reason": None,
            "model": "homogeneous_small_strain_single_phase_field",
            "gradient_scheme": "standard_physical_fourier",
        }

    def pff_lipschitz_provider(self, stress: Any, strain: Any, phi: Any) -> float:
        """Return the live safety-scaled PF tangent bound for FISTA (arguments unused)."""
        if self._sim_data is None:
            raise RuntimeError(
                "SimDataBridge.pff_lipschitz_provider: bridge not fully "
                "constructed; SimData required."
            )
        return self._sim_data.compute_pf_lipschitz_bound()

    def pff_residual_scale_provider(self, stress: Any, strain: Any, phi: Any) -> float:
        """Return the cached PF residual scale ``a0`` (arguments unused).

        Invalidated by mode-mix updates and transaction restores (see
        lesson L306: an uninvalidated host scale drifted from the live
        operator).
        """
        if self._sim_data is None:
            raise RuntimeError(
                "SimDataBridge.pff_residual_scale_provider: bridge not fully "
                "constructed; SimData required."
            )
        if self._pf_a0_cache is None or self._pf_a0_cache_generation != self._pf_a0_generation:
            self._pf_a0_cache = float(self._sim_data.compute_pf_residual_scale())
            self._pf_a0_cache_generation = self._pf_a0_generation
        return self._pf_a0_cache

    def _invalidate_pf_a0_cache(self) -> None:
        """Advance the host generation for the live primary PF residual scale."""
        self._pf_a0_generation += 1

    def pff_operator_builder(
        self, stress: Any, strain: Any, phi: Any
    ) -> Callable[[Any, Any], None]:
        """Build the FISTA ``apply_A(y, x)`` closure for PF assembly.

        The ``pf_assembly`` tags are gathered once; each call dispatches ``PF_LHS_Hom`` /
        ``PF_LHS_Het`` and copies ``Ap_pf → y``. The operator reads compact ``damage`` /
        ``History``, not ``phi``, and adds no sign of its own (both dispatchers emit ``-k0·∇²x``).
        Building also refreshes the auto viscosity ``tau`` and the frozen anisotropic ``r(x)``.
        """
        if self._sim_data is None or self._dm is None:
            raise RuntimeError(
                "SimDataBridge.pff_operator_builder: bridge not fully "
                "constructed; SimData and MaterialDomainManager required."
            )
        sd = self._sim_data
        if self._viscosity_cfg is not None and self._visc_tau_auto:
            # tau='auto': this builder runs first in a stagger, so LHS, RHS and Lipschitz bound all
            # see the refreshed mu; min K_raw is a pure reduction at this iterate.
            self._reduce_pf_min_k_raw(phi)
            self._refresh_auto_tau_primary()
        # Anisotropic ell: refresh r(x) here, not in ``apply_A``: the operator must not change
        # under the solver and the next RHS must share it. Runs once per re-linearisation, i.e.
        # up to ``newton_inner_maxiter`` times per stagger under 'newton'.
        self._last_pf_ell_ratio_stats = self.refresh_pf_ell_ratio(phi)
        # Gathered per domain although the manager currently assigns one tag to the whole PFF set.
        pf_assemblies = self._pf_assembly_tags()
        if not pf_assemblies:
            raise RuntimeError(
                "SimDataBridge.pff_operator_builder: no PFF-flagged "
                "domains present; the operator builder must not be invoked "
                "on a configuration without PFF materials."
            )
        dispatch_list: list[Callable[[Any], None]] = []
        for tag in sorted(pf_assemblies):  # sorted for determinism
            if tag == "hom":
                dispatch_list.append(sd.PF_LHS_Hom)
            elif tag == "het":
                dispatch_list.append(sd.PF_LHS_Het)
            else:
                raise ValueError(
                    "SimDataBridge.pff_operator_builder: unexpected "
                    f"pf_assembly tag {tag!r}; expected 'hom' or 'het'."
                )

        def apply_A(y, x):
            # Each dispatcher zeros sd.Ap_pf; coexisting families would need a sum-into-y variant.
            self._anderson_work["phase_operator_applications"] += 1
            for dispatcher in dispatch_list:
                dispatcher(x)
            self._copy_scalar_field(y, sd.Ap_pf)

        return apply_A

    def _pf_assembly_tags(self) -> set[str]:
        """Assembly tags of the PFF domains of the whole grid.

        A slab may have no PFF voxel, and its rank must still enter the transforms of the operator.
        """
        if self._slab is not None:
            tag = self._dm.facts.pf_assembly
            return set() if tag == "none" else {tag}
        return {d.pf_assembly for d in self._dm.domains if d.phys_flags & PHYS_PFF}

    def pf_assembly_tag(self) -> str:
        """The phase-field assembly (``'hom'`` or ``'het'``) shared by every PFF domain."""
        if self._dm is None:
            raise RuntimeError("SimDataBridge.pf_assembly_tag: bridge not fully constructed.")
        tags = self._pf_assembly_tags()
        if len(tags) != 1:
            raise ValueError(
                f"SimDataBridge.pf_assembly_tag: expected one PFF assembly tag; got {sorted(tags)}."
            )
        return str(next(iter(tags)))

    def refresh_pf_ell_ratio(self, phi: Any) -> dict[str, float]:
        """Recompute the per-voxel ``ell``-ratio field ``r(x)`` from the lagged damage.

        ``r`` is frozen for the bounded solve that follows (keeps the tangent linear and symmetric);
        toughness is unaffected since ``E_s = Gc*sqrt(ell_b/ell_a)`` returns ``Gc`` for any ``r``.
        Runs once per re-linearisation. The orientation closure lives in
        ``ticonstit.PFF.aniso_ell`` (INV-IMP-4).

        Returns:
            ``{}`` on the scalar path, else min/max/mean of ``r``.
        """
        sd = self._sim_data
        if sd is None or sd.pf_ell_ratio is None:
            return {}

        if getattr(sd, "_phase_field_fft_enabled", False):
            grad = sd.standard_phase_gradient_field(
                phi,
                tuple(float(v) for v in self._grid.spacing),
                nyquist_plane=bool(self._gops.Freq.nyquist_plane),
            )
            return sd.set_pf_ell_ratio_from_gradient(grad)

        from ticonstit.PFF.aniso_ell import ell_ratio_field

        phi_np = np.ascontiguousarray(phi.to_numpy(), dtype=float)
        spacing = tuple(float(v) for v in self._grid.spacing)
        grad = self._standard_phase_gradient(
            phi_np,
            spacing,
            nyquist_plane=bool(self._gops.Freq.nyquist_plane),
            fft_backend=self._sim_data.fft,
        )
        ratio = ell_ratio_field(
            grad,
            ell_axes=sd.pf_ell_axes,
            ell_ref=sd.pf_ell_ref,
        )
        return sd.set_pf_ell_ratio(ratio)

    def pff_rhs_builder(self, stress: Any, strain: Any, phi: Any) -> Any:
        """Build the PF RHS for the Picard/Newton tangent system (``stress`` / ``strain`` unused).

        ``b_pf = K_mass(d,H)·d - (a0(d) + s0(d,H))`` from ``phase_tangent_coeffs``, so a fixed point
        of ``K_mass·d - k0·∇²d = b_pf`` satisfies ``a0 + s0 - k0·∇²d = 0``; COUPLED branches add.
        With Duvaut–Lions viscosity the mass is ``max(K_raw + mu, floor)``, the RHS gains ``-mu (d -
        d_n)`` with ``d_n = damage_prev_full``, and ``min K_raw`` / floor hits reduce into
        ``_visc_scratch``.
        """
        if self._sim_data is None or self._dm is None:
            raise RuntimeError(
                "SimDataBridge.pff_rhs_builder: bridge not fully "
                "constructed; SimData and MaterialDomainManager required."
            )
        sd = self._sim_data
        visc, mu = sd.pf_viscosity
        d_prev_full = self._damage_prev_full
        scratch = self._visc_scratch
        if d_prev_full is None or scratch is None:
            raise RuntimeError(
                "SimDataBridge.pff_rhs_builder: bridge field-stage not complete "
                "(damage_prev_full / viscous scratch missing)."
            )
        # Proximal anchor: the pinned load-step-start state, or ``phi`` (the current iterate).
        if visc and self._visc_anchor_iterate:
            d_prev_full = phi
        if visc:
            scratch[0] = _K_RAW_MIN_INIT
            scratch[1] = 0.0
            self._visc_rhs_reduced = True
        sd.b_pf.fill(0.0)
        for domain in self._dm.domains:
            if not (domain.phys_flags & PHYS_PFF):
                continue
            # Composite PF hangs off the domain; ``self._materials`` holds a descriptor there.
            cm = getattr(domain, "composite_pf", None) or self._materials[domain.mat_id]
            coh = sd._pf_cohesive_for(domain)
            if coh is not None:
                self._compute_b_pf_domain_smeared(
                    domain.voxel_indices,
                    cm.PF_Spall,
                    coh.gc_scale,
                    coh.a1,
                    coh.drive_derivative,
                    coh.phase_mass_reduced,
                    sd._pf_cohesive_kappa(coh),
                    phi,
                    sd,
                    visc,
                    mu,
                    d_prev_full,
                    scratch,
                )
                continue
            # (floored, raw) tangent pair per branch; the raw twin is unused off the viscous path.
            tang_fns = []
            if getattr(cm, "has_asb", False):
                tang_fns.append(self._pf_tang_pair(cm.PF_ASB, visc))
            if getattr(cm, "has_spall", False):
                tang_fns.append(self._pf_tang_pair(cm.PF_Spall, visc))
            if not tang_fns:
                raise ValueError(
                    "SimDataBridge.pff_rhs_builder: PFF-flagged material "
                    f"id={domain.mat_id} exposes neither PF_Spall nor "
                    "PF_ASB. Check the source MaterialConfig.PF_model."
                )
            # The proximal ``mu (d - d_n)`` belongs to the damage field: first branch only.
            for branch, (tang_fn, raw_fn) in enumerate(tang_fns):
                mu_branch = mu if branch == 0 else 0.0
                floor_branch = float(tang_fn.__self__.k_mass_floor)
                self._compute_b_pf_domain(
                    domain.voxel_indices,
                    tang_fn,
                    phi,
                    sd,
                    visc,
                    mu_branch,
                    raw_fn,
                    d_prev_full,
                    scratch,
                    floor_branch,
                )
        return sd.b_pf

    @ti.kernel
    def _reduce_pf_local_energy_domain(
        self,
        idx_list: ti.template(),
        pf: ti.template(),
        phi: ti.template(),
        sim_data: ti.template(),
        visc: ti.template(),
        mu: float,
        ratio_on: ti.template(),
        ratio: ti.template(),
        out: ti.template(),
        slot: ti.i32,
    ):
        """``out[slot] += Σ_I [E_loc(phi_I) - ½ K_mass(d_build) phi_I²]`` over one PFF domain.

        ``K_mass`` is the last built operator's mass at the build-point damage (viscous under
        ``visc``), so adding ``½ <phi, A phi>`` yields the channel energy ``E_loc + ½ <phi, K_grad
        phi>``. Atomic float sum.
        """
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            d = phi[I]
            d_build = sim_data._read_damage_at(I)
            H = sim_data._read_history_at(I)
            e = pf.local_energy_density(d, H, sim_data._pf_ratio_at(I))
            K_mass = 0.0
            if ti.static(visc):
                K_mass, _a0, _k0, _s0 = pf.phase_tangent_coeffs_visc(
                    d_build, H, mu, sim_data._pf_ratio_at(I)
                )
            else:
                K_mass, _a0, _k0, _s0 = pf.phase_tangent_coeffs(
                    d_build, H, sim_data._pf_ratio_at(I)
                )
            out[slot] += e - 0.5 * K_mass * d * d

    @ti.kernel
    def _reduce_pf_local_energy_domain_smeared(
        self,
        idx_list: ti.template(),
        pf: ti.template(),
        gc_scale: ti.template(),
        a1: ti.template(),
        drive_derivative: ti.template(),
        phase_mass_anchor: ti.template(),
        reduced: ti.template(),
        kappa_G: float,
        phi: ti.template(),
        sim_data: ti.template(),
        visc: ti.template(),
        mu: float,
        out: ti.template(),
        slot: ti.i32,
    ):
        """Smeared twin of :meth:`_reduce_pf_local_energy_domain` (per-boxel ``gc_scale``, ``a1``).

        ``kappa_G`` is the interface residual ``kappa/beta``, never the bulk ``pf.Params.kappa``.
        """
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            d = phi[I]
            d_build = sim_data._read_damage_at(I)
            H = sim_data._read_history_at(I)
            e = pf.local_energy_density_local(
                d, H, gc_scale[k], a1[k], kappa_G, sim_data._pf_ratio_at(I)
            )
            K_mass = 0.0
            if ti.static(reduced):
                feedback = pf.cohesive_phase_feedback(
                    d_build, a1[k], kappa_G, drive_derivative[k], sim_data._pf_ratio_at(I)
                )
                delta = d - phase_mass_anchor[k]
                e += 0.5 * feedback * delta * delta
                if ti.static(visc):
                    K_mass, _a0, _k0, _s0 = pf.phase_tangent_coeffs_local_reduced_visc(
                        d_build,
                        H,
                        gc_scale[k],
                        a1[k],
                        kappa_G,
                        drive_derivative[k],
                        mu,
                        sim_data._pf_ratio_at(I),
                    )
                else:
                    K_mass, _a0, _k0, _s0 = pf.phase_tangent_coeffs_local_reduced(
                        d_build,
                        H,
                        gc_scale[k],
                        a1[k],
                        kappa_G,
                        drive_derivative[k],
                        sim_data._pf_ratio_at(I),
                    )
            elif ti.static(visc):
                K_mass, _a0, _k0, _s0 = pf.phase_tangent_coeffs_local_visc(
                    d_build, H, gc_scale[k], a1[k], kappa_G, mu, sim_data._pf_ratio_at(I)
                )
            else:
                K_mass, _a0, _k0, _s0 = pf.phase_tangent_coeffs_local(
                    d_build, H, gc_scale[k], a1[k], kappa_G, sim_data._pf_ratio_at(I)
                )
            out[slot] += e - 0.5 * K_mass * d * d

    def pff_local_energy_provider(
        self, stress: Any, strain: Any, phi: Any, out: Any, slot: int
    ) -> None:
        """Add channel 0's local energy minus its frozen quadratic mass into ``out[slot]``.

        Same dispatch as :meth:`pff_rhs_builder`, so ``value + ½ <phi, A phi>`` is the channel
        energy of the assembled operator. The caller zeroes ``out``; ``stress`` / ``strain`` are
        unused.
        """
        if self._sim_data is None or self._dm is None:
            raise RuntimeError(
                "SimDataBridge.pff_local_energy_provider: bridge not fully constructed."
            )
        sd = self._sim_data
        visc, mu = sd.pf_viscosity
        slot = int(slot)
        ratio_on = sd.pf_ell_ratio is not None
        # Template slot needs some field; ``phi`` is inert when ``ratio_on`` is False.
        ratio_field = sd.pf_ell_ratio if ratio_on else phi
        for domain in self._dm.domains:
            if not (domain.phys_flags & PHYS_PFF):
                continue
            cm = getattr(domain, "composite_pf", None) or self._materials[domain.mat_id]
            coh = sd._pf_cohesive_for(domain)
            if coh is not None:
                self._reduce_pf_local_energy_domain_smeared(
                    domain.voxel_indices,
                    cm.PF_Spall,
                    coh.gc_scale,
                    coh.a1,
                    coh.drive_derivative,
                    coh.phase_mass_anchor,
                    coh.phase_mass_reduced,
                    sd._pf_cohesive_kappa(coh),
                    phi,
                    sd,
                    visc,
                    mu,
                    out,
                    slot,
                )
                continue
            branches = []
            if getattr(cm, "has_asb", False):
                branches.append(cm.PF_ASB)
            if getattr(cm, "has_spall", False):
                branches.append(cm.PF_Spall)
            for branch, pf in enumerate(branches):
                mu_branch = mu if branch == 0 else 0.0
                self._reduce_pf_local_energy_domain(
                    domain.voxel_indices,
                    pf,
                    phi,
                    sd,
                    visc,
                    mu_branch,
                    ratio_on,
                    ratio_field,
                    out,
                    slot,
                )

    @ti.kernel
    def _pf_local_energy_domain(
        self,
        idx_list: ti.template(),
        pf: ti.template(),
        phi: ti.template(),
        sim_data: ti.template(),
        ratio_on: ti.template(),
        ratio: ti.template(),
        loss: ti.template(),
    ):
        """``loss += sum_I E_loc(phi_I)`` of one branch over one PFF domain (hom / anisotropic-ell)."""
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            d = phi[I]
            H = sim_data._read_history_at(I)
            e = pf.local_energy_density(d, H, sim_data._pf_ratio_at(I))
            loss[None] += e

    @ti.kernel
    def _pf_local_energy_domain_smeared(
        self,
        idx_list: ti.template(),
        pf: ti.template(),
        gc_scale: ti.template(),
        a1: ti.template(),
        drive_derivative: ti.template(),
        phase_mass_anchor: ti.template(),
        reduced: ti.template(),
        kappa_G: float,
        phi: ti.template(),
        sim_data: ti.template(),
        loss: ti.template(),
    ):
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            d = phi[I]
            ratio = sim_data._pf_ratio_at(I)
            e = pf.local_energy_density_local(
                d, sim_data._read_history_at(I), gc_scale[k], a1[k], kappa_G, ratio
            )
            if ti.static(reduced):
                feedback = pf.cohesive_phase_feedback(
                    phase_mass_anchor[k], a1[k], kappa_G, drive_derivative[k], ratio
                )
                delta = d - phase_mass_anchor[k]
                e += 0.5 * feedback * delta * delta
            loss[None] += e

    @ti.kernel
    def _pf_local_gradient_domain(
        self,
        idx_list: ti.template(),
        pf_tang_fn: ti.template(),
        phi: ti.template(),
        sim_data: ti.template(),
        ratio_on: ti.template(),
        ratio: ti.template(),
        g: ti.template(),
    ):
        """``g[I] += a0(phi_I) (/ r) + s0(phi_I)`` of one branch over one PFF domain."""
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            d = phi[I]
            H = sim_data._read_history_at(I)
            _K, a0, _k0, s0 = sim_data._tangent_at(pf_tang_fn, d, H, I)
            g[I] += a0 + s0

    @ti.kernel
    def _pf_local_gradient_domain_smeared(
        self,
        idx_list: ti.template(),
        pf: ti.template(),
        gc_scale: ti.template(),
        a1: ti.template(),
        drive_derivative: ti.template(),
        phase_mass_anchor: ti.template(),
        reduced: ti.template(),
        kappa_G: float,
        phi: ti.template(),
        sim_data: ti.template(),
        g: ti.template(),
    ):
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            a0, _k0, s0 = pf.phase_coeffs_local(
                phi[I],
                sim_data._read_history_at(I),
                gc_scale[k],
                a1[k],
                kappa_G,
                sim_data._pf_ratio_at(I),
            )
            g[I] += a0 + s0
            if ti.static(reduced):
                feedback = pf.cohesive_phase_feedback(
                    phase_mass_anchor[k],
                    a1[k],
                    kappa_G,
                    drive_derivative[k],
                    sim_data._pf_ratio_at(I),
                )
                g[I] += feedback * (phi[I] - phase_mass_anchor[k])

    @ti.kernel
    def _half_dot_add(self, loss: ti.template(), a: ti.template(), b: ti.template()):
        for I in ti.grouped(a):
            loss[None] += 0.5 * a[I] * b[I]

    def _ensure_minimiser_scratch(self, phi: Any) -> None:
        if self._min_scratch is not None:
            return
        f = ti.field(dtype=phi.dtype)
        builder = ti.FieldsBuilder()
        builder.dense(ti.axes(*range(len(phi.shape))), tuple(int(v) for v in phi.shape)).place(f)
        builder.finalize()
        self._min_scratch = f

    def pff_apply_gradient_operator(self, y: Any, x: Any) -> None:
        """``y = K_grad x`` exactly: the LHS dispatchers with the tangent mass scaled to 0 (frozen
        ``r(x)``).
        """
        sd = self._sim_data
        assert sd is not None and self._dm is not None
        counter = getattr(self, "_poc_phase_operator_counter", None)
        if counter is not None:
            counter["count"] += 1
        self._anderson_work["phase_operator_applications"] += 1
        sd.set_pf_mass_scale(0.0)
        try:
            if self._min_tags is None:  # the assembly dispatch is fixed for the run
                self._min_tags = sorted(self._pf_assembly_tags())
            for tag in self._min_tags:
                (sd.PF_LHS_Hom if tag == "hom" else sd.PF_LHS_Het)(x)
            self._copy_scalar_field(y, sd.Ap_pf)
        finally:
            sd.set_pf_mass_scale(1.0)

    def _pf_walk_branches(self):
        """``(domain, cm, coh, [pf carriers], ratio_on)`` per PFF domain, cached at first use."""
        if self._min_walk is None:
            sd = self._sim_data
            assert sd is not None and self._dm is not None
            ratio_on = sd.pf_ell_ratio is not None
            walk = []
            for domain in self._dm.domains:
                if not (domain.phys_flags & PHYS_PFF):
                    continue
                cm = getattr(domain, "composite_pf", None) or self._materials[domain.mat_id]
                coh = sd._pf_cohesive_for(domain)
                branches = []
                if coh is None:
                    if getattr(cm, "has_asb", False):
                        branches.append(cm.PF_ASB)
                    if getattr(cm, "has_spall", False):
                        branches.append(cm.PF_Spall)
                walk.append((domain, cm, coh, branches, ratio_on))
            self._min_walk = walk
        return self._min_walk

    def pff_minimiser_prepare(self, stress: Any, strain: Any, phi: Any) -> None:
        """Refresh the anisotropic-ell ratio ``r(x)`` once per frozen subproblem; no-op for scalar
        ell.
        """
        self._last_pf_ell_ratio_stats = self.refresh_pf_ell_ratio(phi)

    def pff_minimiser_energy(self) -> None:
        """``loss[None] += E_0(phi) = sum E_loc + 1/2 <phi, K_grad phi>`` at the live ``phi``."""
        sd = self._sim_data
        phi, loss = self._min_phi, self._min_loss
        assert sd is not None and phi is not None and loss is not None
        self._ensure_minimiser_scratch(phi)
        ratio_field = sd.pf_ell_ratio if sd.pf_ell_ratio is not None else phi
        for domain, cm, coh, branches, ratio_on in self._pf_walk_branches():
            if coh is not None:
                self._pf_local_energy_domain_smeared(
                    domain.voxel_indices,
                    cm.PF_Spall,
                    coh.gc_scale,
                    coh.a1,
                    coh.drive_derivative,
                    coh.phase_mass_anchor,
                    coh.phase_mass_reduced,
                    sd._pf_cohesive_kappa(coh),
                    phi,
                    sd,
                    loss,
                )
                continue
            for pf in branches:
                self._pf_local_energy_domain(
                    domain.voxel_indices, pf, phi, sd, ratio_on, ratio_field, loss
                )
        self.pff_apply_gradient_operator(self._min_scratch, phi)
        self._half_dot_add(loss, phi, self._min_scratch)

    def pff_minimiser_gradient(self) -> None:
        """``g = R_0(phi) = a0 + s0 + K_grad phi`` at the live ``phi`` (0 off the PFF set)."""
        sd = self._sim_data
        phi, g = self._min_phi, self._min_g
        assert sd is not None and phi is not None and g is not None
        self.pff_apply_gradient_operator(g, phi)
        ratio_field = sd.pf_ell_ratio if sd.pf_ell_ratio is not None else phi
        for domain, cm, coh, branches, ratio_on in self._pf_walk_branches():
            if coh is not None:
                self._pf_local_gradient_domain_smeared(
                    domain.voxel_indices,
                    cm.PF_Spall,
                    coh.gc_scale,
                    coh.a1,
                    coh.drive_derivative,
                    coh.phase_mass_anchor,
                    coh.phase_mass_reduced,
                    sd._pf_cohesive_kappa(coh),
                    phi,
                    sd,
                    g,
                )
                continue
            for pf in branches:
                self._pf_local_gradient_domain(
                    domain.voxel_indices, pf.phase_tangent_coeffs, phi, sd, ratio_on, ratio_field, g
                )

    def bind_energy_minimiser(self, pff_subsolver: Any, solver_obj: Any) -> None:
        """Wire channel 0's energy/gradient closures into an ``lbfgs_b`` sub-solver (before any
        stagger).

        On x slabs this is a collective. The energy closure then gives this rank's share, the
        voxels of its slab, and the solver sums the shares.
        """
        if self._damage_full is None:
            raise RuntimeError(
                "SimDataBridge.bind_energy_minimiser: bridge field-stage incomplete."
            )
        self._min_phi = self._damage_full

        def place() -> None:
            self._min_g = solver_obj.build_field("g")
            solver_obj.place_fields(self._min_g)
            # the loss in the adapter's backend-aware reduction dtype (no f64 on Metal)
            self._min_loss = ti.field(dtype=solver_obj._reduce_dtype, name="pff_minimiser_loss")
            solver_obj.builder.place(self._min_loss)
            solver_obj.finalize()

        if self._slab is None:
            place()
        else:
            self._slab.build("the energy minimiser", place)
            # Here and not at the first evaluation, where a rank without room would fail alone.
            self._slab.build(
                "the scratch of the energy minimiser",
                lambda: self._ensure_minimiser_scratch(self._damage_full),
            )
        self._min_walk = None
        self._min_tags = None
        pff_subsolver.set_energy_minimiser(
            self.pff_minimiser_energy,
            self.pff_minimiser_gradient,
            self._min_g,
            self._min_loss,
            prepare_fn=self.pff_minimiser_prepare,
        )
        pff_subsolver.set_residual_scale_provider(self.pff_residual_scale_provider)
        pff_subsolver.set_sync_fn(self.gather_damage_from_full)

    def pff_proximal_term_provider(self) -> tuple[float, Any]:
        """``(mu, anchor)`` of channel 0's proximal term; ``anchor`` only under ``step_start``."""
        if self._sim_data is None or self._viscosity_cfg is None:
            return 0.0, None
        _visc, mu = self._sim_data.pf_viscosity
        return float(mu), (None if self._visc_anchor_iterate else self._damage_prev_full)

    @staticmethod
    def _pf_tang_pair(pf: Any, visc: bool) -> tuple[Any, Any]:
        """``(tangent fn, raw twin)`` of a ``UniPF_Frac`` carrier; twin inert without viscosity."""
        if visc:
            return pf.phase_tangent_coeffs_visc, pf.phase_tangent_coeffs_raw
        return pf.phase_tangent_coeffs, pf.phase_tangent_coeffs

    def _install_mech_lhs_adapter(self) -> None:
        """Replace ``sd.Mech_LHS`` with a tisolvers ``(y, x)`` adapter (original kept as
        ``_legacy_mech_lhs``).
        """
        import torch

        sd = self._sim_data
        assert sd is not None
        if hasattr(sd, "_legacy_mech_lhs"):
            return
        sd._legacy_mech_lhs = sd.Mech_LHS

        # Torch inbox for ``x``: legacy kernels need an ``element_dim=2`` ``(*dims, 3, 3)`` ndarray.
        # On x slabs the operator reads the field itself.
        sd._lhs_x_torch = torch.zeros_like(sd.res1) if self._slab is None else None

        # Weak capture avoids a bridge -> sd -> adapter -> bridge cycle; a dead bridge raises.
        import weakref

        bridge_ref = weakref.ref(self)

        def _adapter(y, x):
            bridge = bridge_ref()
            if bridge is None:
                raise RuntimeError(
                    "SimDataBridge mech_lhs adapter invoked after the bridge "
                    "was garbage-collected. This indicates a lifecycle bug: "
                    "the SimData instance outlived its owning bridge."
                )
            return bridge._mech_lhs_adapter(y, x)

        sd.Mech_LHS = _adapter

    def _mech_lhs_adapter(self, y, x) -> None:
        """``y = A x`` via the torch inbox, the legacy ``Mech_LHS`` and ``sd.res1``."""
        sd = self._sim_data
        assert sd is not None
        if getattr(sd, "_field_fft_enabled", False):
            sd.mech_lhs_fields(y, x)
            return
        _copy_field_to_torch_kernel(sd._lhs_x_torch, x)
        sd._legacy_mech_lhs(sd._lhs_x_torch)
        _copy_torch_to_field_kernel(y, sd.res1)

    def _iter_pff_domains(self):
        """Yield domains that own PFF voxels (their compact index lists bound every
        scatter/gather).
        """
        assert self._dm is not None
        for domain in self._dm.domains:
            if domain.phys_flags & PHYS_PFF:
                yield domain

    def _pff_lattice_is_sparse(self) -> bool:
        """Return ``True`` when non-PFF voxels must be cleared explicitly."""
        assert self._dm is not None
        if self._dm.pff_dof_map is None:
            return True
        nx, ny, nz = self._voxel_dims
        return self._dm.pff_dof_map.ndof < int(nx) * int(ny) * int(nz)

    def _scatter_damage_to_full(self) -> None:
        """Populate ``damage_full`` from compact ``SimData.damage``; non-PFF voxels stay 0."""
        assert self._damage_full is not None
        if self._dm.pff_dof_map is None:
            self._damage_full.fill(0.0)
            return
        if self._pff_lattice_is_sparse():
            self._damage_full.fill(0.0)
        for domain in self._iter_pff_domains():
            self._scatter_damage_to_full_domain(domain.voxel_indices)

    @ti.kernel
    def _scatter_damage_to_full_domain(self, idx_list: ti.template()):
        for k in range(idx_list.shape[0]):
            I = self._sim_data._unflatten(idx_list[k])
            dof = self._dm.pff_dof_map.voxel_to_dof[I]
            self._damage_full[I] = self._sim_data.damage[dof]

    def _gather_damage_from_full(self) -> None:
        """Copy ``damage_full`` back to compact ``SimData.damage`` (needs ``pff_dof_map``)."""
        if self._dm.pff_dof_map is None:
            return
        for domain in self._iter_pff_domains():
            self._gather_damage_from_full_domain(domain.voxel_indices)

    @ti.kernel
    def _gather_damage_from_full_domain(self, idx_list: ti.template()):
        """Per-domain gather ``SimData.damage[dof] = damage_full[I]`` (no atomics: dof map is a
        bijection).
        """
        for k in range(idx_list.shape[0]):
            I = self._sim_data._unflatten(idx_list[k])
            dof = self._dm.pff_dof_map.voxel_to_dof[I]
            self._sim_data.damage[dof] = self._damage_full[I]

    def gather_damage_from_full(self) -> None:
        """Gather the sub-solver's ``damage_full`` into ``SimData.damage`` after each PF solve."""
        if self._sim_data is None or self._dm is None or self._damage_full is None:
            raise RuntimeError(
                "SimDataBridge.gather_damage_from_full: bridge not fully "
                "constructed; SimData / MaterialDomainManager / damage_full "
                "are required."
            )
        if self._dm.pff_dof_map is None:
            raise RuntimeError(
                "SimDataBridge.gather_damage_from_full: pff_dof_map is "
                "None; gather is only meaningful for damage-enabled bridges "
                "with at least one PFF-flagged voxel."
            )
        self._gather_damage_from_full()

    def _seed_phi_floor(self, floor: float) -> None:
        for domain in self._iter_pff_domains():
            self._seed_phi_floor_domain(domain.voxel_indices, floor)

    def lock_cohesive_a1_where_damaged(self) -> int:
        """Lock ``a1`` on cohesive planes carrying the seed damage; returns records visited.

        Call right after ``initial_damage``, never after the FISTA floor (a floor is not a crack).
        """
        if self._dm is None or self._sim_data is None:
            return 0
        dof_map = self._dm.pff_dof_map
        if dof_map is None or int(dof_map.ndof) == 0:
            return 0
        # One-off host pass: record k -> C-order flat voxel -> PFF dof -> damage.
        voxel_to_dof = dof_map.voxel_to_dof.to_numpy().astype(np.int64).reshape(-1)
        damage = self._sim_data.damage.to_numpy()
        n_records = 0
        for domain in self._dm.domains:
            for attr in ("composite_cohesive", "yarn_cohesive"):
                coh = getattr(domain, attr, None)
                if coh is None:
                    continue
                dofs = voxel_to_dof[domain.voxel_indices.to_numpy().astype(np.int64)]
                seeded = np.zeros(dofs.shape, dtype=bool)
                has_dof = dofs >= 0
                seeded[has_dof] = damage[dofs[has_dof]] > 0.0
                if seeded.any():
                    locked = coh.a1_locked.to_numpy()
                    locked[seeded] = 1
                    coh.a1_locked.from_numpy(locked.astype(np.int32, copy=False))
                    coh.a1_locked_accepted.from_numpy(locked.astype(np.int32, copy=False))
                    coh.a1_accepted.copy_from(coh.a1)
                n_records += 1
        return n_records

    @ti.kernel
    def _seed_phi_floor_domain(self, idx_list: ti.template(), floor: float):
        """``damage_full[I] = max(damage_full[I], floor)`` on PFF voxels.

        An all-zero seed makes FISTA's power-iteration Lipschitz estimate 0 and its step explode.
        """
        for k in range(idx_list.shape[0]):
            I = self._sim_data._unflatten(idx_list[k])
            self._damage_full[I] = ti.max(self._damage_full[I], floor)

    @property
    def damage_channels(self) -> list[Any]:
        """Every damage channel: the primary full-lattice field first, then the fiber planes."""
        from tifft.Sim_managers.wiring.damage_channels import PrimaryDamageChannel

        channels: list[Any] = []
        if self._damage_enabled and self._dm is not None and self._dm.pff_dof_map is not None:
            channels.append(PrimaryDamageChannel(self))
        channels.extend(self._fiber_channels)
        return channels

    @property
    def has_secondary_damage_channels(self) -> bool:
        return bool(self._fiber_channels)

    def configure_secondary_damage_solvers(self, damage_cfg: Any) -> int:
        """Build one bounded solver per fiber channel; returns the number configured."""
        for channel in self._fiber_channels:
            channel.configure_solver(damage_cfg, self._ti_type)
        return len(self._fiber_channels)

    @property
    def viscosity_enabled(self) -> bool:
        return self._viscosity_cfg is not None

    def configure_viscosity(self, damage_cfg: Any) -> None:
        """Bind each channel's Duvaut-Lions kernels from ``damage_cfg.viscosity`` (``None``: no-op).

        Fiber channels must already be configured with the same block (kernels cannot be
        re-specialised).
        """
        visc_cfg = getattr(damage_cfg, "viscosity", None)
        if visc_cfg is None:
            return
        if self._sim_data is None:
            raise RuntimeError(
                "SimDataBridge.configure_viscosity: bridge not fully constructed; SimData required."
            )
        for channel in self._fiber_channels:
            if not getattr(channel, "viscosity_enabled", False):
                raise RuntimeError(
                    "SimDataBridge.configure_viscosity: fiber channel "
                    f"{channel.name!r} was not configured with the viscosity block; "
                    "call configure_secondary_damage_solvers(damage_cfg) with the "
                    "same DamageSolverConfig first."
                )
        self._viscosity_cfg = visc_cfg
        self._visc_dt = None
        self._visc_dt_ref = None
        self._visc_mu_primary = 0.0
        self._visc_tau_auto = isinstance(visc_cfg.tau, str)
        self._visc_tau_margin = float(getattr(visc_cfg, "tau_auto_margin", 0.5))
        self._visc_anchor_iterate = (
            str(getattr(visc_cfg, "anchor", "step_start")) == "previous_iterate"
        )
        # Geometric part of the auto-tau threshold: ``2 (xi - 1)`` over channel 0's carriers.
        geo = 0.0
        for domain in self._dm.domains if self._dm is not None else ():
            if not (domain.phys_flags & PHYS_PFF):
                continue
            cm = self._sim_data._pf_carrier_for(domain)
            for flag, name in (("has_spall", "PF_Spall"), ("has_asb", "PF_ASB")):
                if getattr(cm, flag, False):
                    geo = max(geo, 2.0 * (float(getattr(cm, name).Params.xi) - 1.0))
        self._visc_tau_geo_primary = geo
        self._visc_tau_primary = (
            geo + self._visc_tau_margin if self._visc_tau_auto else float(visc_cfg.tau)
        )
        self._visc_a0_primary = None
        self._visc_rhs_reduced = False
        self._sim_data.set_pf_viscosity(True, 0.0)

    def configure_tangent_floor(self, damage_cfg: Any) -> dict[str, float]:
        """Set each channel's tangent-mass floor ``value * a0_c``; returns floors keyed by channel.

        Folded into the kernels at first compilation, so call before any stagger.
        """
        value = getattr(damage_cfg, "tangent_floor_over_a0", None)
        if value is None:
            return {}
        if self._sim_data is None or self._dm is None:
            raise RuntimeError(
                "SimDataBridge.configure_tangent_floor: bridge not fully constructed."
            )
        value = float(value)
        out: dict[str, float] = {}
        a0_0 = float(self._sim_data.compute_pf_residual_scale())
        seen: set[int] = set()
        for domain in self._dm.domains:
            if not (domain.phys_flags & PHYS_PFF):
                continue
            cm = getattr(domain, "composite_pf", None) or self._materials[domain.mat_id]
            for name in ("PF_Spall", "PF_ASB"):
                pf = getattr(cm, name, None)
                if pf is None or id(pf) in seen:
                    continue
                seen.add(id(pf))
                pf.set_tangent_mass_floor(value * a0_0)
        out["primary"] = value * a0_0
        for channel in self._fiber_channels:
            floor_c = value * float(channel.residual_scale)
            channel.record.pf.set_tangent_mass_floor(floor_c)
            out[str(channel.name)] = floor_c
        return out

    def set_viscosity_path_arclength(self, L: float) -> None:
        """``L_path = sum_i |dE_i|_F`` of the whole load path, set by the driver."""
        L_f = float(L)
        if not math.isfinite(L_f) or L_f <= 0.0:
            raise ValueError(
                f"SimDataBridge.set_viscosity_path_arclength: L must be finite and > 0, got {L!r}."
            )
        self._visc_L_path = L_f

    def set_viscous_substep_fraction(self, h: float) -> None:
        """Substep fraction ``h`` of the nominal increment (default 1)."""
        h_f = float(h)
        if not math.isfinite(h_f) or h_f <= 0.0:
            raise ValueError(
                f"SimDataBridge.set_viscous_substep_fraction: h must be finite and > 0, got {h!r}."
            )
        self._visc_h = h_f

    def set_viscous_load_step(self, increment: Any) -> dict[str, float]:
        """Set the pseudo-time and proximal coefficients of the load (sub)step about to run.

        ``mu_c = tau a0_c dt_ref / dt``. ``path_arclength``: ``dt = |dE|_F / L_path`` (``dE`` the
        actual sub-increment), ``dt_ref = |dE_ref|_F / L_path`` (``dE / h`` or
        ``cfg.reference_increment``); ``unit_step``: ``dt = h``, ``dt_ref = 1``.
        see lesson L238 (``tau a0 / dt`` inflated mu by ``1/dt``)
        """
        cfg = self._viscosity_cfg
        if cfg is None:
            return {}
        if self._sim_data is None:
            raise RuntimeError(
                "SimDataBridge.set_viscous_load_step: bridge not fully constructed; "
                "SimData required."
            )
        h = float(self._visc_h)
        if str(cfg.time_scale) == "path_arclength":
            if self._visc_L_path is None:
                raise RuntimeError(
                    "SimDataBridge.set_viscous_load_step: time_scale='path_arclength' "
                    "needs the load path's arc length; call "
                    "set_viscosity_path_arclength(sum_i |dE_i|_F) from the driver "
                    "(UnifiedSimManager derives it from the YAML loading schedule; a "
                    "custom loading_fn cannot be pre-integrated) or use "
                    "time_scale='unit_step'."
                )
            inc = np.asarray(increment, dtype=np.float64)
            inc_norm = float(np.sqrt(np.sum(inc * inc)))
            dt = inc_norm / self._visc_L_path
            ref_norm = getattr(cfg, "reference_increment", None)
            ref_norm = float(ref_norm) if ref_norm is not None else inc_norm / h
            dt_ref = ref_norm / self._visc_L_path
        else:
            dt = h
            dt_ref = 1.0
        if not math.isfinite(dt) or dt <= 0.0:
            raise RuntimeError(
                "SimDataBridge.set_viscous_load_step: pseudo-time dt must be finite and "
                f"> 0, got {dt!r} (time_scale={cfg.time_scale!r}, h={h!r}, "
                f"L_path={self._visc_L_path!r}; a zero increment has no arc length)."
            )
        if not math.isfinite(dt_ref) or dt_ref <= 0.0:
            raise RuntimeError(
                "SimDataBridge.set_viscous_load_step: reference pseudo-time dt_ref must "
                f"be finite and > 0, got {dt_ref!r} (time_scale={cfg.time_scale!r}, "
                f"reference_increment={getattr(cfg, 'reference_increment', None)!r}, "
                f"L_path={self._visc_L_path!r})."
            )
        # Effective tau: fixed, or the auto value refreshed per stagger in pff_operator_builder.
        tau = float(self._visc_tau_primary)
        # Generation-aware scale, so a rejected candidate's cached mode-mix value is never used.
        a0 = float(self.pff_residual_scale_provider(None, None, None))
        mu_0 = tau * a0 * dt_ref / dt
        self._visc_dt = dt
        self._visc_dt_ref = dt_ref
        self._visc_a0_primary = a0
        self._visc_mu_primary = mu_0
        self._visc_rhs_reduced = False
        self._sim_data.set_pf_viscosity(True, mu_0)
        out: dict[str, float] = {"dt": dt, "dt_ref": dt_ref, "mu_primary": mu_0}
        for channel in self._fiber_channels:
            # each channel carries its own effective tau (fixed or auto)
            channel.set_viscous_dt(dt, dt_ref)
            out[f"mu_{channel.name}"] = float(channel.viscous_mu)
        return out

    def _refresh_auto_tau_primary(self) -> None:
        """``tau_0 = max(tau_geo, -min K_raw / a0) + margin`` from the last reduction (``tau =
        'auto'``).
        """
        if self._visc_dt is None or self._visc_dt_ref is None or self._visc_a0_primary is None:
            return  # no load step yet: nothing to scale
        measured = 0.0
        scratch = self._visc_scratch
        if self._visc_rhs_reduced and scratch is not None:
            k_raw_min = float(scratch[0])
            if k_raw_min < _K_RAW_MIN_INIT:
                measured = -k_raw_min / float(self._visc_a0_primary)
        self._visc_tau_primary = max(self._visc_tau_geo_primary, measured) + self._visc_tau_margin
        self._visc_mu_primary = (
            self._visc_tau_primary
            * float(self._visc_a0_primary)
            * float(self._visc_dt_ref)
            / float(self._visc_dt)
        )
        assert self._sim_data is not None
        self._sim_data.set_pf_viscosity(True, self._visc_mu_primary)

    def pff_viscosity_diagnostics(self) -> dict[str, Any] | None:
        """Per-stagger viscous record of every channel (``None`` when off)."""
        cfg = self._viscosity_cfg
        if cfg is None:
            return None
        scratch = self._visc_scratch
        k_raw_min_over_a0: float | None = None
        floor_hits = 0
        if self._visc_rhs_reduced and scratch is not None and self._visc_a0_primary:
            sc = scratch.to_numpy()  # one transfer for both scalars
            k_raw_min = float(sc[0])
            if k_raw_min < _K_RAW_MIN_INIT:
                k_raw_min_over_a0 = k_raw_min / float(self._visc_a0_primary)
            floor_hits = round(float(sc[1]))
        out: dict[str, Any] = {
            "primary": {
                "visc_mu": float(self._visc_mu_primary),
                "tau": float(self._visc_tau_primary),
                "tau_auto": bool(self._visc_tau_auto),
                "anchor": "previous_iterate" if self._visc_anchor_iterate else "step_start",
                "k_mass_raw_min_over_a0": k_raw_min_over_a0,
                "floor_hits": floor_hits,
            }
        }
        for channel in self._fiber_channels:
            out[str(channel.name)] = channel.viscosity_diagnostics
        out["dt"] = self._visc_dt
        out["dt_ref"] = self._visc_dt_ref
        return out

    @ti.kernel
    def _reduce_relaxation_primary(self):
        """``(max|d - d_n|, sum (d - d_n)^2, sum d^2)`` of channel 0 into ``_visc_scratch[2:5]``"""
        self._visc_scratch[2] = 0.0
        self._visc_scratch[3] = 0.0
        self._visc_scratch[4] = 0.0
        for dof in range(self._damage_prev.shape[0]):
            a = self._sim_data.damage[dof]
            dl = a - self._damage_prev[dof]
            ti.atomic_max(self._visc_scratch[2], ti.abs(dl))
            self._visc_scratch[3] += dl * dl
            self._visc_scratch[4] += a * a

    def relaxation_increment(self) -> tuple[float, float, float]:
        """``(max_abs, relative_l2, kkt_over_a0)`` of ``d - d_n`` over all damage channels.

        ``kkt_over_a0 = max_c (mu_c / a0_c) max|d_c - d_c,n|`` bounds the rate-independent residual;
        ``max_abs`` alone only says the damped map stopped moving. see
        lesson L238
        """
        if self._sim_data is None or self._damage_prev is None or self._visc_scratch is None:
            raise RuntimeError(
                "SimDataBridge.relaxation_increment: bridge field-stage not complete; "
                "SimData / damage_prev / viscous scratch required."
            )
        self._reduce_relaxation_primary()
        r = self._visc_scratch.to_numpy()
        max_abs_primary = float(r[2])
        max_abs = max_abs_primary
        sum_sq_delta = float(r[3])
        sum_sq_after = float(r[4])
        kkt_over_a0 = 0.0
        if self._visc_a0_primary:
            kkt_over_a0 = (
                float(self._visc_mu_primary) / float(self._visc_a0_primary) * max_abs_primary
            )
        for channel in self._fiber_channels:
            c_max, c_delta, c_after = channel.relaxation_increment()
            max_abs = max(max_abs, float(c_max))
            sum_sq_delta += float(c_delta)
            sum_sq_after += float(c_after)
            a0_c = float(channel.residual_scale)
            if a0_c > 0.0:
                kkt_over_a0 = max(kkt_over_a0, float(channel.viscous_mu) / a0_c * float(c_max))
        relative_l2 = math.sqrt(sum_sq_delta) / max(math.sqrt(sum_sq_after), 1e-30)
        return max_abs, relative_l2, kkt_over_a0

    def solve_secondary_damage_channels(self, step_idx: int) -> dict[str, Any]:
        """Solve every fiber channel once after the primary field; returns the aggregate
        diagnostics.
        """
        out = {"max_abs": 0.0, "relative_l2": 0.0, "converged": True, "channels": {}}
        for channel in self._fiber_channels:
            diag = channel.solve(step_idx)
            out["channels"][channel.name] = diag
            out["max_abs"] = max(out["max_abs"], float(diag["max_abs"]))
            out["relative_l2"] = max(out["relative_l2"], float(diag["relative_l2"]))
            out["converged"] = bool(out["converged"] and diag["converged"])
        # Pair boxels' stored operators must follow the new fiber damage before the next mechanics.
        out["pair_domains_refreshed"] = self.refresh_composite_fiber_stiffness()
        return out

    def refresh_composite_fiber_stiffness(self, *, accepted_history: bool = False) -> int:
        """Rebuild the stiffness of fiber pair domains at the current damage; returns the count."""
        if self._dm is None:
            return 0
        from tifft.domains.composite_fiber_fields import (
            refresh_composite_fiber_stiffness,
        )

        n = 0
        for domain in self._dm.domains:
            rec = getattr(domain, "composite_fiber", None)
            if rec is not None:
                refresh_composite_fiber_stiffness(rec, accepted_history=accepted_history)
                n += 1
        return n

    @property
    def has_composite_fiber(self) -> bool:
        return self._dm is not None and any(
            getattr(d, "composite_fiber", None) is not None for d in self._dm.domains
        )

    def snapshot_damage_prev_for_load_step(self) -> None:
        """Pin ``phi_n`` / ``H_n`` (irreversibility lower bound) once per load step."""
        if self._sim_data is None:
            raise RuntimeError(
                "SimDataBridge.snapshot_damage_prev_for_load_step: "
                "bridge not fully constructed; SimData required."
            )
        if self._damage_prev is None or self._history_prev is None:
            raise RuntimeError(
                "SimDataBridge.snapshot_damage_prev_for_load_step: "
                "damage_prev/history_prev not allocated; bridge field-stage "
                "incomplete."
            )
        self._snapshot_damage_to_prev()
        for channel in self._fiber_channels:
            channel.record.snapshot_prev()
        self._irreversibility_snapshot_active = True

    def enforce_phi_floor_for_fista_call(self, floor: float = 1e-6) -> None:
        """Apply the FISTA seeding floor on every PFF voxel (see :meth:`_seed_phi_floor_domain`)."""
        if self._sim_data is None or self._dm is None or self._damage_full is None:
            raise RuntimeError(
                "SimDataBridge.enforce_phi_floor_for_fista_call: bridge not "
                "fully constructed; SimData / MaterialDomainManager / "
                "damage_full are required."
            )
        if self._dm.pff_dof_map is None:
            raise RuntimeError(
                "SimDataBridge.enforce_phi_floor_for_fista_call: "
                "pff_dof_map is None; FISTA seeding is only meaningful for "
                "damage-enabled "
                "bridges with at least one PFF-flagged voxel."
            )
        self._seed_phi_floor(float(floor))

    def seed_phi_for_first_stagger(self, floor: float = 1e-6) -> None:
        """Backward-compatible alias for ``enforce_phi_floor_for_fista_call``."""
        self.enforce_phi_floor_for_fista_call(floor)

    def _scatter_damage_prev_to_full(self) -> None:
        """Populate ``damage_prev_full`` from compact ``damage_prev`` (as
        :meth:`_scatter_damage_to_full`).
        """
        assert self._damage_prev_full is not None
        if self._dm.pff_dof_map is None:
            self._damage_prev_full.fill(0.0)
            return
        if self._pff_lattice_is_sparse():
            self._damage_prev_full.fill(0.0)
        for domain in self._iter_pff_domains():
            self._scatter_damage_prev_to_full_domain(domain.voxel_indices)

    @ti.kernel
    def _scatter_damage_prev_to_full_domain(self, idx_list: ti.template()):
        for k in range(idx_list.shape[0]):
            I = self._sim_data._unflatten(idx_list[k])
            dof = self._dm.pff_dof_map.voxel_to_dof[I]
            self._damage_prev_full[I] = self._damage_prev[dof]

    @ti.kernel
    def _snapshot_damage_to_prev(self):
        """Copy accepted ``damage`` / ``History`` into the pinned ``phi_n`` / ``H_n`` (compact
        DOFs).
        """
        # Compact size is floored to >= 1; a zero-PFF bridge's sentinel slot is never read.
        for dof in range(self._damage_prev.shape[0]):
            self._damage_prev[dof] = self._sim_data.damage[dof]
            self._history_prev[dof] = self._sim_data.History[dof]

    @ti.kernel
    def _copy_scalar_field(self, dst: ti.template(), src: ti.template()):
        """Element-wise copy between two scalar fields of the same shape."""
        for I in ti.grouped(src):
            dst[I] = src[I]

    def _reduce_pf_min_k_raw(self, phi: Any) -> None:
        """``_visc_scratch[0] = min_I K_raw`` over channel 0's carriers, without the RHS assembly.

        Slot 1 (floor hits) is left to the RHS build that follows, since it depends on ``mu``.
        """
        if self._sim_data is None or self._dm is None:
            raise RuntimeError(
                "SimDataBridge._reduce_pf_min_k_raw: bridge not fully "
                "constructed; SimData and MaterialDomainManager required."
            )
        sd = self._sim_data
        scratch = self._visc_scratch
        if scratch is None:
            raise RuntimeError(
                "SimDataBridge._reduce_pf_min_k_raw: bridge field-stage not complete "
                "(viscous scratch missing)."
            )
        scratch[0] = _K_RAW_MIN_INIT
        self._visc_rhs_reduced = True
        for domain in self._dm.domains:
            if not (domain.phys_flags & PHYS_PFF):
                continue
            cm = getattr(domain, "composite_pf", None) or self._materials[domain.mat_id]
            coh = sd._pf_cohesive_for(domain)
            if coh is not None:
                self._reduce_k_raw_domain_smeared(
                    domain.voxel_indices,
                    cm.PF_Spall,
                    coh.gc_scale,
                    coh.a1,
                    coh.drive_derivative,
                    coh.phase_mass_reduced,
                    sd._pf_cohesive_kappa(coh),
                    phi,
                    sd,
                    scratch,
                )
                continue
            raw_fns = []
            if getattr(cm, "has_asb", False):
                raw_fns.append(cm.PF_ASB.phase_tangent_coeffs_raw)
            if getattr(cm, "has_spall", False):
                raw_fns.append(cm.PF_Spall.phase_tangent_coeffs_raw)
            if not raw_fns:
                raise ValueError(
                    "SimDataBridge._reduce_pf_min_k_raw: PFF-flagged material "
                    f"id={domain.mat_id} exposes neither PF_Spall nor "
                    "PF_ASB. Check the source MaterialConfig.PF_model."
                )
            for raw_fn in raw_fns:
                self._reduce_k_raw_domain(domain.voxel_indices, phi, sd, raw_fn, scratch)

    @ti.kernel
    def _reduce_k_raw_domain(
        self,
        idx_list: ti.template(),
        phi: ti.template(),
        sim_data: ti.template(),
        pf_raw_fn: ti.template(),
        visc_scratch: ti.template(),
    ):
        """``min_I K_raw`` of one PFF branch into ``visc_scratch[0]``."""
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            d = phi[I]
            H = sim_data._read_history_at(I)
            K_raw, _a0, _k0, _s0 = sim_data._tangent_at(pf_raw_fn, d, H, I)
            ti.atomic_min(visc_scratch[0], K_raw)

    @ti.kernel
    def _reduce_k_raw_domain_smeared(
        self,
        idx_list: ti.template(),
        pf: ti.template(),
        gc_scale: ti.template(),
        a1: ti.template(),
        drive_derivative: ti.template(),
        reduced: ti.template(),
        kappa_G: float,
        phi: ti.template(),
        sim_data: ti.template(),
        visc_scratch: ti.template(),
    ):
        """Smeared-cohesive twin of :meth:`_reduce_k_raw_domain` (per-boxel coefficients)."""
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            d = phi[I]
            H = sim_data._read_history_at(I)
            K_raw = 0.0
            if ti.static(reduced):
                K_raw, _a0, _k0, _s0 = pf.phase_tangent_coeffs_local_reduced_raw(
                    d,
                    H,
                    gc_scale[k],
                    a1[k],
                    kappa_G,
                    drive_derivative[k],
                    sim_data._pf_ratio_at(I),
                )
            else:
                K_raw, _a0, _k0, _s0 = pf.phase_tangent_coeffs_local_raw(
                    d, H, gc_scale[k], a1[k], kappa_G, sim_data._pf_ratio_at(I)
                )
            ti.atomic_min(visc_scratch[0], K_raw)

    @ti.kernel
    def _compute_b_pf_domain(
        self,
        idx_list: ti.template(),
        pf_tang_fn: ti.template(),
        phi: ti.template(),
        sim_data: ti.template(),
        visc: ti.template(),
        mu: float,
        pf_raw_fn: ti.template(),
        damage_prev_full: ti.template(),
        visc_scratch: ti.template(),
        floor: float,
    ):
        """Per-PFF-domain Picard RHS ``b_pf[I] += K_mass d - (a0 + s0)``, additive per branch.

        Viscous branch: the RHS gains ``-mu (d - d_n)`` and ``visc_scratch[0:2]`` collects
        ``min K_raw`` and floor hits.
        """
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            d = phi[I]
            H = sim_data._read_history_at(I)
            if ti.static(visc):
                # One raw tangent evaluation; viscous mass ``K_raw + mu``, floored after.
                K_raw, a0, _k0, s0 = sim_data._tangent_at(pf_raw_fn, d, H, I)
                K_visc = K_raw + mu
                K_mass = ti.max(K_visc, floor)
                # Same floored mass on both sides: the fixed point is ``R(d) + mu (d - d_n) = 0``.
                sim_data.b_pf[I] += K_mass * d - (a0 + s0) - mu * (d - damage_prev_full[I])
                ti.atomic_min(visc_scratch[0], K_raw)
                # data-dependent on purpose: an atomic only on the (rare) hits
                if K_visc < floor:
                    visc_scratch[1] += 1.0
            else:
                K_mass, a0, _k0, s0 = sim_data._tangent_at(pf_tang_fn, d, H, I)
                sim_data.b_pf[I] += K_mass * d - (a0 + s0)

    @ti.kernel
    def _compute_b_pf_domain_smeared(
        self,
        idx_list: ti.template(),
        pf: ti.template(),
        gc_scale: ti.template(),
        a1: ti.template(),
        drive_derivative: ti.template(),
        reduced: ti.template(),
        kappa_G: float,
        phi: ti.template(),
        sim_data: ti.template(),
        visc: ti.template(),
        mu: float,
        damage_prev_full: ti.template(),
        visc_scratch: ti.template(),
    ):
        """Smeared-cohesive twin of :meth:`_compute_b_pf_domain` with per-boxel coefficients.

        Uses the interface ``kappa_G = kappa / beta``, not the bulk ``pf.Params.kappa``.
        """
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            d = phi[I]
            H = sim_data._read_history_at(I)
            if ti.static(visc):
                # One raw evaluation; the floor is applied after adding mu.
                K_raw = 0.0
                a0 = 0.0
                s0 = 0.0
                if ti.static(reduced):
                    K_raw, a0, _k0, s0 = pf.phase_tangent_coeffs_local_reduced_raw(
                        d,
                        H,
                        gc_scale[k],
                        a1[k],
                        kappa_G,
                        drive_derivative[k],
                        sim_data._pf_ratio_at(I),
                    )
                else:
                    K_raw, a0, _k0, s0 = pf.phase_tangent_coeffs_local_raw(
                        d, H, gc_scale[k], a1[k], kappa_G, sim_data._pf_ratio_at(I)
                    )
                K_visc = K_raw + mu
                K_mass = ti.max(K_visc, pf.k_mass_floor)
                # Same floored mass on both sides: the fixed point is ``R(d) + mu (d - d_n) = 0``.
                sim_data.b_pf[I] += K_mass * d - (a0 + s0) - mu * (d - damage_prev_full[I])
                ti.atomic_min(visc_scratch[0], K_raw)
                if K_visc < pf.k_mass_floor:
                    visc_scratch[1] += 1.0
            else:
                if ti.static(reduced):
                    K_mass, a0, _k0, s0 = pf.phase_tangent_coeffs_local_reduced(
                        d,
                        H,
                        gc_scale[k],
                        a1[k],
                        kappa_G,
                        drive_derivative[k],
                        sim_data._pf_ratio_at(I),
                    )
                    sim_data.b_pf[I] += K_mass * d - (a0 + s0)
                else:
                    K_mass, a0, _k0, s0 = pf.phase_tangent_coeffs_local(
                        d, H, gc_scale[k], a1[k], kappa_G, sim_data._pf_ratio_at(I)
                    )
                    sim_data.b_pf[I] += K_mass * d - (a0 + s0)

    @property
    def domain_manager(self) -> MaterialDomainManager:
        if self._dm is None:
            raise RuntimeError("SimDataBridge.domain_manager: bridge step 1 not complete.")
        return self._dm

    @property
    def sim_data(self) -> SimData:
        if self._sim_data is None:
            raise RuntimeError("SimDataBridge.sim_data: bridge step 3 not complete.")
        return self._sim_data

    @property
    def sim_manager(self) -> SimManager:
        if self._sim_manager is None:
            raise RuntimeError("SimDataBridge.sim_manager: bridge step 4 not complete.")
        return self._sim_manager

    @property
    def damage_full(self) -> Field:
        if self._damage_full is None:
            raise RuntimeError("SimDataBridge.damage_full: bridge field-stage not complete.")
        return self._damage_full

    @property
    def cohesive_phase_mass(self) -> str:
        """Cohesive phase-mass policy the channels were built with."""
        return self._cohesive_phase_mass

    @property
    def materials(self) -> dict:
        """Runtime material objects by material id."""
        return self._materials

    @property
    def fiber_channels(self) -> tuple:
        """Secondary fiber-rupture damage channels, in solve order."""
        return tuple(self._fiber_channels)

    def channel_bounds_ok(self) -> bool:
        """True while every damage channel stays inside its box ``[d_n, 1]``."""
        return self._channel_bounds_ok()

    @property
    def in_load_step_transaction(self) -> bool:
        """True between ``begin_load_step_transaction`` and its commit or rollback."""
        return self._load_step_transaction_snapshot is not None

    @property
    def in_candidate_checkpoint(self) -> bool:
        """True while a candidate checkpoint is open."""
        return self._candidate_checkpoint_snapshot is not None

    @staticmethod
    def unplaced_field_like(field: Any) -> Any:
        """A Taichi field declaration with ``field``'s dtype and element shape, not yet placed."""
        return SimDataBridge._unplaced_field_like(field)

    @property
    def damage_prev(self) -> Field:
        if self._damage_prev is None:
            raise RuntimeError("SimDataBridge.damage_prev: bridge field-stage not complete.")
        return self._damage_prev

    @property
    def damage_prev_full(self) -> Field:
        if self._damage_prev_full is None:
            raise RuntimeError("SimDataBridge.damage_prev_full: bridge field-stage not complete.")
        return self._damage_prev_full

    @property
    def history_prev(self) -> Field:
        """Compact accepted-load-step ``H_n`` snapshot."""
        if self._history_prev is None:
            raise RuntimeError("SimDataBridge.history_prev: bridge field-stage not complete.")
        return self._history_prev

    @property
    def irreversibility_mode(self) -> str:
        """Resolved ``bounds``/``history``/``hybrid_history`` model."""
        return self._irreversibility_mode

    @property
    def irreversibility_via_bounds(self) -> bool:
        """Compatibility view of :attr:`irreversibility_mode`."""
        return self._irreversibility_mode == "bounds"

    @property
    def deformation_gradient(self) -> Field:
        """The per-voxel deformation gradient ``F`` field (finite_strain only)."""
        self._require_finite_strain("deformation_gradient")
        assert self._F is not None
        return self._F

    @property
    def piola_stress(self) -> Field:
        """The per-voxel 1st Piola-Kirchhoff stress ``P`` field (finite_strain only)."""
        self._require_finite_strain("piola_stress")
        assert self._P is not None
        return self._P

    # Opt-in solver diagnostics: per History update, contact flips and initiated planes per
    # cohesive family. Read-only; class defaults keep the default path unchanged.
    _solver_diagnostics_enabled: bool = False
    _solver_diag_history_updates: "list[dict[str, Any]] | None" = None

    def _ensure_coupled_state_shadows(self) -> None:
        """Lazily allocate the ``contact_state`` / ``a1`` / ``gc_scale`` shadows on one
        FieldsBuilder. Collective on x slabs.
        """
        if self._coupled_shadows is not None:
            return
        if self._slab is None:
            self._place_coupled_state_shadows(list(self._solver_diag_family_records()))
        else:
            self._slab.build(
                "the marks of the cohesive state",
                lambda: self._place_coupled_state_shadows(self._coupled_records_on_slabs()),
            )

    def _coupled_records_on_slabs(self) -> "list[tuple[str, Any]]":
        """The records of the whole grid, in the order of the serial run.

        A slab without a voxel of a yarn has no record of its crack plane; ``None`` keeps the place, so
        that the rows of the counts are the same on every rank.
        """
        own = {
            int(domain.mat_id): domain.yarn_cohesive
            for domain in self._dm.domains
            if getattr(domain, "yarn_cohesive", None) is not None
        }
        yarns = {
            int(config.id)
            for config in self._material_configs
            if getattr(getattr(config.PF_model, "params", None), "yarn_cohesive", None) is not None
        }
        families = getattr(self._dm, "fiber_families", None) or {}
        present = [m for m in self._dm.facts.mat_ids if m in yarns]
        return [("yarn_transverse", own.get(m)) for m in present] + [
            (str(families[m].name), families[m]) for m in sorted(families)
        ]

    def _place_coupled_state_shadows(self, records: "list[tuple[str, Any]]") -> None:
        shadows: list[tuple[str, Any, Any, Any, Any, Any, Any]] = []
        builder = ti.FieldsBuilder()
        from tisolvers.utils.backend import resolve_reduce_dtype

        out = ti.field(resolve_reduce_dtype(self.sim_data.default_fp))
        builder.dense(ti.ij, (max(len(records), 1), 11)).place(out)
        for family, rec in records:
            if rec is None:
                shadows.append((family, None, None, None, None, None, None))
                continue
            n = int(rec.contact_state.shape[0])
            sc = ti.field(ti.i32)
            sa = ti.field(rec.a1.dtype)
            sg = ti.field(rec.gc_scale.dtype)
            branch = getattr(rec, "axial_active", None)
            sb = None
            builder.dense(ti.i, max(n, 1)).place(sc, sa, sg)
            if branch is not None:
                sb = ti.field(ti.i32)
                builder.dense(ti.i, max(n, 1)).place(sb)
            shadows.append((family, rec, sc, sa, sg, sb, branch))
        builder.finalize()
        out.fill(0.0)
        self._coupled_shadows = shadows
        self._coupled_out = out

    def mark_coupled_state(self) -> None:
        """Snapshot every record's contact switch and mechanics-facing coefficients (load-step
        start).
        """
        self._ensure_coupled_state_shadows()
        assert self._coupled_shadows is not None
        for _family, rec, sc, sa, sg, sb, branch in self._coupled_shadows:
            if rec is None or rec.contact_state.shape[0] == 0:
                continue
            sc.copy_from(rec.contact_state)
            sa.copy_from(rec.a1)
            sg.copy_from(rec.gc_scale)
            if branch is not None:
                assert sb is not None
                sb.copy_from(branch)

    def coupled_state_changes(self) -> dict[str, Any]:
        """Compare contact/coefficient inputs with the previous mark, re-mark, and return the
        counts, over the whole grid also on x slabs. Collective there.
        """
        self._ensure_coupled_state_shadows()
        assert self._coupled_shadows is not None and self._coupled_out is not None
        out = self._coupled_out
        out.fill(0.0)
        for row, (_family, rec, sc, sa, sg, sb, branch) in enumerate(self._coupled_shadows):
            if rec is not None and rec.contact_state.shape[0]:
                _coupled_change_metrics(
                    rec.contact_state, rec.a1, rec.gc_scale, sc, sa, sg, out, row
                )
                if branch is not None:
                    assert sb is not None
                    _coupled_branch_change_metrics(branch, sb, out, row)
        packed = out.to_numpy()
        # ``n_dof``: a slab without a voxel of a fiber family still holds one unused entry of it.
        n_of = [
            0 if rec is None else int(getattr(rec, "n_dof", rec.contact_state.shape[0]))
            for _family, rec, *_ in self._coupled_shadows
        ]
        if self._slab is not None:
            maxima = [4, 5, 7, 8]
            sums = [c for c in range(packed.shape[1]) if c not in maxima]
            n_values = packed[:, sums].size
            summed = self._slab.sum(*packed[:, sums].ravel(), *n_of)
            packed[:, maxima] = np.reshape(
                self._slab.max(*packed[:, maxima].ravel()), (len(packed), len(maxima))
            )
            packed[:, sums] = np.reshape(summed[:n_values], (len(packed), len(sums)))
            n_of = [round(value) for value in summed[n_values:]]
        totals = packed[:, :4].sum(axis=0)
        flips, a1c, gcc, nonfinite = (round(float(v)) for v in totals)
        has_axial = any(item[6] is not None for item in self._coupled_shadows)
        branch_flips = round(float(packed[:, 10].sum())) if has_axial else 0
        families = []
        n_records = 0
        for row, (family, _rec, _sc, _sa, _sg, _sb, branch) in enumerate(self._coupled_shadows):
            n = n_of[row]
            n_records += n
            v = packed[row]
            item = {
                "family": family,
                "n_records": n,
                "contact_flips": int(v[0]),
                "a1_changes": int(v[1]),
                "gc_scale_changes": int(v[2]),
                "nonfinite_count": int(v[3]),
                "a1_max_abs": float(v[4]),
                "a1_max_relative": float(v[5]),
                "a1_l2": float(np.sqrt(v[6])),
                "gc_scale_max_abs": float(v[7]),
                "gc_scale_max_relative": float(v[8]),
                "gc_scale_l2": float(np.sqrt(v[9])),
            }
            if branch is not None:
                item["axial_branch_flips"] = int(v[10])
            families.append(item)
        # ``contact_flips`` includes axial branch flips on the opt-in route.
        switch_flips = flips + branch_flips
        result = {
            "contact_flips": switch_flips,
            "a1_changes": a1c,
            "gc_scale_changes": gcc,
            "n_records": n_records,
            "nonfinite_count": nonfinite,
            "families": families,
            "consistent": bool(switch_flips == 0 and a1c == 0 and gcc == 0 and nonfinite == 0),
        }
        if has_axial:
            result["interface_contact_flips"] = flips
            result["axial_branch_flips"] = branch_flips
        return result

    def enable_solver_diagnostics(self) -> None:
        """Arm the per-History-update contact/initiation counters."""
        self._solver_diagnostics_enabled = True
        self._solver_diag_history_updates = []

    def drain_solver_diagnostics(self) -> list[dict[str, Any]]:
        """Return the accumulated History-update records (one per update) and clear the queue."""
        if self._solver_diag_history_updates is None:
            return []
        records = list(self._solver_diag_history_updates)
        self._solver_diag_history_updates.clear()
        return records

    def _solver_diag_family_records(self):
        """Yield ``(family_name, record)`` for every cohesive plane record, deterministic order."""
        if self._dm is None:
            return
        for domain in self._dm.domains:
            coh = getattr(domain, "composite_cohesive", None)
            if coh is not None:
                yield "composite_interface", coh
            yarn = getattr(domain, "yarn_cohesive", None)
            if yarn is not None:
                yield "yarn_transverse", yarn
        families = getattr(self._dm, "fiber_families", None) or {}
        for mat_id in sorted(families):
            fam = families[mat_id]
            yield str(getattr(fam, "name", f"fiber_m{mat_id}")), fam

    def _solver_diag_contact_snapshot(self) -> list[tuple[str, np.ndarray]]:
        """Host-side numpy snapshot of every family's ``contact_state``."""
        return [
            (family, rec.contact_state.to_numpy())
            for family, rec in self._solver_diag_family_records()
        ]

    def _solver_diag_record_history_update(self, pre_contact: list[tuple[str, np.ndarray]]) -> None:
        """Append one per-family flip/initiation record for the update just run."""
        assert self._solver_diag_history_updates is not None
        stats: dict[str, dict[str, int]] = {}
        post_contact = self._solver_diag_contact_snapshot()
        for (family, pre_arr), (family_post, post_arr) in zip(
            pre_contact, post_contact, strict=True
        ):
            assert family == family_post, "cohesive record set changed mid-update"
            entry = stats.setdefault(
                family, {"contact_flips": 0, "initiated_voxels": 0, "n_records": 0}
            )
            entry["contact_flips"] += int(np.count_nonzero(pre_arr != post_arr))
            entry["n_records"] += int(post_arr.shape[0])
        for family, rec in self._solver_diag_family_records():
            stats[family]["initiated_voxels"] += int(
                np.count_nonzero(rec.H_env_new.to_numpy() > 0.0)
            )
        self._solver_diag_history_updates.append({"families": stats})


class MechanicalSensitivity:
    """``A v`` and ``A^-1 r`` at the bridge's current mechanical base tangent.

    Never advances nonlinear state (FFT scratch saved/restored), restores the production
    operator after :meth:`solve_A`, and certifies ``|r - A w|``. It never calls ``Mech_RHS``.
    """

    __slots__ = (
        "_applications",
        "_band_coarse",
        "_bridge",
        "_precond",
        "_precond_assemblies",
        "_precond_generation",
        "_scaling",
        "_scratch",
        "_solves",
    )

    def __init__(self, bridge: "SimDataBridge") -> None:
        self._bridge = bridge
        self._scratch: Any = None
        self._solves = 0
        self._applications = 0
        self._precond: Any = None
        self._precond_generation: tuple | None = None
        self._precond_assemblies = 0
        self._scaling: Any = None
        self._band_coarse: Any = None

    @property
    def operator_applications(self) -> int:
        """Total ``A v`` actions, including preconditioner setup probes (the cost measure)."""
        return self._applications

    @property
    def sensitivity_solves(self) -> int:
        return self._solves

    @property
    def generation(self) -> tuple:
        """Opaque tag of the base linearization in force; not a tangent hash."""
        manager = self._bridge.sim_manager
        residual = float(getattr(manager, "_last_initial_true_residual", float("nan")))
        return (
            int(getattr(self._bridge, "_mech_generation", 0)),
            int(getattr(manager, "_last_operator_applications", -1)),
            # NaN != NaN would make the tag unequal to itself; map it to a token.
            "nan" if math.isnan(residual) else residual,
        )

    def enable_projected_diagonal(
        self,
        *,
        relative_floor: float = 1.0e-10,
        form: str = "reference",
        reference_poisson: float | None = None,
    ) -> dict:
        """Enable a frozen preconditioner for the sensitivity solves only (``A`` frozen per Schur
        solve).

        ``form``: ``"reference"`` (default, non-local ``Gamma0(C_ref)``), ``"block"`` (per-voxel 6x6
        Mandel inverse) or ``"componentwise"`` (magnitude-floored diagonal). ``G`` and ``C`` do not
        commute, so local forms hurt at damaged-cell contrast. ``relative_floor`` must stay below
        ``kappa``.
        """
        if form not in ("reference", "block", "componentwise"):
            raise ValueError(f"form must be 'reference', 'block' or 'componentwise'; got {form!r}")
        if form == "reference":
            from tifft.Sim_managers.wiring.reference_green import ReferenceGreenPreconditioner

            self._precond = ReferenceGreenPreconditioner(
                self._bridge.sim_data,
                poisson=reference_poisson,
                assemble_hook=self._charge_probe_sweep,
            )
        elif form == "block":
            from tifft.Sim_managers.wiring.strain_block import StrainBlockAssembly

            assembly = StrainBlockAssembly(
                self._bridge.sim_data,
                relative_floor=float(relative_floor),
                assemble_hook=self._charge_probe_sweep,
            )
            self._precond = assembly.preconditioner
        else:
            from tifft.Sim_managers.wiring.strain_diagonal import StrainDiagonalAssembly
            from tisolvers.linear.projected_diagonal import ProjectedDiagonalPreconditioner

            assembly = StrainDiagonalAssembly(self._bridge.sim_data)
            self._precond = ProjectedDiagonalPreconditioner(
                assembly.diagonal,
                assembly.project,
                self._counted_assemble(assembly),
                magnitude=True,
                relative_floor=float(relative_floor),
            )
        self._precond_generation = None
        return {
            "preconditioner": {
                "reference": "reference_green_gamma0",
                "block": "projected_mandel_block",
                "componentwise": "projected_absolute_diagonal",
            }[form],
            "form": form,
            "relative_floor": float(relative_floor),
            "reference_poisson": reference_poisson,
            "setup_operator_applications_per_assembly": 6,
        }

    def _charge_probe_sweep(self, applications: int = 6) -> None:
        """Charge preconditioner setup applications to ``operator_applications``."""
        self._applications += int(applications)
        self._precond_assemblies += 1

    def _counted_assemble(self, assembly):
        """Wrap ``assembly.assemble`` so its six probe applications are counted."""

        def _assemble():
            assembly.assemble()
            self._applications += 6
            self._precond_assemblies += 1

        return _assemble

    @property
    def preconditioner_assemblies(self) -> int:
        return self._precond_assemblies

    def frozen_preconditioner(self):
        """The sensitivity preconditioner at the current base linearization, or ``None``."""
        return self._frozen_preconditioner()

    def _frozen_preconditioner(self):
        """The sensitivity preconditioner, re-assembled only when ``A`` moved."""
        if self._precond is None:
            return None
        tag = self.generation
        if self._precond_generation != tag:
            self._precond.assemble()
            self._precond_generation = tag
        return self._precond

    def local_stiffness_scaling(self, floor: float):
        """Per-voxel stiffness weight for conjugating ``Gamma0``, built once (floor fixed per run).

        Refresh at each base linearization before re-estimating any spectral window.
        """
        if self._scaling is None:
            from tifft.Sim_managers.wiring.strain_scaling import LocalStiffnessScaling

            self._scaling = LocalStiffnessScaling(
                self._bridge.sim_data,
                floor=float(floor),
                assemble_hook=self._charge_probe_sweep,
            )
        elif self._scaling.floor != float(floor):
            raise ValueError(
                "the local stiffness scaling was built with floor "
                f"{self._scaling.floor!r} and is being asked for {float(floor)!r}; "
                "the floor is fixed for the run, not per pass"
            )
        return self._scaling

    def crack_band_coarse_space(self, *, threshold: float, aggregate: int):
        """Coarse space for the crack band's near-null modes of ``A``, built once.

        Refresh at each base linearization after installing ``precond_x``.
        """
        if self._band_coarse is None:
            from tifft.Sim_managers.wiring.crack_band_coarse_space import (
                CrackBandCoarseSpace,
            )

            self._band_coarse = CrackBandCoarseSpace(
                self._bridge.sim_data,
                threshold=float(threshold),
                aggregate=int(aggregate),
                assemble_hook=self._charge_probe_sweep,
            )
        elif self._band_coarse.threshold != float(threshold) or self._band_coarse.aggregate != int(
            aggregate
        ):
            raise ValueError(
                "the crack-band coarse space was built with threshold "
                f"{self._band_coarse.threshold!r} / aggregate "
                f"{self._band_coarse.aggregate!r} and is being asked for "
                f"{float(threshold)!r} / {int(aggregate)!r}; both are fixed for the "
                "run, not per pass"
            )
        return self._band_coarse

    def _fields(self):
        """Lattice fields allocated once outside transactions."""
        if self._scratch is None:
            sd = self._bridge.sim_data
            builder = ti.FieldsBuilder()
            work = [ti.Matrix.field(sd.ndim, sd.ndim, dtype=sd.default_fp) for _ in range(3)]
            for f in work:
                builder.dense(ti.axes(*range(sd.ndim)), sd.b_mech.shape).place(f)
            builder.finalize()
            self._scratch = (*work, None, None)
        return self._scratch

    def _save_legacy_fft_workspace(self):
        sd = self._bridge.sim_data
        if getattr(sd, "_field_fft_enabled", False):
            return None
        a, b, c, real, imag = self._fields()
        if real is None:
            real, imag = sd.res1.detach().clone(), sd.res2.detach().clone()
            self._scratch = (a, b, c, real, imag)
        else:
            real.copy_(sd.res1)
            imag.copy_(sd.res2)
        return real, imag

    def _restore_legacy_fft_workspace(self, saved):
        if saved is not None:
            sd = self._bridge.sim_data
            sd.res1.copy_(saved[0])
            sd.res2.copy_(saved[1])

    def _check(self, field, name: str) -> None:
        sd = self._bridge.sim_data
        want = tuple(sd.b_mech.shape)
        got = tuple(getattr(field, "shape", ()))
        if got != want:
            raise ValueError(f"{name} must be a mechanical-layout field of shape {want}; got {got}")

    def apply_A(self, out, v) -> None:
        """``out = A v`` at the frozen base tangent. Saves/restores the FFT scratch."""
        self._check(out, "out")
        self._check(v, "v")
        sd = self._bridge.sim_data
        saved = self._save_legacy_fft_workspace()
        try:
            sd.Mech_LHS(out, v)
        finally:
            self._restore_legacy_fft_workspace(saved)
        self._applications += 1

    def solve_A(self, rhs, out, tol: float, *, maxiter: int | None = None) -> dict[str, Any]:
        """``A w = rhs`` from a zero start; ``tol`` is absolute so ``A^-1`` is one fixed map.

        Returns the solver report plus ``true_residual`` / ``certified`` (reported, never asserted).
        """
        self._check(rhs, "rhs")
        self._check(out, "out")
        bridge = self._bridge
        manager = bridge.sim_manager
        solver = manager.solver
        if solver is None:
            raise RuntimeError("no mechanical linear solver is registered on this bridge")
        policy = getattr(
            getattr(bridge, "_mech_solver_cfg", None), "composite_jacobian_policy", None
        )
        if policy not in (None, "exact"):
            raise RuntimeError(
                "mechanical sensitivity needs the TRUE tangent, but "
                f"composite_jacobian_policy={policy!r} installs a surrogate operator; "
                "the reduced Schur route must fail closed rather than solve against it"
            )
        work, _b, _c, _r, _i = self._fields()
        if maxiter is None:
            maxiter = int(
                getattr(getattr(bridge, "_mech_solver_cfg", None), "krylov_maxiter", 2000)
            )
        saved_diag = getattr(solver, "last_solve_diagnostics", None)
        saved = self._save_legacy_fft_workspace()
        try:
            # Sensitivity preconditioner first: assembled once per base linearization, not per solve.
            precond = self._frozen_preconditioner()
            kwargs = {}
            if precond is not None:
                kwargs["precond"] = precond
            else:
                precond = getattr(manager, "mechanical_preconditioner", None)
                if precond is not None:
                    precond.assemble()
                    kwargs["precond"] = precond
            # Bypass SimManager's application counter; sensitivity applications are counted here.
            solver.set_operator(lambda y, x: self._raw_apply(y, x))
            solver.zero_fields(out)
            info, iterations, recursive = solver.solve(
                rhs, out, rtol=0.0, atol=float(tol), maxiter=maxiter, **kwargs
            )
        finally:
            solver.set_operator(manager._apply_mechanical_operator)
            if saved_diag is not None:
                solver.last_solve_diagnostics = saved_diag
            self._restore_legacy_fft_workspace(saved)
        # True residual, recomputed -- never the Krylov recurrence.
        self.apply_A(work, out)
        true_residual = self._residual_norm(work, rhs)
        self._solves += 1
        return {
            "info": int(info),
            "iterations": int(iterations),
            "recursive_residual": float(recursive),
            "true_residual": float(true_residual),
            "tolerance": float(tol),
            "certified": bool(np.isfinite(true_residual) and true_residual <= float(tol)),
        }

    def _raw_apply(self, out, v) -> None:
        """``apply_A`` without the scratch save/restore -- valid INSIDE ``solve_A`` only."""
        self._bridge.sim_data.Mech_LHS(out, v)
        self._applications += 1

    def _residual_norm(self, ax, rhs) -> float:
        """``|rhs - A w|_2`` through the manager's own field norm (one scalar sync)."""
        _a, _b, diff, _r, _i = self._fields()
        _sensitivity_residual_kernel(diff, rhs, ax)
        return float(self._bridge.sim_manager._field_norm(diff))


@ti.kernel
def _sensitivity_residual_kernel(out: ti.template(), rhs: ti.template(), ax: ti.template()):
    """``out = rhs - ax`` on the mechanical lattice."""
    for I in ti.grouped(out):
        out[I] = rhs[I] - ax[I]


__all__ = ["MechanicalSensitivity", "SimDataBridge"]
