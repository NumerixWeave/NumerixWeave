# %%
# %%
import math
import os
import sys

import numpy as np
import taichi as ti
import torch

from tisolvers.utils.snode_trees import finalize_tree

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from IOPost.output import Output

from ticonstit.AxialFiberPhaseField import axial_acoustic_ti, axial_response_ti

# ticonstit bricks and flat-R4 rotations (index i*27+j*9+k*3+l, as K4_cache).
from ticonstit.bricks.j2_behaviour import J2RadialReturnBehaviour

# Finite composite laminate solves live in ticonstit (INV-IMP-4).
from ticonstit.CompositeBoxel import (
    LocalSolverOptions,
    finite_local_solve_ti,
    finite_taylor_mixture_ti,
)

# Smeared-cohesive jump solve delta = (K_Gamma + eta A_L)^-1 t_L (ticonstit).
from ticonstit.CompositeCohesive import cohesive_boxel_jump_ti
from ticonstit.CompositeCohesiveJumpInverse import (
    cohesive_boxel_scaled_inverse_ti,
    sym3_packed_matvec_ti,
    two_plane_scaled_inverses_ti,
    two_plane_scaled_jumps_ti,
)
from ticonstit.CompositeCohesiveTwoPlane import two_plane_jump_ti
from ticonstit.PFF.aniso_ell import DEFAULT_GRAD_EPS_REL, ell_ratio_from_structure_ti
from ticonstit.utils.math_utils import R4, R4_rotate, from_voigt, to_voigt
from tifft.domains import PHYS_PFF, PHYS_PLASTIC
from tifft.domains.mechanical_response import apply_oriented_elastic
from tifft.IOPost.slab_averages import SlabAverages
from tifft.Operators.spectral_modes import SpectralModes

#: i32 sentinel for "no composite local-solve failure"; atomic_min keeps the smallest failing flat index.
_COMPOSITE_NO_FAILURE = 2**31 - 1

# res1/res2 are torch (nx,ny,nz,3,3); element_dim=2 gives arr[I][m,n]. Every kernel taking them uses this.
_res_ndarray = ti.types.ndarray(element_dim=2)


def _compact_field_size(ndof: int) -> int:
    """``max(ndof, 1)``: Taichi rejects ``shape=(0,)``; the dof map's ``ndof`` stays authoritative."""
    return max(int(ndof), 1)


def _live_taichi_optimizer_settings():
    """Return the live Taichi ``(cfg_optimization, advanced_optimization, opt_level)``, or None if unknown.

    Read from the running program's config, since ``ti.init`` can override the environment.
    Same helper as tifem's ``FE_integrator_Disp_Plastic`` (to be lifted to a shared home).
    """
    try:
        from taichi.lang import impl

        cfg = impl.current_cfg()
        return (
            bool(cfg.cfg_optimization),
            bool(cfg.advanced_optimization),
            int(cfg.opt_level),
        )
    except Exception:  # pragma: no cover - defensive: Taichi not initialised
        return None


def _check_slab(slab, dims, ndim, domain_manager, GOps, fft_backend) -> None:
    """Refuse a slab run whose parts belong to other grids, or that has no slab form."""
    if ndim != 3 or tuple(dims) != slab.dims or tuple(GOps.dims) != slab.dims:
        raise ValueError(
            f"SimData on x slabs needs dims and GOps of the whole grid {slab.dims}; "
            f"got {tuple(dims)} and {tuple(GOps.dims)}"
        )
    if tuple(domain_manager.mat_id_ti.shape) != slab.local_dims:
        raise ValueError(
            f"the domain manager holds {tuple(domain_manager.mat_id_ti.shape)} voxels, the slab "
            f"{slab.local_dims}; use SlabState.domain_manager"
        )
    if fft_backend is not None:
        raise ValueError("SimData on x slabs takes no fft_backend")
    if any(d.constitutive_kind != "standard" for d in domain_manager.domains):
        raise NotImplementedError("composite voxels are not available on x slabs")


class _FastMathOffForF32:
    """Compile the kernels launched inside the block without fast math when ``default_fp`` is f32.

    Taichi reads ``fast_math`` from the live config when a kernel compiles at its first launch,
    so setting it around the launch scopes it to that kernel. At f32 on Linux x64 the fast-math
    build of the registered anisotropic update moves the stress field by 1.7e-3 (arm64 and CUDA
    stay below 1e-5); f64 builds are unchanged. see lesson L505

    The small-strain plastic Jacobian action (``_apply_C_deps_domain_plastic``, the cached
    tangent applied to a strain direction) is scoped too. On CUDA at f32 its fast-math build
    leaves the stress kernel exact but steers the outer Newton-Krylov solve of the anisotropic
    two-orientation deck to an accepted state 7e-3 away from the f64 answer (2.6e-6 without
    fast math). The kernel is cheap, and Taichi compiles it once, so it is fast-math off for
    every plastic domain at f32, J2 included.
    """

    def __init__(self, default_fp):
        self.active = default_fp == ti.f32
        self.saved = None

    def __enter__(self):
        if self.active:
            from taichi.lang import impl

            cfg = impl.current_cfg()
            self.saved = cfg.fast_math
            cfg.fast_math = False
        return self

    def __exit__(self, *exc):
        if self.active:
            from taichi.lang import impl

            impl.current_cfg().fast_math = self.saved
        return False


def _lookup_T_ref(constitutive_model_obj) -> float:
    """Return ``StressModel.thermal.T_ref``, or 293 K when absent or the model is None/stateless.

    A missing ``StressModel.thermal`` raises ``AttributeError`` (schema drift), on purpose.
    """
    if constitutive_model_obj is None:
        return 293.0
    # stateless finite-strain laws carry no StressModel and no reference temperature
    if not hasattr(constitutive_model_obj, "StressModel"):
        return 293.0
    thermal = constitutive_model_obj.StressModel.thermal
    T_ref = getattr(thermal, "T_ref", 293.0)
    assert isinstance(T_ref, (int, float)), (
        "_lookup_T_ref: expected numeric T_ref at "
        "constitutive_model.StressModel.thermal.T_ref, got "
        f"{type(T_ref).__name__}={T_ref!r}"
    )
    return float(T_ref)


@ti.func
def _criterion_row(behaviour: ti.template()):
    """The criterion parameter row a ticonstit brick owns, or the scalar placeholder.

    Bricks with a criterion (the Hencky and small-strain anisotropic blocks) keep their row
    in ``criterion_params``; reading it at run time keeps the values out of the kernel.
    """

    if ti.static(hasattr(behaviour, "criterion_params")):
        return behaviour.criterion_params[None]
    else:
        return 0.0


class _RefusedOnSlabs:
    """Stands where a run on x slabs has nothing yet; any use raises and names what is missing."""

    def __init__(self, what: str) -> None:
        self._what = what

    def __getattr__(self, name):
        if name.startswith("_"):  # Taichi and Python probe objects for private names
            raise AttributeError(name)
        raise NotImplementedError(f"{self._what} is not available on x slabs")


class CohesiveJumpInverses:
    """Stored jump-solve inverses of one smeared-cohesive domain.

    Selected by ``SimData(cache_cohesive_jump_inverses=True)``, in a deck
    ``optimization.cache_cohesive_jump_inverses``. The composite and yarn cohesive tangents
    solve a 3 by 3 jump system per voxel on every Krylov application (a yarn voxel with a
    fiber plane: a transverse and a Schur system), although the matrix depends only on
    inputs that stay frozen during a linear solve: material, geometry, damage weights,
    contact flags and the operator floor. With the switch on, the inverses are built once
    and every application reads them back.

    Layout: one ``default_fp`` vector per domain slot, in the slot order the tangent kernel
    loops over. Six values hold one symmetric inverse; twelve hold the transverse and the
    Schur inverse of a two-plane voxel side by side. The values carry the crack density,
    so an application reads neither ``eta`` nor the damage, contact and penalty fields.
    48 or 96 bytes per cohesive voxel in f64, 24 or 48 in f32. Nothing is allocated before
    the first tangent application with the switch on.

    Refresh: the values are rebuilt at the first tangent application after
    ``SimData.invalidate_cohesive_jump_inverses()``, and whenever the operator surrogate
    (exact, floor, undamaged) or the floor differs from the one they were built for.
    ``Calc_Stress`` and the field-path residual invalidate at every residual evaluation;
    the bridge invalidates after each cohesive history update, which rewrites contact
    flags and ``a1``. Code that edits damage, contact flags, ``a1`` or fiber state and then
    applies the tangent with no residual evaluation in between must invalidate itself,
    otherwise the tangent of the earlier state is applied.

    Status: opt-in, off by default, not qualified as a default. Storing nine values per
    inverse was measured against recomputation on a GB10 in f64 at 4,096 and 262,144
    points; cached over recomputed time, per build followed by 1, 10 and 50 applications:
    one plane 1.20 to 1.76, 0.97 to 1.25 and 0.91 to 1.01; two planes 1.22 to 2.20, 1.04 to
    1.71 and 1.01 to 1.65. Reading the stored values back costs more than a 3 by 3
    inverse. The six-value layout here has not been timed. To become a default it needs a
    cheaper layout or a case with a costlier inverse, and a measured gain.

    Not covered, recomputed as with the switch off: the penalty-free axial fiber route,
    the direct-field tangent and finite strain.
    """

    def __init__(self, n_slots: int, n_values: int, dtype) -> None:
        self.values = ti.Vector.field(n_values, dtype, shape=n_slots)
        self.n_values = int(n_values)
        self.build_count = 0
        self._built_for = None

    def needs_build(self, state) -> bool:
        """Whether the values were built for another ``state``; records ``state`` if so."""
        if state == self._built_for:
            return False
        self._built_for = state
        self.build_count += 1
        return True


@ti.data_oriented
class SimData:
    """Voxel-lattice state container for tifft FFT-Galerkin runs.

    Full-lattice fields carry the FFT chain; damage/History live on the compact PFF dof map and
    peeq/El_Temp/d_s/d_t on the compact plastic dof map (length-1 when ``ndof == 0``). ``res1``/``res2``
    are torch tensors on the FFT device. All Taichi fields sit on one FieldsBuilder, finalized here.
    ``materials`` is ``MaterialFactory.create``'s ``{mat_id: model}``; ``nphases``/``Constit`` raise.

    On x slabs (``slab``, a :class:`tifft.domains.slab_state.SlabState`) ``dims`` is still given for
    the whole grid. The attribute ``dims`` and every voxel field then have the extents of this
    rank's slab, ``Xis`` and ``Xis_imag`` hold the rank's part of the transposed half spectrum in
    the order ``(y, z, x)``, and there is no Torch scratch (``res1``, ``res2``). A kernel that needs
    the mode of a spectral entry asks ``spectral_modes``. ``global_dims`` and ``n_global_voxels``
    describe the whole grid.
    Construct through ``slab.build``, since the constructor does not communicate. The serial FFT
    route is refused on first use; ``enable_mechanical_field_fft`` gives the projection and
    ``enable_phase_field_fft`` the phase operators. Of ``Output`` only the averages over the whole grid remain, and they are collectives.
    """

    def __init__(
        self,
        steps,
        dx,
        ndim,
        dims,
        Solver,
        domain_manager,
        materials,
        GOps,
        output_folder="Output",
        sim_name="sim",
        delete_files=True,
        Lap_freq="Standard",
        Output=Output,
        default_fp=ti.f64,
        fft_backend=None,
        torch_device=None,
        pf_lipschitz_safety=1.05,
        *,
        stub_dead_staging_fields: bool = False,
        cache_cohesive_jump_inverses: bool = False,
        slab=None,
        **legacy_kwargs,
    ):
        # reject dropped legacy kwargs, all offenders in one TypeError
        forbidden_present = [k for k in ("nphases", "Constit") if k in legacy_kwargs]
        unknown = sorted(set(legacy_kwargs) - {"nphases", "Constit"})
        if forbidden_present or unknown:
            parts = []
            if forbidden_present:
                parts.append(
                    f"legacy kwargs no longer accepted: {', '.join(forbidden_present)} "
                    "(pass domain_manager: MaterialDomainManager and "
                    "materials: dict[int, constitutive_model] instead)"
                )
            if unknown:
                parts.append(f"unexpected kwargs: {', '.join(unknown)}")
            raise TypeError("SimData.__init__: " + "; ".join(parts))
        self._pf_lipschitz_safety = float(pf_lipschitz_safety)
        if not math.isfinite(self._pf_lipschitz_safety) or self._pf_lipschitz_safety < 1.0:
            raise ValueError(
                "SimData: pf_lipschitz_safety must be finite and >= 1.0; "
                f"got {pf_lipschitz_safety!r}."
            )

        self.default_fp = default_fp
        self.safety = 1e-6  # floor for PF preconditioner denominators
        self.TwoPi = 2.0 * np.pi
        self.dx = dx
        self.slab = slab
        self.global_dims = dims
        self.n_global_voxels = math.prod(int(n) for n in dims)
        if slab is not None:
            _check_slab(slab, dims, ndim, domain_manager, GOps, fft_backend)
            dims = slab.local_dims
        self.spectral_modes = SpectralModes() if slab is None else slab.modes
        self.dims = dims
        self.ndim = ndim
        self.staggered = Solver == "Implicit_Stag"
        # Opt-in: shrink the dead Dstrain/Ddamage/Stag_strain to 1-element stubs (strain_nr is live).
        # Off by default because tests pin their full-grid shape.
        self.stub_dead_staging_fields = bool(stub_dead_staging_fields)
        # Opt-in, off by default: see ``CohesiveJumpInverses``.
        self.cache_cohesive_jump_inverses = bool(cache_cohesive_jump_inverses)
        self._cohesive_jump_inverses = {}
        self._cohesive_jump_epoch = 0
        # solver-only composite Jacobian policy; the bridge sets the live value
        self.composite_jacobian_policy = "exact"
        self.composite_jacobian_floor = None
        self.Lap_freq = Lap_freq
        if ndim == 2:
            self.axis = ti.ij
        elif ndim == 3:
            self.axis = ti.ijk

        self.domain_manager = domain_manager
        self.materials = dict(materials) if materials is not None else {}
        self.n_materials = (
            len(domain_manager._materials)
            if hasattr(domain_manager, "_materials")
            else len(self.materials)
        )

        self.vec6 = ti.types.vector(6, self.default_fp)
        self.vec3 = ti.types.vector(3, self.default_fp)
        self.mat3 = ti.types.matrix(3, 3, self.default_fp)
        self.mat6 = ti.types.matrix(6, 6, self.default_fp)
        self.mat9 = ti.types.matrix(9, 9, self.default_fp)

        self.steps = steps
        if slab is None:
            self.Output = Output(
                steps,
                dims,
                output_folder,
                sim_name,
                default_fp=self.default_fp,
                delete_files=delete_files,
            )
        else:
            self.Output = SlabAverages(slab)
        # full-lattice fields (FFT chain)
        self.Xis_imag = ti.Vector.field(ndim + 1, self.default_fp)
        self.xi_flag = False
        self.Xis = ti.Vector.field(ndim + 1, self.default_fp)
        self.stress = ti.Matrix.field(ndim, ndim, self.default_fp)
        self.strain = ti.Matrix.field(ndim, ndim, self.default_fp)
        self.Ap_pf = ti.field(self.default_fp)
        self.b_mech = ti.Matrix.field(ndim, ndim, self.default_fp)
        self.b_pf = ti.field(self.default_fp)
        self._last_mechanical_stress_l2 = 0.0

        self.Dstrain = ti.Matrix.field(self.ndim, self.ndim, self.default_fp)
        self.strain_nr = ti.Matrix.field(self.ndim, self.ndim, self.default_fp)
        self.Stag_strain = ti.Matrix.field(self.ndim, self.ndim, self.default_fp)
        self.Ddamage = ti.Vector.field(2, self.default_fp)

        self._fields_builder = ti.FieldsBuilder()
        self.grid = self._fields_builder.dense(self.axis, dims)
        if slab is None:
            self.grid.place(self.Xis, self.Xis_imag)
        else:
            symbols = self._fields_builder.dense(self.axis, slab.spectral_dims)
            symbols.place(self.Xis, self.Xis_imag)
        self.grid.place(
            self.stress,
            self.strain,
            self.Ap_pf,
            self.b_mech,
            self.b_pf,
        )

        if self.staggered:
            if self.stub_dead_staging_fields:
                # strain_nr stays full-grid: it is live
                _stub = self._fields_builder.dense(ti.i, 1)
                _stub.place(
                    self.Dstrain,
                    self.Ddamage,
                    self.Stag_strain,
                )
                self.grid.place(self.strain_nr)
            else:
                self.grid.place(
                    self.Dstrain,
                    self.Ddamage,
                    self.strain_nr,
                    self.Stag_strain,
                )
        else:
            _stub = self._fields_builder.dense(ti.i, 1)
            _stub.place(
                self.Dstrain,
                self.Ddamage,
                self.strain_nr,
                self.Stag_strain,
            )

        # Compact-dof allocation (floored at 1); a missing dof map is a manager bug, so fail loud.
        if not hasattr(domain_manager, "pff_dof_map"):
            raise AttributeError(
                "domain_manager.pff_dof_map is missing — call "
                "MaterialDomainManager.build_pff_dof_map() before "
                "constructing SimData."
            )
        if not hasattr(domain_manager, "plastic_dof_map"):
            raise AttributeError(
                "domain_manager.plastic_dof_map is missing — call "
                "MaterialDomainManager.build_plastic_dof_map() before "
                "constructing SimData."
            )
        pff_map = domain_manager.pff_dof_map
        plastic_map = domain_manager.plastic_dof_map

        pff_alloc = _compact_field_size(pff_map.ndof)
        plastic_alloc = _compact_field_size(plastic_map.ndof)

        self.damage = ti.field(self.default_fp)
        self.History = ti.field(self.default_fp)
        self._fields_builder.dense(ti.i, pff_alloc).place(self.damage, self.History)

        # committed small-strain plastic state; ``*_t`` names alias the same storage
        self.peeq = ti.field(self.default_fp)
        self.El_Temp = ti.field(self.default_fp)
        self.peeq_t = self.peeq
        self.temperature_t = self.El_Temp
        self.d_s = ti.field(self.default_fp)
        self.d_t = ti.field(self.default_fp)
        self.strain_t = ti.Matrix.field(3, 3, self.default_fp)
        self.stress_t = ti.Matrix.field(3, 3, self.default_fp)
        self.stress_new = ti.Matrix.field(3, 3, self.default_fp)
        self.peeq_new = ti.field(self.default_fp)
        self.temperature_new = ti.field(self.default_fp)
        self.Cep_cache = ti.Matrix.field(6, 6, self.default_fp)
        self._fields_builder.dense(ti.i, plastic_alloc).place(
            self.peeq,
            self.El_Temp,
            self.d_s,
            self.d_t,
            self.strain_t,
            self.stress_t,
            self.stress_new,
            self.peeq_new,
            self.temperature_new,
            self.Cep_cache,
        )

        # Finite-strain plastic history (full lattice, only with a plastic domain): be_t (elastic Finger,
        # init I), ep_t (init 0), be_new/ep_new (return-map outputs, rolled over at convergence).
        _formulation_early = getattr(GOps, "formulation", "small_strain")
        # The same on every rank, also on one without a plastic voxel.
        any_plastic = (plastic_map.ndof if slab is None else domain_manager.facts.plastic_ndof) > 0
        self.has_plastic_small_strain = _formulation_early == "small_strain" and any_plastic
        if self.has_plastic_small_strain:
            assert self.ndim == 3, "small-strain plasticity uses 3D raw Voigt state"
        self.has_plastic_finite_strain = _formulation_early == "finite_strain" and any_plastic
        # finite composite domains present (kind stamped by the bridge, never inferred from an id)
        self.has_composite_finite = _formulation_early == "finite_strain" and any(
            getattr(d, "constitutive_kind", "standard") != "standard"
            for d in domain_manager.domains
        )
        # host count of pair local-solve launches: Apply_C_deps must never trigger one
        self.composite_pair_solve_launches = 0
        # host count of Taylor-mixture evaluations (same replay discipline as the pair cache)
        self.composite_taylor_eval_launches = 0
        if self.has_plastic_finite_strain and any(
            callable(getattr(m, "eval_pk1_state_diagnostics", None))
            for m in self.materials.values()
        ):
            # registered Hencky bricks (state seam) are inlined into _eval_plastic_constitutive;
            # same host-side guard as tifem's enable_finite_strain_state_route, decided before any JIT
            self._require_safe_cfg_optimization()
        if self.has_plastic_finite_strain:
            # finite strain is 3-D only (3x3 history, 9x9 K4 index math)
            assert self.ndim == 3, (
                "finite-strain plastic path is 3D-only (be/K4 cache index math assumes ndim==3)"
            )
            self.be_t = ti.Matrix.field(3, 3, self.default_fp)
            self.ep_t = ti.field(self.default_fp)
            self.be_new = ti.Matrix.field(3, 3, self.default_fp)
            self.ep_new = ti.field(self.default_fp)
            self.grid.place(self.be_t, self.ep_t, self.be_new, self.ep_new)
            # Single-pass return-map cache: P_cache and K4_cache (dP_ij/dF_kl at [i*3+j, k*3+l]) are evaluated
            # once per Newton iterate; Calc_Stress and Apply_C_deps only read them. F_t: start-of-increment F.
            self.P_cache = ti.Matrix.field(3, 3, self.default_fp)
            self.K4_cache = ti.Matrix.field(9, 9, self.default_fp)
            self.F_t = ti.Matrix.field(3, 3, self.default_fp)
            self.grid.place(self.P_cache, self.K4_cache, self.F_t)
        else:
            self.be_t = None
            self.ep_t = None
            self.be_new = None
            self.ep_new = None
            self.P_cache = None
            self.K4_cache = None
            self.F_t = None

        # scalar reductions, not on the SimData FieldsBuilder
        self.A_avg = ti.field(self.default_fp, shape=())
        self.G_over_L = ti.field(self.default_fp, shape=())
        self.G_times_L = ti.field(self.default_fp, shape=())
        # analytic FISTA bound reductions (rho_D setup-static; mass/k0 maxima per call)
        self._pf_rho_D_field = ti.field(self.default_fp, shape=())
        self._pf_mass_max_field = ti.field(self.default_fp, shape=())
        self._pf_k0_max_field = ti.field(self.default_fp, shape=())
        self._pf_residual_scale_max_field = ti.field(self.default_fp, shape=())
        self._pf_residual_scale_invalid_field = ti.field(ti.i32, shape=())
        self._pf_rho_D: float | None = None
        self._last_pf_lipschitz_components: dict[str, float] = {}
        # Duvaut-Lions viscosity of channel 0: mu = tau a0 / dt; ``enabled`` is a ti.template() kernel arg
        self._pf_visc_enabled: bool = False
        self._pf_visc_mu: float = 0.0
        # opt-in per-axis PF regularization; None keeps the isotropic kernels
        self._pf_ell_ratio = None
        self._pf_ell_enabled = False
        # generation token: every supported ell-field mutation advances it
        self._pf_ell_generation = 0
        self._pf_ell_axes: tuple[float, float, float] | None = None
        self._pf_ell_ref: float | None = None
        self._pf_ell_ratio_max = 1.0
        self._pf_ell_ratio_mean = 1.0
        # constituent-mixture bulk gradient coefficient K_b(x); None keeps Mult_Q per-domain
        self._pf_bulk_k = None
        self._pf_bulk_k_snode = None
        self._pf_bulk_k_max = 0.0
        self.constitutive_dt = ti.field(self.default_fp, shape=())
        self.local_constitutive_failed = ti.field(ti.i32, shape=())
        # first (smallest) failing flat voxel of a composite local solve, via atomic_min
        self.composite_failed_voxel = ti.field(ti.i32, shape=())
        # Taylor-path failure reason, aggregated over the domain by atomic_max
        self.composite_taylor_failed_reason = ti.field(ti.i32, shape=())

        # finalize before SimManager / SimDataBridge open their own builders
        self._fields_builder.finalize()

        # torch tensors, allocated after finalize, on the caller's device (cuda/cpu if None)
        _torch_dtype = torch.float64 if self.default_fp == ti.f64 else torch.float32
        if torch_device is not None:
            _device = torch.device(torch_device)
        else:
            _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # The slab projection works on Taichi fields alone, which saves these 18 values per voxel.
        self._res1 = self._res2 = None
        if slab is None:
            self._res1 = torch.zeros((*dims, ndim, ndim), dtype=_torch_dtype, device=_device)
            self._res2 = torch.zeros((*dims, ndim, ndim), dtype=_torch_dtype, device=_device)

        self.A_avg[None] = 0.0
        self.G_over_L[None] = 0.0
        self.G_times_L[None] = 0.0
        self._pf_rho_D_field[None] = 0.0
        self._pf_mass_max_field[None] = 0.0
        self._pf_k0_max_field[None] = 0.0
        self.constitutive_dt[None] = 0.0
        self.local_constitutive_failed[None] = 0
        self.composite_failed_voxel[None] = _COMPOSITE_NO_FAILURE
        self.composite_taylor_failed_reason[None] = 0

        # El_Temp: common T_ref of all materials if they agree, else 293 K
        T_ref_default = 293.0
        if self.materials:
            T_refs = {_lookup_T_ref(self.materials.get(mat_id)) for mat_id in self.materials}
            if len(T_refs) == 1:
                T_ref_default = T_refs.pop()
        self.El_Temp.fill(T_ref_default)

        # injected backend, else the PyTorch default
        if slab is not None:
            self.fft = _RefusedOnSlabs("the serial FFT")
        elif fft_backend is None:
            from tifft.Math.fft_torch import FFT3D_Torch as _FFT3D_default

            self.fft = _FFT3D_default(self.dims)
        elif hasattr(fft_backend, "backend_obj"):
            self.fft = fft_backend.backend_obj
        else:
            self.fft = fft_backend
        self.fft_backend = fft_backend

        self.GOps = GOps
        if slab is None:
            self.GOps.fill_Xi(self.Xis, self.Xis_imag)
            self.prepare_pf_spectral_bound()
        else:
            # The bound is a collective, so its first reader prepares it.
            self.GOps.fill_Xi_modes(self.Xis, self.Xis_imag, self.spectral_modes)

        # formulation comes from the bound Green operator; Calc_Stress/Apply_C_deps dispatch on it
        self.formulation = getattr(GOps, "formulation", "small_strain")
        self.finite_strain = self.formulation == "finite_strain"

        # orientation: orient_id is an indexed gather (id 0 = identity); unoriented paths never compile it
        self.has_orientation = bool(
            getattr(domain_manager, "R_palette", None) is not None
            and domain_manager.R_palette.shape[0] > 1
        )

        # per-PFF-domain dispatch trace of the last LHS build
        self._last_pff_diagnostics: list[dict] = []

        # c_alpha > 0 checked once (fixed after binding)
        self._audit_c_alpha_for_pff_materials()

        self.zero_fields(Solver)
        self.temperature_t.fill(T_ref_default)

        # finite strain: strain carries F, seeded to I so strain += DbarF gives barF
        if self.finite_strain:
            self._seed_strain_identity()

        # finite-strain plastic history: be_t = I, ep_t = 0
        if self.has_plastic_finite_strain:
            self._init_be_identity()  # be_t = be_new = F_t = I
            self.ep_t.fill(0.0)
            self.be_new.fill(0.0)
            self.ep_new.fill(0.0)
            self.P_cache.fill(0.0)
            self.K4_cache.fill(0.0)

        if self.has_plastic_small_strain:
            self.strain_t.fill(0.0)
            self.stress_t.fill(0.0)
            self.stress_new.fill(0.0)
            self.peeq_new.fill(0.0)
            self.temperature_new.copy_from(self.temperature_t)
            self.Cep_cache.fill(0.0)

    @property
    def res1(self):
        """Real part of the Torch FFT scratch, ``(*dims, 3, 3)``; refused on x slabs."""
        self._serial_only("the Torch FFT scratch")
        return self._res1

    @property
    def res2(self):
        """Imaginary part of the Torch FFT scratch; refused on x slabs."""
        self._serial_only("the Torch FFT scratch")
        return self._res2

    @ti.kernel
    def _seed_strain_identity(self):
        """Seed the finite-strain carrier ``strain`` (= F) to the identity (P = 0)."""
        I3 = ti.Matrix.identity(self.default_fp, 3)
        for I in ti.grouped(self.strain):
            self.strain[I] = I3

    @ti.kernel
    def _init_be_identity(self):
        """Seed ``be_t`` and ``F_t`` to the identity (undeformed reference)."""
        I3 = ti.Matrix.identity(self.default_fp, 3)
        for I in ti.grouped(self.be_t):
            self.be_t[I] = I3
            self.F_t[I] = I3

    def rollover_history(self):
        """End-of-increment history rollover; no-op without a finite-strain plastic domain."""
        if not self.has_plastic_finite_strain:
            return
        self._rollover_history_kernel()

    def set_time_increment(self, dt: float) -> None:
        """Set the positive physical increment used by constitutive updates."""
        dt_value = float(dt)
        if not np.isfinite(dt_value) or dt_value <= 0.0:
            raise ValueError(f"constitutive dt must be finite and > 0; got {dt!r}")
        self.constitutive_dt[None] = dt_value

    def commit_small_strain_state(self) -> None:
        """Commit the converged candidate state for every plastic domain."""
        if not self.has_plastic_small_strain:
            return
        self.local_constitutive_failed[None] = 0
        for domain in self.domain_manager.domains:
            if domain.phys_flags & PHYS_PLASTIC:
                self._commit_small_strain_domain(domain.voxel_indices)

    @ti.kernel
    def _commit_small_strain_domain(self, idx_list: ti.template()):
        """Candidate -> committed after global convergence only."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            dof = self.domain_manager.plastic_dof_map.voxel_to_dof[I]
            eps = self.strain[I]
            self.strain_t[dof] = 0.5 * (eps + eps.transpose())
            self.stress_t[dof] = self.stress_new[dof]
            self.peeq_t[dof] = self.peeq_new[dof]
            self.temperature_t[dof] = self.temperature_new[dof]
            self.stress[I] = self.stress_new[dof]

    @ti.kernel
    def _rollover_history_kernel(self):
        """``be_t <- be_new``, ``ep_t <- ep_new``, ``F_t <- F`` after Newton convergence."""
        for I in ti.grouped(self.be_t):
            self.be_t[I] = self.be_new[I]
            self.ep_t[I] = self.ep_new[I]
            self.F_t[I] = self.strain[I]

    def zero_fields(self, Solver):
        """Zero the workspace fields. Preserves El_Temp's T_ref initialisation."""
        if self.slab is None:
            self.res1.zero_()
            self.res2.zero_()
        self.stress.fill(0.0)
        self.strain.fill(0.0)
        self.damage.fill(0.0)
        self.History.fill(0.0)
        self.peeq.fill(0.0)
        self.strain_t.fill(0.0)
        self.stress_t.fill(0.0)
        self.stress_new.fill(0.0)
        self.peeq_new.fill(0.0)
        self.temperature_new.fill(0.0)
        self.Cep_cache.fill(0.0)
        self.d_s.fill(0.0)
        self.d_t.fill(0.0)
        self.Ap_pf.fill(0.0)
        self.b_mech.fill(0.0)
        self.b_pf.fill(0.0)
        if Solver == "Implicit_Stag":
            self.Dstrain.fill(0.0)
            self.strain_nr.fill(0.0)
            self.Stag_strain.fill(0.0)
            self.Ddamage.fill(0.0)

    @ti.func
    def _read_damage_at(self, I):
        """Return ``damage[dof]`` if ``I`` maps to a PFF dof, else 0.0."""
        dof = self.domain_manager.pff_dof_map.voxel_to_dof[I]
        out = ti.cast(0.0, self.default_fp)
        if dof >= 0:
            out = self.damage[dof]
        return out

    @ti.func
    def _write_damage_at(self, I, val: float):
        """Store ``val`` into ``damage[dof]`` if ``I`` maps to a PFF dof."""
        dof = self.domain_manager.pff_dof_map.voxel_to_dof[I]
        if dof >= 0:
            self.damage[dof] = val

    @ti.func
    def _read_history_at(self, I):
        dof = self.domain_manager.pff_dof_map.voxel_to_dof[I]
        out = ti.cast(0.0, self.default_fp)
        if dof >= 0:
            out = self.History[dof]
        return out

    @ti.func
    def _write_history_at(self, I, val: float):
        dof = self.domain_manager.pff_dof_map.voxel_to_dof[I]
        if dof >= 0:
            self.History[dof] = val

    @ti.func
    def _read_peeq_at(self, I):
        dof = self.domain_manager.plastic_dof_map.voxel_to_dof[I]
        out = ti.cast(0.0, self.default_fp)
        if dof >= 0:
            out = self.peeq[dof]
        return out

    @ti.func
    def _read_El_Temp_at(self, I):
        dof = self.domain_manager.plastic_dof_map.voxel_to_dof[I]
        out = ti.cast(0.0, self.default_fp)
        if dof >= 0:
            out = self.El_Temp[dof]
        return out

    @ti.func
    def _read_d_s_at(self, I):
        dof = self.domain_manager.plastic_dof_map.voxel_to_dof[I]
        out = ti.cast(0.0, self.default_fp)
        if dof >= 0:
            out = self.d_s[dof]
        return out

    @ti.func
    def _read_d_t_at(self, I):
        dof = self.domain_manager.plastic_dof_map.voxel_to_dof[I]
        out = ti.cast(0.0, self.default_fp)
        if dof >= 0:
            out = self.d_t[dof]
        return out

    @ti.func
    def _write_peeq_at(self, I, val: float):
        dof = self.domain_manager.plastic_dof_map.voxel_to_dof[I]
        if dof >= 0:
            self.peeq[dof] = val

    @ti.func
    def _write_El_Temp_at(self, I, val: float):
        dof = self.domain_manager.plastic_dof_map.voxel_to_dof[I]
        if dof >= 0:
            self.El_Temp[dof] = val

    @ti.func
    def _write_d_s_at(self, I, val: float):
        dof = self.domain_manager.plastic_dof_map.voxel_to_dof[I]
        if dof >= 0:
            self.d_s[dof] = val

    @ti.func
    def _write_d_t_at(self, I, val: float):
        dof = self.domain_manager.plastic_dof_map.voxel_to_dof[I]
        if dof >= 0:
            self.d_t[dof] = val

    @ti.func
    def _unflatten(self, flat_idx: ti.i32):
        """C-order flat index ``x*(ny*nz) + y*nz + z`` -> ``ti.Vector([x, y, z])``."""
        ny = ti.static(self.dims[1])
        nz = ti.static(self.dims[2])
        x = flat_idx // (ny * nz)
        y = (flat_idx // nz) % ny
        z = flat_idx % nz
        return ti.Vector([x, y, z])

    @ti.func
    def _sym(self, eps):
        """Return ``0.5 * (eps + eps.T)`` — the symmetric part of a 3x3 tensor."""
        return 0.5 * (eps + eps.transpose())

    def project_stress_perturbation(self):
        """``(res1, res2) <- F^-1[G : F[(res1, res2)]]``, the equilibrium projector, in place.

        Shared by ``Mech_RHS``, ``Mech_LHS`` and the reduced Schur coupling so none can drift.
        """
        self.fft.fft_tensor(self.res1, self.res2)
        ti.sync()
        self.Apply_Gop(self.res1, self.res2)
        ti.sync()
        self.fft.ifft_tensor(self.res1, self.res2)
        ti.sync()

    def enable_mechanical_field_fft(self, fft=None):
        """Route the mechanical operators through a field-owned FFT projection.

        On x slabs ``fft`` is the run's ``DistributedFFT``; the call is then a collective.
        """
        if (fft is None) != (self.slab is None):
            raise ValueError("a DistributedFFT is needed on x slabs, and only there")
        self._field_projector = (
            None
            if self.slab is None
            else self.slab.build("the mechanical projection", lambda: self._slab_projector(fft))
        )
        self._field_fft_enabled = True
        self.mechanical_cufft_calls = 0

    def _slab_projector(self, fft):
        from tifft.Math.slab_green import SlabGreenProjector

        return SlabGreenProjector(self, fft)

    def _mechanical_field_projector(self):
        if self._field_projector is None:
            if self.slab is not None:
                raise RuntimeError("the slab projection is closed")
            from tifft.Math.cufft_fields import MechanicalFieldProjector

            self._field_projector = MechanicalFieldProjector(self)
        return self._field_projector

    def close_mechanical_field_fft(self):
        project = self._field_projector
        if project is not None:
            project.close()
            self._field_projector = None

    def mech_lhs_fields(self, y, x):
        project = self._mechanical_field_projector()
        self._calc_mechanical_tangent_fields(x, project.stress)
        project.apply(y)
        self.mechanical_cufft_calls += 2

    def project_mechanical_fields(self, out, vector):
        self._mechanical_field_projector().apply_green_field(out, vector)
        self.mechanical_cufft_calls += 2

    @ti.kernel
    def _fill_mechanical_probe(
        self, out: ti.template(), i: ti.template(), j: ti.template(), scale: ti.f64
    ):
        for I in ti.grouped(out):
            value = ti.Matrix.zero(self.default_fp, 3, 3)
            value[i, j] = scale
            value[j, i] = scale
            out[I] = value

    def mechanical_tangent_probe_fields(self, i, j, scale=1.0):
        """Produce a local tangent probe without FFTs or tensor staging."""
        project = self._mechanical_field_projector()
        probe = project.local_probe_workspace()
        self._fill_mechanical_probe(probe, i, j, scale)
        self._calc_mechanical_tangent_fields(probe, project.stress)
        return project.stress

    def _calc_mechanical_tangent_fields(self, x, out):
        for domain in self.domain_manager.domains:
            if not self.finite_strain and self._small_special_field(domain, x, out, False):
                continue
            kind = getattr(domain, "constitutive_kind", "standard")
            if self.finite_strain and kind in ("composite_pair", "composite_multiphase"):
                cache = domain.composite_finite_cache
                if cache is None:
                    raise RuntimeError(
                        "Finite composite field tangent needs an attached local cache"
                    )
                self._finite_cached_tangent_field(
                    domain.voxel_indices, cache.K4_cache, x, out, True
                )
                continue
            cm = self.materials[domain.mat_id]
            degr = self._select_degradation_func(cm)
            if self.finite_strain:
                if getattr(cm, "requires_history", False):
                    self._finite_cached_tangent_field(
                        domain.voxel_indices, self.K4_cache, x, out, False
                    )
                else:
                    self._finite_tangent_field(domain.voxel_indices, cm, degr, x, out)
            elif domain.phys_flags & PHYS_PLASTIC:
                with _FastMathOffForF32(self.default_fp):
                    self._plastic_tangent_field(domain.voxel_indices, x, out)
            else:
                self._elastic_tangent_field(
                    domain.voxel_indices, cm.StressModel.elastic, degr, x, out
                )

    def _calc_mechanical_stress_fields(self, out):
        """Evaluate stress and trial constitutive caches without spectral projection."""
        self.invalidate_cohesive_jump_inverses()
        if (
            self.has_plastic_small_strain
            or self.has_plastic_finite_strain
            or self.has_composite_finite
        ):
            self.local_constitutive_failed[None] = 0
        if self.has_composite_finite:
            self.composite_failed_voxel[None] = _COMPOSITE_NO_FAILURE
            self.composite_taylor_failed_reason[None] = 0
        for domain in self.domain_manager.domains:
            if not self.finite_strain and self._small_special_field(domain, self.strain, out, True):
                continue
            kind = getattr(domain, "constitutive_kind", "standard")
            if self.finite_strain and kind in ("composite_pair", "composite_multiphase"):
                if kind == "composite_pair":
                    self._launch_composite_pair_solve(domain)
                else:
                    self._launch_composite_multiphase_taylor(domain)
                self._finite_cached_stress_field(
                    domain.voxel_indices,
                    domain.composite_finite_cache.P_cache,
                    out,
                    True,
                )
                continue
            cm = self.materials[domain.mat_id]
            degr = self._select_degradation_func(cm)
            if self.finite_strain:
                if getattr(cm, "requires_history", False):
                    self._eval_plastic_constitutive(domain.voxel_indices, cm)
                    self._finite_cached_stress_field(domain.voxel_indices, self.P_cache, out, False)
                else:
                    self._finite_stress_field(domain.voxel_indices, cm, degr, out)
            elif domain.phys_flags & PHYS_PLASTIC:
                j2 = isinstance(cm, J2RadialReturnBehaviour)
                if j2:
                    self._plastic_stress_field(domain.voxel_indices, cm, out, True)
                else:
                    with _FastMathOffForF32(self.default_fp):
                        self._plastic_stress_field(domain.voxel_indices, cm, out, False)
            else:
                self._elastic_stress_field(domain.voxel_indices, cm.StressModel.elastic, degr, out)

    def refresh_final_mechanical_constitutive(self):
        """Refresh trial state at the accepted Newton iterate, without another FFT."""
        if getattr(self, "_field_fft_enabled", False):
            self._calc_mechanical_stress_fields(self._mechanical_field_projector().stress)
        else:
            self.Calc_Stress(self.res1, self.res2)

    def Mech_RHS(self, *, capture_stress_norm: bool = False):
        """Build ``-F⁻¹[G:F[σᵢ]]`` and optionally retain ``||σᵢ||₂``."""
        if getattr(self, "_field_fft_enabled", False):
            project = self._mechanical_field_projector()
            self._calc_mechanical_stress_fields(project.stress)
            if capture_stress_norm:
                self._last_mechanical_stress_l2 = float(np.sqrt(project.stress_norm_squared()))
            project.apply(self.b_mech, sign=-1.0)
            self.mechanical_cufft_calls += 2
            return
        self.Calc_Stress(self.res1, self.res2)
        ti.sync()
        if capture_stress_norm:
            self._last_mechanical_stress_l2 = float(np.sqrt(self._stress_norm_squared(self.res1)))
        self.project_stress_perturbation()
        self.Copy_Stress(self.res1)
        ti.sync()

    def _small_special_field(self, domain, x, out, residual):
        """Apply nonstandard small-strain carriers using the same live coefficients."""
        indices = domain.voxel_indices
        policy = "exact" if residual else str(self.composite_jacobian_policy)
        floor = self._composite_operator_floor() if policy == "floor" else 0.0
        undamaged = policy == "undamaged"
        C_eff = self._composite_linear_c_eff(domain)
        if C_eff is not None:
            local = self._local_czm_for(domain)
            if local is not None:
                if residual and str(getattr(local, "residual_mode", "nonlinear")) == "nonlinear":
                    self._refresh_local_czm_state(domain, with_tangent=True, strict=False)
                    self._finite_cached_stress_field(indices, local.stress_cache, out, True)
                else:
                    self._small_compact_field(
                        indices, local.C_alg_p2, self._identity_degradation, x, out, residual, 0.0
                    )
                return True
            cohesive = self._composite_cohesive_for(domain)
            if cohesive is not None:
                self._small_pair_cohesive_field(
                    indices,
                    C_eff,
                    cohesive,
                    domain.composite_pf.PF_Spall.degradation_local,
                    float(cohesive.params["kappa_Gamma"]),
                    x,
                    out,
                    residual,
                    undamaged,
                    floor,
                )
                return True
            degr = (
                self._identity_degradation
                if undamaged
                else self._composite_degradation_func(domain)
            )
            self._small_compact_field(indices, C_eff, degr, x, out, residual, floor)
            return True

        cm = self.materials[domain.mat_id]
        yarn = self._yarn_cohesive_for(domain)
        if yarn is not None:
            self._small_yarn_cohesive_field(
                indices,
                cm.StressModel.elastic,
                yarn,
                cm.PF_Spall.degradation_local,
                float(yarn.params["kappa_Gamma"]),
                x,
                out,
                residual,
                undamaged,
                floor,
            )
            return True
        if domain.phys_flags & PHYS_PLASTIC:
            return False
        fiber = getattr(cm, "fiber_modal", None)
        if fiber is not None:
            self._small_fiber_field(indices, fiber, cm.fiber_modal_phi, x, out, residual)
            return True
        if callable(getattr(cm, "eval_spectral_pf", None)):
            self._small_spectral_field(indices, cm, x, out, residual)
            return True
        return False

    @ti.func
    def _field_current_strain(self, I):
        eps = self.strain[I]
        if ti.static(self.staggered):
            eps = self.strain_nr[I]
        return eps

    @ti.kernel
    def _small_compact_field(
        self,
        indices: ti.template(),
        C: ti.template(),
        degradation: ti.template(),
        x: ti.template(),
        out: ti.template(),
        residual: ti.template(),
        floor: ti.f64,
    ):
        for k in range(indices.shape[0]):
            I = self._unflatten(indices[k])
            value = x[I]
            if ti.static(residual):
                value = self._field_current_strain(I)
            g = self._degrade_at(degradation, self._read_damage_at(I), I)
            if floor > 0.0:
                g = ti.max(g, floor)
            out[I] = g * self._contract_composite_C_eff_p2(C, k, value)

    @ti.kernel
    def _small_pair_cohesive_field(
        self,
        indices: ti.template(),
        C: ti.template(),
        coh: ti.template(),
        degradation: ti.template(),
        kappa: ti.f64,
        x: ti.template(),
        out: ti.template(),
        residual: ti.template(),
        undamaged: ti.template(),
        floor: ti.f64,
    ):
        for k in range(indices.shape[0]):
            I = self._unflatten(indices[k])
            value = x[I]
            if ti.static(residual):
                value = self._field_current_strain(I)
            w = ti.cast(1.0, self.default_fp)
            if ti.static(not undamaged):
                w = degradation(self._read_damage_at(I), coh.a1[k], kappa, self._pf_ratio_at(I))
                if ti.static(not residual):
                    w = ti.max(w, floor)
            sigma, _delta = self._cohesive_boxel_response(
                C,
                coh.acoustic_eff,
                coh.normal_unit,
                coh.eta_Gamma,
                coh.K_n,
                coh.K_s,
                coh.contact_state,
                k,
                w,
                value,
            )
            out[I] = sigma

    @ti.kernel
    def _small_yarn_cohesive_field(
        self,
        indices: ti.template(),
        elastic: ti.template(),
        coh: ti.template(),
        degradation: ti.template(),
        kappa: ti.f64,
        x: ti.template(),
        out: ti.template(),
        residual: ti.template(),
        undamaged: ti.template(),
        floor: ti.f64,
    ):
        for k in range(indices.shape[0]):
            I = self._unflatten(indices[k])
            value = x[I]
            if ti.static(residual):
                value = self._field_current_strain(I)
            w, w_f = ti.cast(1.0, self.default_fp), ti.cast(1.0, self.default_fp)
            if ti.static(not undamaged):
                w = degradation(self._read_damage_at(I), coh.a1[k], kappa, self._pf_ratio_at(I))
                if ti.static(not residual):
                    w = ti.max(w, floor)
                w_f = self._yarn_fiber_degradation(coh, k, floor)
            sigma, _delta = self._yarn_boxel_response(elastic, coh, k, I, w, w_f, value)
            out[I] = sigma

    @ti.kernel
    def _small_fiber_field(
        self,
        indices: ti.template(),
        law: ti.template(),
        phi: ti.template(),
        x: ti.template(),
        out: ti.template(),
        residual: ti.template(),
    ):
        for k in range(indices.shape[0]):
            I = self._unflatten(indices[k])
            e = self._field_current_strain(I)
            d = self._read_damage_at(I)
            if ti.static(residual):
                out[I] = law.stress(e, d, phi[I])
            else:
                out[I] = law.apply_tangent(e, d, phi[I], x[I])

    @ti.kernel
    def _small_spectral_field(
        self,
        indices: ti.template(),
        material: ti.template(),
        x: ti.template(),
        out: ti.template(),
        residual: ti.template(),
    ):
        for k in range(indices.shape[0]):
            I = self._unflatten(indices[k])
            e = self._field_current_strain(I)
            d = self._read_damage_at(I)
            if ti.static(residual):
                sigma, _tangent, _plus, _minus = material.eval_spectral_pf(e, d)
                out[I] = sigma
            else:
                out[I] = material.apply_spectral_pf_tangent(e, d, x[I])

    @ti.kernel
    def _finite_cached_stress_field(
        self,
        indices: ti.template(),
        stress: ti.template(),
        out: ti.template(),
        compact: ti.template(),
    ):
        for k in range(indices.shape[0]):
            I = self._unflatten(indices[k])
            value = self.mat3(0.0)
            if ti.static(compact):
                for i, j in ti.static(ti.ndrange(3, 3)):
                    value[i, j] = stress[k, i, j]
            else:
                value = stress[I]
            out[I] = value

    @ti.kernel
    def _finite_cached_tangent_field(
        self,
        indices: ti.template(),
        tangent: ti.template(),
        x: ti.template(),
        out: ti.template(),
        compact: ti.template(),
    ):
        for k in range(indices.shape[0]):
            I = self._unflatten(indices[k])
            dF = x[I]
            value = self.mat3(0.0)
            for i, j in ti.static(ti.ndrange(3, 3)):
                acc = ti.cast(0.0, self.default_fp)
                for a, b in ti.static(ti.ndrange(3, 3)):
                    if ti.static(compact):
                        acc += tangent[k, 3 * i + j, 3 * a + b] * dF[a, b]
                    else:
                        acc += tangent[I][3 * i + j, 3 * a + b] * dF[a, b]
                value[i, j] = acc
            out[I] = value

    def _composite_linear_c_eff(self, domain):
        """Compact ``C_eff_p2`` of a composite domain (kind never inferred from a runtime id)."""
        kind = getattr(domain, "constitutive_kind", "standard")
        if kind not in ("composite_pair", "composite_multiphase"):
            return None
        data = getattr(domain, "composite_data", None)
        if data is None:
            raise RuntimeError(
                f"composite domain mat_id={domain.mat_id} kind={kind} "
                "has no compact C_eff_p2; attach_composite_compact_fields "
                "must run before Calc_Stress / Apply_C_deps"
            )
        if data.C_eff_p2 is None:
            # a finite-family pair has no linear C_eff
            raise RuntimeError(
                f"composite domain mat_id={domain.mat_id} carries a "
                "finite-family compact record (C_eff_p2 is None) but was "
                "dispatched on the small-strain path; finite composite "
                "domains require formulation='finite_strain'."
            )
        return data.C_eff_p2

    def _composite_degradation_func(self, domain):
        """``g(phi)`` of a composite boxel via its ComBo-PF carrier (``UniPF_Frac.degradation``); identity if none."""
        pf_carrier = getattr(domain, "composite_pf", None)
        if pf_carrier is None:
            return self._identity_degradation
        return self._select_degradation_func(pf_carrier)

    def _composite_degradation_slope_func(self, domain):
        """``g'(phi)`` sibling of ``_composite_degradation_func`` (reduced-Schur ``B`` only)."""
        pf_carrier = getattr(domain, "composite_pf", None)
        if pf_carrier is None:
            return self._identity_degradation_slope
        return self._select_degradation_slope_func(pf_carrier)

    def _pf_carrier_for(self, domain):
        """Object carrying this domain's ``UniPF_Frac`` adapters (composite domains carry their own)."""
        pf_carrier = getattr(domain, "composite_pf", None)
        if pf_carrier is not None:
            return pf_carrier
        return self.materials[domain.mat_id]

    @staticmethod
    def _require_safe_cfg_optimization():
        """Refuse Taichi configs that silently corrupt the R4 tangent (see lesson L126).

        Measured (Taichi 1.7.4 / LLVM 15 / arm64 / f64): only advanced_optimization=1, opt_level>=1,
        cfg_optimization=1 is wrong; set ``TI_CFG_OPTIMIZATION=0`` or
        ``ti.init(..., cfg_optimization=False)``. Unknown settings are refused too.
        Identical to tifem's ``FE_integrator_Disp_Plastic._require_safe_cfg_optimization``.
        """
        settings = _live_taichi_optimizer_settings()
        if settings is None:
            raise RuntimeError(
                "SimData (registered finite-strain plastic route): could not read the live Taichi "
                "compile config, so it cannot be proven that the finite-strain R4 "
                "tangent will be computed correctly (see "
                "lesson L126). Initialise Taichi with "
                "ti.init(..., cfg_optimization=False) — or set TI_CFG_OPTIMIZATION=0 "
                "before ti.init — and construct SimData afterwards."
            )
        cfg_opt, advanced, opt_level = settings
        if cfg_opt and advanced and opt_level >= 1:
            raise RuntimeError(
                "SimData (registered finite-strain plastic route): refusing to arm the registered "
                "finite-strain return-map route under Taichi's CFG optimization "
                f"(cfg_optimization={cfg_opt}, advanced_optimization={advanced}, "
                f"opt_level={opt_level}). In that configuration the fused "
                "finite-strain dP/dF is returned near-zero but FINITE together "
                "with converged == 1, so the wrong tangent is undetectable at "
                "runtime: the cached K4 is silently wrong and the global "
                "Newton either stalls or converges to the wrong equilibrium. "
                "See lesson L126. Run with "
                "TI_CFG_OPTIMIZATION=0 (equivalently ti.init(..., "
                "cfg_optimization=False)); whole-kernel CSE and the remaining "
                "advanced optimizer passes stay enabled."
            )

    def Calc_Stress(self, res1, res2):
        """Per-domain stress dispatch into ``res1`` (``res2`` zeroed).

        Composite: ``g(phi) (C_eff_p2 : eps)``; plastic: one registered update with cached candidate
        state/tangent; otherwise Hooke with ``g(d)``. Finite strain writes PK1 ``P`` (laminate/Taylor/
        return-map caches filled once here). Plastic history is committed only by ``SimManager``.
        """
        self.invalidate_cohesive_jump_inverses()
        # failure flag covers this residual evaluation only; reset once so domains aggregate via atomic_max
        if (
            self.has_plastic_small_strain
            or self.has_plastic_finite_strain
            or self.has_composite_finite
        ):
            self.local_constitutive_failed[None] = 0
        if self.has_composite_finite:
            self.composite_failed_voxel[None] = _COMPOSITE_NO_FAILURE
            self.composite_taylor_failed_reason[None] = 0

        # finite strain: strain carries F; write PK1 P (not a symmetrized Cauchy stress)
        if self.finite_strain:
            for domain in self.domain_manager.domains:
                # composite pair: one local laminate solve per residual evaluation; ids map to descriptors
                kind = getattr(domain, "constitutive_kind", "standard")
                if kind == "composite_pair":
                    self._launch_composite_pair_solve(domain)
                    cache = domain.composite_finite_cache
                    self._copy_composite_pair_stress_cache(
                        domain.voxel_indices, cache.P_cache, res1, res2
                    )
                    continue
                if kind == "composite_multiphase":
                    # multiphase boxel: Taylor mixture of the four constituent laws, evaluated once
                    self._launch_composite_multiphase_taylor(domain)
                    cache = domain.composite_finite_cache
                    self._copy_composite_pair_stress_cache(
                        domain.voxel_indices, cache.P_cache, res1, res2
                    )
                    continue
                cm = self.materials[domain.mat_id]
                # history laws: one return map per voxel per iterate, cached (P, K4, be_new, ep_new)
                if getattr(cm, "requires_history", False):
                    self._eval_plastic_constitutive(domain.voxel_indices, cm)
                    self._copy_plastic_stress_cache(domain.voxel_indices, res1, res2)
                else:
                    # same degradation selector as the small-strain path (identity if damage-free)
                    degr = self._select_degradation_func(cm)
                    self._calc_stress_domain_finite(domain.voxel_indices, cm, degr, res1, res2)
            return
        for domain in self.domain_manager.domains:
            C_eff = self._composite_linear_c_eff(domain)
            if C_eff is not None:
                local = self._local_czm_for(domain)
                if local is not None:
                    if str(getattr(local, "residual_mode", "nonlinear")) == "nonlinear":
                        # nonlinear residual: surface-jump solve at the live strain; also refreshes the tangent at this iterate
                        self._refresh_local_czm_state(domain, with_tangent=True, strict=False)
                        self._copy_composite_pair_stress_cache(
                            domain.voxel_indices, local.stress_cache, res1, res2
                        )
                        continue
                    # elastic prefix: sigma_bar = C_alg : eps, exact only while every interface voxel is intact
                    self._calc_stress_domain_composite_linear(
                        domain.voxel_indices,
                        local.C_alg_p2,
                        self._identity_degradation,
                        res1,
                        res2,
                    )
                    continue
                coh = self._composite_cohesive_for(domain)
                if coh is not None:
                    # smeared-cohesive pair boxel: sigma = C_box(phi, contact) : eps, not g(phi) C_eff
                    pf = domain.composite_pf.PF_Spall
                    self._calc_stress_domain_composite_cohesive(
                        domain.voxel_indices,
                        C_eff,
                        coh.acoustic_eff,
                        coh.normal_unit,
                        coh.eta_Gamma,
                        coh.K_n,
                        coh.K_s,
                        coh.contact_state,
                        coh.a1,
                        pf.degradation_local,
                        coh.params["kappa_Gamma"],
                        res1,
                        res2,
                    )
                    continue
                degr = self._composite_degradation_func(domain)
                self._calc_stress_domain_composite_linear(
                    domain.voxel_indices, C_eff, degr, res1, res2
                )
                continue
            cm = self.materials[domain.mat_id]
            sm = cm.StressModel
            yarn = self._yarn_cohesive_for(domain)
            if yarn is not None:
                # yarn cohesive plane: exact stiffness degraded only across the plane
                self._calc_stress_domain_yarn_cohesive(
                    domain.voxel_indices,
                    sm.elastic,
                    yarn,
                    cm.PF_Spall.degradation_local,
                    yarn.params["kappa_Gamma"],
                    res1,
                    res2,
                )
                continue
            if domain.phys_flags & PHYS_PLASTIC:
                self._calc_stress_domain_plastic(domain.voxel_indices, cm, res1, res2)
            else:
                fiber_modal = getattr(cm, "fiber_modal", None)
                if fiber_modal is not None:
                    # opt-in fiber-modal tow law with a second damage field phi_F
                    self._calc_stress_domain_fiber_modal(
                        domain.voxel_indices, fiber_modal, cm.fiber_modal_phi, res1, res2
                    )
                elif callable(getattr(cm, "eval_spectral_pf", None)):
                    self._calc_stress_domain_spectral(
                        domain.voxel_indices, cm.eval_spectral_pf, res1, res2
                    )
                else:
                    degr = self._select_degradation_func(cm)
                    self._calc_stress_domain_elastic(
                        domain.voxel_indices, sm.elastic, degr, res1, res2
                    )

    # Orientation in the finite-strain stateless kernels (inlined, ti.static-gated):
    #   R = R_palette[orient_id[I]]; F_mat = R^T F R; (P_mat, A_mat) = eval_pk1(F_mat);
    #   P = R P_mat R^T; A = R4_rotate(A_mat, R) (flat i*27+j*9+k*3+l).
    # Inlined because a tuple-returning @ti.func with discarded outputs mis-compiles under Taichi 1.7.4.

    @ti.kernel
    def _calc_stress_domain_finite(
        self,
        idx_list: ti.template(),
        constit: ti.template(),
        degr_func: ti.template(),
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Degraded finite-strain PK1 stress ``res1[I] = g(d) eval_pk1(F[I])[0]`` (F unsymmetrized).

        Orientation is applied inline when ``has_orientation``; ``res2`` is zeroed.
        """
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            res1[I] = self._finite_pk1(I, constit, degr_func)
            res2[I] = self.mat3(0.0)

    @ti.kernel
    def _finite_stress_field(
        self,
        idx_list: ti.template(),
        constit: ti.template(),
        degr_func: ti.template(),
        out: ti.template(),
    ):
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            out[I] = self._finite_pk1(I, constit, degr_func)

    @ti.func
    def _finite_pk1(self, I, constit: ti.template(), degr_func: ti.template()):
        F = self.strain[I]
        P = self.mat3(0.0)
        if ti.static(self.has_orientation):
            # per-voxel rotate-in/out, R = R_palette[orient_id[I]] (indexed gather, no branch)
            R = self.domain_manager.R_palette[self.domain_manager.orient_id[I]]
            F_mat = R.transpose() @ F @ R
            P_mat, _A_mat = constit.eval_pk1(F_mat)
            P = R @ P_mat @ R.transpose()
        else:
            P, _dPdF = constit.eval_pk1(F)
        d = self._read_damage_at(I)
        return self._degrade_at(degr_func, d, I) * P

    @ti.kernel
    def _eval_plastic_constitutive(
        self,
        idx_list: ti.template(),
        constit: ti.template(),
    ):
        """Single-pass history return map: one ``eval_pk1(F, F_t, be_t, ep_t)`` per plastic voxel per iterate.

        Caches ``P_cache``, ``K4_cache[I][i*3+j, k*3+l] = dP_dF[i*27+j*9+k*3+l]``, ``be_new``, ``ep_new``;
        the tangent path replays ``K4_cache``. With orientation, F and F_t are rotated in, P and K4 out;
        be_t/ep_t stay in the material frame (R is constant under Total Lagrangian).
        """
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            F = self.strain[I]
            F_t = self.F_t[I]
            # material-frame history, never rotated (R is TL-constant)
            be_t = self.be_t[I]
            ep_t = self.ep_t[I]
            P = self.mat3(0.0)
            dP_dF = R4(0.0)
            be_n = self.mat3(0.0)
            ep_n = 0.0
            if ti.static(self.has_orientation):
                # per-voxel rotate-in/out, R = R_palette[orient_id[I]] (indexed gather, no branch)
                R = self.domain_manager.R_palette[self.domain_manager.orient_id[I]]
                F_mat = R.transpose() @ F @ R
                F_t_mat = R.transpose() @ F_t @ R
                # predeclare: branch-local assignments do not escape (lesson L130)
                P_mat = self.mat3(0.0)
                A_mat = R4(0.0)
                if ti.static(callable(getattr(constit, "eval_pk1_state_diagnostics", None))):
                    state = constit._default_state(F_mat, F_t_mat, be_t, ep_t)
                    (
                        P_mat,
                        A_mat,
                        be_n,
                        ep_n,
                        _tau,
                        _dgamma,
                        _iterations,
                        converged,
                        _plastic,
                    ) = constit.eval_pk1_state_diagnostics(state, _criterion_row(constit))
                    if converged == 0:
                        ti.atomic_max(self.local_constitutive_failed[None], 1)
                elif ti.static(callable(getattr(constit, "eval_pk1_converged", None))):
                    P_mat, A_mat, be_n, ep_n, converged = constit.eval_pk1_converged(
                        F_mat, F_t_mat, be_t, ep_t
                    )
                    if converged == 0:
                        ti.atomic_max(self.local_constitutive_failed[None], 1)
                else:
                    P_mat, A_mat, be_n, ep_n = constit.eval_pk1(F_mat, F_t_mat, be_t, ep_t)
                # rotate P and the R4 tangent out once, before caching
                P = R @ P_mat @ R.transpose()
                dP_dF = R4_rotate(A_mat, R)
            else:
                if ti.static(callable(getattr(constit, "eval_pk1_state_diagnostics", None))):
                    state = constit._default_state(F, F_t, be_t, ep_t)
                    (
                        P,
                        dP_dF,
                        be_n,
                        ep_n,
                        _tau,
                        _dgamma,
                        _iterations,
                        converged,
                        _plastic,
                    ) = constit.eval_pk1_state_diagnostics(state, _criterion_row(constit))
                    if converged == 0:
                        ti.atomic_max(self.local_constitutive_failed[None], 1)
                elif ti.static(callable(getattr(constit, "eval_pk1_converged", None))):
                    P, dP_dF, be_n, ep_n, converged = constit.eval_pk1_converged(F, F_t, be_t, ep_t)
                    if converged == 0:
                        ti.atomic_max(self.local_constitutive_failed[None], 1)
                else:
                    P, dP_dF, be_n, ep_n = constit.eval_pk1(F, F_t, be_t, ep_t)
            self.P_cache[I] = P
            # K4_cache[i*3+j, k*3+l] = dP_dF[i*27+j*9+k*3+l]
            for i, j in ti.static(ti.ndrange(self.ndim, self.ndim)):
                for k_, l_ in ti.static(ti.ndrange(self.ndim, self.ndim)):
                    self.K4_cache[I][i * 3 + j, k_ * 3 + l_] = dP_dF[i * 27 + j * 9 + k_ * 3 + l_]
            self.be_new[I] = be_n
            self.ep_new[I] = ep_n

    @ti.kernel
    def _copy_plastic_stress_cache(
        self,
        idx_list: ti.template(),
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Copy ``P_cache`` into ``res1`` (zero ``res2``); the return map is not re-run."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            res1[I] = self.P_cache[I]
            res2[I] = self.mat3(0.0)

    def _launch_composite_pair_solve(self, domain) -> None:
        """Run the local pair laminate solve once for one pair domain (``sigma0 = max`` of the laws' scales)."""
        desc = self.materials[domain.mat_id]
        law_plus = self.materials[int(desc.phase_plus_id)]
        law_minus = self.materials[int(desc.phase_minus_id)]
        opts = desc.local_solver if desc.local_solver is not None else (LocalSolverOptions())
        sigma0 = max(
            float(law_plus.reference_stress_scale()),
            float(law_minus.reference_stress_scale()),
        )
        cache = domain.composite_finite_cache
        data = domain.composite_data
        if cache is None or data is None:
            raise RuntimeError(
                f"composite pair domain mat_id={domain.mat_id} is missing its "
                "compact data/finite cache; attach_composite_compact_fields + "
                "attach_composite_finite_caches must run before Calc_Stress"
            )
        self._eval_composite_pair_constitutive(
            domain.voxel_indices,
            data.c_plus,
            data.normal_xyz,
            cache.a_cache,
            cache.P_cache,
            cache.K4_cache,
            cache.local_iterations,
            cache.local_converged,
            cache.backprojection_count,
            cache.failure_reason,
            law_plus,
            law_minus,
            sigma0,
            opts.rel_tol,
            opts.abs_tol,
            opts.max_iter,
            1 if opts.warm_start else 0,
            1 if opts.selective_backprojection else 0,
        )
        self.composite_pair_solve_launches += 1

    @ti.kernel
    def _eval_composite_pair_constitutive(
        self,
        idx_list: ti.template(),
        c_plus_f: ti.template(),
        normal_f: ti.template(),
        a_cache: ti.template(),
        p_cache: ti.template(),
        k4_cache: ti.template(),
        iterations_f: ti.template(),
        converged_f: ti.template(),
        backproj_f: ti.template(),
        reason_f: ti.template(),
        law_plus: ti.template(),
        law_minus: ti.template(),
        sigma0: float,
        rel_tol: float,
        abs_tol: float,
        max_iter: ti.i32,
        warm_start: ti.i32,
        backproject: ti.i32,
    ):
        """Single-pass local pair solve (ticonstit ``finite_local_solve_ti``) over one compact domain.

        Writes ``P_cache``/``K4_cache`` (zeros on failure), per-slot diagnostics and, on success only, the
        ``a_cache`` warm start. Failure sets ``local_constitutive_failed`` and atomic-mins the flat index
        into ``composite_failed_voxel``; no silent fallback.
        """
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            F_bar = self.strain[I]
            # f64 locals (finite ComBo is f64-only)
            normal_unit = ti.Vector([normal_f[k, 0], normal_f[k, 1], normal_f[k, 2]])
            a_seed = ti.Vector([a_cache[k, 0], a_cache[k, 1], a_cache[k, 2]])
            conv, reason, iters, nbp, a, P_eff, A_eff = finite_local_solve_ti(
                F_bar,
                c_plus_f[k],
                normal_unit,
                a_seed,
                law_plus,
                law_minus,
                sigma0,
                rel_tol,
                abs_tol,
                max_iter,
                warm_start,
                backproject,
            )
            converged_f[k] = conv
            reason_f[k] = reason
            iterations_f[k] = iters
            backproj_f[k] = nbp
            if conv == 1:
                for c in ti.static(range(3)):
                    a_cache[k, c] = a[c]
            for i, j in ti.static(ti.ndrange(3, 3)):
                p_cache[k, i, j] = P_eff[i, j]
            for r, c in ti.ndrange(9, 9):
                k4_cache[k, r, c] = A_eff[r * 9 + c]
            if conv == 0:
                ti.atomic_max(self.local_constitutive_failed[None], 1)
                ti.atomic_min(self.composite_failed_voxel[None], idx_list[k])

    @ti.kernel
    def _copy_composite_pair_stress_cache(
        self,
        idx_list: ti.template(),
        p_cache: ti.template(),
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Copy the compact pair ``P_cache[k]`` into ``res1`` (zero ``res2``); no re-solve."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            P = self.mat3(0.0)
            for i, j in ti.static(ti.ndrange(3, 3)):
                P[i, j] = p_cache[k, i, j]
            res1[I] = P
            res2[I] = self.mat3(0.0)

    def _launch_composite_multiphase_taylor(self, domain) -> None:
        """Evaluate the Taylor mixture once for one multiphase domain (phases 0-3)."""
        desc = self.materials[domain.mat_id]
        phase_ids = tuple(int(p) for p in desc.phase_ids)
        if len(phase_ids) != 4:
            raise RuntimeError(
                f"composite multiphase domain mat_id={domain.mat_id} mixes "
                f"{len(phase_ids)} phases; the finite Taylor fallback is "
                "fixed at four for the first release (schema pins "
                "phase_ids=(0, 1, 2, 3))."
            )
        cache = domain.composite_finite_cache
        data = domain.composite_data
        if cache is None or data is None:
            raise RuntimeError(
                f"composite multiphase domain mat_id={domain.mat_id} is "
                "missing its compact data/finite cache; "
                "attach_composite_compact_fields + "
                "attach_composite_finite_caches must run before Calc_Stress"
            )
        laws = [self.materials[pid] for pid in phase_ids]
        self._eval_composite_multiphase_taylor(
            domain.voxel_indices,
            data.phase_fractions,
            cache.P_cache,
            cache.K4_cache,
            laws[0],
            laws[1],
            laws[2],
            laws[3],
        )
        self.composite_taylor_eval_launches += 1

    @ti.kernel
    def _eval_composite_multiphase_taylor(
        self,
        idx_list: ti.template(),
        fractions_f: ti.template(),
        p_cache: ti.template(),
        k4_cache: ti.template(),
        law0: ti.template(),
        law1: ti.template(),
        law2: ti.template(),
        law3: ti.template(),
    ):
        """Single-pass Taylor mixture ``P_T = sum c_p P_p(F)``, ``A_T = sum c_p A_p(F)`` over one compact domain.

        Writes ``P_cache``/``K4_cache`` (zeros on failure); a failure sets the global flag, the first flat
        index and the domain-wide ``composite_taylor_failed_reason``.
        """
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            F_bar = self.strain[I]
            conv, reason, P_eff, A_eff = finite_taylor_mixture_ti(
                F_bar,
                fractions_f[k, 0],
                fractions_f[k, 1],
                fractions_f[k, 2],
                fractions_f[k, 3],
                law0,
                law1,
                law2,
                law3,
            )
            for i, j in ti.static(ti.ndrange(3, 3)):
                p_cache[k, i, j] = P_eff[i, j]
            for r, c in ti.ndrange(9, 9):
                k4_cache[k, r, c] = A_eff[r * 9 + c]
            if conv == 0:
                ti.atomic_max(self.local_constitutive_failed[None], 1)
                ti.atomic_min(self.composite_failed_voxel[None], idx_list[k])
                ti.atomic_max(self.composite_taylor_failed_reason[None], reason)

    def _apply_C_deps_composite_pair_cache(self, idx_list, k4_cache, x, res1, res2) -> None:
        """Pair Krylov action from the cached K4 (separate name so tests can count it)."""
        self._apply_C_deps_composite_k4_cache(idx_list, k4_cache, x, res1, res2)

    def _apply_C_deps_composite_multiphase_cache(self, idx_list, k4_cache, x, res1, res2) -> None:
        """Taylor-fallback Krylov action from the cached K4 (separate name so tests can count it)."""
        self._apply_C_deps_composite_k4_cache(idx_list, k4_cache, x, res1, res2)

    @ti.kernel
    def _apply_C_deps_composite_k4_cache(
        self,
        idx_list: ti.template(),
        k4_cache: ti.template(),
        x: _res_ndarray,
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """``res1[I][i, j] = sum_kl K4[slot, 3i+j, 3k+l] dF[k, l]`` (last-pair; dP/dF has no minor symmetry).

        Never evaluates a law or a local solve: every Krylov action replays the cached K4.
        """
        for slot in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[slot])
            dF = x[I]
            temp = self.mat3(0.0)
            for i, j in ti.static(ti.ndrange(self.ndim, self.ndim)):
                acc = 0.0
                for k, l in ti.static(ti.ndrange(self.ndim, self.ndim)):
                    acc += k4_cache[slot, i * 3 + j, k * 3 + l] * dF[k, l]
                temp[i, j] = acc
            res1[I] = temp
            res2[I] = self.mat3(0.0)

    @ti.kernel
    def _calc_stress_domain_elastic(
        self,
        idx_list: ti.template(),
        elastic: ti.template(),
        degr_func: ti.template(),
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Degraded small-strain elastic stress ``sigma = g(d) (C : eps)`` via ``elastic.apply_C``.

        ``g`` keeps the residual stiffness ``kappa``; strain source is ``strain`` or ``strain_nr`` (static).
        """
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            eps = self.strain[I]
            if ti.static(self.staggered):
                eps = self.strain_nr[I]
            res1[I] = self._elastic_action(I, eps, elastic, degr_func)
            res2[I] = self.mat3(0.0)

    @ti.func
    def _elastic_action(self, I, eps, elastic: ti.template(), degr_func: ti.template()):
        d = self._read_damage_at(I)
        stress = self.mat3(0.0)
        if ti.static(self.has_orientation):
            R = self.domain_manager.R_palette[self.domain_manager.orient_id[I]]
            stress = apply_oriented_elastic(elastic, eps, R)
        else:
            stress = elastic.apply_C(eps)
        return self._degrade_at(degr_func, d, I) * stress

    @ti.kernel
    def _elastic_stress_field(
        self,
        indices: ti.template(),
        elastic: ti.template(),
        degr: ti.template(),
        out: ti.template(),
    ):
        for k in range(indices.shape[0]):
            I = self._unflatten(indices[k])
            eps = self.strain[I]
            if ti.static(self.staggered):
                eps = self.strain_nr[I]
            out[I] = self._elastic_action(I, eps, elastic, degr)

    @ti.kernel
    def _elastic_tangent_field(
        self,
        indices: ti.template(),
        elastic: ti.template(),
        degr: ti.template(),
        vector: ti.template(),
        out: ti.template(),
    ):
        for k in range(indices.shape[0]):
            I = self._unflatten(indices[k])
            out[I] = self._elastic_action(I, vector[I], elastic, degr)

    @ti.kernel
    def _calc_stress_domain_spectral(
        self,
        idx_list: ti.template(),
        spectral_eval: ti.template(),
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Capability path for ticonstit's full Miehe small-strain stress."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            eps = self.strain[I]
            if ti.static(self.staggered):
                eps = self.strain_nr[I]
            d = self._read_damage_at(I)
            sigma, _tangent, _psi_plus, _psi_minus = spectral_eval(eps, d)
            res1[I] = sigma
            res2[I] = self.mat3(0.0)

    @ti.kernel
    def _calc_stress_domain_fiber_modal(
        self,
        idx_list: ti.template(),
        law: ti.template(),
        phi_fiber: ti.template(),
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Pure-tow ``FiberModalAmorDamage`` stress at bulk damage ``d`` and fiber damage ``phi_F``."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            eps = self.strain[I]
            if ti.static(self.staggered):
                eps = self.strain_nr[I]
            d = self._read_damage_at(I)
            res1[I] = law.stress(eps, d, phi_fiber[I])
            res2[I] = self.mat3(0.0)

    @ti.kernel
    def _calc_stress_domain_composite_linear(
        self,
        idx_list: ti.template(),
        C_eff_p2: ti.template(),
        degr_func: ti.template(),
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Composite-boxel stress ``sigma = g(phi) (C_eff_p2[k] : eps)`` (Pattern-2, compact index ``k``)."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            eps = self.strain[I]
            if ti.static(self.staggered):
                eps = self.strain_nr[I]
            eps6 = to_voigt(self._sym(eps))
            sig6 = self.vec6(0.0)
            for a in ti.static(range(6)):
                acc = 0.0
                for b in ti.static(range(6)):
                    acc += C_eff_p2[k, a, b] * eps6[b]
                sig6[a] = acc
            d = self._read_damage_at(I)
            res1[I] = self._degrade_at(degr_func, d, I) * from_voigt(sig6)
            res2[I] = self.mat3(0.0)

    def _calc_stress_domain_plastic(
        self,
        idx_list,
        cm,
        res1,
        res2,
    ):
        """Evaluate one registered ticonstit update and cache its tangent."""
        if isinstance(cm, J2RadialReturnBehaviour):
            self._calc_stress_domain_j2(idx_list, cm, res1, res2)
        else:
            with _FastMathOffForF32(self.default_fp):
                self._calc_stress_domain_anisotropic(idx_list, cm, res1, res2)

    @ti.kernel
    def _calc_stress_domain_j2(
        self,
        idx_list: ti.template(),
        cm: ti.template(),
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Candidate J2 stress/state/tangent from one registered return map."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            res1[I] = self._small_j2_candidate(I, cm)
            res2[I] = self.mat3(0.0)

    @ti.func
    def _small_j2_candidate(self, I, cm: ti.template()):
        eps = self.strain[I]
        if ti.static(self.staggered):
            eps = self.strain_nr[I]
        dof = self.domain_manager.plastic_dof_map.voxel_to_dof[I]
        deps_global = 0.5 * (eps + eps.transpose()) - self.strain_t[dof]
        sigma_n_global = self.stress_t[dof]
        deps_material = deps_global
        sigma_n_material = sigma_n_global
        R = self.mat3(0.0)
        if ti.static(self.has_orientation):
            R = self.domain_manager.R_palette[self.domain_manager.orient_id[I]]
            deps_material = R.transpose() @ deps_global @ R
            sigma_n_material = R.transpose() @ sigma_n_global @ R

        C = cm.StressModel.elastic.get_Lmat(2)
        _dl, sigma_v, peeq, Cep, converged = cm.update_with_tangent(
            to_voigt(sigma_n_material),
            to_voigt(deps_material),
            self.peeq_t[dof],
            self.constitutive_dt[None],
            self.temperature_t[dof],
            1.0,
            C,
            cm.StressModel.elastic.mu,
        )
        sigma_material = from_voigt(sigma_v)
        sigma_global = sigma_material
        if ti.static(self.has_orientation):
            sigma_global = R @ sigma_material @ R.transpose()
        if converged:
            self.stress_new[dof] = sigma_global
            self.peeq_new[dof] = peeq
            self.temperature_new[dof] = self.temperature_t[dof]
            self.Cep_cache[dof] = Cep
        else:
            self.stress_new[dof] = self.stress_t[dof]
            self.peeq_new[dof] = self.peeq_t[dof]
            self.temperature_new[dof] = self.temperature_t[dof]
            self.Cep_cache[dof] *= 0.0
            ti.atomic_max(self.local_constitutive_failed[None], 1)
        return self.stress_new[dof]

    @ti.kernel
    def _calc_stress_domain_anisotropic(
        self,
        idx_list: ti.template(),
        cm: ti.template(),
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Candidate Hill/Yld stress/state/tangent from one registered update."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            res1[I] = self._small_anisotropic_candidate(I, cm)
            res2[I] = self.mat3(0.0)

    @ti.func
    def _small_anisotropic_candidate(self, I, cm: ti.template()):
        eps = self.strain[I]
        if ti.static(self.staggered):
            eps = self.strain_nr[I]
        dof = self.domain_manager.plastic_dof_map.voxel_to_dof[I]
        deps_global = 0.5 * (eps + eps.transpose()) - self.strain_t[dof]
        sigma_n_global = self.stress_t[dof]
        deps_material = deps_global
        sigma_n_material = sigma_n_global
        R = self.mat3(0.0)
        if ti.static(self.has_orientation):
            R = self.domain_manager.R_palette[self.domain_manager.orient_id[I]]
            deps_material = R.transpose() @ deps_global @ R
            sigma_n_material = R.transpose() @ sigma_n_global @ R
        (
            sigma_v,
            peeq,
            _edot,
            _eqv,
            _j2vm,
            _dlam,
            _work,
            _iters,
            _substeps,
            converged,
            Cep,
        ) = cm.update_with_tangent(
            to_voigt(sigma_n_material),
            to_voigt(deps_material),
            self.peeq_t[dof],
            self.constitutive_dt[None],
            self.temperature_t[dof],
            1.0,
            _criterion_row(cm),
        )
        sigma_material = from_voigt(sigma_v)
        sigma_global = sigma_material
        if ti.static(self.has_orientation):
            sigma_global = R @ sigma_material @ R.transpose()
        if converged:
            self.stress_new[dof] = sigma_global
            self.peeq_new[dof] = peeq
            self.temperature_new[dof] = self.temperature_t[dof]
            self.Cep_cache[dof] = Cep
        else:
            self.stress_new[dof] = self.stress_t[dof]
            self.peeq_new[dof] = self.peeq_t[dof]
            self.temperature_new[dof] = self.temperature_t[dof]
            self.Cep_cache[dof] *= 0.0
            ti.atomic_max(self.local_constitutive_failed[None], 1)
        return self.stress_new[dof]

    @ti.kernel
    def Stress_to_res(self, res1: _res_ndarray, res2: _res_ndarray):
        """Copy ``stress`` into ``res1`` and zero ``res2``."""
        for I in ti.grouped(self.strain):
            res1[I] = self.stress[I]
            res2[I] = self.mat3(0.0)

    @ti.kernel
    def _stress_norm_squared(self, res1: _res_ndarray) -> float:
        norm_squared = 0.0
        for I in ti.grouped(self.strain):
            for i, j in ti.static(ti.ndrange(self.ndim, self.ndim)):
                norm_squared += res1[I][i, j] ** 2
        return norm_squared

    @ti.kernel
    def Copy_Stress(self, res1: _res_ndarray):
        """Copy the FFT result to b_mech (with sign flip)."""
        for I in ti.grouped(self.b_mech):
            self.b_mech[I] = -res1[I]

    def Mech_LHS(self, x):
        """Mechanical LHS ``F^-1[G : F[A dEps]]`` with ``A`` from ``Apply_mechanical_operator``."""
        self.Apply_mechanical_operator(x, self.res1, self.res2)
        ti.sync()
        self.project_stress_perturbation()

    def Apply_C_deps(self, x, res1, res2):
        """Per-domain tangent contraction ``y[I][i, j] = sum_kl C_ijkl x[I][k, l]`` (last-pair order).

        Composite domains use ``C_eff_p2`` (or the cached finite K4); plastic domains contract the
        tangent cached by the matching residual evaluation; the return map is never re-run.
        """
        # finite strain: dP = dP/dF : dF about the current F; last-pair order is required (no minor symmetry)
        if self.finite_strain:
            for domain in self.domain_manager.domains:
                # composite pair: contract the cached K4 only, never a local solve
                kind = getattr(domain, "constitutive_kind", "standard")
                if kind == "composite_pair":
                    cache = domain.composite_finite_cache
                    if cache is None:
                        raise RuntimeError(
                            f"composite pair domain mat_id={domain.mat_id} has "
                            "no finite cache; attach_composite_finite_caches "
                            "must run before Apply_C_deps"
                        )
                    self._apply_C_deps_composite_pair_cache(
                        domain.voxel_indices, cache.K4_cache, x, res1, res2
                    )
                    continue
                if kind == "composite_multiphase":
                    # Taylor fallback: replay its cached K4
                    cache = domain.composite_finite_cache
                    if cache is None:
                        raise RuntimeError(
                            f"composite multiphase domain mat_id={domain.mat_id} "
                            "has no finite cache; attach_composite_finite_caches "
                            "must run before Apply_C_deps"
                        )
                    self._apply_C_deps_composite_multiphase_cache(
                        domain.voxel_indices, cache.K4_cache, x, res1, res2
                    )
                    continue
                cm = self.materials[domain.mat_id]
                # history laws replay K4_cache; elastic StVK re-evaluates eval_pk1(F) (stateless)
                if getattr(cm, "requires_history", False):
                    self._apply_C_deps_domain_finite_plastic(domain.voxel_indices, x, res1, res2)
                else:
                    # same degradation selector as the stress kernel
                    degr = self._select_degradation_func(cm)
                    self._apply_C_deps_domain_finite(domain.voxel_indices, cm, degr, x, res1, res2)
            return
        self._dispatch_small_strain_tangent(x, res1, res2, composite_surrogate="exact")

    def Apply_mechanical_operator(self, x, res1, res2):
        """Solver-facing Jacobian action selected by ``composite_jacobian_policy``.

        ``exact`` equals ``Apply_C_deps``; ``floor``/``undamaged`` change only small-strain composite-linear
        degradation. Finite strain always uses ``Apply_C_deps``.
        """
        policy = str(getattr(self, "composite_jacobian_policy", "exact"))
        if bool(getattr(self, "finite_strain", False)) or policy == "exact":
            self.Apply_C_deps(x, res1, res2)
            return
        self._dispatch_small_strain_tangent(x, res1, res2, composite_surrogate=policy)

    def _composite_operator_floor(self) -> float:
        """Return the live floor, or raise if the policy is misconfigured."""
        floor = getattr(self, "composite_jacobian_floor", None)
        if floor is None:
            raise ValueError(
                "composite_jacobian_policy='floor' requires composite_jacobian_floor in (0, 1]."
            )
        value = float(floor)
        if not (0.0 < value <= 1.0):
            raise ValueError(f"composite_jacobian_floor must lie in (0, 1]; got {floor!r}.")
        return value

    def _dispatch_small_strain_tangent(self, x, res1, res2, *, composite_surrogate: str):
        """Small-strain tangent dispatch; ``composite_surrogate`` (exact/floor/undamaged) affects composite-linear boxels only."""
        if composite_surrogate not in ("exact", "floor", "undamaged"):
            raise ValueError(
                "unknown composite_jacobian_policy "
                f"{composite_surrogate!r}; expected 'exact', 'floor', or 'undamaged'."
            )
        g_floor = self._composite_operator_floor() if composite_surrogate == "floor" else 0.0
        for domain in self.domain_manager.domains:
            C_eff = self._composite_linear_c_eff(domain)
            if C_eff is not None:
                local = self._local_czm_for(domain)
                if local is not None:
                    self._apply_C_deps_domain_composite_linear(
                        domain.voxel_indices,
                        local.C_alg_p2,
                        self._identity_degradation,
                        x,
                        res1,
                        res2,
                    )
                    continue
                coh = self._composite_cohesive_for(domain)
                if coh is not None:
                    # same condensation as Calc_Stress at frozen (phi, contact); surrogates pin w = 1 or clamp w >= floor
                    pf = domain.composite_pf.PF_Spall
                    if self._apply_stored_composite_cohesive_tangent(
                        domain,
                        C_eff,
                        coh,
                        pf.degradation_local,
                        1 if composite_surrogate == "undamaged" else 0,
                        g_floor,
                        x,
                        res1,
                        res2,
                    ):
                        continue
                    self._apply_C_deps_domain_composite_cohesive(
                        domain.voxel_indices,
                        C_eff,
                        coh.acoustic_eff,
                        coh.normal_unit,
                        coh.eta_Gamma,
                        coh.K_n,
                        coh.K_s,
                        coh.contact_state,
                        coh.a1,
                        pf.degradation_local,
                        coh.params["kappa_Gamma"],
                        1 if composite_surrogate == "undamaged" else 0,
                        g_floor,
                        x,
                        res1,
                        res2,
                    )
                    continue
                if composite_surrogate == "undamaged":
                    degr = self._identity_degradation
                else:
                    degr = self._composite_degradation_func(domain)
                if composite_surrogate == "floor":
                    self._apply_mechanical_operator_domain_composite_linear(
                        domain.voxel_indices, C_eff, degr, g_floor, x, res1, res2
                    )
                else:
                    self._apply_C_deps_domain_composite_linear(
                        domain.voxel_indices, C_eff, degr, x, res1, res2
                    )
                continue
            cm = self.materials[domain.mat_id]
            sm = cm.StressModel
            yarn = self._yarn_cohesive_for(domain)
            if yarn is not None:
                if self._apply_stored_yarn_cohesive_tangent(
                    domain,
                    sm.elastic,
                    yarn,
                    cm.PF_Spall.degradation_local,
                    1 if composite_surrogate == "undamaged" else 0,
                    g_floor,
                    x,
                    res1,
                    res2,
                ):
                    continue
                self._apply_C_deps_domain_yarn_cohesive(
                    domain.voxel_indices,
                    sm.elastic,
                    yarn,
                    cm.PF_Spall.degradation_local,
                    yarn.params["kappa_Gamma"],
                    1 if composite_surrogate == "undamaged" else 0,
                    g_floor,
                    x,
                    res1,
                    res2,
                )
                continue
            if domain.phys_flags & PHYS_PLASTIC:
                with _FastMathOffForF32(self.default_fp):
                    self._apply_C_deps_domain_plastic(domain.voxel_indices, x, res1, res2)
            else:
                fiber_modal = getattr(cm, "fiber_modal", None)
                if fiber_modal is not None:
                    # exact derivative of the fiber-modal stress at frozen (d, phi_F)
                    self._apply_C_deps_domain_fiber_modal(
                        domain.voxel_indices, fiber_modal, cm.fiber_modal_phi, x, res1, res2
                    )
                elif callable(getattr(cm, "eval_spectral_pf", None)):
                    self._apply_C_deps_domain_spectral(
                        domain.voxel_indices,
                        cm.apply_spectral_pf_tangent,
                        x,
                        res1,
                        res2,
                    )
                else:
                    degr = self._select_degradation_func(cm)
                    self._apply_C_deps_domain_elastic(
                        domain.voxel_indices, sm.elastic, degr, x, res1, res2
                    )

    @ti.kernel
    def _apply_C_deps_domain_finite(
        self,
        idx_list: ti.template(),
        constit: ti.template(),
        degr_func: ti.template(),
        x: _res_ndarray,
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Degraded finite-strain tangent ``res1[I][i, j] = g(d) sum_kl dP_ij/dF_kl dF_kl`` about the live F.

        Last-pair order is required (dP/dF has no minor symmetry; FD-verified on non-symmetric F).
        Orientation is applied exactly as in the stress kernel so tangent and stress share one frame.
        """
        for k_idx in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k_idx])
            res1[I] = self._finite_dpk1(I, x[I], constit, degr_func)
            res2[I] = self.mat3(0.0)

    @ti.kernel
    def _finite_tangent_field(
        self,
        idx_list: ti.template(),
        constit: ti.template(),
        degr_func: ti.template(),
        x: ti.template(),
        out: ti.template(),
    ):
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            out[I] = self._finite_dpk1(I, x[I], constit, degr_func)

    @ti.func
    def _finite_dpk1(self, I, dF, constit: ti.template(), degr_func: ti.template()):
        F = self.strain[I]
        dP_dF = R4(0.0)
        if ti.static(self.has_orientation):
            # rotate in/out exactly as the stress kernel, so tangent and stress share one frame
            R = self.domain_manager.R_palette[self.domain_manager.orient_id[I]]
            F_mat = R.transpose() @ F @ R
            _P_mat, A_mat = constit.eval_pk1(F_mat)
            dP_dF = R4_rotate(A_mat, R)
        else:
            _P, dP_dF = constit.eval_pk1(F)
        temp = self.mat3(0.0)
        for i, j in ti.static(ti.ndrange(self.ndim, self.ndim)):
            acc = 0.0
            for k, l in ti.static(ti.ndrange(self.ndim, self.ndim)):
                # last-pair contraction, flat index i*27+j*9+k*3+l
                acc += dP_dF[i * 27 + j * 9 + k * 3 + l] * dF[k, l]
            temp[i, j] = acc
        d = self._read_damage_at(I)
        return self._degrade_at(degr_func, d, I) * temp

    @ti.kernel
    def _apply_C_deps_domain_finite_plastic(
        self,
        idx_list: ti.template(),
        x: _res_ndarray,
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Finite-strain plastic tangent from the cached ``K4_cache`` (last-pair contraction).

        Never calls ``eval_pk1``: every Krylov action replays the K4 of the current Newton iterate.
        """
        for k_idx in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k_idx])
            dF = x[I]
            K4 = self.K4_cache[I]
            temp = self.mat3(0.0)
            for i, j in ti.static(ti.ndrange(self.ndim, self.ndim)):
                acc = 0.0
                for k, l in ti.static(ti.ndrange(self.ndim, self.ndim)):
                    acc += K4[i * 3 + j, k * 3 + l] * dF[k, l]
                temp[i, j] = acc
            res1[I] = temp
            res2[I] = self.mat3(0.0)

    @ti.kernel
    def _apply_C_deps_domain_elastic(
        self,
        idx_list: ti.template(),
        elastic: ti.template(),
        degr_func: ti.template(),
        x: _res_ndarray,
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Degraded elastic tangent ``y = g(d) (C : x)`` via ``elastic.apply_C``, the same call as the stress.

        So ``Apply_C_deps(eps) == Calc_Stress(eps)`` exactly; ``g`` keeps ``kappa`` (non-singular at d = 1).
        """
        for k_idx in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k_idx])
            res1[I] = self._elastic_action(I, x[I], elastic, degr_func)
            res2[I] = self.mat3(0.0)

    @ti.kernel
    def _apply_C_deps_domain_spectral(
        self,
        idx_list: ti.template(),
        spectral_tangent: ti.template(),
        x: _res_ndarray,
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Capability path for the consistent fixed-damage Miehe tangent."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            eps = self.strain[I]
            if ti.static(self.staggered):
                eps = self.strain_nr[I]
            d = self._read_damage_at(I)
            res1[I] = spectral_tangent(eps, d, x[I])
            res2[I] = self.mat3(0.0)

    @ti.kernel
    def _apply_C_deps_domain_fiber_modal(
        self,
        idx_list: ti.template(),
        law: ti.template(),
        phi_fiber: ti.template(),
        x: _res_ndarray,
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Consistent fixed-``(d, phi_F)`` tangent of the fiber-modal tow law."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            eps = self.strain[I]
            if ti.static(self.staggered):
                eps = self.strain_nr[I]
            d = self._read_damage_at(I)
            res1[I] = law.apply_tangent(eps, d, phi_fiber[I], x[I])
            res2[I] = self.mat3(0.0)

    @ti.func
    def _contract_composite_C_eff_p2(self, C_eff_p2: ti.template(), k: ti.i32, x_I):
        """Pattern-2 ``C_eff : sym(x)`` for one composite boxel (shared by exact and floored operators)."""
        deps6 = to_voigt(self._sym(x_I))
        dsig6 = self.vec6(0.0)
        for a in ti.static(range(6)):
            acc = 0.0
            for b in ti.static(range(6)):
                acc += C_eff_p2[k, a, b] * deps6[b]
            dsig6[a] = acc
        return from_voigt(dsig6)

    @ti.kernel
    def _apply_C_deps_domain_composite_linear(
        self,
        idx_list: ti.template(),
        C_eff_p2: ti.template(),
        degr_func: ti.template(),
        x: _res_ndarray,
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Composite tangent ``y = g(phi) (C_eff_p2[k] : sym(x))``, identical to the stress (damage frozen in a solve)."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            d = self._read_damage_at(I)
            res1[I] = self._degrade_at(degr_func, d, I) * self._contract_composite_C_eff_p2(
                C_eff_p2, k, x[I]
            )
            res2[I] = self.mat3(0.0)

    @ti.kernel
    def _apply_mechanical_operator_domain_composite_linear(
        self,
        idx_list: ti.template(),
        C_eff_p2: ti.template(),
        degr_func: ti.template(),
        g_floor: float,
        x: _res_ndarray,
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Solver-only floored composite action ``y = max(g(phi), floor) (C_eff : sym(x))``."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            d = self._read_damage_at(I)
            g = ti.max(self._degrade_at(degr_func, d, I), g_floor)
            res1[I] = g * self._contract_composite_C_eff_p2(C_eff_p2, k, x[I])
            res2[I] = self.mat3(0.0)

    def _composite_cohesive_for(self, domain):
        """The domain's ``CompositeCohesiveDomainData`` (smeared-cohesive pair domains only), else None."""
        return getattr(domain, "composite_cohesive", None)

    def _local_czm_for(self, domain):
        """The domain's local Chen-2021 CZM record (only with ``composite_boxel.interface``), else None."""
        return getattr(domain, "local_czm", None)

    @property
    def local_czm_diagnostics(self) -> dict:
        """Local-interface counters summed over pair domains (one device sync per record).

        ``nonconverged_voxels`` accumulates so a line-search trial cannot hide a failure; ``max_*`` are from
        the latest solve. Reset at load-step entry, read once at its end.
        """
        from tifft.domains.local_czm_fields import read_local_czm_stats

        merged: dict = {}
        for domain in self.domain_manager.domains:
            local = self._local_czm_for(domain)
            if local is None:
                continue
            stats = read_local_czm_stats(local)
            for key in (
                "local_solves",
                "voxels",
                "nonconverged_solves",
                "nonconverged_voxels",
                "abnormal_voxels",
            ):
                merged[key] = merged.get(key, 0) + int(stats[key])
            for key in ("max_traction_residual", "max_kinematics_residual"):
                merged[key] = max(merged.get(key, 0.0), float(stats[key]))
        return merged

    def reset_local_czm_diagnostics(self) -> None:
        """Zero the local-interface counters (call at load-step entry; no sync)."""
        from tifft.domains.local_czm_fields import reset_local_czm_stats

        for domain in self.domain_manager.domains:
            local = self._local_czm_for(domain)
            if local is not None:
                reset_local_czm_stats(local)

    def _refresh_local_czm_state(self, domain, *, with_tangent: bool = False, strict: bool = True):
        """Device six-variable jump solve on every interface voxel at the live (symmetrized) strain.

        Writes the compact jump state and, with ``with_tangent``, ``C_alg_p2``; ``z_n`` is read only.
        ``strict=False`` (residual path) records non-convergence instead of raising. The raw strain is not
        symmetric (Rotated/FD), so the device gather symmetrizes it once.
        """
        from tifft.domains.local_czm_fields import (
            gather_local_czm_strain,
            raise_if_local_czm_failed,
            solve_local_czm_record,
        )

        local = domain.local_czm
        src = self.strain_nr if self.staggered else self.strain
        gather_local_czm_strain(local, domain.voxel_indices, src, self.dims)
        solve_local_czm_record(local, with_tangent=bool(with_tangent))
        if strict:
            raise_if_local_czm_failed(local, domain.mat_id)

    @ti.kernel
    def _snapshot_stress_domain_local_czm(
        self,
        idx_list: ti.template(),
        cache: ti.template(),
        sim_data: ti.template(),
    ):
        """Copy compact local-CZM ``stress_cache`` into ``sim_data.stress``."""
        for k in range(idx_list.shape[0]):
            I = sim_data._unflatten(idx_list[k])
            P = self.mat3(0.0)
            for a, b in ti.static(ti.ndrange(3, 3)):
                P[a, b] = cache[k, a, b]
            sim_data.stress[I] = P

    def _yarn_cohesive_for(self, domain):
        """The domain's ``YarnCohesiveDomainData`` (yarn transverse plane), else None."""
        return getattr(domain, "yarn_cohesive", None)

    def _pf_cohesive_for(self, domain):
        """Cohesive record (pair or yarn) whose ``gc_scale``/``a1`` feed the phase-field seams."""
        coh = self._composite_cohesive_for(domain)
        if coh is not None:
            return coh
        return self._yarn_cohesive_for(domain)

    @staticmethod
    def _pf_cohesive_kappa(coh) -> float:
        """Interface residual stiffness ``kappa_Gamma = kappa/beta`` of a cohesive record.

        Not the bulk ``PF_Spall.Params.kappa`` (beta times larger); see lesson L311.
        """
        return float(coh.params["kappa_Gamma"])

    @ti.func
    def _yarn_fiber_degradation(self, coh: ti.template(), k: ti.i32, g_floor):
        """``w_F`` of the fiber plane at record slot ``k`` (``1`` when no fiber plane)."""
        w_F = 1.0
        if ti.static(coh.has_fiber):
            w_F = ti.max(coh.fiber.degradation_at(k), g_floor)
        return w_F

    @ti.func
    def _yarn_boxel_response(
        self, elastic: ti.template(), coh: ti.template(), k: ti.i32, I, w, w_F, eps
    ):
        """``(sigma, delta_T)`` of one yarn voxel with its cohesive plane(s) at degradation ``w``.

        ``sigma = C:(eps - eta sym(delta (x) n))`` with the plane rebuilt from ``coh.normal_at(I)``; with a
        fiber plane the two jumps come from ``two_plane_jump_ti`` at frozen ``(w, w_F)``.
        """
        n, eta, A_L, K_n, K_s = coh.plane_at(I, elastic.apply_C)
        sig_L = elastic.apply_C(eps)
        t_L = sig_L @ n
        delta = ti.Vector.zero(self.default_fp, 3)
        sig = sig_L
        if ti.static(coh.has_fiber):
            if ti.static(coh.fiber.is_axial_pf):
                # penalty-free Wu-Nguyen route: degrade the tensile axial projector, no fiber opening
                a = coh.fiber.axis_at(I)
                active = coh.fiber.axial_active_at(k)
                sig_L = axial_response_ti(elastic.apply_C, a, w_F, active, eps)
                A_ax = axial_acoustic_ti(elastic.apply_C, a, n, A_L, w_F, active)
                t_L = sig_L @ n
                delta = cohesive_boxel_jump_ti(n, A_ax, eta, K_n, K_s, w, coh.contact_state[k], t_L)
                u = 0.5 * eta * (delta.outer_product(n) + n.outer_product(delta))
                sig = axial_response_ti(elastic.apply_C, a, w_F, active, eps - u)
            else:
                a, eta_F, A_FF, A_TF, K_nF, K_sF = coh.fiber.plane_at(I, n, elastic.apply_C)
                delta, d_F = two_plane_jump_ti(
                    n, a, A_L, A_FF, A_TF, eta, eta_F,
                    K_n, K_s, w, coh.contact_state[k],
                    K_nF, K_sF, w_F, coh.fiber.contact_state[k],
                    t_L, sig_L @ a,
                )  # fmt: skip
                u = 0.5 * eta * (delta.outer_product(n) + n.outer_product(delta)) + 0.5 * eta_F * (
                    d_F.outer_product(a) + a.outer_product(d_F)
                )
                sig = sig_L - elastic.apply_C(u)
        else:
            delta = cohesive_boxel_jump_ti(n, A_L, eta, K_n, K_s, w, coh.contact_state[k], t_L)
            ds = 0.5 * (delta.outer_product(n) + n.outer_product(delta))
            sig = sig_L - eta * elastic.apply_C(ds)
        return sig, delta

    @ti.kernel
    def _calc_stress_domain_yarn_cohesive(
        self,
        idx_list: ti.template(),
        elastic: ti.template(),
        coh: ti.template(),
        degr_local: ti.template(),
        kappa_G: float,
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Yarn stress ``sigma = C_box(phi, contact) : eps`` on the crack plane."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            eps = self.strain[I]
            if ti.static(self.staggered):
                eps = self.strain_nr[I]
            d = self._read_damage_at(I)
            w = degr_local(d, coh.a1[k], kappa_G, self._pf_ratio_at(I))
            w_F = self._yarn_fiber_degradation(coh, k, 0.0)
            sig, _delta = self._yarn_boxel_response(elastic, coh, k, I, w, w_F, eps)
            res1[I] = sig
            res2[I] = self.mat3(0.0)

    @ti.kernel
    def _apply_C_deps_domain_yarn_cohesive(
        self,
        idx_list: ti.template(),
        elastic: ti.template(),
        coh: ti.template(),
        degr_local: ti.template(),
        kappa_G: float,
        undamaged: ti.template(),
        g_floor: float,
        x: _res_ndarray,
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Yarn tangent ``y = C_box(phi, contact) : sym(x)``, the stress operator at frozen state; surrogates act on ``w``."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            w = 1.0
            w_F = 1.0
            if ti.static(undamaged == 0):
                d = self._read_damage_at(I)
                w = ti.max(degr_local(d, coh.a1[k], kappa_G, self._pf_ratio_at(I)), g_floor)
                w_F = self._yarn_fiber_degradation(coh, k, g_floor)
            sig, _delta = self._yarn_boxel_response(elastic, coh, k, I, w, w_F, x[I])
            res1[I] = sig
            res2[I] = self.mat3(0.0)

    @ti.func
    def _cohesive_boxel_response(
        self,
        C_eff_p2: ti.template(),
        coh_A: ti.template(),
        coh_n: ti.template(),
        coh_eta: ti.template(),
        coh_Kn: ti.template(),
        coh_Ks: ti.template(),
        coh_contact: ti.template(),
        k: ti.i32,
        w,
        eps,
    ):
        """``(sigma, delta)`` of one smeared-cohesive boxel at interface degradation ``w``.

        ``t_L = n.(C_L:eps)``, ``J delta = t_L`` (ticonstit), ``sigma = C_L:(eps - eta sym(delta (x) n))``;
        linear in eps at frozen ``(w, contact)``, so it serves residual and Krylov action.
        """
        sig_L = self._contract_composite_C_eff_p2(C_eff_p2, k, eps)
        n = coh_n[k]
        t_L = sig_L @ n
        delta = cohesive_boxel_jump_ti(
            n, coh_A[k], coh_eta[k], coh_Kn[k], coh_Ks[k], w, coh_contact[k], t_L
        )
        ds = 0.5 * (delta.outer_product(n) + n.outer_product(delta))
        sig = sig_L - coh_eta[k] * self._contract_composite_C_eff_p2(C_eff_p2, k, ds)
        return sig, delta

    @ti.kernel
    def _calc_stress_domain_composite_cohesive(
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
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Smeared-cohesive stress ``sigma = C_box(phi, contact) : eps`` with per-boxel ``a1`` and ``kappa/beta``."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            eps = self.strain[I]
            if ti.static(self.staggered):
                eps = self.strain_nr[I]
            d = self._read_damage_at(I)
            w = degr_local(d, coh_a1[k], kappa_G, self._pf_ratio_at(I))
            sig, _delta = self._cohesive_boxel_response(
                C_eff_p2, coh_A, coh_n, coh_eta, coh_Kn, coh_Ks, coh_contact, k, w, eps
            )
            res1[I] = sig
            res2[I] = self.mat3(0.0)

    @ti.kernel
    def _apply_C_deps_domain_composite_cohesive(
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
        undamaged: ti.template(),
        g_floor: float,
        x: _res_ndarray,
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Smeared-cohesive tangent, identical operator to the stress at frozen ``(phi, contact)``; ``undamaged``/``g_floor`` are the solver surrogates."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            w = 1.0
            if ti.static(undamaged == 0):
                d = self._read_damage_at(I)
                w = ti.max(degr_local(d, coh_a1[k], kappa_G, self._pf_ratio_at(I)), g_floor)
            sig, _delta = self._cohesive_boxel_response(
                C_eff_p2, coh_A, coh_n, coh_eta, coh_Kn, coh_Ks, coh_contact, k, w, x[I]
            )
            res1[I] = sig
            res2[I] = self.mat3(0.0)

    def invalidate_cohesive_jump_inverses(self) -> None:
        """Mark stored cohesive jump inverses stale; the next tangent application rebuilds them.

        Call after any change of damage, contact flags, ``a1`` or fiber state that is not
        followed by a residual evaluation. See :class:`CohesiveJumpInverses`.
        """
        self._cohesive_jump_epoch = getattr(self, "_cohesive_jump_epoch", 0) + 1

    def _cohesive_jump_inverses_for(self, domain, n_values: int, undamaged: int, g_floor: float):
        """``(record, rebuild)`` of ``domain``; ``(None, False)`` with the switch off or no voxel."""
        if not getattr(self, "cache_cohesive_jump_inverses", False):
            return None, False
        n_slots = int(domain.voxel_indices.shape[0])
        if n_slots == 0:
            return None, False
        if not hasattr(self, "_cohesive_jump_inverses"):
            self._cohesive_jump_inverses = {}
        record = self._cohesive_jump_inverses.get(domain.mat_id)
        if record is None:
            record = CohesiveJumpInverses(n_slots, n_values, self.default_fp)
            self._cohesive_jump_inverses[domain.mat_id] = record
        state = (getattr(self, "_cohesive_jump_epoch", 0), int(undamaged), float(g_floor))
        return record, record.needs_build(state)

    def _apply_stored_composite_cohesive_tangent(
        self, domain, C_eff_p2, coh, degr_local, undamaged, g_floor, x, res1, res2
    ) -> bool:
        """Composite cohesive tangent from stored inverses; ``False`` when the switch is off."""
        record, rebuild = self._cohesive_jump_inverses_for(domain, 6, undamaged, g_floor)
        if record is None:
            return False
        if rebuild:
            self._store_composite_cohesive_jump_inverses(
                domain.voxel_indices,
                coh.acoustic_eff,
                coh.normal_unit,
                coh.eta_Gamma,
                coh.K_n,
                coh.K_s,
                coh.contact_state,
                coh.a1,
                degr_local,
                coh.params["kappa_Gamma"],
                undamaged,
                g_floor,
                record.values,
            )
        self._apply_C_deps_domain_composite_cohesive_stored(
            domain.voxel_indices, C_eff_p2, coh.normal_unit, record.values, x, res1, res2
        )
        return True

    def _apply_stored_yarn_cohesive_tangent(
        self, domain, elastic, coh, degr_local, undamaged, g_floor, x, res1, res2
    ) -> bool:
        """Yarn cohesive tangent from stored inverses; ``False`` when the switch is off.

        Also ``False`` on the penalty-free axial fiber route, whose stress needs the live
        fiber degradation and branch flag at every application.
        """
        two_plane = bool(coh.has_fiber)
        if two_plane and coh.fiber.is_axial_pf:
            return False
        record, rebuild = self._cohesive_jump_inverses_for(
            domain, 12 if two_plane else 6, undamaged, g_floor
        )
        if record is None:
            return False
        if rebuild:
            self._store_yarn_cohesive_jump_inverses(
                domain.voxel_indices,
                elastic,
                coh,
                degr_local,
                coh.params["kappa_Gamma"],
                undamaged,
                g_floor,
                record.values,
            )
        self._apply_C_deps_domain_yarn_cohesive_stored(
            domain.voxel_indices, elastic, coh, record.values, x, res1, res2
        )
        return True

    @ti.kernel
    def _store_composite_cohesive_jump_inverses(
        self,
        idx_list: ti.template(),
        coh_A: ti.template(),
        coh_n: ti.template(),
        coh_eta: ti.template(),
        coh_Kn: ti.template(),
        coh_Ks: ti.template(),
        coh_contact: ti.template(),
        coh_a1: ti.template(),
        degr_local: ti.template(),
        kappa_G: float,
        undamaged: ti.template(),
        g_floor: float,
        stored: ti.template(),
    ):
        """Fill ``stored`` with ``eta J^-1`` at the degradation the tangent kernel would use."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            w = 1.0
            if ti.static(undamaged == 0):
                d = self._read_damage_at(I)
                w = ti.max(degr_local(d, coh_a1[k], kappa_G, self._pf_ratio_at(I)), g_floor)
            stored[k] = cohesive_boxel_scaled_inverse_ti(
                coh_n[k], coh_A[k], coh_eta[k], coh_Kn[k], coh_Ks[k], w, coh_contact[k]
            )

    @ti.kernel
    def _apply_C_deps_domain_composite_cohesive_stored(
        self,
        idx_list: ti.template(),
        C_eff_p2: ti.template(),
        coh_n: ti.template(),
        stored: ti.template(),
        x: _res_ndarray,
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """The operator of ``_apply_C_deps_domain_composite_cohesive`` with the jump read from ``stored``."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            sig_L = self._contract_composite_C_eff_p2(C_eff_p2, k, x[I])
            n = coh_n[k]
            u = sym3_packed_matvec_ti(stored[k], 0, sig_L @ n)
            ds = 0.5 * (u.outer_product(n) + n.outer_product(u))
            res1[I] = sig_L - self._contract_composite_C_eff_p2(C_eff_p2, k, ds)
            res2[I] = self.mat3(0.0)

    @ti.kernel
    def _store_yarn_cohesive_jump_inverses(
        self,
        idx_list: ti.template(),
        elastic: ti.template(),
        coh: ti.template(),
        degr_local: ti.template(),
        kappa_G: float,
        undamaged: ti.template(),
        g_floor: float,
        stored: ti.template(),
    ):
        """Fill ``stored`` for a yarn plane, or for its transverse and fiber plane pair."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            w = 1.0
            w_F = 1.0
            if ti.static(undamaged == 0):
                d = self._read_damage_at(I)
                w = ti.max(degr_local(d, coh.a1[k], kappa_G, self._pf_ratio_at(I)), g_floor)
                w_F = self._yarn_fiber_degradation(coh, k, g_floor)
            n, eta, A_L, K_n, K_s = coh.plane_at(I, elastic.apply_C)
            if ti.static(coh.has_fiber):
                a, eta_F, A_FF, A_TF, K_nF, K_sF = coh.fiber.plane_at(I, n, elastic.apply_C)
                stored[k] = two_plane_scaled_inverses_ti(
                    n, a, A_L, A_FF, A_TF, eta, eta_F,
                    K_n, K_s, w, coh.contact_state[k],
                    K_nF, K_sF, w_F, coh.fiber.contact_state[k],
                )  # fmt: skip
            else:
                stored[k] = cohesive_boxel_scaled_inverse_ti(
                    n, A_L, eta, K_n, K_s, w, coh.contact_state[k]
                )

    @ti.kernel
    def _apply_C_deps_domain_yarn_cohesive_stored(
        self,
        idx_list: ti.template(),
        elastic: ti.template(),
        coh: ti.template(),
        stored: ti.template(),
        x: _res_ndarray,
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """The operator of ``_apply_C_deps_domain_yarn_cohesive`` with the jumps read from ``stored``."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            n = coh.normal_at(I)
            sig_L = elastic.apply_C(x[I])
            u_T = ti.Vector.zero(self.default_fp, 3)
            u = self.mat3(0.0)
            if ti.static(coh.has_fiber):
                a, _eta_F, _A_FF, A_TF, _K_nF, _K_sF = coh.fiber.plane_at(I, n, elastic.apply_C)
                u_F = ti.Vector.zero(self.default_fp, 3)
                u_T, u_F = two_plane_scaled_jumps_ti(stored[k], A_TF, sig_L @ n, sig_L @ a)
                u = 0.5 * (u_F.outer_product(a) + a.outer_product(u_F))
            else:
                u_T = sym3_packed_matvec_ti(stored[k], 0, sig_L @ n)
            u += 0.5 * (u_T.outer_product(n) + n.outer_product(u_T))
            res1[I] = sig_L - elastic.apply_C(u)
            res2[I] = self.mat3(0.0)

    @ti.kernel
    def _apply_C_deps_domain_plastic(
        self,
        idx_list: ti.template(),
        x: _res_ndarray,
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Apply the tangent cached by the residual's constitutive update."""
        for k_idx in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k_idx])
            res1[I] = self._small_plastic_tangent(I, x[I])
            res2[I] = self.mat3(0.0)

    @ti.func
    def _small_plastic_tangent(self, I, value):
        dof = self.domain_manager.plastic_dof_map.voxel_to_dof[I]
        deps_global = 0.5 * (value + value.transpose())
        deps_material = deps_global
        R = self.mat3(0.0)
        if ti.static(self.has_orientation):
            R = self.domain_manager.R_palette[self.domain_manager.orient_id[I]]
            deps_material = R.transpose() @ deps_global @ R
        dsigma_material = from_voigt(self.Cep_cache[dof] @ to_voigt(deps_material))
        dsigma_global = dsigma_material
        if ti.static(self.has_orientation):
            dsigma_global = R @ dsigma_material @ R.transpose()
        return dsigma_global

    @ti.kernel
    def _plastic_tangent_field(self, indices: ti.template(), x: ti.template(), out: ti.template()):
        for k in range(indices.shape[0]):
            I = self._unflatten(indices[k])
            out[I] = self._small_plastic_tangent(I, x[I])

    @ti.kernel
    def _plastic_stress_field(
        self, indices: ti.template(), material: ti.template(), out: ti.template(), j2: ti.template()
    ):
        for k in range(indices.shape[0]):
            I = self._unflatten(indices[k])
            if ti.static(j2):
                out[I] = self._small_j2_candidate(I, material)
            else:
                out[I] = self._small_anisotropic_candidate(I, material)

    @ti.kernel
    def Apply_Gop(self, res1: _res_ndarray, res2: _res_ndarray):
        """Apply ``GOps.apply_green`` (small- or finite-strain Green action, bound by the factory) to res1/res2."""
        if ti.static(self.xi_flag):
            xi_imag = self.vec3(0.0)
            for I in ti.grouped(self.Xis):
                res1[I], res2[I] = self.GOps.apply_green(self.Xis[I], xi_imag, res1[I], res2[I])
        else:
            for I in ti.grouped(self.Xis):
                res1[I], res2[I] = self.GOps.apply_green(
                    self.Xis[I], self.Xis_imag[I], res1[I], res2[I]
                )

    def _over_ranks(self, op: str, *values: float) -> tuple[float, ...]:
        """``values`` reduced over the slabs with ``sum`` or ``max``; unchanged in a serial run."""
        return values if self.slab is None else getattr(self.slab, op)(*values)

    def _serial_only(self, what: str) -> None:
        if self.slab is not None:
            raise NotImplementedError(f"{what} is not available on x slabs")

    def _has_pff_domain(self, n_local: int) -> bool:
        """Whether the grid has a PFF domain, when this process holds ``n_local`` of them."""
        return n_local > 0 if self.slab is None else self.domain_manager.facts.pff_ndof > 0

    def prepare_pf_spectral_bound(self) -> float:
        """Precompute ``rho_D = max_q sum_i |D_i(q)|^2`` from the live phase symbol, once."""
        self._pf_rho_D_field[None] = 0.0
        self._reduce_pf_spectral_radius()
        ti.sync()
        # |D(-q)| = |D(q)|, so the half spectrum of the slabs has the same maximum.
        rho_D = self._over_ranks("max", float(self._pf_rho_D_field[None]))[0]
        if not math.isfinite(rho_D) or rho_D < 0.0:
            raise RuntimeError(
                "SimData.prepare_pf_spectral_bound produced an invalid "
                f"phase-symbol radius {rho_D!r}."
            )
        self._pf_rho_D = rho_D
        return rho_D

    @ti.kernel
    def _reduce_pf_spectral_radius(self):
        """Reduce the maximum squared norm of the live phase symbol."""
        for I in ti.grouped(self.Xis):
            x, y, z = self.spectral_modes.mode(I[0], I[1], I[2])
            D_real, D_imag = self.GOps.phase_frequency(x, y, z)
            rho = D_real.norm_sqr() + D_imag.norm_sqr()
            ti.atomic_max(self._pf_rho_D_field[None], rho)

    def compute_pf_lipschitz_bound(self) -> float:
        """Safe live upper bound of the PF tangent ``A = diag(K_mass) + D* diag(k0) D``.

        ``||A|| <= max K_mass + max k0 * rho_D`` (times ``pf_lipschitz_safety``), using the same coefficient
        callables as the LHS (coupled branches summed per voxel). Units: energy/volume.
        """
        if self._pf_rho_D is None:
            self.prepare_pf_spectral_bound()
        assert self._pf_rho_D is not None

        self._pf_mass_max_field[None] = 0.0
        self._pf_k0_max_field[None] = 0.0
        n_pff_domains = 0
        for domain in self.domain_manager.domains:
            if not (domain.phys_flags & PHYS_PFF):
                continue
            n_pff_domains += 1
            cm = self._pf_carrier_for(domain)
            pf_tang_func, _name, pf_tang_func2, _name2 = self._select_pf_tang_func(cm)
            coh = self._pf_cohesive_for(domain)
            if coh is not None:
                # per-voxel (gc_scale, a1) maxima
                self._reduce_pf_coeff_bounds_smeared(
                    domain.voxel_indices,
                    cm.PF_Spall,
                    coh.gc_scale,
                    coh.a1,
                    coh.drive_derivative,
                    coh.phase_mass_reduced,
                    self._pf_cohesive_kappa(coh),
                )
                continue
            if pf_tang_func2 is None:
                self._reduce_pf_coeff_bounds_single(
                    domain.voxel_indices,
                    pf_tang_func,
                )
            else:
                self._reduce_pf_coeff_bounds_coupled(
                    domain.voxel_indices,
                    pf_tang_func,
                    pf_tang_func2,
                )
        if not self._has_pff_domain(n_pff_domains):
            raise RuntimeError(
                "SimData.compute_pf_lipschitz_bound requires at least one PFF-flagged domain."
            )
        ti.sync()

        if self.slab is not None:
            self.slab.reduce_scalars((self._pf_mass_max_field, self._pf_k0_max_field), "max")
        mass_max = float(self._pf_mass_max_field[None])
        k0_max = float(self._pf_k0_max_field[None])
        # anisotropic ell: the gradient coefficient is k0 r(x), so scale by max r
        ell_ratio_max = float(self._pf_ell_ratio_max) if self._pf_ell_ratio is not None else 1.0
        # viscosity: max(K_raw + mu, f) <= max(K_raw, f) + mu, so adding mu keeps the bound valid
        visc_mu = float(self._pf_visc_mu) if self._pf_visc_enabled else 0.0
        base_bound = mass_max + visc_mu + k0_max * ell_ratio_max * self._pf_rho_D
        safe_bound = self._pf_lipschitz_safety * base_bound
        if not math.isfinite(safe_bound) or safe_bound <= 0.0:
            raise RuntimeError(
                "SimData.compute_pf_lipschitz_bound produced an invalid "
                f"bound {safe_bound!r} from mass_max={mass_max!r}, "
                f"k0_max={k0_max!r}, ell_ratio_max={ell_ratio_max!r}, "
                f"rho_D={self._pf_rho_D!r}, and "
                f"safety={self._pf_lipschitz_safety!r}."
            )
        self._last_pf_lipschitz_components = {
            "mass_max": mass_max,
            "k0_max": k0_max,
            "ell_ratio_max": ell_ratio_max,
            "rho_D": self._pf_rho_D,
            "safety": self._pf_lipschitz_safety,
            "base_bound": base_bound,
            "safe_bound": safe_bound,
        }
        if self._pf_visc_enabled:
            self._last_pf_lipschitz_components["visc_mu"] = visc_mu
        return safe_bound

    def set_pf_mass_scale(self, scale: float) -> None:
        """Scale of the PF tangent mass term (0 gives the exact gradient action ``K_grad x``); restore 1.0 after use."""
        s = float(scale)
        if s not in (0.0, 1.0):
            raise ValueError(f"SimData.set_pf_mass_scale: scale must be 0.0 or 1.0, got {scale!r}.")
        self._pf_mass_scale = s

    def set_pf_viscosity(self, enabled: bool, mu: float) -> None:
        """Bind the Duvaut-Lions coefficient ``mu = tau a0 / dt`` of channel 0 (finite, >= 0).

        ``enabled`` selects the viscous LHS variant (static); ``mu = 0`` reproduces the plain tangent bit for bit.
        """
        mu_f = float(mu)
        if not math.isfinite(mu_f) or mu_f < 0.0:
            raise ValueError(f"SimData.set_pf_viscosity: mu must be finite and >= 0, got {mu!r}.")
        self._pf_visc_enabled = bool(enabled)
        self._pf_visc_mu = mu_f

    @property
    def pf_viscosity(self) -> tuple[bool, float]:
        """``(enabled, mu)`` of the primary channel's viscous term."""
        return self._pf_visc_enabled, self._pf_visc_mu

    @ti.kernel
    def _reset_pf_residual_scale_reduction(self):
        self._pf_residual_scale_max_field[None] = 0.0
        self._pf_residual_scale_invalid_field[None] = 0

    @ti.kernel
    def _reduce_pf_residual_scale_from_gc_scale(
        self,
        gc_scale: ti.template(),
        base_scale: ti.f64,
    ):
        """Fold one cohesive family's scaled ``gc_scale`` into the device maximum."""
        base = ti.cast(base_scale, self.default_fp)
        for k in range(gc_scale.shape[0]):
            value = base * gc_scale[k]
            if ti.math.isnan(value) or ti.math.isinf(value):
                # atomic_max does not reliably propagate NaN or -inf
                ti.atomic_or(self._pf_residual_scale_invalid_field[None], 1)
            else:
                ti.atomic_max(self._pf_residual_scale_max_field[None], value)

    def compute_pf_residual_scale(self) -> float:
        """Residual scale ``a0 = max over PFF domains of max_k gc_scale[k] * Gc / (c_alpha ell)`` (energy/volume).

        The unit of the KKT stop test, the tangent-mass floor and the viscous coefficient; ``gc_scale`` is
        included only where the residual carries it. Refuses while a bulk ``K_b`` is installed.
        See lesson L308.
        """
        if self._pf_bulk_k is not None:
            raise RuntimeError(
                "SimData.compute_pf_residual_scale: the bulk phase gradient coefficient "
                "K_b is installed (set_pf_bulk_gradient_coefficient), so the gradient leg "
                "of the channel-0 residual no longer carries the cohesive gc_scale this "
                "scale multiplies in. A bulk residual is certified with "
                "CompositeBulkPFClosure.residual_scale, "
                "never with this interface-scaled a0; clear_pf_bulk_gradient_coefficient "
                "restores the channel-0 contract."
            )
        scale = 0.0
        n_pff_domains = 0
        self._reset_pf_residual_scale_reduction()
        for domain in self.domain_manager.domains:
            if not (domain.phys_flags & PHYS_PFF):
                continue
            n_pff_domains += 1
            cm = self._pf_carrier_for(domain)
            local = 0.0
            for flag, name in (("has_spall", "PF_Spall"), ("has_asb", "PF_ASB")):
                if not getattr(cm, flag, False):
                    continue
                params = getattr(cm, name).Params
                local = max(local, float(params.Gc) / (float(params.c_alpha) * float(params.ell)))
            coh = self._pf_cohesive_for(domain)
            if coh is not None and getattr(coh, "gc_scale", None) is not None:
                self._reduce_pf_residual_scale_from_gc_scale(coh.gc_scale, local)
            else:
                scale = max(scale, local)
        if not self._has_pff_domain(n_pff_domains):
            raise RuntimeError(
                "SimData.compute_pf_residual_scale requires at least one PFF-flagged domain."
            )
        invalid = int(self._pf_residual_scale_invalid_field[None])
        scale = max(scale, float(self._pf_residual_scale_max_field[None]))
        scale, invalid = self._over_ranks("max", scale, invalid)
        if invalid:
            raise RuntimeError("SimData.compute_pf_residual_scale found non-finite gc_scale.")
        if not math.isfinite(scale) or scale <= 0.0:
            raise RuntimeError(
                f"SimData.compute_pf_residual_scale produced an invalid scale {scale!r}."
            )
        return scale

    @ti.kernel
    def _reduce_pf_coeff_bounds_single(
        self,
        idx_list: ti.template(),
        pf_tang_func: ti.template(),
    ):
        """Reduce exact single-branch ``K_mass`` and ``k0`` maxima."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            d = self._read_damage_at(I)
            H = self._read_history_at(I)
            K_mass, _a0, k0, _s0 = self._tangent_at(pf_tang_func, d, H, I)
            ti.atomic_max(self._pf_mass_max_field[None], K_mass)
            ti.atomic_max(self._pf_k0_max_field[None], k0 / self._pf_ratio_at(I))

    @ti.kernel
    def _reduce_pf_coeff_bounds_coupled(
        self,
        idx_list: ti.template(),
        pf_tang_func: ti.template(),
        pf_tang_func2: ti.template(),
    ):
        """Reduce additive ASB+SPALL coefficients per voxel before max."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            d = self._read_damage_at(I)
            H = self._read_history_at(I)
            K_mass1, _a01, k01, _s01 = self._tangent_at(pf_tang_func, d, H, I)
            K_mass2, _a02, k02, _s02 = self._tangent_at(pf_tang_func2, d, H, I)
            ti.atomic_max(self._pf_mass_max_field[None], K_mass1 + K_mass2)
            ti.atomic_max(self._pf_k0_max_field[None], (k01 + k02) / self._pf_ratio_at(I))

    @ti.kernel
    def _reduce_pf_coeff_bounds_smeared(
        self,
        idx_list: ti.template(),
        pf: ti.template(),
        gc_scale: ti.template(),
        a1: ti.template(),
        drive_derivative: ti.template(),
        reduced: ti.template(),
        kappa_G: float,
    ):
        """Per-voxel ``K_mass``/``k0`` maxima of the smeared-cohesive family (interface ``kappa/beta``)."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            d = self._read_damage_at(I)
            H = self._read_history_at(I)
            K_mass = 0.0
            k0 = 0.0
            if ti.static(reduced):
                K_mass, _a0, k0, _s0 = pf.phase_tangent_coeffs_local_reduced(
                    d,
                    H,
                    gc_scale[k],
                    a1[k],
                    kappa_G,
                    drive_derivative[k],
                    self._pf_ratio_at(I),
                )
            else:
                K_mass, _a0, k0, _s0 = pf.phase_tangent_coeffs_local(
                    d, H, gc_scale[k], a1[k], kappa_G, self._pf_ratio_at(I)
                )
            ti.atomic_max(self._pf_mass_max_field[None], K_mass)
            ti.atomic_max(self._pf_k0_max_field[None], k0 / self._pf_ratio_at(I))

    def standard_phase_gradient_field(self, x, spacing, *, nyquist_plane):
        """Reuse the FP64 flux workspace when possible; keep the host reference precision."""
        if not getattr(self, "_phase_field_fft_enabled", False):
            raise RuntimeError("Field-native phase FFT is not enabled")
        if self.slab is not None or (
            self.default_fp == ti.f64 and self._phase_field_fft_heterogeneous
        ):
            projector = self._phase_field_workspace()
        else:
            projector = self._standard_phase_projector
            if projector is None:
                from tifft.Math.cufft_fields import MechanicalFieldProjector

                projector = MechanicalFieldProjector(
                    self, scalar_phase=True, phase_flux=True, dtype=ti.f64
                )
                self._standard_phase_projector = projector
        out = projector.standard_phase_gradient(x, spacing, nyquist_plane=nyquist_plane)
        self.phase_cufft_calls += 2
        return out

    def enable_phase_field_fft(self, fft=None, *, heterogeneous=False):
        """Route the phase operators through field-owned FFTs.

        On x slabs ``fft`` is the run's ``DistributedFFT``; the call and every phase operator
        after it are then collectives.
        """
        if (fft is None) != (self.slab is None):
            raise ValueError("a DistributedFFT is needed on x slabs, and only there")
        self._phase_projector = (
            None
            if self.slab is None
            else self.slab.build("the phase operators", lambda: self._slab_phase_operator(fft))
        )
        self._phase_field_fft_enabled = True
        self._standard_phase_projector = None
        self._phase_ell_stats = None
        self._phase_energy_stats = None
        self._phase_field_fft_heterogeneous = heterogeneous
        self._phase_coefficient = None
        self._phase_coefficient_tree = None
        self.phase_cufft_calls = 0

    def _slab_phase_operator(self, fft):
        from tifft.Math.slab_phase import SlabPhaseOperator

        return SlabPhaseOperator(self, fft)

    def close_phase_field_fft(self):
        standard = getattr(self, "_standard_phase_projector", None)
        if standard is not None:
            standard.close()
            self._standard_phase_projector = None
        self._phase_ell_stats = None
        self._phase_energy_stats = None
        projector = getattr(self, "_phase_projector", None)
        if projector is not None:
            projector.close()
            self._phase_projector = None
        if getattr(self, "_phase_coefficient_tree", None) is not None:
            self._phase_coefficient_tree.destroy()
            self._phase_coefficient = None
            self._phase_coefficient_tree = None

    def _phase_field_workspace(self):
        if self._phase_projector is None:
            if self.slab is not None:
                raise RuntimeError("the slab phase operators are closed")
            from tifft.Math.cufft_fields import MechanicalFieldProjector

            self._phase_projector = MechanicalFieldProjector(
                self, scalar_phase=True, phase_flux=self._phase_field_fft_heterogeneous
            )
        return self._phase_projector

    def phase_laplacian_field(self, x):
        out = self._phase_field_workspace().phase_laplacian(x)
        self.phase_cufft_calls += 2
        return out

    @ti.kernel
    def _copy_phase_fft_field(self, out: ti.template(), source: ti.template()):
        for I in ti.grouped(out):
            out[I] = source[I]

    def apply_phase_inverse_field(self, out, vector, mass, gradient, floor=0.0, *, legacy_q=False):
        source = self._phase_field_workspace().phase_inverse(
            vector, mass, gradient, floor, legacy_q=legacy_q
        )
        self._copy_phase_fft_field(out, source)
        self.phase_cufft_calls += 2

    @ti.kernel
    def _set_phase_coefficient(
        self,
        indices: ti.template(),
        q: ti.f64,
        ratio: ti.template(),
        out: ti.template(),
    ):
        for k in range(indices.shape[0]):
            I = self._unflatten(indices[k])
            out[I] = q
            if ti.static(ratio):
                out[I] *= self._pf_ratio_at(I)

    @ti.kernel
    def _set_phase_coefficient_cohesive(
        self,
        indices: ti.template(),
        q: ti.f64,
        scale: ti.template(),
        out: ti.template(),
    ):
        for k in range(indices.shape[0]):
            I = self._unflatten(indices[k])
            out[I] = q * scale[k] * self._pf_ratio_at(I)

    def _phase_gradient_coefficient(self):
        dm = self.domain_manager
        if self._pf_bulk_k is not None:
            return self._pf_bulk_k
        if self._phase_coefficient is None:
            coefficient = ti.field(ti.f64)
            builder = ti.FieldsBuilder()
            builder.dense(ti.ijk, tuple(self.dims)).place(coefficient)
            self._phase_coefficient_tree = finalize_tree(builder)
            self._phase_coefficient = coefficient
        coefficient = self._phase_coefficient
        ratio = self._pf_ell_ratio is not None
        for d in dm.domains:
            q = 0.0
            if d.phys_flags & PHYS_PFF:
                q = (
                    (2.0 / self._c_alpha_for(d.mat_id))
                    * dm.Gc_by_mat[d.mat_id]
                    * dm.lc_by_mat[d.mat_id]
                )
                cohesive = self._pf_cohesive_for(d)
                if cohesive is not None:
                    self._set_phase_coefficient_cohesive(
                        d.voxel_indices, float(q), cohesive.gc_scale, coefficient
                    )
                    continue
            self._set_phase_coefficient(d.voxel_indices, float(q), ratio, coefficient)
        return coefficient

    def phase_gradient_diagonal_field(self, delta):
        out = self._phase_field_workspace().phase_gradient_diagonal(
            delta, self._phase_gradient_coefficient()
        )
        self.phase_cufft_calls += 5
        return out

    def phase_gradient_field(self, x):
        out = self._phase_field_workspace().phase_gradient(x)
        self.phase_cufft_calls += 2
        return out

    def phase_gradient_form_field(self, x):
        coefficient = self._phase_gradient_coefficient()
        out = self._phase_field_workspace().phase_gradient_form(x, coefficient)
        self.phase_cufft_calls += 4
        return out

    def PF_LHS_Hom(self, x):
        """Homogeneous-PFF LHS operator (``Make_LHS_pf``)."""
        if getattr(self, "_phase_field_fft_enabled", False):
            self.Make_LHS_pf(x, self.phase_laplacian_field(x), field_laplacian=True)
            return
        self.Copy_PF(x, self.res1, self.res2)
        ti.sync()
        self.fft.fft3d(self.res1, self.res2, component=(0, 0))
        self.Apply_lap(self.res1, self.res2)
        ti.sync()
        self.fft.fft3d(self.res1, self.res2, inverse=1, component=(0, 0))
        ti.sync()
        self.Make_LHS_pf(x, self.res1)

    def PF_LHS_Het(self, x):
        """Heterogeneous-PFF LHS using standard physical Fourier frequencies."""
        if getattr(self, "_phase_field_fft_enabled", False):
            if not self._phase_field_fft_heterogeneous:
                raise ValueError("Heterogeneous phase requires a field-native flux workspace")
            self.Make_LHS_pf_Het(x, self.phase_gradient_form_field(x), field_laplacian=True)
            return
        self.PF_Grad_Form_Het(x)
        self.Make_LHS_pf_Het(x, self.res1)

    def PF_Grad_Form_Het(self, x):
        """Gradient legs ``D* diag(k0) D x`` into ``res1[., 0, 0]`` (``PF_LHS_Het`` without the mass term).

        Operator, gradient energy and flux certificates share this one discrete gradient/adjoint pair.
        """
        self.Copy_PF(x, self.res1, self.res2)
        ti.sync()
        self.fft.fft3d(self.res1, self.res2, component=(0, 0))
        ti.sync()
        self.Apply_grad(self.res1, self.res2)
        ti.sync()
        self.fft.fft3d(self.res1, self.res2, inverse=1, component=(0, 0))
        self.fft.fft3d(self.res1, self.res2, inverse=1, component=(0, 1))
        self.fft.fft3d(self.res1, self.res2, inverse=1, component=(0, 2))
        ti.sync()
        self.Mult_Q(self.res1, self.res2)
        ti.sync()
        self.fft.fft3d(self.res1, self.res2, component=(0, 0))
        self.fft.fft3d(self.res1, self.res2, component=(0, 1))
        self.fft.fft3d(self.res1, self.res2, component=(0, 2))
        ti.sync()
        self.Apply_div(self.res1, self.res2)
        ti.sync()
        self.fft.fft3d(self.res1, self.res2, inverse=1, component=(0, 0))
        ti.sync()

    def PF_Grad_Het(self, x):
        """Gradient leg only: ``D x`` into ``res1[., 0, 0:3]`` (real space), the same ``D`` as ``PF_Grad_Form_Het``."""
        self.Copy_PF(x, self.res1, self.res2)
        ti.sync()
        self.fft.fft3d(self.res1, self.res2, component=(0, 0))
        ti.sync()
        self.Apply_grad(self.res1, self.res2)
        ti.sync()
        self.fft.fft3d(self.res1, self.res2, inverse=1, component=(0, 0))
        self.fft.fft3d(self.res1, self.res2, inverse=1, component=(0, 1))
        self.fft.fft3d(self.res1, self.res2, inverse=1, component=(0, 2))
        ti.sync()

    @ti.kernel
    def Copy_PF(self, x: ti.template(), res1: _res_ndarray, res2: _res_ndarray):
        """Copy the phase-field scalar ``x`` into ``res1[., 0, 0]``; zero ``res2``."""
        for I in ti.grouped(x):
            res1[I][0, 0] = x[I]
            res2[I][0, 0] = 0.0

    @ti.kernel
    def Apply_grad(self, res1: _res_ndarray, res2: _res_ndarray):
        """Apply the phase-field gradient ``D_i = i q_i`` to (res1, res2)."""
        for I in ti.grouped(self.Xis):
            x, y, z = I
            xi_real, xi_imag = self.GOps.phase_gradient_frequency(x, y, z)
            re, im = self.GOps.Freq.Complex_mult(res1[I][0, 0], res2[I][0, 0], xi_real, xi_imag)
            res1[I][0, 0] = re.x
            res2[I][0, 0] = im.x
            res1[I][0, 1] = re.y
            res2[I][0, 1] = im.y
            res1[I][0, 2] = re.z
            res2[I][0, 2] = im.z

    # Anisotropic phase-field length: a scalar field ell(x) fills both slots of the AT1 density, so
    # E_s = Gc sqrt(ell_b/ell_a) returns Gc for every crack orientation. SimData stores r = ell/ell_ref;
    # gradient coefficients are multiplied by r and the local coefficient a0 divided by it.
    def enable_anisotropic_pf_ell(
        self,
        *,
        ell_axes: tuple[float, float, float],
        ell_ref: float,
    ) -> None:
        """Allocate the per-voxel ``ell`` ratio field and switch on the anisotropic path.

        Only the heterogeneous chain assembles the symmetric ``D* diag(r) D``; scaling ``k0 |q|^2`` by ``r``
        afterwards would not be symmetric, so the homogeneous assembly fails closed.
        """
        self._serial_only("the anisotropic phase-field length")
        from ticonstit.PFF.aniso_ell import normalize_ell_axes

        axes = normalize_ell_axes(ell_axes, ell_ref)
        if axes is None:
            # equal axes are the scalar path
            self._pf_ell_ratio = None
            self._pf_ell_enabled = False
            self._pf_ell_axes = None
            self._pf_ell_ref = None
            self._pf_ell_ratio_max = 1.0
            self._pf_ell_ratio_mean = 1.0
            return

        bad = sorted(
            {
                str(domain.pf_assembly)
                for domain in self.domain_manager.domains
                if (domain.phys_flags & PHYS_PFF) and str(domain.pf_assembly) != "het"
            }
        )
        if bad:
            raise ValueError(
                "SimData.enable_anisotropic_pf_ell requires the heterogeneous "
                f"PFF assembly ('het') for every PFF domain; found {bad}. The "
                "homogeneous path applies a constant k0 against |q|^2 in "
                "Fourier space, so a per-voxel ell ratio cannot be applied to "
                "it symmetrically. Give the PFF materials distinct (Gc, ell) "
                "so MaterialDomainManager tags the set 'het', or run with a "
                "scalar ell."
            )

        # validated AT1 and strength-calibrated Wu/cohesive families only
        offenders: list[str] = []
        for domain in self.domain_manager.domains:
            if not (domain.phys_flags & PHYS_PFF):
                continue
            cm = self._pf_carrier_for(domain)
            for attr in ("PF_ASB", "PF_Spall"):
                branch = getattr(cm, attr, None)
                if branch is None:
                    continue
                xi = float(branch.Params.xi)
                if xi not in (1.0, 2.0) or (
                    xi == 2.0 and (self.finite_strain or getattr(cm, "requires_history", False))
                ):
                    offenders.append(f"mat_id={int(domain.mat_id)} {attr} xi={xi!r}")
        if offenders:
            raise ValueError(
                "SimData.enable_anisotropic_pf_ell requires the AT1 geometric family "
                "or Wu/cohesive xi=2; found " + str(sorted(set(offenders)))
            )

        for rec in getattr(self.domain_manager, "fiber_families", {}).values():
            rec.ell_axes = axes
            rec._ell_enabled = True
        self._pf_ell_enabled = True
        self._pf_ell_axes = axes
        self._pf_ell_ref = float(ell_ref)
        if self._pf_ell_ratio is None:
            # root SNode after finalize: safe only once, at setup (mid-run placement segfaults on arm64)
            self._pf_ell_ratio = ti.field(self.default_fp, shape=tuple(self.dims))
        self._pf_ell_ratio.fill(1.0)
        self._pf_ell_ratio_max = 1.0
        self._pf_ell_ratio_mean = 1.0
        self._pf_ell_generation += 1

    @ti.func
    def _degrade_at(self, fn: ti.template(), d, I):
        value = 0.0
        if ti.static(self._pf_ell_enabled):
            value = fn(d, self._pf_ratio_at(I))
        else:
            value = fn(d)
        return value

    @ti.func
    def _tangent_at(self, fn: ti.template(), d, H, I):
        K, a, q, drive = 0.0, 0.0, 0.0, 0.0
        if ti.static(self._pf_ell_enabled):
            K, a, q, drive = fn(d, H, self._pf_ratio_at(I))
        else:
            K, a, q, drive = fn(d, H)
        return K, a, q, drive

    @ti.func
    def _tangent_visc_at(self, fn: ti.template(), d, H, mu, I):
        K, a, q, drive = 0.0, 0.0, 0.0, 0.0
        if ti.static(self._pf_ell_enabled):
            K, a, q, drive = fn(d, H, mu, self._pf_ratio_at(I))
        else:
            K, a, q, drive = fn(d, H, mu)
        return K, a, q, drive

    @ti.func
    def _pf_ratio_at(self, I):
        r = 1.0
        if ti.static(self._pf_ell_enabled):
            r = self._pf_ell_ratio[I]
        return r

    @property
    def pf_ell_ratio(self):
        """Per-voxel ``ell(x)/ell_ref`` field, or ``None`` on the scalar path."""
        return self._pf_ell_ratio

    @property
    def pf_ell_axes(self) -> tuple[float, float, float] | None:
        """Configured ``(ell_x, ell_y, ell_z)``, or ``None`` on the scalar path."""
        return self._pf_ell_axes

    @property
    def pf_ell_ref(self) -> float | None:
        """Reference length the ratio field is measured against."""
        return self._pf_ell_ref

    @ti.kernel
    def _phase_gradient_peak(
        self, grad: ti.template(), stats: ti.types.ndarray(dtype=ti.f64, ndim=1)
    ):
        stats[1] = 1.0e300
        for I in ti.grouped(grad):
            magnitude_sq = grad[I].norm_sqr()
            if ti.math.isnan(magnitude_sq) or ti.math.isinf(magnitude_sq):
                ti.atomic_add(stats[4], 1.0)
            else:
                ti.atomic_max(stats[0], magnitude_sq)

    @ti.func
    def _phase_length_ratio(self, grad: ti.template(), I, axes, ell_ref, peak):
        # Radius-one edge-replicated box average, matching aniso_ell._box_smooth.
        diagonal = ti.Vector.zero(ti.f64, 3)
        for a, b, c in ti.ndrange((-1, 2), (-1, 2), (-1, 2)):
            J = I + ti.Vector([a, b, c])
            for d in ti.static(range(3)):
                J[d] = ti.min(ti.max(J[d], 0), grad.shape[d] - 1)
            g = grad[J]
            diagonal += g * g
        cutoff_sq = ti.static(DEFAULT_GRAD_EPS_REL**2) * peak
        ratio = ell_ratio_from_structure_ti(diagonal / 27.0, axes, ell_ref, cutoff_sq)
        if axes[0] == axes[1] and axes[1] == axes[2]:
            ratio = axes[0] / ell_ref
        return ratio

    @ti.kernel
    def _write_phase_length_ratio(
        self,
        grad: ti.template(),
        axes: ti.types.vector(3, ti.f64),
        ell_ref: ti.f64,
        stats: ti.types.ndarray(dtype=ti.f64, ndim=1),
    ):
        for I in ti.grouped(grad):
            ratio = self._phase_length_ratio(grad, I, axes, ell_ref, stats[0])
            self._pf_ell_ratio[I] = ratio
            ti.atomic_min(stats[1], ratio)
            ti.atomic_max(stats[2], ratio)
            ti.atomic_add(stats[3], ratio)

    def set_pf_ell_ratio_from_gradient(self, grad) -> dict[str, float]:
        """Update the lagged live ratio and reduce its diagnostics without a lattice readback."""
        stats = self._phase_ell_statistics(grad)
        self._write_phase_length_ratio(
            grad, ti.Vector(self.pf_ell_axes, dt=ti.f64), self.pf_ell_ref, stats
        )
        _, r_min, r_max, r_sum, nonfinite = stats.to_numpy()
        if nonfinite or not np.all(np.isfinite((r_min, r_max, r_sum))) or r_min <= 0.0:
            raise ValueError("The ell ratio must be finite and strictly positive")
        return self._record_pf_ell_ratio(
            float(r_min), float(r_max), float(r_sum) / math.prod(self.dims)
        )

    def _phase_ell_statistics(self, grad):
        if self._phase_ell_stats is None:
            self._phase_ell_stats = ti.ndarray(ti.f64, shape=5)
        stats = self._phase_ell_stats
        stats.fill(0.0)
        self._phase_gradient_peak(grad, stats)
        return stats

    @ti.kernel
    def _reduce_native_phase_energy(
        self,
        damage: ti.template(),
        grad: ti.template(),
        elastic: ti.template(),
        pf: ti.template(),
        anisotropic: ti.template(),
        ell: ti.f64,
        axes: ti.types.vector(3, ti.f64),
        ell_ref: ti.f64,
        ell_stats: ti.types.ndarray(dtype=ti.f64, ndim=1),
        out: ti.types.ndarray(dtype=ti.f64, ndim=1),
    ):
        for I in ti.grouped(damage):
            d = ti.cast(damage[I], ti.f64)
            strain = ti.cast(self.strain[I], ti.f64)
            strain = 0.5 * (strain + strain.transpose())
            # The diagnostics use the unmodified degradation, as in the host reference.
            stress = pf.degradation(d) * elastic.apply_C(strain)
            length = ell
            if ti.static(anisotropic):
                length = ell_ref * self._phase_length_ratio(grad, I, axes, ell_ref, ell_stats[0])
            crack = (ti.cast(pf.Params.Gc, ti.f64) / ti.cast(pf.Params.c_alpha, ti.f64)) * (
                pf.alpha(d) / length + length * grad[I].norm_sqr()
            )
            ti.atomic_add(out[0], 0.5 * (stress * strain).sum())
            ti.atomic_add(out[1], crack)
            for a, b in ti.static(ti.ndrange(3, 3)):
                ti.atomic_add(out[2 + 3 * a + b], stress[a, b])

    def reduce_native_phase_energy(self, damage, grad, elastic, pf):
        """Read back only energy sums and the nine stress sums, over the whole grid also on x slabs."""
        if self._phase_energy_stats is None:
            self._phase_energy_stats = ti.ndarray(ti.f64, shape=11)
        out = self._phase_energy_stats
        out.fill(0.0)
        anisotropic = self.pf_ell_ratio is not None
        stats = self._phase_ell_statistics(grad) if anisotropic else out
        self._reduce_native_phase_energy(
            damage,
            grad,
            elastic,
            pf,
            anisotropic,
            float(pf.Params.ell),
            ti.Vector(self.pf_ell_axes or (1.0, 1.0, 1.0), dt=ti.f64),
            self.pf_ell_ref or 1.0,
            stats,
            out,
        )
        sums = out.to_numpy()
        return sums if self.slab is None else np.array(self.slab.sum(*sums))

    def set_pf_ell_ratio(self, ratio_np) -> dict[str, float]:
        """Upload a host ``r(x)`` and refresh its max (Lipschitz bound) and mean (preconditioner)."""
        if self._pf_ell_ratio is None:
            raise RuntimeError(
                "SimData.set_pf_ell_ratio: the anisotropic ell path is not "
                "enabled; call enable_anisotropic_pf_ell first."
            )
        ratio_np = np.ascontiguousarray(ratio_np, dtype=np.float64)
        if tuple(ratio_np.shape) != tuple(self.dims):
            raise ValueError(
                "SimData.set_pf_ell_ratio: ratio shape "
                f"{tuple(ratio_np.shape)} does not match the lattice "
                f"{tuple(self.dims)}."
            )
        if not np.all(np.isfinite(ratio_np)) or float(ratio_np.min()) <= 0.0:
            raise ValueError(
                "SimData.set_pf_ell_ratio: the ell ratio must be finite and "
                f"strictly positive; got min={float(ratio_np.min())!r}."
            )
        np_fp = np.float64 if self.default_fp == ti.f64 else np.float32
        self._pf_ell_ratio.from_numpy(ratio_np.astype(np_fp, copy=False))
        return self._record_pf_ell_ratio(
            float(ratio_np.min()), float(ratio_np.max()), float(ratio_np.mean())
        )

    def _record_pf_ell_ratio(self, minimum, maximum, mean):
        self._pf_ell_ratio_max = maximum
        self._pf_ell_ratio_mean = mean
        self._pf_ell_generation += 1
        return {
            "ell_ratio_min": minimum,
            "ell_ratio_max": maximum,
            "ell_ratio_mean": mean,
        }

    def Mult_Q(self, res1, res2):
        """Multiply the phase flux by the heterogeneous gradient coefficient between ``D`` and ``D*``.

        ``k0 = 2 Gc ell / c_alpha`` (times ``gc_scale`` and ``r`` where active); keeping ``c_alpha`` inside
        preserves symmetry for mixed AT1/Wu populations. See lesson L246.
        """
        if self._pf_bulk_k is not None:
            # bulk mixture K_b(x) replaces the per-domain walk (it carries its own zeros)
            self._mult_q_bulk_field(self._pf_bulk_k, res1, res2)
            return
        dm = self.domain_manager
        for domain in dm.domains:
            if domain.phys_flags & PHYS_PFF:
                Gc = float(dm.Gc_by_mat[domain.mat_id])
                lc = float(dm.lc_by_mat[domain.mat_id])
                Q = (2.0 / self._c_alpha_for(domain.mat_id)) * Gc * lc
                coh = self._pf_cohesive_for(domain)
                if coh is not None:
                    # smeared-cohesive: Q * gc_scale[k], still the symmetric D* diag(Q rho) D
                    self._mult_q_domain_scale(domain.voxel_indices, Q, coh.gc_scale, res1, res2)
                    continue
                if self._pf_ell_ratio is None:
                    self._mult_q_domain(domain.voxel_indices, Q, res1, res2)
                else:
                    self._mult_q_domain_ratio(
                        domain.voxel_indices, Q, self._pf_ell_ratio, res1, res2
                    )

            else:
                # non-PFF domains: Q = 0, not an implicit 1 (lesson L263)
                self._mult_q_domain(domain.voxel_indices, 0.0, res1, res2)

    @ti.kernel
    def _mult_q_domain(
        self,
        idx_list: ti.template(),
        Q: float,
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Scale the gradient components ``res1/res2[I][0, 0:3]`` at domain voxels by ``Q``."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            for c in ti.static(range(3)):
                res1[I][0, c] = Q * res1[I][0, c]
                res2[I][0, c] = Q * res2[I][0, c]

    @ti.kernel
    def _mult_q_domain_ratio(
        self,
        idx_list: ti.template(),
        Q: float,
        ratio: ti.template(),
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Anisotropic twin of ``_mult_q_domain``: scale by ``Q * r(I)`` (symmetric ``D* diag(Q r) D``)."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            Qr = Q * ratio[I]
            for c in ti.static(range(3)):
                res1[I][0, c] = Qr * res1[I][0, c]
                res2[I][0, c] = Qr * res2[I][0, c]

    @ti.kernel
    def _mult_q_bulk_field(
        self,
        k_b: ti.template(),
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Multiply the real-space phase flux by ``K_b(x)``, giving ``D* diag(K_b) D`` (keeps coefficient jumps)."""
        for I in ti.grouped(k_b):
            Q = k_b[I]
            for c in ti.static(range(3)):
                res1[I][0, c] = Q * res1[I][0, c]
                res2[I][0, c] = Q * res2[I][0, c]

    def set_pf_bulk_gradient_coefficient(self, k_b_np):
        """Install the per-voxel bulk gradient coefficient ``K_b = sum_a f_a 2 Gc_a ell_a / c_alpha_a``.

        A plain array, bulk only (no interface quantities); replaces the per-domain walk in ``Mult_Q``.
        """
        self._serial_only("the bulk phase gradient coefficient")
        k_b_np = np.ascontiguousarray(k_b_np, dtype=np.float64)
        if tuple(k_b_np.shape) != tuple(self.dims):
            raise ValueError(
                "SimData.set_pf_bulk_gradient_coefficient: coefficient shape "
                f"{tuple(k_b_np.shape)} does not match the lattice {tuple(self.dims)}."
            )
        if not np.all(np.isfinite(k_b_np)) or float(k_b_np.min()) < 0.0:
            raise ValueError(
                "SimData.set_pf_bulk_gradient_coefficient: K_b must be finite and "
                f"non-negative; got min={float(k_b_np.min())!r}."
            )
        if self._pf_bulk_k is None:
            builder = ti.FieldsBuilder()
            field = ti.field(self.default_fp)
            builder.dense(ti.ijk, tuple(self.dims)).place(field)
            self._pf_bulk_k_snode = finalize_tree(builder)
            self._pf_bulk_k = field
        np_fp = np.float64 if self.default_fp == ti.f64 else np.float32
        self._pf_bulk_k.from_numpy(k_b_np.astype(np_fp, copy=False))
        self._pf_bulk_k_max = float(k_b_np.max())
        return {"K_b_min": float(k_b_np.min()), "K_b_max": self._pf_bulk_k_max}

    def clear_pf_bulk_gradient_coefficient(self):
        """Stop using the per-voxel bulk ``K_b``; ``Mult_Q`` returns to the domain walk."""
        self._pf_bulk_k = None
        self._pf_bulk_k_max = 0.0

    @ti.kernel
    def _mult_q_domain_scale(
        self,
        idx_list: ti.template(),
        Q: float,
        scale: ti.template(),
        res1: _res_ndarray,
        res2: _res_ndarray,
    ):
        """Multiply the complete reference k0 by compact gc_scale[k] and r(I)."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            Qs = Q * scale[k] * self._pf_ratio_at(I)
            for c in ti.static(range(3)):
                res1[I][0, c] = Qs * res1[I][0, c]
                res2[I][0, c] = Qs * res2[I][0, c]

    @ti.kernel
    def Apply_lap(self, res1: _res_ndarray, res2: _res_ndarray):
        """Multiply phase-field coefficients by ``|q|^2`` (physical q)."""
        for I in ti.grouped(self.Xis):
            x, y, z = I
            q_real, q_imag = self.GOps.phase_frequency(x, y, z)
            lap_r = q_real.norm_sqr() + q_imag.norm_sqr()
            lap_i = 0.0
            re, im = self.GOps.Freq.Complex_mult(res1[I][0, 0], res2[I][0, 0], lap_r, lap_i)
            res1[I][0, 0] = re
            res2[I][0, 0] = im

    @ti.kernel
    def Apply_div(self, res1: _res_ndarray, res2: _res_ndarray):
        """Apply the positive Helmholtz adjoint leg ``D*`` to phase flux."""
        for I in ti.grouped(self.Xis):
            x, y, z = I
            xi_real, xi_imag = self.GOps.phase_divergence_frequency(x, y, z)
            Sr = 0.0
            Si = 0.0
            for i in ti.static(range(self.ndim)):
                re, im = self.GOps.Freq.Complex_mult(
                    res1[I][0, i], res2[I][0, i], xi_real[i], xi_imag[i]
                )
                Sr += re
                Si += im
            res1[I][0, 0] = Sr
            res2[I][0, 0] = Si

    # Per-domain PFF LHS dispatch: one kernel specialisation per UniPF_Frac callable (ti.template()).
    # c_alpha_by_mat > 0 is required so a0 = Gc/(c_alpha ell) alpha'(d) and k0 = 2 Gc ell / c_alpha are finite.
    @ti.func
    def _identity_degradation_slope(self, d, ell_ratio=1.0):
        """Derivative of ``_identity_degradation``: exactly zero."""
        return 0.0

    @ti.func
    def _identity_degradation(self, d, ell_ratio=1.0):
        """``g(d) = 1`` for damage-free materials, as a ``@ti.func`` usable as a ``ti.template()`` argument."""
        return 1.0

    def _select_degradation_func(self, cm):
        """Scalar mechanical degradation ``g(d) = kappa + (1 - kappa) omega(d)`` of a material.

        ``PF_ASB`` if present, else ``PF_Spall``; ``_identity_degradation`` for damage-free materials.
        """
        if getattr(cm, "has_asb", False):
            return cm.PF_ASB.degradation
        if getattr(cm, "has_spall", False):
            return cm.PF_Spall.degradation
        return self._identity_degradation

    def _select_degradation_slope_func(self, cm):
        """``g'(d)`` with the same adapter selection as ``_select_degradation_func`` (reduced-Schur ``B`` only)."""
        if getattr(cm, "has_asb", False):
            return cm.PF_ASB.degradation_slope
        if getattr(cm, "has_spall", False):
            return cm.PF_Spall.degradation_slope
        return self._identity_degradation_slope

    def _select_pf_func(self, cm):
        """Return ``(primary_phase_coeffs, name, secondary_phase_coeffs, secondary_name)`` of a model.

        The secondary pair is set only for coupled ASB+SPALL materials (applied additively).
        """
        has_spall = getattr(cm, "has_spall", False)
        has_asb = getattr(cm, "has_asb", False)
        if not (has_spall or has_asb):
            raise ValueError(
                "_select_pf_func: material has neither PF_Spall nor "
                "PF_ASB; PFF-flagged domains require a configured "
                "PF_model block on the source MaterialConfig."
            )
        if has_spall and has_asb:
            return (
                cm.PF_ASB.phase_coeffs,
                "PF_ASB",
                cm.PF_Spall.phase_coeffs,
                "PF_Spall",
            )
        if has_spall:
            return (cm.PF_Spall.phase_coeffs, "PF_Spall", None, None)
        return (cm.PF_ASB.phase_coeffs, "PF_ASB", None, None)

    def _select_pf_tang_func(self, cm, visc: bool = False):
        """Like ``_select_pf_func`` but for ``phase_tangent_coeffs`` (``_visc`` variants when ``visc``)."""
        has_spall = getattr(cm, "has_spall", False)
        has_asb = getattr(cm, "has_asb", False)
        if not (has_spall or has_asb):
            raise ValueError(
                "_select_pf_tang_func: material has neither PF_Spall nor "
                "PF_ASB; PFF-flagged domains require a configured "
                "PF_model block on the source MaterialConfig."
            )
        attr = "phase_tangent_coeffs_visc" if visc else "phase_tangent_coeffs"
        if has_spall and has_asb:
            return (
                getattr(cm.PF_ASB, attr),
                "PF_ASB",
                getattr(cm.PF_Spall, attr),
                "PF_Spall",
            )
        if has_spall:
            return (getattr(cm.PF_Spall, attr), "PF_Spall", None, None)
        return (getattr(cm.PF_ASB, attr), "PF_ASB", None, None)

    def _c_alpha_for(self, mat_id: int) -> float:
        """``c_alpha_by_mat[mat_id]`` as a float (positivity checked at construction)."""
        return float(self.domain_manager.c_alpha_by_mat[mat_id])

    def _audit_c_alpha_for_pff_materials(self) -> None:
        """Raise ``ValueError`` naming any PFF material with ``c_alpha <= 0``."""
        dm = self.domain_manager
        if not hasattr(dm, "domains") or not hasattr(dm, "c_alpha_by_mat"):
            return
        seen: set[int] = set()
        for domain in dm.domains:
            if not (domain.phys_flags & PHYS_PFF):
                continue
            mat_id = int(domain.mat_id)
            if mat_id in seen:
                continue
            seen.add(mat_id)
            c_alpha = float(dm.c_alpha_by_mat[mat_id])
            if c_alpha <= 0.0:
                raise ValueError(
                    f"c_alpha_by_mat[{mat_id}] = {c_alpha} must be > 0 "
                    "for PFF material; geometric-function normalisation "
                    "is degenerate. Check MaterialConfig.PF_model.params."
                )

    def Make_LHS_pf(self, x, res1, *, field_laplacian=False):
        """Per-domain homogeneous PFF LHS: ``Ap_pf[I] = K_mass(d, H) x[I] + k0 res1[I][0, 0]``.

        ``res1`` carries ``-lap x`` in real space; coupled materials add both branches.
        """
        dm = self.domain_manager
        self._last_pff_diagnostics = []
        visc = self._pf_visc_enabled
        mu = self._pf_visc_mu
        mass_scale = float(getattr(self, "_pf_mass_scale", 1.0))
        # non-PFF voxels leave with Ap_pf = 0
        self.Ap_pf.fill(0.0)
        apply_domain = (
            self._make_lhs_pf_domain_hom_field if field_laplacian else self._make_lhs_pf_domain_hom
        )
        for domain in dm.domains:
            if not (domain.phys_flags & PHYS_PFF):
                continue
            # composite boxels resolve UniPF_Frac off the domain
            cm = self._pf_carrier_for(domain)
            pf_tang_func, pf_name, pf_tang_func2, pf_name2 = self._select_pf_tang_func(cm, visc)
            apply_domain(
                domain.voxel_indices, pf_tang_func, x, res1, self.Ap_pf, visc, mu, mass_scale
            )
            if pf_tang_func2 is not None:
                # coupled: viscosity mu enters once (first branch); the second runs with mu = 0
                apply_domain(
                    domain.voxel_indices, pf_tang_func2, x, res1, self.Ap_pf, visc, 0.0, mass_scale
                )
            label = f"{pf_name}+{pf_name2}" if pf_name2 is not None else pf_name
            self._last_pff_diagnostics.append(
                {
                    "mat_id": int(domain.mat_id),
                    "pf_assembly": str(domain.pf_assembly),
                    "pf_func_name": label,
                }
            )

    @ti.kernel
    def _make_lhs_pf_domain_hom(
        self,
        idx_list: ti.template(),
        pf_tang_func: ti.template(),
        x: ti.template(),
        res1: _res_ndarray,
        Ap_pf: ti.template(),
        visc: ti.template(),
        mu: float,
        mass_scale: float,
    ):
        """Accumulate ``Ap_pf[I] += K_mass x[I] + k0 res1[I][0, 0]`` per voxel (Picard/Newton tangent).

        ``visc`` (static) selects ``phase_tangent_coeffs_visc``: ``K_mass = max(K_raw + mu, floor)``.
        """
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            Ap_pf[I] += self._homogeneous_phase_action(
                I,
                pf_tang_func,
                visc,
                mu,
                mass_scale,
                x[I],
                res1[I][0, 0],
            )

    @ti.kernel
    def _make_lhs_pf_domain_hom_field(
        self,
        idx_list: ti.template(),
        pf_tang_func: ti.template(),
        x: ti.template(),
        lap: ti.template(),
        Ap_pf: ti.template(),
        visc: ti.template(),
        mu: float,
        mass_scale: float,
    ):
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            Ap_pf[I] += self._homogeneous_phase_action(
                I,
                pf_tang_func,
                visc,
                mu,
                mass_scale,
                x[I],
                lap[I],
            )

    @ti.func
    def _homogeneous_phase_action(
        self,
        I,
        pf_tang_func: ti.template(),
        visc: ti.template(),
        mu,
        mass_scale,
        value,
        lap,
    ):
        d = self._read_damage_at(I)
        H = self._read_history_at(I)
        action = 0.0
        if ti.static(visc):
            K_mass, _a0, k0, _s0 = self._tangent_visc_at(pf_tang_func, d, H, mu, I)
            action = mass_scale * K_mass * value + k0 * lap
        else:
            K_mass, _a0, k0, _s0 = self._tangent_at(pf_tang_func, d, H, I)
            action = mass_scale * K_mass * value + k0 * lap
        return action

    def Make_LHS_pf_Het(self, x, res1, *, field_laplacian=False):
        """Add the frozen local tangent mass to the already normalized gradient action.

        ``Mult_Q`` supplies the complete k0; nothing may rescale its divergence output (L246).
        """
        dm = self.domain_manager
        self._last_pff_diagnostics = []
        visc = self._pf_visc_enabled
        mu = self._pf_visc_mu
        mass_scale = float(getattr(self, "_pf_mass_scale", 1.0))
        self.Ap_pf.fill(0.0)
        apply_domain = (
            self._make_lhs_pf_domain_het_field if field_laplacian else self._make_lhs_pf_domain_het
        )
        for domain in dm.domains:
            if not (domain.phys_flags & PHYS_PFF):
                continue
            cm = self._pf_carrier_for(domain)
            pf_tang_func, pf_name, pf_tang_func2, pf_name2 = self._select_pf_tang_func(cm, visc)
            scale = 1.0  # c_alpha normalization lives inside D* diag(k0) D
            coh = self._pf_cohesive_for(domain)
            if coh is not None:
                # smeared-cohesive: per-boxel (gc_scale, a1)
                apply_smeared = (
                    self._make_lhs_pf_domain_smeared_field
                    if field_laplacian
                    else self._make_lhs_pf_domain_smeared
                )
                apply_smeared(
                    domain.voxel_indices,
                    cm.PF_Spall,
                    coh.gc_scale,
                    coh.a1,
                    coh.drive_derivative,
                    coh.phase_mass_reduced,
                    self._pf_cohesive_kappa(coh),
                    scale,
                    x,
                    res1,
                    self.Ap_pf,
                    visc,
                    mu,
                    mass_scale,
                )
                self._last_pff_diagnostics.append(
                    {
                        "mat_id": int(domain.mat_id),
                        "pf_assembly": str(domain.pf_assembly),
                        "pf_func_name": "PF_Spall(smeared_cohesive)",
                    }
                )
                continue
            apply_domain(
                domain.voxel_indices, pf_tang_func, scale, x, res1, self.Ap_pf, visc, mu, mass_scale
            )
            if pf_tang_func2 is not None:
                # coupled second branch: ``mu`` once, on the first branch only
                apply_domain(
                    domain.voxel_indices,
                    pf_tang_func2,
                    scale,
                    x,
                    res1,
                    self.Ap_pf,
                    visc,
                    0.0,
                    mass_scale,
                )
            label = f"{pf_name}+{pf_name2}" if pf_name2 is not None else pf_name
            self._last_pff_diagnostics.append(
                {
                    "mat_id": int(domain.mat_id),
                    "pf_assembly": str(domain.pf_assembly),
                    "pf_func_name": label,
                }
            )

    @ti.kernel
    def _make_lhs_pf_domain_het(
        self,
        idx_list: ti.template(),
        pf_tang_func: ti.template(),
        grad_scale: float,
        x: ti.template(),
        res1: _res_ndarray,
        Ap_pf: ti.template(),
        visc: ti.template(),
        mu: float,
        mass_scale: float,
    ):
        """Heterogeneous per-voxel LHS: ``Ap_pf[I] += K_mass x[I] + grad_scale res1[I][0, 0]``.

        ``res1`` holds the positive semidefinite ``D* Q D x``, the same sign as the homogeneous ``-lap``.
        """
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            Ap_pf[I] += self._heterogeneous_phase_action(
                I,
                pf_tang_func,
                visc,
                mu,
                mass_scale,
                x[I],
                grad_scale * res1[I][0, 0],
            )

    @ti.kernel
    def _make_lhs_pf_domain_het_field(
        self,
        idx_list: ti.template(),
        pf_tang_func: ti.template(),
        grad_scale: float,
        x: ti.template(),
        lap: ti.template(),
        Ap_pf: ti.template(),
        visc: ti.template(),
        mu: float,
        mass_scale: float,
    ):
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            Ap_pf[I] += self._heterogeneous_phase_action(
                I,
                pf_tang_func,
                visc,
                mu,
                mass_scale,
                x[I],
                grad_scale * lap[I],
            )

    @ti.func
    def _heterogeneous_phase_action(
        self,
        I,
        pf_tang_func: ti.template(),
        visc: ti.template(),
        mu,
        mass_scale,
        value,
        gradient,
    ):
        d = self._read_damage_at(I)
        H = self._read_history_at(I)
        action = 0.0
        if ti.static(visc):
            K_mass, _a0, _k0, _s0 = self._tangent_visc_at(pf_tang_func, d, H, mu, I)
            action = mass_scale * K_mass * value + gradient
        else:
            K_mass, _a0, _k0, _s0 = self._tangent_at(pf_tang_func, d, H, I)
            action = mass_scale * K_mass * value + gradient
        return action

    @ti.kernel
    def _make_lhs_pf_domain_smeared(
        self,
        idx_list: ti.template(),
        pf: ti.template(),
        gc_scale: ti.template(),
        a1: ti.template(),
        drive_derivative: ti.template(),
        reduced: ti.template(),
        kappa_G: float,
        grad_scale: float,
        x: ti.template(),
        res1: _res_ndarray,
        Ap_pf: ti.template(),
        visc: ti.template(),
        mu: float,
        mass_scale: float,
    ):
        """Cohesive mass (viscosity added before the floor; interface ``kappa/beta``) plus the gradient action."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            mass = self._smeared_mass_at(
                I, k, pf, gc_scale, a1, drive_derivative, reduced, kappa_G, visc, mu
            )
            Ap_pf[I] += mass_scale * mass * x[I] + grad_scale * res1[I][0, 0]

    @ti.kernel
    def _make_lhs_pf_domain_smeared_field(
        self,
        idx_list: ti.template(),
        pf: ti.template(),
        gc_scale: ti.template(),
        a1: ti.template(),
        drive_derivative: ti.template(),
        reduced: ti.template(),
        kappa_G: float,
        grad_scale: float,
        x: ti.template(),
        lap: ti.template(),
        Ap_pf: ti.template(),
        visc: ti.template(),
        mu: float,
        mass_scale: float,
    ):
        """Cohesive mass (viscosity added before the floor; interface ``kappa/beta``) plus the gradient action."""
        for k in range(idx_list.shape[0]):
            I = self._unflatten(idx_list[k])
            mass = self._smeared_mass_at(
                I, k, pf, gc_scale, a1, drive_derivative, reduced, kappa_G, visc, mu
            )
            Ap_pf[I] += mass_scale * mass * x[I] + grad_scale * lap[I]

    @ti.func
    def _smeared_mass_at(
        self,
        I,
        k,
        pf: ti.template(),
        gc_scale: ti.template(),
        a1: ti.template(),
        drive_derivative: ti.template(),
        reduced: ti.template(),
        kappa_G,
        visc: ti.template(),
        mu,
    ):
        d = self._read_damage_at(I)
        H = self._read_history_at(I)
        K_mass = 0.0
        if ti.static(reduced):
            if ti.static(visc):
                K_mass, _a0, _k0, _s0 = pf.phase_tangent_coeffs_local_reduced_visc(
                    d,
                    H,
                    gc_scale[k],
                    a1[k],
                    kappa_G,
                    drive_derivative[k],
                    mu,
                    self._pf_ratio_at(I),
                )
            else:
                K_mass, _a0, _k0, _s0 = pf.phase_tangent_coeffs_local_reduced(
                    d,
                    H,
                    gc_scale[k],
                    a1[k],
                    kappa_G,
                    drive_derivative[k],
                    self._pf_ratio_at(I),
                )
        elif ti.static(visc):
            K_mass, _a0, _k0, _s0 = pf.phase_tangent_coeffs_local_visc(
                d, H, gc_scale[k], a1[k], kappa_G, mu, self._pf_ratio_at(I)
            )
        else:
            K_mass, _a0, _k0, _s0 = pf.phase_tangent_coeffs_local(
                d, H, gc_scale[k], a1[k], kappa_G, self._pf_ratio_at(I)
            )
        return K_mass

    # PF preconditioner. Spectral coefficients of the tangent K_mass + k0 |xi|^2; single material, N voxels:
    #   sum_k_mass = alpha'' Gc / (c_alpha ell) N  with alpha'' = 2(1 - xi);  sum_k0 = 2 Gc ell / c_alpha N
    def _compute_coeff_sums(self):
        """Return ``(sum_k_mass, sum_k0)`` over PFF domains (coupled branches additive)."""
        dm = self.domain_manager
        sum_k_mass = 0.0
        sum_k0 = 0.0
        for domain in dm.domains:
            if not (domain.phys_flags & PHYS_PFF):
                continue
            n = domain.n_voxels
            coh = self._pf_cohesive_for(domain)
            if coh is not None:
                # smeared-cohesive: sum_k gc_scale[k] replaces the voxel count
                n = float(np.sum(coh.gc_scale.to_numpy()))
            c_alpha = float(dm.c_alpha_by_mat[domain.mat_id])
            cm = self._pf_carrier_for(domain)
            pf_branches = []
            if getattr(cm, "has_asb", False):
                pf_branches.append(cm.PF_ASB)
            if getattr(cm, "has_spall", False):
                pf_branches.append(cm.PF_Spall)
            for pf in pf_branches:
                Gc = float(pf.Params.Gc)
                lc = float(pf.Params.ell)
                xi_param = float(pf.Params.xi)
                alpha_pp = 2.0 * (1.0 - xi_param)  # alpha''(d) = 2(1 - xi), constant
                sum_k_mass += (alpha_pp * Gc / (c_alpha * lc)) * n
                sum_k0 += (2.0 * Gc * lc / c_alpha) * n
        if self._pf_ell_ratio is not None:
            # anisotropic ell: mean of k0 r(x); a stale mean costs iterations, not correctness
            sum_k0 *= float(self._pf_ell_ratio_mean)
            sum_k_mass /= float(self._pf_ell_ratio_mean)
        return (sum_k_mass, sum_k0)

    def get_Coeff_avg(self):
        """Set ``G_over_L = <alpha'' Gc / (c_alpha ell)>`` and ``G_times_L = <k0>`` (lattice means)."""
        sums = self._over_ranks("sum", *self._compute_coeff_sums())
        Npoints = self.n_global_voxels
        self.G_over_L[None] = sums[0] / Npoints
        self.G_times_L[None] = sums[1] / Npoints

    @ti.kernel
    def _sum_history(self) -> float:
        """Sum of the compact History field (non-PFF voxels contribute zero)."""
        s = 0.0
        for dof in ti.grouped(self.History):
            s += self.History[dof]
        return s

    def get_A_avg(self):
        """``A_avg = <History>`` over the full lattice (divisor ``Npoints``, not ``ndof``)."""
        total = self._over_ranks("sum", self._sum_history())[0]
        Npoints = self.n_global_voxels
        self.A_avg[None] = total / Npoints

    @ti.kernel
    def Copy_r(self, r: ti.template(), res1: _res_ndarray, res2: _res_ndarray):
        """Copy the residual into ``res1[., 0, 0]``; zero ``res2``."""
        for I in ti.grouped(r):
            res1[I][0, 0] = r[I]
            res2[I][0, 0] = 0.0

    @ti.kernel
    def Copy_to_z(self, z: ti.template(), res1: _res_ndarray):
        """Copy the IFFT result into the preconditioned residual scalar field."""
        for I in ti.grouped(z):
            z[I] = res1[I][0, 0]

    @ti.kernel
    def copy_scalar_to_matrix_component(
        self,
        scalar: ti.types.ndarray(),
        matrix: _res_ndarray,
        i: ti.i32,
        j: ti.i32,
    ):
        """Copy scalar ndarray values into ``matrix[x,y,z][i,j]``."""
        for I in ti.grouped(scalar):
            matrix[I][i, j] = scalar[I]

    @ti.kernel
    def copy_matrix_component_to_scalar(
        self,
        matrix: _res_ndarray,
        scalar: ti.types.ndarray(),
        i: ti.i32,
        j: ti.i32,
    ):
        """Copy ``matrix[x,y,z][i,j]`` into a scalar ndarray."""
        for I in ti.grouped(scalar):
            scalar[I] = matrix[I][i, j]

    @ti.kernel
    def Apply_PF_precond_op(self, res1: _res_ndarray, res2: _res_ndarray):
        """Divide each Fourier mode by ``P(xi) = 2 <H> + <alpha'' Gc / (c_alpha ell)> + <k0> |xi|^2``.

        ``Xis_imag[I][3] = |xi|^2``; the divisor is floored by ``self.safety``.
        """
        for I in ti.grouped(self.Xis):
            precon = (
                2.0 * self.A_avg[None]
                + self.G_over_L[None]
                + self.G_times_L[None] * self.Xis_imag[I][3]
            )
            precon = ti.max(precon, self.safety)
            res1[I][0, 0] /= precon
            res2[I][0, 0] /= precon

    def Apply_PF_precond(self, r: ti.template(), z: ti.template()):
        """Apply the PF preconditioner ``z = P⁻¹ r``."""
        self.get_A_avg()
        if getattr(self, "_phase_field_fft_enabled", False):
            self.apply_phase_inverse_field(
                z,
                r,
                2.0 * float(self.A_avg[None]) + float(self.G_over_L[None]),
                float(self.G_times_L[None]),
                self.safety,
                legacy_q=True,
            )
            return
        self.Copy_r(r, self.res1, self.res2)
        ti.sync()
        self.fft.fft3d(self.res1, self.res2, component=(0, 0))
        ti.sync()
        self.Apply_PF_precond_op(self.res1, self.res2)
        ti.sync()
        self.fft.fft3d(self.res1, self.res2, inverse=1, component=(0, 0))
        ti.sync()
        self.Copy_to_z(z, self.res1)
        ti.sync()
