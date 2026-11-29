"""Pure small-strain material response for generalized displacement J-FFT.

Entry point: :class:`PureMaterialResponseProvider` (built from live ``SimData``). Torch owns
the dense buffers, Taichi reads them by reference; orientation is ``R_palette[orient_id]``.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import taichi as ti
import torch

from ticonstit.bricks.damage_coupling import PFDamageCoupling
from ticonstit.utils.math_utils import from_voigt, to_voigt

# No postponed annotations: Taichi needs live annotations, see lesson L210


@ti.func
def identity_degradation(d, ell_ratio=1.0):
    """Damage-free sentinel with the same call surface as ``UniPF_Frac``."""
    return 1.0


def resolve_pure_degradation(cm: Any):
    """Return the factory-built scalar degradation function for ``cm``."""
    if getattr(cm, "has_asb", False):
        return cm.PF_ASB.degradation
    if getattr(cm, "has_spall", False):
        return cm.PF_Spall.degradation
    return identity_degradation


@ti.func
def apply_oriented_elastic(elastic: ti.template(), tensor, R):
    """Apply a material-frame elastic law in the global frame; see lesson L336."""
    tensor_material = R.transpose() @ tensor @ R
    response_material = elastic.apply_C(tensor_material)
    return R @ response_material @ R.transpose()


@dataclass(frozen=True)
class ResponseDomain:
    """One live pure-material domain (all members are authoritative objects)."""

    mat_id: int
    voxel_indices: Any
    elastic: Any
    degradation: Any
    label: str = ""
    response_kind: str = "scalar"
    response_eval: Any | None = None
    tangent_apply: Any | None = None
    pf_asb: Any | None = None
    pf_spall: Any | None = None
    damage_coupling: Any | None = None
    bulk_modulus: float = 0.0
    shear_modulus: float = 0.0
    spall_drive_uses_damage: bool = False
    experimental: bool = False
    drive_matches_mechanical_potential: bool = True

    @property
    def n_voxels(self) -> int:
        return int(self.voxel_indices.shape[0])


@dataclass(frozen=True)
class ResponseToken:
    """Immutable linearization identity created by a successful stress pass."""

    provider_id: int
    linearization_generation: int
    damage_data_ptr: int
    damage_version: int
    damage_generation: int
    ell_generation: int
    domain_mat_ids: tuple[int, ...]
    n_voxels_served: int


@ti.func
def _unflatten(flat_idx, ny, nz):
    x = flat_idx // (ny * nz)
    y = (flat_idx // nz) % ny
    z = flat_idx % nz
    return ti.Vector([x, y, z])


@ti.kernel
def _apply_pure_elastic_domain(
    idx_list: ti.template(),
    elastic: ti.template(),
    degr: ti.template(),
    R_palette: ti.template(),
    orient_id: ti.template(),
    has_orientation: ti.template(),
    ell_ratio: ti.template(),
    ell_enabled: ti.template(),
    ny: ti.i32,
    nz: ti.i32,
    t_in: ti.types.ndarray(element_dim=2),
    damage: ti.types.ndarray(),
    res1: ti.types.ndarray(element_dim=2),
    res2: ti.types.ndarray(element_dim=2),
):
    """Apply ``g(d) C:t`` on one compact domain without dense copies."""
    for k in range(idx_list.shape[0]):
        I = _unflatten(idx_list[k], ny, nz)
        d = damage[I]
        g = degr(d)
        if ti.static(ell_enabled):
            g = degr(d, ell_ratio[I])
        if ti.static(has_orientation):
            R = R_palette[orient_id[I]]
            res1[I] = g * apply_oriented_elastic(elastic, t_in[I], R)
        else:
            res1[I] = g * elastic.apply_C(t_in[I])
        res2[I] = 0.0 * t_in[I]


@ti.kernel
def _apply_split_stress_domain(
    idx_list: ti.template(),
    response_eval: ti.template(),
    ny: ti.i32,
    nz: ti.i32,
    strain: ti.types.ndarray(element_dim=2),
    damage: ti.types.ndarray(),
    res1: ti.types.ndarray(element_dim=2),
    res2: ti.types.ndarray(element_dim=2),
):
    for k in range(idx_list.shape[0]):
        I = _unflatten(idx_list[k], ny, nz)
        sigma, _tangent, _psi_plus, _psi_minus = response_eval(strain[I], damage[I])
        res1[I] = sigma
        res2[I] = 0.0 * strain[I]


@ti.kernel
def _apply_split_tangent_domain(
    idx_list: ti.template(),
    tangent_apply: ti.template(),
    ny: ti.i32,
    nz: ti.i32,
    strain: ti.types.ndarray(element_dim=2),
    damage: ti.types.ndarray(),
    increment: ti.types.ndarray(element_dim=2),
    res1: ti.types.ndarray(element_dim=2),
    res2: ti.types.ndarray(element_dim=2),
):
    for k in range(idx_list.shape[0]):
        I = _unflatten(idx_list[k], ny, nz)
        res1[I] = tangent_apply(strain[I], damage[I], increment[I])
        res2[I] = 0.0 * increment[I]


@ti.kernel
def _apply_coupled_stress_domain(
    idx_list: ti.template(),
    elastic: ti.template(),
    coupling: ti.template(),
    ny: ti.i32,
    nz: ti.i32,
    strain: ti.types.ndarray(element_dim=2),
    damage_asb: ti.types.ndarray(),
    damage_spall: ti.types.ndarray(),
    res1: ti.types.ndarray(element_dim=2),
    res2: ti.types.ndarray(element_dim=2),
):
    for k in range(idx_list.shape[0]):
        I = _unflatten(idx_list[k], ny, nz)
        intact = elastic.apply_C(strain[I])
        res1[I] = from_voigt(
            coupling.degrade_stress(to_voigt(intact), damage_asb[I], damage_spall[I])
        )
        res2[I] = 0.0 * strain[I]


@ti.kernel
def _apply_coupled_tangent_domain(
    idx_list: ti.template(),
    elastic: ti.template(),
    coupling: ti.template(),
    ny: ti.i32,
    nz: ti.i32,
    strain: ti.types.ndarray(element_dim=2),
    damage_asb: ti.types.ndarray(),
    damage_spall: ti.types.ndarray(),
    increment: ti.types.ndarray(element_dim=2),
    res1: ti.types.ndarray(element_dim=2),
    res2: ti.types.ndarray(element_dim=2),
):
    for k in range(idx_list.shape[0]):
        I = _unflatten(idx_list[k], ny, nz)
        C = elastic.get_Lmat(2.0)
        intact = elastic.apply_C(strain[I])
        tangent = coupling.degrade_spatial_tangent(
            C,
            C,
            intact.trace(),
            damage_asb[I],
            damage_spall[I],
        )
        deps = to_voigt(0.5 * (increment[I] + increment[I].transpose()))
        res1[I] = from_voigt(tangent @ deps)
        res2[I] = 0.0 * increment[I]


@ti.kernel
def _recover_strain_drive_domain(
    idx_list: ti.template(),
    drive: ti.template(),
    K: ti.template(),
    mu: ti.template(),
    ny: ti.i32,
    nz: ti.i32,
    strain: ti.types.ndarray(element_dim=2),
    out: ti.types.ndarray(),
):
    for k in range(idx_list.shape[0]):
        I = _unflatten(idx_list[k], ny, nz)
        out[I] = drive(K, mu, to_voigt(strain[I]), 1.0)


@ti.kernel
def _recover_damage_dependent_strain_drive_domain(
    idx_list: ti.template(),
    drive: ti.template(),
    K: ti.template(),
    mu: ti.template(),
    ny: ti.i32,
    nz: ti.i32,
    strain: ti.types.ndarray(element_dim=2),
    damage: ti.types.ndarray(),
    out: ti.types.ndarray(),
):
    for k in range(idx_list.shape[0]):
        I = _unflatten(idx_list[k], ny, nz)
        out[I] = drive(K, mu, to_voigt(strain[I]), 1.0, damage[I])


@ti.kernel
def _recover_asb_drive_domain(
    idx_list: ti.template(),
    elastic: ti.template(),
    degr: ti.template(),
    ell_ratio: ti.template(),
    ell_enabled: ti.template(),
    drive: ti.template(),
    R_palette: ti.template(),
    orient_id: ti.template(),
    has_orientation: ti.template(),
    K: ti.template(),
    mu: ti.template(),
    ny: ti.i32,
    nz: ti.i32,
    strain: ti.types.ndarray(element_dim=2),
    damage: ti.types.ndarray(),
    out: ti.types.ndarray(),
):
    for k in range(idx_list.shape[0]):
        I = _unflatten(idx_list[k], ny, nz)
        d = damage[I]
        g = degr(d)
        if ti.static(ell_enabled):
            g = degr(d, ell_ratio[I])
        sigma_degraded = elastic.apply_C(strain[I]) * 0.0
        if ti.static(has_orientation):
            R = R_palette[orient_id[I]]
            sigma_degraded = g * apply_oriented_elastic(elastic, strain[I], R)
        else:
            sigma_degraded = g * elastic.apply_C(strain[I])
        out[I] = drive(K, mu, to_voigt(sigma_degraded), 1.0, g)


@ti.kernel
def _recover_asb_drive_from_intact_domain(
    idx_list: ti.template(),
    elastic: ti.template(),
    drive: ti.template(),
    K: ti.template(),
    mu: ti.template(),
    ny: ti.i32,
    nz: ti.i32,
    strain: ti.types.ndarray(element_dim=2),
    out: ti.types.ndarray(),
):
    """ASB drive from the virgin elastic stress (split mechanics has no scalar ``g`` to invert)."""
    for k in range(idx_list.shape[0]):
        I = _unflatten(idx_list[k], ny, nz)
        sigma_effective = elastic.apply_C(strain[I])
        out[I] = drive(K, mu, to_voigt(sigma_effective), 1.0)


@ti.kernel
def _recover_coupled_asb_drive_domain(
    idx_list: ti.template(),
    elastic: ti.template(),
    coupling: ti.template(),
    drive: ti.template(),
    K: ti.template(),
    mu: ti.template(),
    ny: ti.i32,
    nz: ti.i32,
    strain: ti.types.ndarray(element_dim=2),
    damage_asb: ti.types.ndarray(),
    damage_spall: ti.types.ndarray(),
    out: ti.types.ndarray(),
):
    for k in range(idx_list.shape[0]):
        I = _unflatten(idx_list[k], ny, nz)
        intact = elastic.apply_C(strain[I])
        ws, _ = coupling.degradation_pair(damage_asb[I], damage_spall[I])
        sigma_degraded = coupling.degrade_stress(to_voigt(intact), damage_asb[I], damage_spall[I])
        out[I] = drive(K, mu, sigma_degraded, 1.0, ws)


@ti.kernel
def _mark_domain_coverage(
    idx_list: ti.template(),
    coverage: ti.template(),
    invalid_count: ti.template(),
    first_invalid: ti.template(),
    n_voxels: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
):
    for k in range(idx_list.shape[0]):
        flat = idx_list[k]
        if 0 <= flat < n_voxels:
            I = _unflatten(flat, ny, nz)
            ti.atomic_add(coverage[I], 1)
        else:
            ti.atomic_add(invalid_count[None], 1)
            ti.atomic_min(first_invalid[None], flat)


@ti.kernel
def _finish_domain_coverage(
    coverage: ti.template(),
    invalid_count: ti.template(),
    first_invalid: ti.template(),
    ny: ti.i32,
    nz: ti.i32,
):
    for I in ti.grouped(coverage):
        if coverage[I] != 1:
            flat = I[0] * ny * nz + I[1] * nz + I[2]
            ti.atomic_add(invalid_count[None], 1)
            ti.atomic_min(first_invalid[None], flat)


@ti.kernel
def _copy_sim_data_damage(sim_data: ti.template(), out: ti.types.ndarray()):
    for I in ti.grouped(out):
        out[I] = sim_data._read_damage_at(I)


def _torch_sync(tensor: torch.Tensor) -> None:
    if tensor.device.type == "cuda":
        torch.cuda.synchronize(tensor.device)
    elif tensor.device.type == "mps":
        torch.mps.synchronize()


def _require_runtime_device(tensor: torch.Tensor) -> None:
    """Reject pairs for which Taichi cannot directly access the Torch buffer."""
    arch_name = str(ti.lang.impl.current_cfg().arch).lower()
    if tensor.device.type == "cpu":
        if any(name in arch_name for name in ("cuda", "metal", "vulkan", "opengl")):
            raise ValueError(
                f"Torch tensor is on CPU but Taichi arch is {arch_name}; "
                "zero-copy requires both runtimes on the same device"
            )
        return
    if tensor.device.type == "cuda" and "cuda" in arch_name:
        return
    raise ValueError(
        f"unsupported Torch/Taichi zero-copy pair: torch={tensor.device}, taichi={arch_name}"
    )


class PureMaterialResponseProvider:
    """Device-resident pure elastic response assembled from live tifft state."""

    def __init__(
        self,
        dims: tuple[int, int, int],
        domains: list[ResponseDomain],
        *,
        R_palette: Any,
        orient_id: Any,
        has_orientation: bool,
        ell_ratio: Any | None = None,
        ell_generation: Callable[[], int] | None = None,
        sim_data: Any | None = None,
    ):
        self.dims = tuple(int(v) for v in dims)
        if len(self.dims) != 3 or any(v <= 0 for v in self.dims):
            raise ValueError(f"expected a non-empty 3-D grid, got {dims!r}")
        if not domains:
            raise ValueError("PureMaterialResponseProvider requires at least one domain")
        if tuple(orient_id.shape) != self.dims:
            raise ValueError(
                f"orient_id shape {tuple(orient_id.shape)} does not match grid {self.dims}"
            )
        if getattr(R_palette, "n", None) != 3 or getattr(R_palette, "m", None) != 3:
            raise ValueError("R_palette must be a Taichi 3x3 matrix field")
        if ell_ratio is not None and tuple(ell_ratio.shape) != self.dims:
            raise ValueError(
                f"ell_ratio shape {tuple(ell_ratio.shape)} does not match grid {self.dims}"
            )
        self.domains = list(domains)
        self.R_palette = R_palette
        self.orient_id = orient_id
        self.has_orientation = bool(has_orientation)
        self.ell_ratio = ell_ratio
        self._ell_generation = ell_generation or (lambda: 0)
        self._sim_data = sim_data
        self.calc_stress_launches = 0
        self.apply_jv_launches = 0
        self.recover_drive_launches = 0
        self._linearization_generation = 0
        self._token: ResponseToken | None = None
        self._frozen_strain: torch.Tensor | None = None
        self._frozen_strain_signature: tuple[int, int] | None = None
        self._needs_frozen_strain = any(
            domain.response_eval is not None
            or domain.response_kind == "coupled"
            or domain.pf_asb is not None
            or domain.pf_spall is not None
            for domain in self.domains
        )
        self._frozen_damage_state: dict[str, torch.Tensor] = {}
        self._frozen_damage_signatures: tuple[tuple[str, int, int], ...] = ()
        self._validate_domain_coverage()

    @classmethod
    def from_sim_data(cls, sim_data: Any) -> "PureMaterialResponseProvider":
        """Build exclusively from live factory/domain-manager/SimData objects."""
        if bool(getattr(sim_data, "finite_strain", False)):
            raise ValueError("PureMaterialResponseProvider is small-strain only")
        if bool(getattr(sim_data, "has_plastic_small_strain", False)):
            raise ValueError("PureMaterialResponseProvider does not accept plastic domains")
        manager = sim_data.domain_manager
        domains: list[ResponseDomain] = []
        for domain in manager.domains:
            kind = getattr(domain, "constitutive_kind", "standard")
            if kind != "standard":
                raise NotImplementedError(
                    f"J04 pure provider does not serve mat_id={domain.mat_id} "
                    f"with constitutive_kind={kind!r}"
                )
            if getattr(domain, "yarn_cohesive", None) is not None:
                raise NotImplementedError(
                    f"J04 pure provider does not serve yarn-cohesive mat_id={domain.mat_id}"
                )
            model = sim_data.materials.get(int(domain.mat_id))
            if model is None or not hasattr(model, "StressModel"):
                raise TypeError(f"pure domain mat_id={domain.mat_id} has no built StressModel")
            if bool(getattr(model, "requires_history", False)):
                raise ValueError(f"mat_id={domain.mat_id} is history-dependent")
            if getattr(model, "fiber_modal", None) is not None:
                # The live SimData serves this tow through the fiber-modal law (second damage field);
                # eval_spectral_pf would silently give the plain modal-Amor response instead (#901).
                raise NotImplementedError(
                    f"mat_id={domain.mat_id} carries the fiber-modal tow law; "
                    "the pure provider serves only eval_spectral_pf"
                )
            response_kind = str(getattr(model, "mechanical_degradation", "scalar"))
            response_eval = getattr(model, "eval_spectral_pf", None)
            tangent_apply = getattr(model, "apply_spectral_pf_tangent", None)
            has_asb = bool(getattr(model, "has_asb", False))
            has_spall = bool(getattr(model, "has_spall", False))
            damage_coupling = None
            if has_asb and has_spall:
                if callable(response_eval):
                    raise ValueError(
                        f"mat_id={domain.mat_id} requests two damage fields with "
                        f"mechanical_degradation={response_kind!r}; the source schema "
                        "requires one field for spectral/modal mechanics"
                    )
                response_kind = "coupled"
                elastic = model.StressModel.elastic
                if not all(hasattr(elastic, name) for name in ("K", "mu", "get_Lmat")):
                    raise ValueError(
                        f"coupled mat_id={domain.mat_id} requires source isotropic K/mu "
                        "and tangent capabilities"
                    )
                damage_coupling = PFDamageCoupling.from_constitutive(model)
            elif callable(response_eval):
                if response_kind not in ("spectral", "modal_amor"):
                    raise ValueError(
                        f"mat_id={domain.mat_id} exposes eval_spectral_pf but reports "
                        f"mechanical_degradation={response_kind!r}"
                    )
                if not callable(tangent_apply):
                    raise TypeError(
                        f"split mat_id={domain.mat_id} has no matching tangent callable"
                    )
            else:
                response_kind = "scalar"
            elastic = model.StressModel.elastic
            K_source = getattr(elastic, "K", None)
            mu_source = getattr(elastic, "mu", None)
            # Host palettes, not reads from the mirrored Taichi fields.
            K = float(manager._K_np[domain.mat_id] if K_source is None else K_source)
            mu = float(manager._mu_np[domain.mat_id] if mu_source is None else mu_source)
            actual_drive = type(
                getattr(getattr(model, "PF_Spall", None), "decomp", None)
            ).__name__.lower()
            modal_selected = response_kind == "modal_amor" or actual_drive == "modal_amor"
            drive_matches_mechanical_potential = True
            if response_kind in ("spectral", "modal_amor"):
                expected_drive = "spectral" if response_kind == "spectral" else "modal_amor"
                drive_matches_mechanical_potential = (
                    not has_asb and has_spall and actual_drive == expected_drive
                )
            elif response_kind == "coupled":
                drive_matches_mechanical_potential = True
            elif has_asb or has_spall:
                # Scalar g degrades all of psi; ASB/SPALL drives use only part: no common potential.
                drive_matches_mechanical_potential = False
            domains.append(
                ResponseDomain(
                    mat_id=int(domain.mat_id),
                    voxel_indices=domain.voxel_indices,
                    elastic=model.StressModel.elastic,
                    degradation=resolve_pure_degradation(model),
                    label=type(model.StressModel.elastic).__name__,
                    response_kind=response_kind,
                    response_eval=response_eval,
                    tangent_apply=tangent_apply,
                    pf_asb=getattr(model, "PF_ASB", None),
                    pf_spall=getattr(model, "PF_Spall", None),
                    damage_coupling=damage_coupling,
                    bulk_modulus=K,
                    shear_modulus=mu,
                    spall_drive_uses_damage=bool(
                        has_spall and getattr(model, "has_dev_degradation", False)
                    ),
                    experimental=modal_selected,
                    drive_matches_mechanical_potential=drive_matches_mechanical_potential,
                )
            )
        ell_enabled = bool(getattr(sim_data, "_pf_ell_enabled", False))
        ell_ratio = getattr(sim_data, "_pf_ell_ratio", None) if ell_enabled else None
        if ell_enabled and ell_ratio is None:
            raise RuntimeError(
                "SimData declares anisotropic ell enabled but has no authoritative ell_ratio field"
            )
        return cls(
            tuple(sim_data.dims),
            domains,
            R_palette=manager.R_palette,
            orient_id=manager.orient_id,
            has_orientation=bool(getattr(sim_data, "has_orientation", False)),
            ell_ratio=ell_ratio,
            ell_generation=lambda: int(getattr(sim_data, "_pf_ell_generation", 0)),
            sim_data=sim_data,
        )

    @property
    def token(self) -> ResponseToken | None:
        return self._token

    def capabilities(self) -> dict[str, Any]:
        """Describe the resolved source-law cohorts without relabelling them."""
        cohorts = []
        for domain in self.domains:
            drives = []
            if domain.pf_asb is not None:
                drives.append("asb")
            if domain.pf_spall is not None:
                decomp_name = type(domain.pf_spall.decomp).__name__.lower()
                drives.append(
                    "modal_amor"
                    if decomp_name == "modal_amor"
                    else "spectral"
                    if decomp_name == "spectral"
                    else "spall"
                )
            cohorts.append(
                {
                    "mat_id": domain.mat_id,
                    "source_law": domain.response_kind,
                    "drives": drives,
                    "experimental": domain.experimental,
                    "drive_matches_mechanical_potential": (
                        domain.drive_matches_mechanical_potential
                    ),
                }
            )
        return {
            "stress": True,
            "consistent_tangent": True,
            "tangent_symmetry": "source_declared",
            "energy_is_potential": all(d.drive_matches_mechanical_potential for d in self.domains),
            "history": False,
            "local_condensation": False,
            "recovered_constituents": False,
            "positive_surrogate": False,
            "cohorts": cohorts,
        }

    def _validate_domain_coverage(self) -> None:
        self._coverage = ti.field(ti.i32, shape=self.dims)
        self._coverage_invalid_count = ti.field(ti.i32, shape=())
        self._coverage_first_invalid = ti.field(ti.i32, shape=())
        self._coverage.fill(0)
        self._coverage_invalid_count[None] = 0
        self._coverage_first_invalid[None] = int(np.prod(self.dims))
        _, ny, nz = self.dims
        for domain in self.domains:
            _mark_domain_coverage(
                domain.voxel_indices,
                self._coverage,
                self._coverage_invalid_count,
                self._coverage_first_invalid,
                int(np.prod(self.dims)),
                ny,
                nz,
            )
        _finish_domain_coverage(
            self._coverage,
            self._coverage_invalid_count,
            self._coverage_first_invalid,
            ny,
            nz,
        )
        ti.sync()
        invalid = int(self._coverage_invalid_count[None])
        if invalid:
            first = int(self._coverage_first_invalid[None])
            raise ValueError(
                "pure response domains must cover every voxel exactly once; "
                f"found {invalid} invalid coverage entries, first flat index={first}"
            )

    @staticmethod
    def _damage_mapping(damage: torch.Tensor | dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if isinstance(damage, torch.Tensor):
            return {"damage": damage}
        if not isinstance(damage, dict) or not damage:
            raise TypeError("damage must be a Torch tensor or a non-empty channel mapping")
        if any(not isinstance(value, torch.Tensor) for value in damage.values()):
            raise TypeError("every damage channel must be a Torch tensor")
        return dict(damage)

    def _damage_for_domain(
        self, damage: dict[str, torch.Tensor], domain: ResponseDomain
    ) -> torch.Tensor:
        if domain.response_kind == "coupled":
            raise RuntimeError("coupled domains require both ASB and spall buffers")
        if "damage" in damage:
            return damage["damage"]
        if domain.pf_asb is not None and domain.pf_spall is None and "asb" in damage:
            return damage["asb"]
        if domain.pf_spall is not None and "spall" in damage:
            return damage["spall"]
        raise ValueError(
            f"damage mapping has no channel for mat_id={domain.mat_id} ({domain.response_kind})"
        )

    @staticmethod
    def _coupled_damage(damage: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if "asb" not in damage or "spall" not in damage:
            raise ValueError(
                "coupled response requires explicit {'asb': tensor, 'spall': tensor} "
                "damage; scalar fallback is forbidden"
            )
        return damage["asb"], damage["spall"]

    def _validate_buffers(self, t_in, damage, res1, res2) -> dict[str, torch.Tensor]:
        expected_tensor = (*self.dims, 3, 3)
        damage_map = self._damage_mapping(damage)
        entries = [
            ("t_in", t_in, expected_tensor),
            ("res1", res1, expected_tensor),
            ("res2", res2, expected_tensor),
        ]
        entries.extend((f"damage[{name}]", value, self.dims) for name, value in damage_map.items())
        for name, value, shape in entries:
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{name} must be a Torch tensor for zero-copy Taichi interop")
            if tuple(value.shape) != shape:
                raise ValueError(f"{name} must have shape {shape}, got {tuple(value.shape)}")
            if not value.is_contiguous():
                raise ValueError(
                    f"{name} must be contiguous; implicit hot-path copies are forbidden"
                )
            if value.dtype not in (torch.float32, torch.float64):
                raise ValueError(f"{name} must be float32 or float64, got {value.dtype}")
        all_values = [*damage_map.values(), res1, res2]
        if any(value.device != t_in.device for value in all_values):
            raise ValueError("all provider buffers must be on the same Torch device")
        if any(value.dtype != t_in.dtype for value in all_values):
            raise ValueError("all provider buffers must have the same dtype")
        _require_runtime_device(t_in)
        if any(domain.response_kind == "coupled" for domain in self.domains):
            self._coupled_damage(damage_map)
        return damage_map

    def _dispatch_stress(self, t_in, damage, res1, res2) -> dict[str, torch.Tensor]:
        damage_map = self._validate_buffers(t_in, damage, res1, res2)
        # Torch may write on another CUDA stream: barrier before Taichi reads the buffers.
        _torch_sync(t_in)
        _, ny, nz = self.dims
        ell_arg = self.ell_ratio if self.ell_ratio is not None else self.orient_id
        for domain in self.domains:
            if domain.response_kind == "coupled":
                damage_asb, damage_spall = self._coupled_damage(damage_map)
                _apply_coupled_stress_domain(
                    domain.voxel_indices,
                    domain.elastic,
                    domain.damage_coupling,
                    ny,
                    nz,
                    t_in,
                    damage_asb,
                    damage_spall,
                    res1,
                    res2,
                )
            elif domain.response_eval is not None:
                _apply_split_stress_domain(
                    domain.voxel_indices,
                    domain.response_eval,
                    ny,
                    nz,
                    t_in,
                    self._damage_for_domain(damage_map, domain),
                    res1,
                    res2,
                )
            else:
                _apply_pure_elastic_domain(
                    domain.voxel_indices,
                    domain.elastic,
                    domain.degradation,
                    self.R_palette,
                    self.orient_id,
                    self.has_orientation,
                    ell_arg,
                    self.ell_ratio is not None,
                    ny,
                    nz,
                    t_in,
                    self._damage_for_domain(damage_map, domain),
                    res1,
                    res2,
                )
        # Taichi writes res1/res2; synchronize before Torch consumes them.
        ti.sync()
        return damage_map

    def _dispatch_tangent(self, strain, increment, damage, res1, res2) -> None:
        damage_map = self._validate_buffers(increment, damage, res1, res2)
        if self._needs_frozen_strain:
            self._validate_tensor_anchor(strain, "frozen strain")
        _torch_sync(strain)
        _torch_sync(increment)
        _, ny, nz = self.dims
        ell_arg = self.ell_ratio if self.ell_ratio is not None else self.orient_id
        for domain in self.domains:
            if domain.response_kind == "coupled":
                damage_asb, damage_spall = self._coupled_damage(damage_map)
                _apply_coupled_tangent_domain(
                    domain.voxel_indices,
                    domain.elastic,
                    domain.damage_coupling,
                    ny,
                    nz,
                    strain,
                    damage_asb,
                    damage_spall,
                    increment,
                    res1,
                    res2,
                )
            elif domain.tangent_apply is not None:
                _apply_split_tangent_domain(
                    domain.voxel_indices,
                    domain.tangent_apply,
                    ny,
                    nz,
                    strain,
                    self._damage_for_domain(damage_map, domain),
                    increment,
                    res1,
                    res2,
                )
            else:
                _apply_pure_elastic_domain(
                    domain.voxel_indices,
                    domain.elastic,
                    domain.degradation,
                    self.R_palette,
                    self.orient_id,
                    self.has_orientation,
                    ell_arg,
                    self.ell_ratio is not None,
                    ny,
                    nz,
                    increment,
                    self._damage_for_domain(damage_map, domain),
                    res1,
                    res2,
                )
        ti.sync()

    def _validate_tensor_anchor(self, tensor: torch.Tensor, label: str) -> None:
        if (int(tensor.data_ptr()), int(tensor._version)) != self._frozen_strain_signature:
            raise RuntimeError(f"{label} changed after the residual linearization was frozen")

    def _freeze_strain(self, strain: torch.Tensor) -> torch.Tensor:
        if not self._needs_frozen_strain:
            return strain
        if (
            self._frozen_strain is None
            or self._frozen_strain.device != strain.device
            or self._frozen_strain.dtype != strain.dtype
            or tuple(self._frozen_strain.shape) != tuple(strain.shape)
        ):
            self._frozen_strain = torch.empty_like(strain)
        self._frozen_strain.copy_(strain)
        self._frozen_strain_signature = self._damage_signature(self._frozen_strain)
        return self._frozen_strain

    @staticmethod
    def _damage_signature(damage: torch.Tensor) -> tuple[int, int]:
        return int(damage.data_ptr()), int(damage._version)

    @classmethod
    def _damage_state_signature(
        cls, damage: dict[str, torch.Tensor]
    ) -> tuple[tuple[str, int, int], ...]:
        return tuple(
            (name, *cls._damage_signature(value)) for name, value in sorted(damage.items())
        )

    @staticmethod
    def _primary_damage(damage: dict[str, torch.Tensor]) -> torch.Tensor:
        if "damage" in damage:
            return damage["damage"]
        if "asb" in damage:
            return damage["asb"]
        return next(iter(damage.values()))

    def stress(
        self,
        strain: torch.Tensor,
        damage: torch.Tensor | dict[str, torch.Tensor],
        res1: torch.Tensor,
        res2: torch.Tensor,
        *,
        damage_generation: int = 0,
    ) -> ResponseToken:
        """Evaluate stress and replace any previous linearization token."""
        # Validate before snapshotting, or a non-contiguous input is silently copied.
        self._validate_buffers(strain, damage, res1, res2)
        linearization_strain = self._freeze_strain(strain)
        damage_map = self._dispatch_stress(linearization_strain, damage, res1, res2)
        self._linearization_generation += 1
        primary_damage = self._primary_damage(damage_map)
        damage_ptr, damage_version = self._damage_signature(primary_damage)
        token = ResponseToken(
            provider_id=id(self),
            linearization_generation=self._linearization_generation,
            damage_data_ptr=damage_ptr,
            damage_version=damage_version,
            damage_generation=int(damage_generation),
            ell_generation=int(self._ell_generation()),
            domain_mat_ids=tuple(domain.mat_id for domain in self.domains),
            n_voxels_served=sum(domain.n_voxels for domain in self.domains),
        )
        self._token = token
        self._frozen_damage_state = damage_map
        self._frozen_damage_signatures = self._damage_state_signature(damage_map)
        self.calc_stress_launches += 1
        return token

    def apply_jv(
        self,
        token: ResponseToken,
        x: torch.Tensor,
        damage: torch.Tensor | dict[str, torch.Tensor],
        res1: torch.Tensor,
        res2: torch.Tensor,
        *,
        damage_generation: int = 0,
    ) -> ResponseToken:
        """Apply the frozen elastic tangent; never refresh material state."""
        if self._token is None:
            raise RuntimeError("apply_jv requires a preceding stress/residual evaluation")
        if token is not self._token:
            raise RuntimeError("apply_jv received a stale or foreign linearization token")
        damage_map = self._damage_mapping(damage)
        primary_damage = self._primary_damage(damage_map)
        damage_ptr, damage_version = self._damage_signature(primary_damage)
        if (
            damage_ptr != token.damage_data_ptr
            or damage_version != token.damage_version
            or int(damage_generation) != token.damage_generation
        ):
            raise RuntimeError("damage changed after the residual linearization was frozen")
        if int(self._ell_generation()) != token.ell_generation:
            raise RuntimeError("anisotropic ell_ratio changed after the residual was evaluated")
        if self._damage_state_signature(damage_map) != self._frozen_damage_signatures:
            raise RuntimeError(
                "damage channels changed after the residual linearization was frozen"
            )
        if self._needs_frozen_strain:
            if self._frozen_strain is None:
                raise RuntimeError("provider lost its frozen strain anchor")
            self._validate_tensor_anchor(self._frozen_strain, "strain")
            strain = self._frozen_strain
        else:
            strain = x
        self._dispatch_tangent(strain, x, damage_map, res1, res2)
        self.apply_jv_launches += 1
        return token

    @staticmethod
    def _drive_channel(domain: ResponseDomain) -> str | None:
        if domain.pf_spall is None:
            return None
        name = type(domain.pf_spall.decomp).__name__.lower()
        if name == "modal_amor":
            return "modal_amor"
        if name == "spectral":
            return "spectral"
        return "spall"

    def recover_drives(
        self,
        token: ResponseToken,
        damage: torch.Tensor | dict[str, torch.Tensor],
        out: dict[str, torch.Tensor],
        requested_channels: tuple[str, ...] | list[str] | None = None,
        *,
        damage_generation: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Write requested instantaneous source-law drives (no history max) into Torch buffers."""
        if token is not self._token or self._frozen_strain is None:
            raise RuntimeError("recover_drives received a stale or foreign token")
        self._validate_tensor_anchor(self._frozen_strain, "strain")
        damage_map = self._damage_mapping(damage)
        primary_damage = self._primary_damage(damage_map)
        damage_ptr, damage_version = self._damage_signature(primary_damage)
        if (
            damage_ptr != token.damage_data_ptr
            or damage_version != token.damage_version
            or int(damage_generation) != token.damage_generation
        ):
            raise RuntimeError("damage changed after the residual linearization was frozen")
        if int(self._ell_generation()) != token.ell_generation:
            raise RuntimeError("anisotropic ell_ratio changed after the residual was evaluated")
        if self._damage_state_signature(damage_map) != self._frozen_damage_signatures:
            raise RuntimeError(
                "damage channels changed after the residual linearization was frozen"
            )
        available = {
            channel
            for domain in self.domains
            for channel in (["asb"] if domain.pf_asb is not None else [])
            + ([self._drive_channel(domain)] if self._drive_channel(domain) is not None else [])
        }
        requested = tuple(sorted(available) if requested_channels is None else requested_channels)
        unknown = sorted(set(requested) - available)
        if unknown:
            raise ValueError(f"requested unavailable drive channels: {unknown}")
        if set(out) != set(requested):
            raise ValueError(
                f"drive output keys must equal requested channels {sorted(requested)}; "
                f"got {sorted(out)}"
            )
        strain = self._frozen_strain
        for channel, value in out.items():
            if tuple(value.shape) != self.dims:
                raise ValueError(
                    f"drive output {channel!r} must have shape {self.dims}, got {tuple(value.shape)}"
                )
            if not value.is_contiguous():
                raise ValueError(f"drive output {channel!r} must be contiguous")
            if value.dtype != strain.dtype or value.device != strain.device:
                raise ValueError("drive outputs must match the frozen strain dtype and device")
            value.zero_()
        _torch_sync(strain)
        for value in out.values():
            _torch_sync(value)
        _, ny, nz = self.dims
        ell_arg = self.ell_ratio if self.ell_ratio is not None else self.orient_id
        for domain in self.domains:
            if domain.pf_spall is not None:
                channel = self._drive_channel(domain)
                if channel in requested:
                    if domain.spall_drive_uses_damage:
                        _recover_damage_dependent_strain_drive_domain(
                            domain.voxel_indices,
                            domain.pf_spall.psi_drive_instant_dev,
                            domain.bulk_modulus,
                            domain.shear_modulus,
                            ny,
                            nz,
                            strain,
                            self._damage_for_domain(damage_map, domain),
                            out[channel],
                        )
                    else:
                        _recover_strain_drive_domain(
                            domain.voxel_indices,
                            domain.pf_spall.psi_drive_instant,
                            domain.bulk_modulus,
                            domain.shear_modulus,
                            ny,
                            nz,
                            strain,
                            out[channel],
                        )
            if domain.pf_asb is not None and "asb" in requested:
                if not bool(getattr(domain.pf_asb, "has_effective_drive", False)):
                    raise RuntimeError(
                        f"ASB mat_id={domain.mat_id} lacks the source effective-drive closure"
                    )
                if domain.response_kind == "coupled":
                    damage_asb, damage_spall = self._coupled_damage(damage_map)
                    _recover_coupled_asb_drive_domain(
                        domain.voxel_indices,
                        domain.elastic,
                        domain.damage_coupling,
                        domain.pf_asb.psi_drive_instant_effective,
                        domain.bulk_modulus,
                        domain.shear_modulus,
                        ny,
                        nz,
                        strain,
                        damage_asb,
                        damage_spall,
                        out["asb"],
                    )
                elif domain.response_kind == "scalar":
                    _recover_asb_drive_domain(
                        domain.voxel_indices,
                        domain.elastic,
                        domain.degradation,
                        ell_arg,
                        self.ell_ratio is not None,
                        domain.pf_asb.psi_drive_instant_effective,
                        self.R_palette,
                        self.orient_id,
                        self.has_orientation,
                        domain.bulk_modulus,
                        domain.shear_modulus,
                        ny,
                        nz,
                        strain,
                        self._damage_for_domain(damage_map, domain),
                        out["asb"],
                    )
                else:
                    _recover_asb_drive_from_intact_domain(
                        domain.voxel_indices,
                        domain.elastic,
                        domain.pf_asb.psi_drive_instant,
                        domain.bulk_modulus,
                        domain.shear_modulus,
                        ny,
                        nz,
                        strain,
                        out["asb"],
                    )
        ti.sync()
        self.recover_drive_launches += 1
        return out

    def copy_damage_from_sim_data(self, out: torch.Tensor) -> torch.Tensor:
        """Refresh a full-grid Torch damage buffer device-to-device, without NumPy."""
        if self._sim_data is None:
            raise RuntimeError("provider was not built from SimData")
        if not isinstance(out, torch.Tensor) or tuple(out.shape) != self.dims:
            raise ValueError(f"out must be a Torch tensor with shape {self.dims}")
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
        _require_runtime_device(out)
        _copy_sim_data_damage(self._sim_data, out)
        ti.sync()
        return out

    def field_allocation_report(self) -> dict[str, Any]:
        n_voxels = int(np.prod(self.dims))
        return {
            "dims": list(self.dims),
            "n_voxels": n_voxels,
            "n_domains": len(self.domains),
            "domains": [
                {
                    "mat_id": domain.mat_id,
                    "label": domain.label,
                    "source_law": domain.response_kind,
                    "experimental": domain.experimental,
                    "n_voxels": domain.n_voxels,
                }
                for domain in self.domains
            ],
            "compact_index_list_bytes": 4 * sum(d.n_voxels for d in self.domains),
            "coverage_validation_bytes": 4 * n_voxels,
            "dense_stiffness_bytes_avoided": 8 * n_voxels * 36,
            "materializes_dense_C6_field": False,
            "persistent_frozen_strain_buffer": self._needs_frozen_strain,
            "uses_authoritative_orientation_palette": True,
            "ell_ratio_enabled": self.ell_ratio is not None,
            "host_full_field_transfers_per_stress": 0,
            "host_full_field_transfers_per_jv": 0,
            "host_full_field_transfers_per_drive_recovery": 0,
        }


__all__ = [
    "PureMaterialResponseProvider",
    "ResponseDomain",
    "ResponseToken",
    "apply_oriented_elastic",
    "identity_degradation",
    "resolve_pure_degradation",
]
