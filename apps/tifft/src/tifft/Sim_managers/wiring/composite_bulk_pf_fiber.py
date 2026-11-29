"""Fiber-modal rupture fields ``phi_F`` on the pure tow voxels of the bulk route.

Each declared family attaches the fiber-modal tow law to one physical material: its pure
voxels then degrade the fiber mode of the C-orthogonal axial split by ``phi_F`` and the rest
of the modal-Amor split by the bulk ``d``, whose drive there becomes the open complement
energy (``modal_amor_axial``). ``phi_F`` is a quadratic-AT1 field on the family's compact pure
voxel dofs (:class:`~tifft.domains.fiber_modal_channel.FiberModalChannel`), length
``ell_F = 3 G_F E_axial / (8 (1 - kappa) X_t^2)``, bounds ``[phi_n, k_cap]``. The fields are
host-owned between passes, like the bulk ``d``, and solved as extra damage blocks of the
monolithic Newton route.
"""

import numpy as np

from ticonstit.PFF.FiberModalAmorDamage import FiberModalAmorDamage, fiber_at1_length
from ticonstit.PFF.ModalAmorDamage import ModalAmorModes
from ticonstit.utils.elastic_tensor import axial_modal_amor_basis_from_c4
from tifft.domains.composite_bulk_pf_drive import FiberModalDrive
from tifft.domains.fiber_modal_channel import FiberModalChannel
from tiprpo.pre.microstructure.composite_boxel_bundle import KIND_PURE

__all__ = ["BulkFiberFamilies", "FiberFamily"]

_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
#: ``ell_F`` must span this many voxels for quadratic AT1 to resolve it.
MIN_ELL_OVER_H = 2.0


class FiberFamily:
    """One tow family: its law, channel, drive and accepted ``phi_F``."""

    def __init__(self, *, name, mat_id, axis, modes, law, channel, drive, ell_F, X_t):
        self.name = name
        self.mat_id = mat_id
        self.axis = axis
        self.modes = modes
        self.law = law
        self.channel = channel
        self.drive = drive
        self.ell_F = ell_F
        self.X_t = X_t
        self.accepted = np.zeros(channel.ndof, dtype=np.float64)


class BulkFiberFamilies:
    """The fiber families of one bulk route, built after the bridge and before the drive laws."""

    def __init__(self, bridge, configs, *, c4s, spacing, kappa: float, k_cap: float) -> None:
        sd = bridge.sim_data
        if bool(getattr(sd, "has_orientation", False)):
            raise ValueError(
                "composite_boxel.bulk_pf.fiber_modal needs the fixed lattice fiber frame; an "
                "orientation palette is refused"
            )
        bundle = bridge.composite_bundle
        kind = np.asarray(bundle.kind)
        mat = np.asarray(bundle.runtime_material_id)
        dims = tuple(int(v) for v in sd.dims)
        self.k_cap = float(k_cap)
        self.families: list[FiberFamily] = []
        for cfg in configs:
            mid = int(cfg.material_id)
            name = f"fiber_{mid}"
            cm = sd.materials[mid]
            if getattr(cm, "mechanical_degradation", None) != "modal_amor":
                raise ValueError(
                    f"fiber family {name}: material {mid} must carry "
                    "mechanical_degradation='modal_amor', the split the fiber mode amends"
                )
            active = (kind == KIND_PURE) & (mat == mid)
            if not active.any():
                raise ValueError(f"fiber family {name}: no pure voxel of material {mid}")
            axis = np.asarray(_AXES[cfg.axis], dtype=np.float64)
            basis = axial_modal_amor_basis_from_c4(np.asarray(c4s[mid], dtype=np.float64), axis)
            modes = ModalAmorModes(basis)
            pf = cm.StressModel.PF_model[0]
            law = FiberModalAmorDamage(
                modes, pf.degradation, degradation_slope=pf.degradation_slope, kappa_fiber=kappa
            )
            ell_F = float(fiber_at1_length(cfg.G_F, basis.E_axial, cfg.X_t, kappa))
            ratio = min(ell_F / h for h in spacing)
            if ratio < MIN_ELL_OVER_H:
                raise ValueError(
                    f"fiber family {name}: ell_F/h = {ratio:.4g} < {MIN_ELL_OVER_H} "
                    f"(ell_F = {ell_F:.6g} from X_t = {cfg.X_t:g}, G_F = {cfg.G_F:g}); "
                    "quadratic AT1 cannot resolve it"
                )
            channel = FiberModalChannel(
                name=name,
                mat_id=mid,
                runtime_phase_id=mid,
                axis=cfg.axis,
                active=active,
                spacing=spacing,
                G_F=float(cfg.G_F),
                ell_F=ell_F,
                kappa=kappa,
                upper_cap=self.k_cap,
                isolated_voxels=cfg.isolated_voxels,
            )
            drive = FiberModalDrive(sd, law, channel.operator.dof_to_flat, channel.ndof, dims=dims)
            # The routing seam SimData and the Schur B assembly read.
            cm.fiber_modal = law
            cm.fiber_modal_phi = channel.phi_full
            fam = FiberFamily(
                name=name,
                mat_id=mid,
                axis=cfg.axis,
                modes=modes,
                law=law,
                channel=channel,
                drive=drive,
                ell_F=ell_F,
                X_t=float(cfg.X_t),
            )
            channel.install(fam.accepted)
            self.families.append(fam)
        self.by_mat_id = {f.mat_id: f for f in self.families}

    def accepted(self) -> dict:
        return {f.name: f.accepted.copy() for f in self.families}

    def install(self, phis: dict | None = None) -> None:
        """Upload host ``phi_F`` (default: the accepted state) to every carrier."""
        for f in self.families:
            f.channel.install(f.accepted if phis is None else np.asarray(phis[f.name]))

    def commit(self, phis: dict) -> None:
        for f in self.families:
            f.accepted = np.array(phis[f.name], dtype=np.float64, copy=True)

    def bounds(self) -> dict:
        """``[min(phi_n, k_cap), k_cap]`` per family."""
        out = {}
        for f in self.families:
            upper = np.full(f.channel.ndof, self.k_cap, dtype=np.float64)
            out[f.name] = (np.minimum(f.accepted, upper), upper)
        return out

    def recover(self) -> None:
        """``H_F`` of every family from the live strain."""
        for f in self.families:
            f.drive.recover(f.channel.H)

    def natural_maps(self, phis: dict, bounds: dict) -> dict:
        """Natural map of each ``R_F`` at ``phis`` (installed first) and the current ``H_F``."""
        out = {}
        for f in self.families:
            f.channel.install(np.asarray(phis[f.name]))
            f.channel.residual()
            lower, upper = bounds[f.name]
            out[f.name] = f.channel.natural_map(lower_np=lower, upper_np=upper)
        return out

    def residuals(self) -> dict:
        return {f.name: np.asarray(f.channel.residual_numpy()) for f in self.families}

    def summary(self, phis: dict) -> dict:
        row = {}
        for f in self.families:
            phi = np.asarray(phis[f.name], dtype=np.float64)
            row[f.name] = {
                "material_id": f.mat_id,
                "axis": f.axis,
                "ell_F": f.ell_F,
                "dofs": int(f.channel.ndof),
                "phi_max": float(phi.max()) if phi.size else 0.0,
                "max_s_over_X_t": float(f.drive.s_max()) / f.X_t,
            }
        return row
