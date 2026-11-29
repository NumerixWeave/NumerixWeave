"""The incremental-energy route (``solver.route: variational_energy``) on a composite boxel lattice.

One load step minimizes the reduced incremental energy

    Pi(eps_tilde, d) = sum_voxels [ psi_local(eps_bar + s * sym(eps_tilde), d; q) ] / e_s
                       + fracture(d)

over the compatible strain fluctuation ``eps_tilde`` (projected by
:class:`~tifft.Sim_managers.wiring.energy_mechanical_projector.SymmetricCompatibleProjector`)
and the bulk damage ``d`` in ``[d_n, 1]``. ``psi_local`` is each boxel's laminate energy with
its local unknowns ``q`` condensed (pure boxels: one constituent; pair boxels: two
constituents with the ComBo fraction and normal, perfectly bonded under ``V0`` or joined by
the variational equal-toughness cohesive law under ``V1``). Every constituent degrades its
whole energy by ``g(d)`` (``full_scalar`` split); the fracture energy is the
constituent-mixture AT1 closure of the materials' ``PF_model.params``.

The optimizer is tisolvers' (``MixedProjectedLBFGS`` or ``BoundTrustRegion``). A step is
committed only after the optimizer's fresh common certificate passes and the curvature probe
finds no negative curvature; otherwise the route raises and the schedule stops. Nothing is
retried with a smaller step or another model.

Device evaluation requires ``ti.init(fast_math=False)`` and f64. Multiphase boxels are refused.
"""

from dataclasses import asdict, replace
from typing import Any

import numpy as np
import taichi as ti

from ticonstit.CohesiveVariational import resolve_variational_interface_params
from ticonstit.CompositeLocalEnergy import LocalLaminateEnergy
from ticonstit.CompositeLocalEnergyDevice import DeviceLocalLaminateEnergy
from ticonstit.VariationalBulkEnergy import DegradationParameters, VariationalConstituentEnergy
from tifft.domains.composite_boxel_fields import physical_c4s_from_models
from tifft.domains.composite_bulk_pf import (
    CompositeBulkPFClosure,
    CompositeBulkPFOperator,
    resolve_constituent_bulk_pf_profile,
)
from tifft.domains.composite_bulk_pf_device import DeviceBulkPFLinearOperator
from tifft.domains.composite_incremental_energy_device import (
    DeviceCompositeFractureEnergy,
    DeviceV1Energy,
)
from tifft.domains.device_local_staging import stage_variable_constituent_geometry
from tifft.Sim_managers.strategies.energy_certificates import EnergyAcceptanceTolerances
from tifft.Sim_managers.strategies.energy_device_backend import CompositeEnergyDeviceBackend
from tifft.Sim_managers.strategies.energy_device_probes import DeviceEnergyCurvatureProbes
from tifft.Sim_managers.strategies.energy_minimization import TransactionalEnergyEvaluator
from tifft.Sim_managers.strategies.energy_trust_region import TransactionalTrustRegionProblem
from tifft.Sim_managers.strategies.incremental_energy import EnergyToken
from tifft.Sim_managers.wiring.composite_bulk_pf_route import _profile_raw
from tifft.Sim_managers.wiring.energy_mechanical_projector import SymmetricCompatibleProjector
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    KIND_MULTIPHASE,
    KIND_PAIR,
    KIND_PURE,
)
from tiprpo.pre.microstructure.interface_area import interface_area_density
from tisolvers.nonlinear import MixedLBFGSSettings, MixedObjectiveEvaluation, MixedProjectedLBFGS
from tisolvers.nonlinear.bound_trust_region import BoundTrustRegion, TrustRegionSettings
from tisolvers.utils import EnergyVectorSpace, TaichiEnergyBlockVector

__all__ = ["VariationalEnergyRoute"]

#: Acceptance tolerances of the common certificate (the proof-of-concept device pilot's).
ACCEPTANCE = EnergyAcceptanceTolerances(
    mechanical_rms=2e-7,
    damage_max=2e-7,
    damage_rms=2e-7,
    local_kkt=1e-8,
    traction=1e-8,
    kinematic=1e-10,
    bound=1e-12,
    compatibility=1e-12,
    repeat_objective=1e-12,
    repeat_gradient_rms=1e-11,
    movement_rms=1e-12,
)


class VariationalEnergyRoute:
    """Builds the energy objective from the deck and runs one certified minimization per step.

    Args:
        bridge: The production bridge (its ``SimData`` hosts the FFT workspaces and the phase
            gradient operator; its mechanics is not used).
        config: ``solver.variational_energy``.
        material_configs / models: The physical materials and their built models.
        spacing: Grid spacing (the voxel volume weights the fracture energy).
        first_macro_strain: The first step's target; later targets open with each commit.
    """

    def __init__(
        self, bridge, config, *, material_configs, models, spacing, first_macro_strain
    ) -> None:
        if ti.lang.impl.current_cfg().fast_math:
            raise ValueError(
                "solver.route='variational_energy' needs ti.init(fast_math=False): the "
                "certificate compares objective and gradient repeats at 1e-12."
            )
        bundle = bridge.composite_bundle
        if bundle is None:
            raise ValueError("solver.route='variational_energy' needs a composite boxel lattice")
        kind = np.asarray(bundle.kind)
        n_multi = int(np.count_nonzero(kind == KIND_MULTIPHASE))
        if n_multi:
            raise ValueError(
                f"solver.route='variational_energy': the lattice has {n_multi} multiphase "
                "boxels, which the route does not model; use pure and pair boxels only."
            )
        self.config = config
        sd = bridge.sim_data
        self.sim_data = sd
        dims = tuple(int(v) for v in sd.dims)
        self.dims = dims
        spacing = tuple(float(v) for v in spacing)
        voxel_volume = float(np.prod(spacing))

        physical = sorted((m for m in material_configs if int(m.id) < 4), key=lambda m: int(m.id))
        ids = [int(m.id) for m in physical]
        c4s = physical_c4s_from_models(models)
        profiles = tuple(
            resolve_constituent_bulk_pf_profile(
                f"phase{int(m.id)}",
                int(m.id),
                _profile_raw(m.PF_model.params),
                C4=np.asarray(c4s[int(m.id)], dtype=np.float64),
            )
            for m in physical
        )
        keys = ("kappa", "m", "a1", "a2", "a3")
        shared = {tuple(float(getattr(p, k)) for k in keys) for p in profiles}
        if len(shared) != 1:
            raise ValueError(
                "solver.route='variational_energy': the materials resolve to different "
                f"degradation laws {sorted(shared)}; the route uses one"
            )
        degradation = DegradationParameters(**dict(zip(keys, next(iter(shared)), strict=True)))
        laws = {
            pid: VariationalConstituentEnergy(
                np.asarray(c4s[pid], dtype=np.float64), degradation, split="full_scalar"
            )
            for pid in ids
        }
        interface = None
        if config.profile == "V1_equal_gc_interface":
            i = config.interface
            interface = resolve_variational_interface_params(
                {
                    "t0n": i.t0n_MPa,
                    "t0t": i.t0t_MPa,
                    "GIc": i.GIc_N_per_mm,
                    "GIIc": i.GIIc_N_per_mm,
                    "eta": i.eta_shape,
                    "mu_interface": i.mu_interface,
                }
            )
        pair_mask = kind == KIND_PAIR
        c_plus = np.asarray(bundle.c_plus, dtype=np.float64)
        normals = np.asarray(bundle.normal_xyz, dtype=np.float64)
        area = np.zeros(dims)
        if interface is not None:
            area[pair_mask] = interface_area_density(c_plus[pair_mask], normals[pair_mask], spacing)
        runtime = np.asarray(bundle.runtime_material_id)
        problems = []
        for index in np.ndindex(dims):
            if kind[index] == KIND_PAIR:
                desc = models[int(runtime[index])]
                plus, minus = int(desc.phase_plus_id), int(desc.phase_minus_id)
                first, second = laws[plus], laws[minus]
                fraction, normal = float(c_plus[index]), normals[index]
            elif kind[index] == KIND_PURE:
                first = second = laws[int(runtime[index])]
                fraction, normal = 1.0, np.zeros(3)
            else:
                raise ValueError(f"unknown boxel kind {kind[index]}")
            problems.append(
                LocalLaminateEnergy(
                    first,
                    second,
                    f_yarn=fraction,
                    f_matrix=1.0 - fraction,
                    area_density=float(area[index]),
                    normal=normal,
                    accepted_interface_damage=0.0,
                    interface=interface if kind[index] == KIND_PAIR else None,
                )
            )
        fy, area_d, normals_d, zn, stiffnesses, law, interface_d = (
            stage_variable_constituent_geometry(problems, dims)
        )
        fractions = np.asarray(bundle.physical_phase_fractions, dtype=np.float64)[..., ids]
        self.closure = CompositeBulkPFClosure(profiles, fractions)
        # Installs the closure's gradient coefficient on SimData for the spectral operator.
        CompositeBulkPFOperator(sd, self.closure, voxel_volume)
        spectral = DeviceBulkPFLinearOperator(sd, np.ones(dims))
        fracture = DeviceCompositeFractureEnergy(self.closure, spectral, voxel_volume=voxel_volume)
        local = DeviceLocalLaminateEnergy(
            law,
            law,
            interface_d,
            fractions_yarn=fy,
            area_density=area_d,
            normals=normals_d,
            accepted_interface_damage=zn,
            constituent_stiffnesses=stiffnesses,
        )
        self.problem = DeviceV1Energy(
            local,
            fracture,
            SymmetricCompatibleProjector(sd),
            strain_scale=float(config.strain_scale),
            energy_density_scale=float(config.energy_density_scale),
            macro_strain=np.asarray(first_macro_strain, dtype=np.float64),
        )
        space = EnergyVectorSpace(
            f"tifft-energy-{dims[0]}x{dims[1]}x{dims[2]}",
            "volume_weighted_frobenius_rms_v1",
            "uniform-grid",
            "symmetric_tensor_3x3",
            float(config.strain_scale),
            float(config.energy_density_scale),
        )
        seed = ti.Vector.field(6, ti.f64, shape=dims)
        accepted_z = ti.field(ti.f64, shape=dims)
        strain = ti.Matrix.field(3, 3, ti.f64, shape=dims)
        damage = ti.field(ti.f64, shape=dims)
        weights = ti.field(ti.f64, shape=dims)
        weights.fill(1.0)
        accepted_z.from_numpy(zn)
        initial = TaichiEnergyBlockVector(
            strain, damage, weights, space=space, projector=self.problem.projector.project
        )
        self.backend = CompositeEnergyDeviceBackend(
            self.problem,
            initial,
            seed_q=seed,
            accepted_z=accepted_z,
            model_id=config.profile,
            store_namespace="tifft-energy",
            tolerances=ACCEPTANCE,
            damage_scale=float(np.max(self.closure.local_coefficient())),
            accepted_macro_strain=np.zeros((3, 3)),
        )
        self.binding = self._bind()
        common = {
            "max_iterations": int(config.max_iterations),
            "max_objective_evaluations": int(config.max_objective_evaluations),
            "mechanical_tolerance": float(config.mechanical_tolerance),
            "damage_tolerance": float(config.damage_tolerance),
            "rms_tolerance": float(config.rms_tolerance),
        }
        if config.method == "plbfgs":
            self.settings = MixedLBFGSSettings(history_size=5, initial_inverse_scale=0.01, **common)
            self.solver = MixedProjectedLBFGS(self.binding, self.settings)
        else:
            self.settings = TrustRegionSettings(**common)
            self.solver = BoundTrustRegion(self.binding, self.settings)
        self.state = self.backend.vector_factory()
        self.backend._copy_pair(self.state, self.backend.accepted)
        self.accepted_targets = 0

    def _bind(self):
        """The transactional problem over the backend's accepted anchor (curvature probes on)."""
        b = self.backend
        evaluator = TransactionalEnergyEvaluator(
            b,
            model_id=b.model_id,
            store_namespace=b.store_namespace,
            vector_space=b.vector_space,
            local_tolerance=1e-9,
        )
        token = EnergyToken(
            b.anchor.history_generation,
            0,
            b.model_id,
            b.anchor.identity,
            b.store_namespace,
            b.anchor.history_generation,
            b.vector_space,
        )
        return TransactionalTrustRegionProblem(
            evaluator,
            anchor=b.anchor,
            seed=b.seed,
            token_template=token,
            vector_factory=b.vector_factory,
            free_damage_selector=b.free_damage_selector,
            free_face=b.free_face,
            box_step_limit=b.box_step_limit,
            curvature_diagnostic=DeviceEnergyCurvatureProbes(b).diagnostic,
        )

    def solve_target(self, step_idx: int, next_macro_strain) -> dict:
        """Minimize at the installed target; commit and open ``next_macro_strain`` on success.

        Raises ``RuntimeError`` when the optimizer, its certificate or the curvature probe
        refuses the step; the accepted state is then reinstalled.
        """
        result = self.solver.solve(self.state)
        row = {
            "step": int(step_idx),
            "macro_strain": np.asarray(self.problem.macro_strain).tolist(),
            "solver_status": result.status,
            "certificate_passed": bool(result.certificate_passed),
            "certificate_status": result.certificate_status,
            "iterations": int(result.iterations),
            "work": asdict(result.work),
            "objective": float(result.objective) if np.isfinite(result.objective) else None,
        }
        if not result.accepted:
            self.backend.restore_anchor(self.backend.anchor)
            raise RuntimeError(
                f"variational energy route: step {step_idx} refused by the optimizer "
                f"(status {result.status!r}, certificate {result.certificate_status!r})"
            )
        binding = self.binding
        if self.config.method == "plbfgs":
            raw = binding.certified_evaluation
            evaluated = MixedObjectiveEvaluation(raw.objective, raw.branch_signature, raw)
            frozen = binding.freeze_hessian(evaluated)
            budget = max(
                0, self.settings.max_objective_evaluations - result.work.objective_evaluations
            )
            curvature = binding.curvature_diagnostic(self.state, evaluated, frozen, budget)
            del frozen, evaluated, raw
        else:
            curvature = result.curvature
        row["curvature"] = {
            "status": curvature.status,
            "hvps": curvature.hvps,
            "minimum_rayleigh": curvature.minimum_rayleigh,
        }
        if curvature.status != "no_negative_curvature_detected":
            self.backend.restore_anchor(self.backend.anchor)
            raise RuntimeError(
                f"variational energy route: step {step_idx} refused by the curvature probe "
                f"({curvature.status!r})"
            )
        certificate = binding.final_certificate
        binding.evaluator.commit_physical(
            binding.certified_evaluation,
            certificate,
            anchor=binding.anchor,
            next_macro_strain=np.asarray(next_macro_strain, dtype=np.float64),
        )
        self.accepted_targets += 1
        row["history_generation"] = int(self.backend.anchor.history_generation)
        b = self.backend
        token = replace(
            binding.token_template,
            attempt=b.anchor.history_generation,
            generation=0,
            anchor_id=b.anchor.identity,
            anchor_history_generation=b.anchor.history_generation,
            store_namespace=b.store_namespace,
        )
        binding.rebind_accepted_anchor(anchor=b.anchor, seed=b.seed, token_template=token)
        damage = self.backend.accepted.damage.to_numpy()
        row["damage_max"] = float(damage.max())
        row["damage_mean"] = float(damage.mean())
        return row

    def accepted_fields(self, macro_strain) -> dict:
        """Accepted damage and total strain ``eps_bar + s * sym(eps_tilde)`` (host copies)."""
        hat = self.backend.accepted.mechanical.to_numpy()
        eps = np.asarray(macro_strain, dtype=np.float64) + float(self.config.strain_scale) * 0.5 * (
            hat + np.swapaxes(hat, -1, -2)
        )
        return {"damage": self.backend.accepted.damage.to_numpy(), "strain": eps}

    def summary(self) -> dict:
        return {
            "profile": self.config.profile,
            "method": self.config.method,
            "accepted_targets": int(self.accepted_targets),
            "strain_scale": float(self.config.strain_scale),
            "energy_density_scale": float(self.config.energy_density_scale),
            "profiles": self.closure.profile_table(),
        }

    def restore_accepted(self) -> None:
        self.backend.restore_anchor(self.backend.anchor)

    def describe(self) -> dict[str, Any]:
        return self.summary()
