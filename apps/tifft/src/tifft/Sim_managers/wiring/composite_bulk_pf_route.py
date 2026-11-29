"""Bulk phase field on composite boxels beside the local interface CZM (Picard coupling).

One damage ``d`` per voxel is governed by the constituent-mixture closure
:class:`~tifft.domains.composite_bulk_pf.CompositeBulkPFClosure`: each voxel's fracture density
is the fraction-weighted sum of its constituents' AT1 densities, and the drive is each
constituent's ``psi_a^+`` at its recovered strain (pair boxels read the strains the local CZM
solve exported). The damage reaches the mechanics in two ways: pure voxels through the
``SimData`` damage field, pair boxels through ``g_a(d)`` installed on each constituent inside
the local surface-jump solve (``bulk_coupling: constituent_degradation``).

Each load step runs: mechanics at the applied increment; then passes of (recover the drive,
solve the bounded bulk problem at that frozen drive with tisolvers FISTA, install the damage,
re-equilibrate mechanics) until the natural map of the bulk residual, the fresh mechanical
certificate and every local interface solve pass together. Irreversibility is the lower bound
``d >= d_n`` (the accepted damage of the previous step); the upper bound is 1.

With ``composite_boxel.cap`` the bounds follow Chen et al. (2021): on pair boxels whose
interface damage ``z`` exceeds ``k_cap`` the upper bound is ``k_cap`` and the lower bound is
``min(d_n, k_cap)``; the bounds are rebuilt from ``z`` before every phase solve and again after
the mechanics, and a pass certifies only if they did not change (the cap is stable).

Multiphase boxels are refused: they need a homogenized carrier whose ``g(d)`` matches every
constituent's, which this route does not wire.
"""

from typing import Any

import numpy as np
import taichi as ti

from ticonstit.PFF.UniPF_Frac import degradation_host, domega_host
from ticonstit.utils.elastic_tensor import (
    bulk_modulus_from_tensor4,
    isotropic_C4,
    modal_amor_basis_from_c4,
    shear_modulus_from_tensor4,
)
from tifft.domains.composite_boxel_fields import physical_c4s_from_models, unravel_flat_indices
from tifft.domains.composite_bulk_pf import (
    CompositeBulkPFClosure,
    CompositeBulkPFOperator,
    resolve_constituent_bulk_pf_profile,
)
from tifft.domains.composite_bulk_pf_device import DeviceBulkPFLinearOperator
from tifft.domains.composite_bulk_pf_drive import (
    ConstituentDriveLaw,
    DeviceBulkPFClosure,
    DeviceBulkResidual,
    DeviceConstituentDrive,
)
from tifft.Sim_managers.strategies.chen21_anderson import (
    CandidateEvaluation,
    PhysicalAnchor,
    SVE96SafeguardThresholds,
    branch_signature_from_state,
    cap_signature_from_bounds,
    run_ordinary_pass_with_optional_acceleration,
)
from tifft.Sim_managers.wiring.composite_bulk_pf_anderson import BulkAnderson, branch_state
from tifft.Sim_managers.wiring.pf_czm_coupling import CapBounds, CapPolicy, build_cap_bounds
from tiprpo.pre.microstructure.composite_boxel_bundle import KIND_MULTIPHASE, KIND_PAIR
from tisolvers.damage.fista import FISTASolver
from tisolvers.utils.layout import Layout

__all__ = ["CompositeBulkPFRoute"]

#: A stiffness is isotropic when it equals the isotropic tensor of its own (K, mu) projection
#: to this relative defect; the ``amor`` drive then takes the closed-form classical Amor law.
ISOTROPY_DEFECT_TOL = 1.0e-12
#: The inner FISTA certificate is this fraction of the outer natural-map gate, so the frozen
#: quadratic is solved well inside the tolerance the coupled pass is judged by.
INNER_CERTIFICATE_FRACTION = 0.025
#: A damage update smaller than this leaves the mechanics untouched (no re-equilibration).
MOVE_FLOOR = 1.0e-14


def _isotropy_defect(C4: np.ndarray) -> float:
    K = float(bulk_modulus_from_tensor4(C4))
    mu = float(shear_modulus_from_tensor4(C4))
    iso = isotropic_C4(K - 2.0 * mu / 3.0, mu)
    return float(np.max(np.abs(C4 - iso)) / max(float(np.max(np.abs(C4))), 1.0e-30))


def _profile_raw(params: Any) -> dict:
    """The bulk fracture coefficients of one material's ``PFParams`` (no interface keys)."""
    raw = {
        "model": str(params.model),
        "Gc": float(params.Gc),
        "ell": float(params.ell),
        "kappa": float(params.kappa),
        "xi": float(params.xi),
        "m": float(params.m),
        "c_alpha": float(params.c_alpha),
    }
    for key in ("a1", "a2", "a3"):
        value = getattr(params, key, None)
        if value is not None:
            raw[key] = float(value)
    return raw


def _same_bounds(a: CapBounds, b: CapBounds) -> bool:
    return bool(
        np.array_equal(a.lower, b.lower)
        and np.array_equal(a.upper, b.upper)
        and np.array_equal(a.active, b.active)
    )


def _local_failures(sim_data) -> int:
    """Accumulated non-converged local interface voxels (``SimData.local_czm_diagnostics``)."""
    return int(sim_data.local_czm_diagnostics.get("nonconverged_voxels", 0))


class CompositeBulkPFRoute:
    """Owns the closure, the device drive and the FISTA workspace of the bulk route.

    Args:
        bridge: The production :class:`SimDataBridge` after step 4, built with the interface
            CZM, ``bulk_coupling='constituent_degradation'`` and damage enabled.
        config: ``composite_boxel.bulk_pf``.
        material_configs: The physical materials (ids 0..n-1), each with ``PF_model.params``.
        models: The built material models (for the constituent stiffnesses).
        spacing: Grid spacing; the voxel volume weights the fracture energy.
        cap: ``composite_boxel.cap`` or ``None``.
        mechanical_rtol: Normalizes the mechanical residual in the Anderson merit.
    """

    def __init__(
        self,
        bridge,
        config,
        *,
        material_configs,
        models,
        spacing,
        cap=None,
        mechanical_rtol: float = 1.0e-6,
    ) -> None:
        bundle = bridge.composite_bundle
        if bundle is None:
            raise ValueError("composite_boxel.bulk_pf needs a composite_boxel_bundle lattice")
        n_multi = int(np.count_nonzero(np.asarray(bundle.kind) == KIND_MULTIPHASE))
        if n_multi:
            raise ValueError(
                f"composite_boxel.bulk_pf: the lattice has {n_multi} multiphase boxels. They "
                "degrade through a homogenized carrier whose g(d) must match every "
                "constituent's, which this route does not wire; use a lattice of pure and "
                "pair boxels only."
            )
        records = bridge.local_czm_domains()
        if not records:
            raise ValueError("composite_boxel.bulk_pf needs local-CZM pair records")
        self.bridge = bridge
        self.config = config
        self.cap_policy = (
            CapPolicy(k_cap=float(cap.k_cap), scope=str(cap.scope))
            if cap is not None and cap.enabled
            else None
        )
        self.pair_mask = np.asarray(bundle.kind) == KIND_PAIR
        self._records = records
        sd = bridge.sim_data
        self.dims = tuple(int(v) for v in sd.dims)

        physical = sorted((m for m in material_configs if int(m.id) < 4), key=lambda m: int(m.id))
        c4s = physical_c4s_from_models(models)
        self.fiber = None
        if config.fiber_modal is not None:
            from tifft.Sim_managers.wiring.composite_bulk_pf_fiber import BulkFiberFamilies

            fm = config.fiber_modal
            self.fiber = BulkFiberFamilies(
                bridge,
                fm.families,
                c4s=c4s,
                spacing=tuple(float(v) for v in spacing),
                kappa=float(fm.kappa),
                k_cap=float(fm.k_cap),
            )
        profiles = []
        laws = []
        drive_kinds = {}
        for m in physical:
            pid = int(m.id)
            C4 = np.asarray(c4s[pid], dtype=np.float64)
            profiles.append(
                resolve_constituent_bulk_pf_profile(
                    f"phase{pid}", pid, _profile_raw(m.PF_model.params), C4=C4
                )
            )
            K = float(bulk_modulus_from_tensor4(C4))
            fam = None if self.fiber is None else self.fiber.by_mat_id.get(pid)
            if fam is not None:
                # Pure tow voxels drive d by the open complement of the axial split.
                laws.append(
                    ConstituentDriveLaw(
                        "modal_amor_axial",
                        basis=modal_amor_basis_from_c4(C4),
                        axial_modes=fam.modes,
                        voxel_to_dof=fam.channel.voxel_to_dof,
                    )
                )
                drive_kinds[pid] = "modal_amor_axial"
            elif _isotropy_defect(C4) <= ISOTROPY_DEFECT_TOL:
                mu = float(shear_modulus_from_tensor4(C4))
                laws.append(ConstituentDriveLaw("amor", bulk_modulus=K, shear_modulus=mu))
                drive_kinds[pid] = "amor"
            else:
                laws.append(ConstituentDriveLaw("modal_amor", C4=C4))
                drive_kinds[pid] = "modal_amor"
        ids = [int(m.id) for m in physical]
        fractions = np.asarray(bundle.physical_phase_fractions, dtype=np.float64)[..., ids]
        self.closure = CompositeBulkPFClosure(profiles, fractions)
        self.drive_kinds = drive_kinds
        self.operator = CompositeBulkPFOperator(sd, self.closure, float(np.prod(spacing)))

        self.solver = FISTASolver(
            Layout(ndim=3, dims=self.dims, kind="scalar"), dtype=ti.f64, name="tifft_bulk_pf"
        )
        self.d, self.lb, self.ub, self.rhs = self.solver.build_and_place(
            "bulk_d", "bulk_lb", "bulk_ub", "bulk_rhs"
        )
        self.solver.finalize()
        self.solver.set_rhs(self.rhs)
        self.device_operator = DeviceBulkPFLinearOperator.from_composite_operator(
            self.operator, np.ones(self.dims, dtype=np.float64), name="tifft_bulk_pf_device"
        )
        self.operator_applications = 0

        def apply_A(y, x):
            self.operator_applications += 1
            self.device_operator.apply_A(y, x)

        self.solver.set_operator(apply_A)
        self.device_closure = DeviceBulkPFClosure(self.closure, ti_type=ti.f64)
        self.residual = DeviceBulkResidual(self.dims, name="tifft_bulk_pf", ti_type=ti.f64)
        self.drive = DeviceConstituentDrive(sd, self.closure, laws, records, dims=self.dims)
        self.slot_mech = self.drive.new_slot("mech")
        self.slot_candidate = self.drive.new_slot("candidate")

        self.mechanical_rtol = float(mechanical_rtol)
        self._slopes = config.coupling != "picard"
        initial = np.asarray(bridge.damage_full.to_numpy(), dtype=np.float64)
        self.d_accepted = np.clip(initial, 0.0, 1.0)
        self._candidate: np.ndarray | None = None
        self.counts = {"steps": 0, "passes": 0, "mechanical_reequilibrations": 0}
        self.install(self.d_accepted)
        self.coupled = None
        if config.coupling != "picard":
            from tifft.Sim_managers.wiring.composite_bulk_pf_coupled import CoupledBulkNewton

            self.coupled = CoupledBulkNewton(self, config.coupling, config.newton)
        self.anderson = None
        if config.anderson is not None and config.anderson.enabled:
            self.anderson = BulkAnderson(self, config.anderson, dt=1.0)
            self.anderson.thresholds = SVE96SafeguardThresholds(
                bulk_max=float(config.natural_map_max),
                bulk_rms=float(config.natural_map_rms),
                mech_norm=float(mechanical_rtol),
            )

    # ------------------------------------------------------------------ state transfer

    def degradation_by_phase(self, d: np.ndarray) -> dict[int, np.ndarray]:
        """``g_a(d)`` per phase id, from each profile's own degradation tuple."""
        return {
            int(p.phase_id): np.ascontiguousarray(
                degradation_host(d, p.kappa, p.m, p.a1, p.a2, p.a3), dtype=np.float64
            )
            for p in self.closure.profiles
        }

    def degradation_slope_by_phase(self, d: np.ndarray) -> dict[int, np.ndarray]:
        """``dg_a/dd = (1 - kappa_a) omega_a'(d)`` per phase id, the exact slope of ``g_a``."""
        return {
            int(p.phase_id): np.ascontiguousarray(
                (1.0 - float(p.kappa)) * domega_host(d, p.m, p.a1, p.a2, p.a3), dtype=np.float64
            )
            for p in self.closure.profiles
        }

    def install(self, d: np.ndarray, *, slopes: bool | None = None) -> None:
        """Write ``d`` to the bridge damage field and ``g_a(d)`` to every pair record.

        ``slopes`` (default: on for the coupled Newton routes) also installs ``dg_a/dd``, which
        the pair records need to export the drive derivative that ``B`` and ``D`` read.
        """
        d = np.ascontiguousarray(d, dtype=np.float64)
        self.bridge.damage_full.from_numpy(d)
        self.bridge.gather_damage_from_full()
        self.bridge.apply_bulk_degradation_by_phase_to_local_czm(self.degradation_by_phase(d))
        if slopes if slopes is not None else self._slopes:
            self.bridge.apply_bulk_degradation_slopes_by_phase_to_local_czm(
                self.degradation_slope_by_phase(d)
            )

    @property
    def records(self) -> list[Any]:
        """Material domains carrying a local-CZM pair record."""
        return self._records

    def z_lattice(self, *, accepted: bool = False) -> np.ndarray:
        """Interface damage ``z`` (or its accepted value) of every pair record on the lattice."""
        out = np.zeros(self.dims, dtype=np.float64)
        for domain in self._records:
            idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
            i, j, k = unravel_flat_indices(idx, self.dims)
            field = domain.local_czm.z_accepted if accepted else domain.local_czm.z
            out[i, j, k] = np.asarray(field.to_numpy(), dtype=np.float64)[: idx.size]
        return out

    def cap_bounds(self, d_accepted, z, pair_mask) -> CapBounds:
        """``build_cap_bounds`` under this route's cap (a disabled policy without one)."""
        policy = self.cap_policy or CapPolicy(enabled=False)
        return build_cap_bounds(d_accepted, z, pair_mask, policy)

    def bounds(self) -> CapBounds:
        """Bounds of the current pass from the accepted damage and the live ``z``.

        Without a cap: ``l = d_n``, ``u = 1``.
        """
        return self.cap_bounds(self.d_accepted, self.z_lattice(), self.pair_mask)

    def local_failures(self) -> int:
        """Accumulated non-converged local interface voxels."""
        return _local_failures(self.bridge.sim_data)

    def common_certificate(self, local_base: int) -> dict:
        """Fresh mechanical certificate plus local interface solves since ``local_base``.

        ``mechanical.normalized_residual`` is the true residual over the stress scale the
        mechanical gate uses, so it compares with ``solver.mechanical.rtol``.
        """
        cert = self.bridge.mechanical_certificate()
        residual = float(cert.get("final_true_residual", float("nan")))
        scale = float(cert.get("residual_reference_scale", float("nan")))
        normalized = residual / scale if scale > 0.0 else float("inf")
        failures = self.local_failures() - int(local_base)
        return {
            "mechanical": {
                "final_true_residual": residual,
                "normalized_residual": normalized,
                "passed": bool(cert.get("converged", False)),
            },
            "interface": {"local_nonconverged_voxels": failures, "passed": failures == 0},
        }

    def natural_map_at(self, d, slot, lower, upper) -> dict:
        """Device natural map of ``R_b(d, H)`` for host ``d`` and bounds, drive in ``slot``."""
        self.d.from_numpy(np.ascontiguousarray(d, dtype=np.float64))
        self.lb.from_numpy(np.ascontiguousarray(lower, dtype=np.float64))
        self.ub.from_numpy(np.ascontiguousarray(upper, dtype=np.float64))
        return self._natural_map(slot)

    def gate(self, natural, certificate, stable, fiber=None) -> bool:
        """The physical gate a pass (or a trial) must pass to certify the step.

        ``fiber``: per-family ``phi_F`` natural maps, held to the same max / RMS gates.
        """
        cfg = self.config
        fiber_ok = all(
            bool(nm.get("finite", True))
            and nm["max"] <= cfg.natural_map_max
            and nm["rms"] <= cfg.natural_map_rms
            for nm in (fiber or {}).values()
        )
        return bool(
            natural["finite"]
            and natural["max"] <= cfg.natural_map_max
            and natural["rms"] <= cfg.natural_map_rms
            and certificate["mechanical"]["passed"]
            and certificate["interface"]["passed"]
            and stable
            and fiber_ok
        )

    # ------------------------------------------------------------------ phase solve

    def _natural_map(self, slot) -> dict:
        """Natural map of ``R_b(self.d, H)`` against the staged bounds."""
        self.device_closure.bulk_residual(self.d, slot, self.device_operator, self.residual)
        return self.residual.natural_map(self.d, self.lb, self.ub, self.closure.residual_scale())

    def solve_phase(self, d0, slot, lower, upper) -> tuple[np.ndarray, list[dict], dict]:
        """Bounded bulk solve at the frozen drive in ``slot``, relinearizing the local term.

        Each relinearization assembles the frozen quadratic at the current ``d`` and solves it
        with FISTA to a certificate inside the outer gate; it stops when the natural map of the
        full residual at the frozen drive passes.
        """
        cfg = self.config
        d = np.clip(np.asarray(d0, dtype=np.float64), lower, upper)
        self.lb.from_numpy(np.ascontiguousarray(lower, dtype=np.float64))
        self.ub.from_numpy(np.ascontiguousarray(upper, dtype=np.float64))
        s_b = self.closure.residual_scale()
        history: list[dict] = []
        natural: dict = {}
        for outer in range(int(cfg.max_relinearizations)):
            self.d.from_numpy(np.ascontiguousarray(d, dtype=np.float64))
            self.device_closure.assemble_frozen_system(
                self.d, slot.field, self.device_operator.mass, self.rhs
            )
            lipschitz = self.device_operator.refresh_device_mass()
            before = self.operator_applications
            result = self.solver.solve(
                self.d,
                self.lb,
                ub_field=self.ub,
                max_iter=int(cfg.fista_maxiter),
                tol=1.0e-12,
                certificate_scale=s_b,
                certificate_tol=INNER_CERTIFICATE_FRACTION * float(cfg.natural_map_max),
                stop_units="gradient",
                lipschitz=lipschitz.L_used,
                verbose=0,
                check_interval=10,
            )
            d_new = np.asarray(self.d.to_numpy(), dtype=np.float64)
            move = float(np.max(np.abs(d_new - d)))
            d = d_new
            natural = self._natural_map(slot)
            history.append(
                {
                    "relinearization": outer,
                    "fista_iterations": int(result.get("iterations", -1)),
                    "fista_converged": bool(result.get("converged", False)),
                    "operator_applications": int(self.operator_applications - before),
                    "max_state_move": move,
                    "natural_map_max": float(natural["max"]),
                    "natural_map_rms": float(natural["rms"]),
                }
            )
            if natural["max"] <= cfg.natural_map_max and natural["rms"] <= cfg.natural_map_rms:
                break
        return d, history, natural

    # ------------------------------------------------------------------ load step

    def solve_step(self, step_idx: int, applied_strain, dt: float, mech_step, mech_reequilibrate):
        """Run one load step; return ``(mechanical diagnostics, bulk payload)``.

        Raises ``RuntimeError`` when mechanics fails or the pass budget runs out; the caller
        rolls back the load-step transaction and calls :meth:`restore_accepted`.
        """
        cfg = self.config
        local_base = self.local_failures()
        mech = mech_step(step_idx, applied_strain, dt)
        if not bool(mech.get("converged", False)):
            raise RuntimeError(
                f"composite bulk PF: mechanical step {step_idx} did not converge; "
                f"diagnostics {mech!r}"
            )
        aa = self.anderson
        anchor = None
        previous_branch = None
        if aa is not None:
            aa.begin_step(step_idx, dt)
            anchor = PhysicalAnchor(
                d_accepted=self.d_accepted.copy(),
                z_accepted=self.z_lattice(accepted=True),
                lam_current=float(step_idx),
                attempt_id=f"step{step_idx}",
            )
        d_c = self.d_accepted.copy()
        passes: list[dict] = []
        passed = False
        committed_by = "ordinary"
        if self.coupled is not None:
            return self._solve_step_coupled(step_idx, dt, mech, d_c, local_base)
        for outer in range(int(cfg.max_outer)):
            self.counts["passes"] += 1
            d_k = d_c.copy()
            self.drive.recover(self.slot_mech)
            bounds_before = self.bounds()
            d_new, phase_history, _ = self.solve_phase(
                d_c, self.slot_mech, bounds_before.lower, bounds_before.upper
            )
            phase_converged = bool(phase_history and phase_history[-1]["fista_converged"])
            # The Anderson trial is evaluated from the state before this pass's install.
            seed = (
                aa.evaluator.snapshot_numerical_state(purpose="seed")
                if aa is not None and phase_converged
                else None
            )
            move = float(np.max(np.abs(d_new - d_c)))
            d_c = d_new
            self.install(d_c)
            if move > MOVE_FLOOR:
                mech = mech_reequilibrate(step_idx, dt)
                self.counts["mechanical_reequilibrations"] += 1
                if not bool(mech.get("converged", False)):
                    raise RuntimeError(
                        f"composite bulk PF: re-equilibration failed at step {step_idx}, pass "
                        f"{outer}; diagnostics {mech!r}"
                    )
            self.drive.recover(self.slot_candidate)
            bounds_after = self.bounds()
            stable = _same_bounds(bounds_after, bounds_before)
            natural = self.natural_map_at(
                d_c, self.slot_candidate, bounds_after.lower, bounds_after.upper
            )
            certificate = self.common_certificate(local_base)
            passed = self.gate(natural, certificate, stable)
            row = {
                "outer": outer,
                "d_move_max": move,
                "natural_map_max": float(natural["max"]),
                "natural_map_rms": float(natural["rms"]),
                "mechanical_certificate": certificate["mechanical"]["passed"],
                "mechanical_residual": certificate["mechanical"]["final_true_residual"],
                "local_nonconverged_voxels": certificate["interface"]["local_nonconverged_voxels"],
                "bounds_stable": stable,
                "cap": bounds_after.to_record() if self.cap_policy is not None else None,
                "phase": phase_history,
                "passed": passed,
            }
            passes.append(row)
            if passed:
                break
            if aa is None:
                continue
            p_eval = CandidateEvaluation(
                candidate_id=f"P-s{step_idx}-o{outer}",
                d=d_c.copy(),
                drive=self.slot_candidate,
                bounds=bounds_after,
                natural_map=natural,
                certificate=certificate,
                mechanics_converged=bool(mech.get("converged", True)),
                install_diagnostics={},
                mechanics_diagnostics=dict(mech),
                branch_signature=branch_signature_from_state(branch_state(self._records)),
                cap_signature=cap_signature_from_bounds(bounds_after),
                checkpoint=None,
            )

            def physical_gate(ev, _before=bounds_before):
                return self.gate(ev.natural_map, ev.certificate, _same_bounds(ev.bounds, _before))

            trial_base = self.local_failures()
            outcome = run_ordinary_pass_with_optional_acceleration(
                aa.evaluator,
                aa.mixer.ops_for_bounds(bounds_after.lower, bounds_after.upper),
                enabled=True,
                d_k=d_k,
                d_P=d_c,
                P_eval=p_eval,
                phase_subproblem_converged=phase_converged,
                bounds_stable=stable,
                evaluation_seed=seed,
                physical_anchor=anchor,
                target=float(step_idx),
                candidate_id=f"AA-s{step_idx}-o{outer}",
                physical_gate=physical_gate,
                thresholds=aa.thresholds,
                previous_branch=previous_branch,
            )
            previous_branch = p_eval.branch_signature
            if outcome.aa_attempted:
                aa.counts["trials"] += 1
            row["anderson"] = {
                "retained": outcome.retained,
                "committed": outcome.committed,
                "reason": outcome.reason,
                "aa_attempted": outcome.aa_attempted,
                "history_action": outcome.history_action,
                "history_count": outcome.history_count,
                "E_bulk_baseline": outcome.e_bulk_baseline,
                "Psi_baseline": outcome.psi_baseline,
            }
            if outcome.retained == "AA" and outcome.aa_eval is not None:
                aa.counts["retained"] += 1
                ev = outcome.aa_eval
                d_c = np.asarray(ev.d, dtype=np.float64).copy()
                mech = dict(ev.mechanics_diagnostics)
                row["anderson"]["natural_map_max"] = float(ev.natural_map["max"])
                if outcome.committed:
                    aa.counts["committed"] += 1
                    passed = True
                    committed_by = "anderson"
                    break
            elif outcome.aa_attempted:
                # P was restored exactly; a rejected trial's local failures do not count.
                local_base += self.local_failures() - trial_base
        if not passed:
            raise RuntimeError(
                f"composite bulk PF: step {step_idx} did not certify within {cfg.max_outer} "
                f"passes; last pass {passes[-1] if passes else None!r}"
            )
        self._candidate = d_c
        payload = {
            "route": "composite_bulk_pf_picard",
            "passes": passes,
            "stagger_iterations": len(passes),
            "stagger_converged": True,
            # "anderson": the last pass's ordinary candidate failed and its trial certified.
            "committed_by": committed_by,
            "damage_max": float(np.max(d_c)),
            "damage_increment_max": float(np.max(d_c - self.d_accepted)),
        }
        return mech, payload

    def _solve_step_coupled(self, step_idx, dt, mech, d_c, local_base):
        """Newton passes (``coupling: schur | monolithic``) until the step's gate passes."""
        passes: list[dict] = []
        passed = False
        phi_c = None if self.fiber is None else self.fiber.accepted()
        for outer in range(int(self.config.max_outer)):
            self.counts["passes"] += 1
            record = self.coupled.pass_once(
                step_idx=step_idx, dt=dt, d_c=d_c, local_base=local_base, phi_c=phi_c
            )
            row = {
                "outer": outer,
                "route": record["route"],
                "base_gate": record["base_gate"],
                "free_voxels": record["free_voxels"],
                "natural_map_max": record["natural_map_max"],
                "natural_map_rms": record["natural_map_rms"],
                "mechanical_certificate": record["certificate"]["mechanical"]["passed"],
                "bounds_stable": record["stable"],
                "cap": record["bounds"].to_record() if self.cap_policy is not None else None,
                "newton": record.get("newton"),
                "termination_reason": record["termination_reason"],
                "passed": bool(record["passed"]),
            }
            passes.append(row)
            if record.get("fiber_natural") is not None:
                row["fiber_natural_map_max"] = {
                    k: float(v["max"]) for k, v in record["fiber_natural"].items()
                }
            if record["accepted"]:
                d_c = np.asarray(record["d"], dtype=np.float64).copy()
                mech = record["mech"]
                if record.get("phi") is not None:
                    phi_c = {k: np.asarray(v).copy() for k, v in record["phi"].items()}
                self.counts["mechanical_reequilibrations"] += 1
            if record["passed"]:
                passed = True
                break
            if not record["accepted"]:
                raise RuntimeError(
                    f"composite bulk PF ({self.config.coupling}): step {step_idx} pass {outer} "
                    f"refused every trial ({record['termination_reason']})"
                )
        if not passed:
            raise RuntimeError(
                f"composite bulk PF ({self.config.coupling}): step {step_idx} did not certify "
                f"within {self.config.max_outer} passes; last pass {passes[-1]!r}"
            )
        self._candidate = d_c
        self._phi_candidate = phi_c
        payload = {
            "route": f"composite_bulk_pf_{self.config.coupling}",
            "fiber": None if self.fiber is None else self.fiber.summary(phi_c),
            "passes": passes,
            "stagger_iterations": len(passes),
            "stagger_converged": True,
            "committed_by": "ordinary",
            "damage_max": float(np.max(d_c)),
            "damage_increment_max": float(np.max(d_c - self.d_accepted)),
        }
        return mech, payload

    def accept(self) -> None:
        """The step committed: its candidate damage is the new lower bound."""
        if self._candidate is None:
            raise RuntimeError("accept() without a certified step")
        self.d_accepted = self._candidate
        self._candidate = None
        if self.fiber is not None and getattr(self, "_phi_candidate", None) is not None:
            self.fiber.commit(self._phi_candidate)
            self._phi_candidate = None
        self.counts["steps"] += 1

    def restore_accepted(self) -> None:
        """Reinstall the accepted damage after a rolled-back step."""
        self._candidate = None
        self.install(self.d_accepted)
        if self.fiber is not None:
            self._phi_candidate = None
            self.fiber.install(None)

    def field_provider(self, step_idx: int) -> dict:
        """The bridge's output fields with ``damage`` holding the route's damage everywhere.

        The bridge refreshes ``damage_full`` from the compact ``SimData`` damage, which has no
        dof on pair boxels; the route's damage covers every voxel.
        """
        fields = self.bridge.field_provider(step_idx)
        self.bridge.damage_full.from_numpy(np.ascontiguousarray(self.d_accepted))
        return fields

    def summary(self) -> dict:
        """Manifest record: the closure, the drive per phase and the work done."""
        return {
            "route": f"composite_bulk_pf_{self.config.coupling}",
            "drive": self.config.drive,
            "drive_by_phase": {str(k): v for k, v in self.drive_kinds.items()},
            "profiles": self.closure.profile_table(),
            "residual_scale": float(self.closure.residual_scale()),
            "cap": None
            if self.cap_policy is None
            else {"k_cap": float(self.cap_policy.k_cap), "scope": self.cap_policy.scope},
            "gates": {
                "natural_map_max": float(self.config.natural_map_max),
                "natural_map_rms": float(self.config.natural_map_rms),
            },
            "phase_operator_applications": int(self.operator_applications),
            **self.counts,
            "anderson": None if self.anderson is None else dict(self.anderson.counts),
            "coupling": self.config.coupling,
            "newton": None if self.coupled is None else self.coupled.summary(),
            "damage_max": float(np.max(self.d_accepted)),
        }
