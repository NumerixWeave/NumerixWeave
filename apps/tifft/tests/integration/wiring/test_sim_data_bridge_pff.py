"""The SimDataBridge phase-field wiring: energy diagnostics, the History update,
the ``damage_prev`` snapshot, the converged PFF residual through ``PFFSubSolver``,
and the UnifiedSimManager damage arm with its all-or-nothing override contract.
"""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING

import numpy as np
import pytest
import taichi as ti

if TYPE_CHECKING:
    from tifft.Sim_managers.config.schema import SimConfig


# One ``ti.init`` per module: repeated in-process re-init after bridge
# construction + FISTA work segfaults on macOS arm64 (Taichi 1.7.4).
@pytest.fixture(scope="module", autouse=True)
def _taichi_module_init() -> None:
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _strain_xx_loading(eps_xx: float):
    """Constant-eps_xx macroscopic strain loading callable.

    Returned closure ignores the step index and always returns the same
    3×3 macroscopic strain tensor with ``eps_xx`` on the (0, 0) slot.
    """

    def _fn(step_idx: int) -> np.ndarray:
        E = np.zeros((3, 3), dtype=np.float64)
        E[0, 0] = float(eps_xx)
        return E

    return _fn


def _seed_random_history(bridge, seed: int = 0, scale: float = 0.0) -> None:
    """Seed ``SimData.History`` with deterministic random non-negative values."""
    sd = bridge.sim_data
    n = sd.History.shape[0]
    rng = np.random.default_rng(seed)
    arr = (scale * rng.random(n)).astype(np.float64)
    sd.History.from_numpy(arr)


def _seed_random_damage(bridge, seed: int = 1, low: float = 0.0, high: float = 0.3) -> None:
    """Seed ``SimData.damage`` with deterministic random values in [low, high]."""
    sd = bridge.sim_data
    n = sd.damage.shape[0]
    rng = np.random.default_rng(seed)
    arr = (low + (high - low) * rng.random(n)).astype(np.float64)
    sd.damage.from_numpy(arr)


@pytest.mark.integration
def test_homogeneous_energy_diagnostics_match_uniform_closed_form(make_single_pff_bridge):
    """The supported single-material functional reports real energies."""
    dims = (3, 3, 3)
    spacing = (0.25, 0.5, 0.75)
    K = 10.0
    G = 4.0
    damage = 0.2
    eps_xx = 0.03
    bridge = make_single_pff_bridge(
        K=K,
        G=G,
        Gc=1.7,
        ell=0.4,
        dims=dims,
        spacing=spacing,
        pf_type="spall",
        damage_enabled=True,
    )
    sd = bridge.sim_data
    sd.damage.from_numpy(np.full(sd.damage.shape[0], damage, dtype=np.float64))
    strain = np.zeros((*dims, 3, 3), dtype=np.float64)
    strain[..., 0, 0] = eps_xx
    sd.strain.from_numpy(strain)

    energy = bridge.pff_energy_diagnostics_provider(0)

    assert energy["available"] is True
    cm = bridge._materials[0]
    params = cm.PF_Spall.Params
    numerator = (1.0 - damage) ** float(params.m)
    polynomial = 1.0 + float(params.a2) * damage + float(params.a3) * damage**2
    omega = numerator / (numerator + float(params.a1) * damage * polynomial)
    degradation = float(params.kappa) + (1.0 - float(params.kappa)) * omega
    volume = float(np.prod(dims) * np.prod(spacing))
    lame = K - 2.0 * G / 3.0
    expected_elastic = 0.5 * degradation * (lame + 2.0 * G) * eps_xx**2 * volume
    alpha = float(params.xi) * damage + (1.0 - float(params.xi)) * damage**2
    expected_fracture = (
        float(params.Gc) / float(params.c_alpha) * alpha / float(params.ell) * volume
    )

    assert energy["elastic_energy"] == pytest.approx(expected_elastic, rel=1e-12)
    assert energy["fracture_energy"] == pytest.approx(expected_fracture, rel=1e-12)
    assert energy["total_energy"] == pytest.approx(expected_elastic + expected_fracture, rel=1e-12)
    assert energy["volume"] == pytest.approx(volume)
    assert energy["gradient_scheme"] == "standard_physical_fourier"


def test_energy_gradient_uses_each_axis_physical_spacing():
    from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge

    dims = (5, 7, 3)
    spacing = (0.25, 0.5, 0.8)
    amplitude = 0.1
    x = np.arange(dims[0], dtype=np.float64)[:, None, None]
    y = np.arange(dims[1], dtype=np.float64)[None, :, None]
    phi = 0.3 + amplitude * (np.cos(2.0 * np.pi * x / dims[0]) + np.cos(2.0 * np.pi * y / dims[1]))
    phi = np.broadcast_to(phi, dims).copy()

    grad_x, grad_y, grad_z = SimDataBridge._standard_phase_gradient(
        phi, spacing, nyquist_plane=False
    )

    qx = 2.0 * np.pi / (dims[0] * spacing[0])
    qy = 2.0 * np.pi / (dims[1] * spacing[1])
    expected_x = -amplitude * qx * np.sin(2.0 * np.pi * x / dims[0])
    expected_y = -amplitude * qy * np.sin(2.0 * np.pi * y / dims[1])
    np.testing.assert_allclose(grad_x, np.broadcast_to(expected_x, dims), atol=1e-14)
    np.testing.assert_allclose(grad_y, np.broadcast_to(expected_y, dims), atol=1e-14)
    np.testing.assert_allclose(grad_z, 0.0, atol=1e-14)


class TestDamageMonotonicity:
    """Element-wise ``History_t >= History_{t-1}`` after every ``mech_step``."""

    @pytest.mark.integration
    def test_history_monotonicity_4cubed_3steps(self, make_single_pff_bridge):
        """Random initial damage and History, three increasing steps."""
        bridge = make_single_pff_bridge(
            K=10.0,
            G=4.0,
            pf_type="spall",
            loading_fn=_strain_xx_loading(0.0),
        )
        # Random initial damage (drives ω(d) effects — but ω is consumed
        # by Calc_Stress; History is independent of damage at the
        # update step). Random initial History so the ti.max clamp
        # actually sees a non-zero baseline at half the voxels.
        _seed_random_damage(bridge, seed=1)
        _seed_random_history(bridge, seed=2, scale=1.0)

        for step in range(3):
            # Use an increasing eps_xx so each step actually drives a
            # non-trivial Cauchy stress / strain — without that, psi=0
            # and the ti.max clamp returns the previous History
            # unchanged (trivially monotone).
            E = np.zeros((3, 3), dtype=np.float64)
            E[0, 0] = 0.001 * (step + 1)

            # Snapshot History BEFORE the bridge update.
            H_before = bridge.sim_data.History.to_numpy().copy()
            bridge.mech_step(step, E, 1.0)
            bridge.update_history_for_domain()
            H_after = bridge.sim_data.History.to_numpy()

            assert np.all(H_after >= H_before - 1e-15), (
                f"Step {step}: History decreased somewhere — max drop = "
                f"{float(np.max(H_before - H_after)):e}"
            )


class TestPFFConvergedResidual:
    """Operator and RHS builders agree on the converged ``phi`` after a ``PFFSubSolver`` solve."""

    @pytest.mark.integration
    def test_coupled_rhs_accumulates_asb_and_spall(self, make_single_pff_bridge):
        """COUPLED RHS must sum distinct ASB and SPALL ``domega`` branches.

        Build three otherwise-identical bridges:
        1. COUPLED with distinct ASB/SPALL degradation parameters.
        2. ASB-only using the ASB branch parameters.
        3. SPALL-only using the SPALL branch parameters.

        With identical ``damage`` and ``History`` seeds, the coupled RHS
        must equal the pointwise sum of the single-branch RHS fields. This
        catches both the historical single-branch dispatch bug and the
        overwrite-vs-accumulate bug inside ``_compute_b_pf_domain``.
        """
        from tifft.Sim_managers.config.schema import PFParams

        # Distinct Gc / ell / m keep the ASB and SPALL branches genuinely
        # different; xi stays at 1.0 (AT1).
        asb_params = PFParams(Gc=1.0, ell=0.5, a1=1.0, a2=0.0, xi=1.0, m=2.0)
        spall_params = PFParams(Gc=1.7, ell=0.35, a1=1.0, a2=0.0, xi=1.0, m=1.25)

        coupled_bridge = make_single_pff_bridge(
            pf_type="coupled",
            asb_params=asb_params,
            spall_params=spall_params,
            damage_enabled=False,
        )
        asb_bridge = make_single_pff_bridge(
            pf_type="asb",
            pf_params=asb_params,
            damage_enabled=False,
        )
        spall_bridge = make_single_pff_bridge(
            pf_type="spall",
            pf_params=spall_params,
            damage_enabled=False,
        )

        def _rhs_numpy(bridge):
            bridge.sim_data.damage.from_numpy(
                np.full(bridge.sim_data.damage.shape[0], 0.35, dtype=np.float64)
            )
            bridge.sim_data.History.from_numpy(
                np.full(bridge.sim_data.History.shape[0], 2.0, dtype=np.float64)
            )
            state = bridge.pff_state_provider(0)
            return bridge.pff_rhs_builder(state["stress"], state["strain"], state["phi"]).to_numpy()

        rhs_coupled = _rhs_numpy(coupled_bridge)
        rhs_asb = _rhs_numpy(asb_bridge)
        rhs_spall = _rhs_numpy(spall_bridge)

        assert np.allclose(rhs_coupled, rhs_asb + rhs_spall, atol=1e-12), (
            "COUPLED RHS must equal the additive sum of ASB-only and SPALL-only "
            "RHS fields when the branches carry distinct degradation parameters."
        )
        assert not np.allclose(rhs_coupled, rhs_asb, atol=1e-12)
        assert not np.allclose(rhs_coupled, rhs_spall, atol=1e-12)

    @pytest.mark.integration
    def test_pff_converged_residual_after_subsolver(
        self, make_single_pff_bridge, build_pff_subsolver
    ):
        """After a FISTA solve, the projected-gradient residual of the rebuilt
        system at the converged ``phi`` is within 100x the FISTA tolerance.
        """
        fista_rtol = 1e-8
        fista_maxiter = 2000
        bridge = make_single_pff_bridge(
            K=10.0,
            G=4.0,
            pf_type="spall",
            damage_enabled=False,
            loading_fn=_strain_xx_loading(0.005),
        )
        pff = build_pff_subsolver(bridge, fista_rtol=fista_rtol, fista_maxiter=fista_maxiter)

        # ``mech_step`` auto-invokes the History update and snapshot only under
        # ``damage_enabled=True``; trigger the post-Newton hooks explicitly.
        bridge.mech_step(0, bridge.loading_fn(0), 1.0)
        bridge.update_history_for_domain()
        bridge._snapshot_damage_to_prev()

        state = bridge.pff_state_provider(0)
        # Seed phi with a small positive value so FISTA's power iteration
        # finds a non-zero Lipschitz estimate (with phi == 0, ``apply_A``
        # returns zero and the Lipschitz estimator clamps to 1e-12, which
        # collapses the step size and FISTA never moves). Any small
        # constant seed works; we pick 1e-3 — well below the box upper
        # bound (1.0) and well above floating-point noise.
        state["phi"].fill(1.0e-3)
        # Run the FISTA solve. ``state['phi']`` is the bridge's
        # full-lattice damage_full; FISTA mutates it in place.
        pff.solve(
            stress=state["stress"],
            strain=state["strain"],
            phi=state["phi"],
            phi_prev=state["phi_prev"],
        )

        # Re-evaluate apply_A on the converged phi and recompute the RHS.
        sd = bridge.sim_data
        # Re-evaluate apply_A on the converged phi. The workspace ``y`` is
        # ``sd.Ap_pf`` — the very field the operator writes its result into
        # (the closure's final copy is then a harmless self-copy). Reusing
        # this existing field instead of a fresh ``ti.root.dense(...).place()``
        # is REQUIRED for stability: a mid-test root-SNode placement, after
        # SimData's fields are live and after the autouse fixture's repeated
        # ti.reset()/ti.init() cycles, corrupts the Taichi arm64 runtime and
        # segfaults the process when this test runs after others. ``b_pf``
        # (the RHS) is a distinct field, so no aliasing.
        apply_A = bridge.pff_operator_builder(state["stress"], state["strain"], state["phi"])
        apply_A(sd.Ap_pf, state["phi"])
        rhs = bridge.pff_rhs_builder(state["stress"], state["strain"], state["phi"])

        Ay_np = sd.Ap_pf.to_numpy()
        rhs_np = rhs.to_numpy()
        phi_np = state["phi"].to_numpy()
        # PFFSubSolver minimises the PF energy subject to the box
        # constraint ``φ ∈ [0, 1]`` (FISTA with projection). The correct
        # stationarity measure for a *constrained* minimiser is the
        # projected-gradient residual, NOT the raw linear residual
        # ``‖A φ − b‖_∞``.
        #
        # The raw residual ``g = A φ − b`` is only zero in the strict
        # interior of the box. At a sub-critical load (this test:
        # ``eps_xx = 0.005`` with ``damage_enabled=False``, so the
        # compact damage ``d`` stays 0 and the driving force ``H`` is
        # weak) the unconstrained minimiser is negative and FISTA pins
        # the whole field to the lower bound ``φ = 0``. There
        # ``A·0 = 0`` and ``b = −(a0 + s0)``, so the raw residual equals
        # ``a0 + s0`` (≈ 0.75 for this SPALL config) — the inward-pointing
        # gradient. That ``g ≥ 0`` at an active lower bound is exactly the
        # KKT optimality condition: the iterate IS converged, and the
        # operator and RHS builders agree perfectly.
        #
        # The projected-gradient residual ``φ − clip(φ − g, 0, 1)`` is
        # zero at this constrained optimum yet still equals ``g`` at any
        # interior point, so it keeps catching a genuine operator/RHS
        # builder disagreement without the active-set false positive.
        g = Ay_np - rhs_np
        r_proj = phi_np - np.clip(phi_np - g, 0.0, 1.0)
        residual = np.max(np.abs(r_proj))
        # ``fista_rtol = 1e-8``; the projected-gradient residual at a true
        # constrained optimum is at FISTA-stopping precision, so a ``×100``
        # slack (≈ 1e-6) absorbs the inner-solver tolerance while staying
        # far below any real builder-mismatch signal (which is O(a0) ~ 0.1).
        threshold = fista_rtol * 100.0
        assert residual < threshold, (
            f"PFF converged projected-gradient residual = {residual:e} "
            f">= {threshold:e}. The operator and RHS builders disagree on "
            "the converged φ (the box-constrained KKT stationarity is "
            "violated)."
        )

    @pytest.mark.integration
    def test_pff_converged_residual_het_assembly(
        self, make_two_pff_material_bridge, build_pff_subsolver
    ):
        """Same residual check with ``pf_assembly='het'``: two distinct PFF
        materials route the operator through ``Make_LHS_pf_Het``.
        """
        fista_rtol = 1e-8
        fista_maxiter = 2000
        bridge = make_two_pff_material_bridge(
            damage_enabled=False,
            loading_fn=_strain_xx_loading(0.005),
        )
        # Sanity: confirm we actually built a heterogeneous PFF set.
        pff_assemblies = {
            d.pf_assembly
            for d in bridge.domain_manager.domains
            if d.phys_flags & 0x20  # PHYS_PFF
        }
        assert pff_assemblies == {"het"}, (
            f"fixture must produce a heterogeneous PFF assembly; got {pff_assemblies}."
        )
        pff = build_pff_subsolver(bridge, fista_rtol=fista_rtol, fista_maxiter=fista_maxiter)

        bridge.mech_step(0, bridge.loading_fn(0), 1.0)
        bridge.update_history_for_domain()
        bridge._snapshot_damage_to_prev()
        state = bridge.pff_state_provider(0)
        # Seed phi with a small positive value (see homogeneous variant
        # above) so FISTA's Lipschitz estimator finds a real eigenvalue.
        state["phi"].fill(1.0e-3)
        pff.solve(
            stress=state["stress"],
            strain=state["strain"],
            phi=state["phi"],
            phi_prev=state["phi_prev"],
        )

        sd = bridge.sim_data
        # Reuse sd.Ap_pf as the apply_A workspace (see homogeneous variant):
        # a mid-test ti.root.dense(...).place(...) segfaults the arm64 runtime
        # after prior tests' reset/init cycles. sd.Ap_pf is where the operator
        # writes anyway; sd.b_pf (rhs) is distinct, so no aliasing.
        apply_A = bridge.pff_operator_builder(state["stress"], state["strain"], state["phi"])
        apply_A(sd.Ap_pf, state["phi"])
        rhs = bridge.pff_rhs_builder(state["stress"], state["strain"], state["phi"])

        # Projected-gradient stationarity residual — see the homogeneous
        # variant for the full rationale. Under sub-critical load FISTA
        # pins φ to the lower box bound, where the raw residual
        # ``‖A φ − b‖_∞`` legitimately equals the active material's
        # ``a0 + s0`` (here up to ≈ 3.0 for the stiffer het material).
        # The KKT-aware projected-gradient residual is zero at that
        # constrained optimum while still flagging a true het-path
        # operator/RHS mismatch at an interior iterate.
        Ay_np = sd.Ap_pf.to_numpy()
        rhs_np = rhs.to_numpy()
        phi_np = state["phi"].to_numpy()
        g = Ay_np - rhs_np
        r_proj = phi_np - np.clip(phi_np - g, 0.0, 1.0)
        residual = float(np.max(np.abs(r_proj)))
        threshold = fista_rtol * 100.0
        assert residual < threshold, (
            f"het PFF converged projected-gradient residual = "
            f"{residual:e} >= {threshold:e}. The het-path operator "
            "(Make_LHS_pf_Het) and RHS builders disagree on the "
            "converged φ (box-constrained KKT stationarity violated)."
        )


class TestDamagePrevSnapshot:
    """Load-step-start ``damage → damage_prev`` snapshot."""

    @pytest.mark.integration
    def test_damage_prev_snapshot_at_load_step_start(self, make_single_pff_bridge):
        """The snapshot kernel must leave ``damage_prev[dof] == damage[dof]``.

        Seed ``SimData.damage`` with non-trivial values, invoke the public
        load-step-start snapshot hook, then run one mechanics solve. This unit
        test stays at ``damage_enabled=False`` so it isolates the compact-DOF
        snapshot kernel from the full Newton+FISTA chain. It proves mechanics
        does not resnapshot or move the pinned lower bound.
        """
        bridge = make_single_pff_bridge(
            K=10.0,
            G=4.0,
            pf_type="spall",
            damage_enabled=False,
            loading_fn=_strain_xx_loading(0.001),
        )
        # mech_step does not mutate compact-DOF damage, so damage_prev mirrors the seed.
        _seed_random_damage(bridge, seed=3, low=0.05, high=0.4)
        damage_before = bridge.sim_data.damage.to_numpy().copy()

        bridge.snapshot_damage_prev_for_load_step()
        bridge.mech_step(0, bridge.loading_fn(0), 1.0)

        damage_after = bridge.sim_data.damage.to_numpy()
        damage_prev = bridge.damage_prev.to_numpy()
        assert np.array_equal(damage_after, damage_before), (
            "mech_step must not mutate compact-DOF damage."
        )
        assert np.array_equal(damage_prev, damage_after), (
            "damage_prev must equal the damage pinned "
            f"at load-step start. max|Δ| = "
            f"{float(np.max(np.abs(damage_prev - damage_after))):e}."
        )

    @pytest.mark.integration
    def test_damage_prev_full_scatter_matches_compact(self, make_single_pff_bridge):
        """``damage_prev_full`` must mirror compact ``damage_prev`` at PFF voxels.

        ``pff_state_provider`` is the consumer that triggers the scatter;
        after invoking it, every PFF voxel's full-lattice slot must equal
        the compact-DOF entry. Non-PFF voxels stay at 0 (sentinel). Single
        PFF material → every voxel maps to a real DOF, so the full-lattice
        and compact-DOF totals match.
        """
        bridge = make_single_pff_bridge(
            K=10.0,
            G=4.0,
            pf_type="spall",
            damage_enabled=False,
            loading_fn=_strain_xx_loading(0.0),
        )
        _seed_random_damage(bridge, seed=4, low=0.1, high=0.5)
        # Snapshot damage → damage_prev so the scatter has something to mirror.
        bridge.mech_step(0, bridge.loading_fn(0), 1.0)
        bridge._snapshot_damage_to_prev()

        state = bridge.pff_state_provider(0)
        # ``state['phi_prev']`` is bridge._damage_prev_full.
        prev_full = state["phi_prev"].to_numpy()
        compact = bridge.damage_prev.to_numpy()

        # Single-material bridge → every voxel maps to a PFF DOF.
        # The voxel_to_dof map is C-order over (nx, ny, nz); compare via
        # the same DOF mapping the scatter kernel uses.
        v2d = bridge.domain_manager.pff_dof_map.voxel_to_dof.to_numpy()
        flat_v2d = v2d.reshape(-1)
        flat_full = prev_full.reshape(-1)
        for vox_idx, dof in enumerate(flat_v2d):
            if dof >= 0:
                assert flat_full[vox_idx] == compact[dof], (
                    f"damage_prev_full[{vox_idx}] = {flat_full[vox_idx]} != "
                    f"damage_prev[{dof}] = {compact[dof]}"
                )
            else:
                assert flat_full[vox_idx] == 0.0, (
                    f"non-PFF voxel {vox_idx} should be 0.0 in damage_prev_full, "
                    f"got {flat_full[vox_idx]}."
                )


class TestSignedTensileSanity:
    """Tensile single-material elastic+SPALL sign check."""

    @pytest.mark.integration
    def test_signed_tensile_sanity_eps_xx_0_005(self, make_single_pff_bridge):
        """``eps_xx = 0.005`` on elastic+SPALL: tensile macroscopic stress,
        non-trivial magnitude, and a strictly positive History (a misordered
        Voigt map would pass the first two and leave H ≈ 0).
        """
        bridge = make_single_pff_bridge(
            K=10.0,
            G=4.0,
            pf_type="spall",
            loading_fn=_strain_xx_loading(0.005),
        )
        # No seeded History — start from zero so we observe the rise
        # purely from the SPALL ψ_drive.
        E = bridge.loading_fn(0)
        bridge.mech_step(0, E, 1.0)
        bridge.update_history_for_domain()

        sigma = bridge.sim_data.stress.to_numpy()  # shape (nx, ny, nz, 3, 3)
        sigma_avg = sigma.reshape(-1, 3, 3).mean(axis=0)
        tr_sigma = float(np.trace(sigma_avg))
        sigma_norm = float(np.linalg.norm(sigma_avg))

        assert tr_sigma > 0.0, (
            f"tensile-sign failure: tr(σ_avg) = {tr_sigma} "
            f"<= 0 under ε_xx=+0.005. Likely a sign error in the "
            "stress integrator or psi_drive call site."
        )
        assert sigma_norm > 1e-3, (
            f"magnitude failure: ‖σ_avg‖ = {sigma_norm} "
            "≤ 1e-3 — the constitutive update did effectively nothing."
        )

        H = bridge.sim_data.History.to_numpy()
        assert float(H.mean()) > 0.0, (
            f"History no-op: mean(History) = {float(H.mean())} "
            "after a tensile load. Either the bridge skipped its PFF "
            "domain or the Voigt ordering miscoded ε_xx into a shear "
            "slot (zeroing the volumetric strain)."
        )


class TestHistoryUpdateDeterminism:
    """Determinism gate — bit-identical re-run catches atomic-add races."""

    @pytest.mark.integration
    def test_history_update_determinism(self, make_single_pff_bridge):
        """Two identical runs give bit-identical History; ASB so the stress-reading
        branch (the more sensitive determinism target) is exercised.
        """

        def _run_once(seed: int) -> np.ndarray:
            bridge = make_single_pff_bridge(
                K=10.0,
                G=4.0,
                pf_type="asb",
                loading_fn=_strain_xx_loading(0.005),
            )
            _seed_random_damage(bridge, seed=seed)
            _seed_random_history(bridge, seed=seed + 1, scale=0.5)
            E = bridge.loading_fn(0)
            bridge.mech_step(0, E, 1.0)
            bridge.update_history_for_domain()
            return bridge.sim_data.History.to_numpy().copy()

        H1 = _run_once(seed=7)
        H2 = _run_once(seed=7)
        assert np.array_equal(H1, H2), (
            "Determinism failure: History differs across two identical "
            f"runs. max|H1 - H2| = {float(np.max(np.abs(H1 - H2))):e}"
        )


class TestMechStepAutoSnapshotDamageEnabled:
    """``mech_step`` with ``damage_enabled=True`` runs the post-Newton History
    update itself; the load-step snapshot stays pinned. No FISTA sub-solver here.
    """

    @pytest.mark.integration
    def test_load_step_snapshot_then_mech_step_writes_history(self, make_single_pff_bridge):
        """One explicit load-step snapshot, then a tensile ``mech_step``: History
        rises and ``damage_prev`` stays pinned.
        """
        bridge = make_single_pff_bridge(
            K=10.0,
            G=4.0,
            pf_type="spall",
            damage_enabled=True,
            loading_fn=_strain_xx_loading(0.005),
        )
        _seed_random_damage(bridge, seed=11, low=0.05, high=0.4)
        damage_seeded = bridge.sim_data.damage.to_numpy().copy()

        # The start-of-load-step snapshot is owned by MacroStrainStrategy
        # (snapshotting per stagger would collapse the irreversibility bound
        # onto the current iterate); the bridge exposes it as an explicit hook.
        bridge.snapshot_damage_prev_for_load_step()

        diag = bridge.mech_step(0, bridge.loading_fn(0), 1.0)

        assert diag["applied_strain_norm"] > 0.0, (
            "Loading function returned a zero strain — the mech_step "
            "short-circuit would skip both the snapshot and history updates."
        )

        damage_after = bridge.sim_data.damage.to_numpy()
        damage_prev = bridge.damage_prev.to_numpy()
        assert np.array_equal(damage_after, damage_seeded), (
            "mech_step must not mutate compact-DOF damage."
        )
        assert np.array_equal(damage_prev, damage_after), (
            "damage_prev must equal the damage "
            "pinned before mechanics when damage_enabled=True. "
            f"max|Δ| = {float(np.max(np.abs(damage_prev - damage_after))):e}."
        )

        H = bridge.sim_data.History.to_numpy()
        assert H.max() > 0.0, (
            "History.max() must be "
            "strictly positive after a tensile mech_step on a single "
            f"elastic+SPALL material. max(H) = {float(H.max()):e}."
        )


class TestUpdateHistoryFailureRoutes:
    """Failure-route coverage for ``SimDataBridge.update_history_for_domain``."""

    @pytest.mark.integration
    def test_pure_elastic_config_is_a_no_op(self, make_single_material_bridge):
        """A bridge with no PFF materials → no kernel launches; History stays 0.

        Pure-elastic configurations have no PFF-flagged domains, so the
        Python loop in ``update_history_for_domain`` skips every domain
        and ``History`` (a 1-element compact field) remains at zero.
        Must not raise.
        """
        bridge = make_single_material_bridge(damage_enabled=False)
        H_before = bridge.sim_data.History.to_numpy().copy()
        bridge.update_history_for_domain()  # must not raise
        H_after = bridge.sim_data.History.to_numpy()
        assert np.array_equal(H_before, H_after), (
            "Pure-elastic update_history_for_domain must be a no-op; "
            f"max|ΔH| = {float(np.max(np.abs(H_after - H_before))):e}"
        )

    @pytest.mark.integration
    def test_history_clamp_does_not_decrease(self, make_single_pff_bridge):
        """``ti.max(H_old, ψ)`` clamp prevents decrease when ψ < H_old.

        Seed History above any plausible ψ_drive value, run on a tiny
        strain (so ψ ≈ 0), and confirm History does not drop. Catches
        a missing ``ti.max`` clamp inside the SPALL/ASB adapter.
        """
        bridge = make_single_pff_bridge(
            K=10.0,
            G=4.0,
            pf_type="spall",
            loading_fn=_strain_xx_loading(0.0),
        )
        # Seed History huge so ψ=O(K·eps²)≈O(1e-7) is well below.
        n = bridge.sim_data.History.shape[0]
        H_seed = np.full(n, 1.0e6, dtype=np.float64)
        bridge.sim_data.History.from_numpy(H_seed)
        # Inject a tiny strain.
        eps = np.zeros((4, 4, 4, 3, 3), dtype=np.float64)
        eps[..., 0, 0] = 1e-6
        bridge.sim_data.strain.from_numpy(eps)

        bridge.update_history_for_domain()
        H_after = bridge.sim_data.History.to_numpy()
        assert np.all(H_after >= H_seed - 1e-12), (
            f"History clamp failed: max drop = {float(np.max(H_seed - H_after)):e}"
        )

    @pytest.mark.integration
    def test_plastic_pff_combination_raises(self, make_single_pff_bridge):
        """A plastic+PFF domain raises NotImplementedError before any kernel launch
        (the elastic stress snapshot would feed the wrong stress into the ASB drive).

        No shipped material type carries the plastic bitmask, so the condition is
        faked by flipping ``PHYS_PLASTIC`` on the frozen ``VoxelDomain``.
        """
        from tifft.domains.material_domain_manager import PHYS_PLASTIC

        bridge = make_single_pff_bridge(
            K=10.0,
            G=4.0,
            pf_type="spall",
            loading_fn=_strain_xx_loading(0.0),
        )
        target_domain = None
        for d in bridge.domain_manager.domains:
            if d.phys_flags & 0x20:  # PHYS_PFF
                target_domain = d
                break
        assert target_domain is not None, "fixture must produce a PFF domain"
        object.__setattr__(target_domain, "phys_flags", target_domain.phys_flags | PHYS_PLASTIC)
        with pytest.raises(NotImplementedError, match=r"plastic.*PFF.*stress_final"):
            bridge.update_history_for_domain()


def _make_damage_enabled_config(out_dir: str) -> SimConfig:
    """Build a minimal 4³ × 1-step SimConfig with damage.enabled=True.

    Uses a single elastic+SPALL PFF material so the bridge's
    pff_operator_builder / pff_rhs_builder / pff_state_provider are
    populated rather than no-oped.
    """
    from tifft.Sim_managers.config.schema import SimConfig

    return SimConfig.model_validate(
        {
            "version": "1.0",
            "name": "damage_arm_test",
            # canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
            "allow_pfczm_nonconvex_onset": True,
            "grid": {"dims": (4, 4, 4), "spacing": 0.25, "periodic": True},
            "physics": {
                "mechanics": {"enabled": True, "analysis_type": "quasi_static"},
                "damage": {
                    "enabled": True,
                    "model": "phase_field",
                    "coupling": "staggered",
                },
            },
            "materials": [
                {
                    "id": 0,
                    "type": "Elastic",
                    "Elastic": {"K": 10.0, "G": 4.0},
                    "PF_model": {
                        "pf_type": "spall",
                        "params": {"Gc": 1.0, "ell": 0.5, "xi": 1.0, "a1": 1.0, "a2": 0.0},
                    },
                },
                {
                    "id": 1,
                    "type": "Elastic",
                    "Elastic": {"K": 20.0, "G": 8.0},
                },
            ],
            "microstructure": {
                "type": "random_spheres",
                "params": {
                    "nphases": 2,
                    "volume_fraction": 0.05,
                    "r_min": 1.0,
                    "r_max": 1.5,
                    "seed": 0,
                },
            },
            "loading": {
                "control": "strain",
                "components": [
                    {"field": "eps_xx", "value": 0.001},
                    {"field": "eps_yy", "value": 0.0},
                    {"field": "eps_zz", "value": 0.0},
                    {"field": "eps_xy", "value": 0.0},
                    {"field": "eps_yz", "value": 0.0},
                    {"field": "eps_zx", "value": 0.0},
                ],
            },
            "solver": {
                "time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
                "fft": {"backend": "pytorch"},
                "mechanical": {"linear_solver": "cg"},
                "damage": {
                    "type": "staggered_iteration",
                    "max_stagger": 1,
                    "stagger_tol": 1e-6,
                    "phi_solver": {
                        "type": "fista",
                        "rtol": 1e-6,
                        "maxiter": 100,
                        "preconditioner": "none",
                    },
                },
            },
            "output": {
                "directory": out_dir,
                "format": "npz",
                "fields": ["stress", "damage_full"],
                "frequency": 1,
                "mode": "step_count",
            },
        }
    )


class TestUnifiedManagerDamageArm:
    """``damage.enabled=True`` without overrides wires the analytic Lipschitz
    provider through the bridge; overrides are all-or-nothing.
    """

    @pytest.mark.integration
    def test_analytic_lipschitz_provider_and_seed_policy_are_wired(self, tmp_path):
        """Analytic FISTA uses the bridge bound and disables the old seed."""
        from tifft.Sim_managers.config.schema import SimConfig
        from tifft.Sim_managers.unified_manager import UnifiedSimManager

        raw = _make_damage_enabled_config(str(tmp_path / "analytic_lipschitz")).model_dump()
        raw["solver"]["damage"]["phi_solver"].update(
            {"lipschitz_mode": "analytic", "lipschitz_safety": 1.08}
        )
        manager = UnifiedSimManager(config=SimConfig.model_validate(raw))

        assert manager._bridge is not None
        assert manager.pff_subsolver is not None
        provider = manager.pff_subsolver._lipschitz_provider
        assert provider is not None
        assert provider.__self__ is manager._bridge
        assert provider.__func__ is manager._bridge.pff_lipschitz_provider.__func__
        assert manager._bridge.sim_data._pf_lipschitz_safety == pytest.approx(1.08)
        assert manager.strategy.phi_seed_fn is None

    @pytest.mark.integration
    def test_analytic_complete_override_requires_lipschitz_provider(self, tmp_path):
        """The all-or-nothing override gate includes the analytic provider."""
        from tifft.Sim_managers.config.schema import SimConfig
        from tifft.Sim_managers.unified_manager import UnifiedSimManager

        raw = _make_damage_enabled_config(str(tmp_path / "analytic_override")).model_dump()
        raw["solver"]["damage"]["phi_solver"]["lipschitz_mode"] = "analytic"
        cfg = SimConfig.model_validate(raw)
        overrides = self._override_map()
        overrides.pop("pff_lipschitz_provider")

        with pytest.raises(ValueError, match="pff_lipschitz_provider"):
            UnifiedSimManager(config=cfg, **overrides)

        manager = UnifiedSimManager(config=cfg, **self._override_map())
        assert manager._bridge is None
        assert manager.pff_subsolver is not None
        assert manager.pff_subsolver._lipschitz_provider is not None

    # Minimal override callables (right positional arity) shared by the
    # partial-override fail-fast test and the complete-override skip test.
    @staticmethod
    def _override_map():
        def _noop_loading(step_idx):
            return np.zeros((3, 3), dtype=np.float64)

        def _noop_mech(step_idx, strain, dt):
            return {
                "converged": True,
                "newton_iterations": 0,
                "residual": 0.0,
                "applied_strain_norm": 0.0,
            }

        def _noop_reequilibrate(step_idx, dt):
            return {"converged": True}

        def _noop_state(step_idx):
            return {}

        def _noop_op_builder(stress, strain, phi):
            def _apply(y, x):
                pass

            return _apply

        def _noop_rhs_builder(stress, strain, phi):
            return phi

        def _noop_lipschitz_provider(stress, strain, phi):
            return 1.0

        def _noop_field_provider(step_idx):
            return {}

        transaction_active = False

        def _begin_load_step():
            nonlocal transaction_active
            assert not transaction_active
            transaction_active = True

        def _rollback_load_step():
            nonlocal transaction_active
            assert transaction_active
            transaction_active = False

        def _commit_load_step():
            nonlocal transaction_active
            assert transaction_active
            transaction_active = False

        return {
            "loading_fn": _noop_loading,
            "mech_step": _noop_mech,
            "mech_reequilibrate": _noop_reequilibrate,
            "pff_state_provider": _noop_state,
            "pff_operator_builder": _noop_op_builder,
            "pff_rhs_builder": _noop_rhs_builder,
            "pff_lipschitz_provider": _noop_lipschitz_provider,
            "field_provider": _noop_field_provider,
            "begin_load_step_fn": _begin_load_step,
            "rollback_load_step_fn": _rollback_load_step,
            "commit_load_step_fn": _commit_load_step,
        }

    @pytest.mark.integration
    @pytest.mark.parametrize(
        "override_kwarg",
        [
            "mech_step",
            "mech_reequilibrate",
            "loading_fn",
            "pff_state_provider",
            "pff_operator_builder",
            "pff_rhs_builder",
            "pff_lipschitz_provider",
            "field_provider",
            "begin_load_step_fn",
            "rollback_load_step_fn",
            "commit_load_step_fn",
        ],
    )
    def test_partial_damage_override_fails_fast(self, tmp_path, override_kwarg):
        """A PARTIAL override set with damage enabled fails fast (issue #260).

        The override-via-kwargs contract is all-or-nothing: supplying any
        single hook skips SimDataBridge construction, so the bridge can no
        longer fill the coupled mech↔PFF gaps. Before #260 a single hook
        (e.g. ``loading_fn``) silently skipped the bridge and the run then
        died mid-step with a cryptic ``NoneType is not callable``. Now the
        constructor raises a ValueError naming the missing hooks. Parametrized
        over all eleven hooks — each in isolation is incomplete, so each raises.
        """
        from tifft.Sim_managers.unified_manager import UnifiedSimManager

        cfg = _make_damage_enabled_config(str(tmp_path / f"partial_{override_kwarg}"))
        kwargs = {override_kwarg: self._override_map()[override_kwarg]}

        with pytest.raises(ValueError, match="Incomplete damage-provider"):
            UnifiedSimManager(config=cfg, **kwargs)

    @pytest.mark.integration
    def test_complete_damage_override_skips_bridge(self, tmp_path):
        """A COMPLETE override set with damage enabled skips the bridge.

        The override-skip contract is preserved for the full hook
        set: when every coupled-path provider is supplied, SimDataBridge
        construction is skipped and the caller's callables are honoured
        as-is. ``loading_fn`` is included but optional — the required set is
        {mech_step, mech_reequilibrate, field_provider, pff_state_provider,
        pff_operator_builder, pff_rhs_builder, begin_load_step_fn,
        rollback_load_step_fn, commit_load_step_fn}; the optional analytic
        Lipschitz provider is also accepted in this power-mode fixture.
        """
        from tifft.Sim_managers.unified_manager import UnifiedSimManager

        cfg = _make_damage_enabled_config(str(tmp_path / "complete"))
        manager = UnifiedSimManager(config=cfg, **self._override_map())

        assert manager._bridge is None, (
            "A complete damage-provider override set must skip bridge "
            f"construction; got _bridge={manager._bridge!r}."
        )
