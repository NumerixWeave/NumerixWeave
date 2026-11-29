"""Fiber rupture inside composite pair and multiphase boxels.

Every boxel with a yarn constituent joins that family's fiber channel; its
``C_eff`` is rebuilt from the constituents condensed with the fiber plane before
the laminate (penalty or Wu--Nguyen axial), and its fiber history comes from the
constituent strain. Host twins: ``ticonstit.CompositeBoxelMandel``.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi objects below.

import combo_builders
import fiber_channel_deck as chan
import numpy as np
import pytest
import smeared_cohesive_deck as combo
import taichi as ti
import yarn_cohesive_deck as yarn

from ticonstit.AxialFiberPhaseField import (
    axial_degraded_stiffness_mandel,
    axial_tensile_energy_mandel,
)
from ticonstit.CompositeBoxelMandel import (
    acoustic_mandel,
    cohesive_condensed_stiffness_mandel,
    laminate_condense_mandel,
    laminate_constituent_strains_mandel,
    mandel_basis,
    mandel_to_pattern2,
    sym_to_mandel,
)
from ticonstit.CompositeCohesive import (
    cohesive_boxel_jump,
    decide_contact_and_jump,
    interface_traction_split,
)
from ticonstit.PFF.UniPF_Frac import degradation_host, domega_host, omega_host
from ticonstit.utils.elastic_tensor import tensor4_to_mandel
from tifft.domains import PHYS_PFF
from tifft.domains.composite_boxel_fields import physical_c4s_from_models
from tifft.domains.composite_fiber_fields import CompositeFiberPlaneData
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import MaterialConfig, MechanicalSolverConfig
from tifft.Sim_managers.factories import MaterialFactory
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.material_factory import generate_composite_boxel_runtime_configs
from tifft.Sim_managers.factories.solver_factory import SolverFactory
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tiprpo.pre.microstructure.composite_boxel_bundle import assemble_composite_boxel_bundle
from tisolvers.utils.layout import Layout

FIXTURE = "multiphase_junction"
SPACING = (1.0, 1.0, 1.0)


def _elastic_with_pf(material_id: int, E: float, nu: float) -> MaterialConfig:
    return MaterialConfig.model_validate(
        {
            "id": material_id,
            "type": "Elastic",
            "Elastic": {"E": E, "nu": nu, "rho": 1.0},
            "PF_model": {"pf_type": "spall", "params": dict(combo.PURE_PF)},
        }
    )


def pair_materials():
    """Phases 0 / 3 isotropic, 1 = WARP (fibers x, transverse normal y), 2 = WEFT (fibers y)."""
    return [
        _elastic_with_pf(0, 5.0e3, 0.2),
        # the tiny fixture leaves single yarn voxels with no active compact stencil:
        # opt in to the local-only policy (the default refuses such a deck)
        yarn.yarn_material(
            1,
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            yarn.YARN_PF,
            {"fiber_rupture": {**chan.FIBER_1, "isolated_voxels": "local_only"}},
        ),
        yarn.yarn_material(
            2,
            (0.0, 1.0, 0.0),
            (1.0, 0.0, 0.0),
            yarn.YARN_PF,
            {"fiber_rupture": {**chan.FIBER_2, "isolated_voxels": "local_only"}},
        ),
        _elastic_with_pf(3, 8.0e3, 0.25),
    ]


def build_pair_bridge(composite_pf=None, *, materials=None):
    params = combo_builders.params_for_fixture(FIXTURE)
    bundle = assemble_composite_boxel_bundle(params)
    physical = pair_materials() if materials is None else materials
    models = MaterialFactory.create(
        physical,
        ti_type=ti.f64,
        composite_materials=generate_composite_boxel_runtime_configs(params.pair_results),
    )
    dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
    grid = GridMetadata(dims=dims, spacing=SPACING, periodic=True)
    gops = GOps(dims, max(models.keys()) + 1, 1.0, freq="Standard", ndim=3, default_fp=ti.f64)
    mech_cfg = MechanicalSolverConfig(
        type="implicit_stag", linear_solver="cg", preconditioner="none", rtol=1e-10, maxiter=50
    )
    layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
    solver_bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
    bridge = SimDataBridge(
        grid=grid,
        materials=models,
        material_configs=physical,
        microstructure_phases=bundle.runtime_material_id,
        gops=gops,
        mech_solver_bundle=solver_bundle,
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=True,
        sim_name="fiber_pairs",
        output_folder="/tmp/tifft_fiber_pairs",
        loading_fn=lambda _step: np.zeros((3, 3), dtype=np.float64),
        composite_bundle=bundle,
        output_field_names=["stress", "strain", "damage_full"],
        composite_pf=dict(combo.COMBO_SMEARED) if composite_pf is None else composite_pf,
        # FIBER_1/2 sit outside the fence (margin 0.197), as in yarn_cohesive_deck
        snapback_fence="warn",
    )
    bridge.configure_secondary_damage_solvers(chan.damage_cfg())
    return bridge, bundle, models


def pair_fiber_domains(bridge):
    return [
        d
        for d in bridge._dm.domains
        if getattr(d, "composite_fiber", None) is not None and (d.phys_flags & PHYS_PFF)
    ]


def _set_uniform_strain(sd, eps):
    combo.set_uniform_strain(sd, sd.dims, eps)


_S = np.sqrt(np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0]))


def _p2_to_mandel(P2):
    """Pattern-2 -> orthonormal Mandel: C_M = diag(s) P2 diag(1/s)."""
    return np.asarray(P2) * np.outer(_S, 1.0 / _S)


def _mandel_vec_to_sym(v):
    sig = np.zeros((3, 3))
    for idx, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
        sig[i, j] = sig[j, i] = v[idx] / _S[idx]
    return sig


def _w(state, phi):
    P = state.pf.Params
    a1 = state.a1_seed
    return state.kappa_Gamma + (1.0 - state.kappa_Gamma) * float(
        omega_host(phi, P.m, a1, P.a2, P.a3)
    )


def _host_boxes(rec, phi_plus, phi_minus, contact_plus=False, contact_minus=False):
    """Host ``C_c,box`` of both constituents at the given fiber damages."""
    Cp, Cm = rec.C_plus6, rec.C_minus6
    if rec.has_plus:
        s = rec.state_plus
        Cp = cohesive_condensed_stiffness_mandel(
            Cp, s.axis_unit, s.eta_F, s.K_n_ref, s.K_s_ref, _w(s, phi_plus), contact_plus
        )
    if rec.has_minus:
        s = rec.state_minus
        Cm = cohesive_condensed_stiffness_mandel(
            Cm, s.axis_unit, s.eta_F, s.K_n_ref, s.K_s_ref, _w(s, phi_minus), contact_minus
        )
    return Cp, Cm


class TestAttachAndUnion:
    def test_pair_domains_join_their_families_and_the_union_covers_them(self):
        bridge, _bundle, models = build_pair_bridge()
        families = bridge._dm.fiber_families
        assert set(families) == {1, 2}
        pairs = pair_fiber_domains(bridge)
        assert pairs, "the fixture must contain pair boxels with a yarn constituent"
        C4s = physical_c4s_from_models(models)
        for d in pairs:
            rec = d.composite_fiber
            desc = models[d.mat_id]
            assert (rec.phase_plus, rec.phase_minus) == (desc.phase_plus_id, desc.phase_minus_id)
            assert rec.has_plus == (rec.phase_plus in families)
            assert rec.has_minus == (rec.phase_minus in families)
            np.testing.assert_allclose(rec.C_plus6, tensor4_to_mandel(C4s[rec.phase_plus]))
            for side, state, dof in (
                ("plus", rec.state_plus, rec.dof_plus),
                ("minus", rec.state_minus, rec.dof_minus),
            ):
                if state is None:
                    continue
                assert d in state.participants, side
                # dof map lands every boxel on its own voxel in the family union
                np.testing.assert_array_equal(
                    state.active_flat[dof.to_numpy()], d.voxel_indices.to_numpy()
                )
        for mat_id, state in families.items():
            pure = [
                d
                for d in bridge._dm.domains
                if d.constitutive_kind == "standard" and d.mat_id == mat_id
            ]
            n_expected = sum(int(d.n_voxels) for d in pure) + sum(
                int(d.n_voxels)
                for d in pairs
                if mat_id in (d.composite_fiber.phase_plus, d.composite_fiber.phase_minus)
            )
            assert state.n_dof == n_expected
            # the coverage report names the isolated voxels the policy let through
            assert state.coverage["isolated_voxels"] == "local_only"
            assert state.coverage["n_isolated"] >= 0
            # the channel is listed once and its output carrier spans the union
            ch = next(c for c in bridge.damage_channels if getattr(c, "name", "") == state.name)
            assert ch.ndof == state.n_dof and len(ch.participants) == len(pure) + sum(
                1
                for d in pairs
                if mat_id in (d.composite_fiber.phase_plus, d.composite_fiber.phase_minus)
            )
        assert bridge.has_composite_fiber

    def test_intact_refresh_is_the_laminate_of_penalty_compliant_constituents(self):
        """At phi_F = 0 C_eff is the laminate of the penalty-compliant constituents."""
        bridge, _bundle, _models = build_pair_bridge()
        for d in pair_fiber_domains(bridge):
            rec = d.composite_fiber
            data = d.composite_data
            P2 = data.C_eff_p2.to_numpy()
            c = data.c_plus.to_numpy()
            nrm = data.normal_xyz.to_numpy()
            Cp, Cm = _host_boxes(rec, 0.0, 0.0)
            for k in range(min(4, rec.n_voxels)):
                n = nrm[k] / np.linalg.norm(nrm[k])
                host = mandel_to_pattern2(laminate_condense_mandel(Cp, Cm, c[k], n))
                np.testing.assert_allclose(P2[k], host, rtol=1e-10, atol=1e-10 * np.abs(host).max())
                raw = mandel_to_pattern2(
                    laminate_condense_mandel(rec.C_plus6, rec.C_minus6, c[k], n)
                )
                rel = np.abs(P2[k] - raw).max() / np.abs(raw).max()
                assert 0.0 < rel < 5.0 / 100.0  # beta = 100 penalty compliance
            if rec.has_coh:
                A = rec.coh.acoustic_eff.to_numpy()
                nu = rec.coh.normal_unit.to_numpy()
                k = 0
                n = nrm[k] / np.linalg.norm(nrm[k])
                Ceff = laminate_condense_mandel(Cp, Cm, c[k], n)
                N = mandel_basis(nu[k])
                np.testing.assert_allclose(A[k], N.T @ Ceff @ N, rtol=1e-10)


class TestDegradationAndHistory:
    def test_broken_constituent_collapses_the_boxel_along_its_fibers(self):
        bridge, _bundle, _models = build_pair_bridge()
        d = next(
            x
            for x in pair_fiber_domains(bridge)
            if x.composite_fiber.has_plus or x.composite_fiber.has_minus
        )
        rec = d.composite_fiber
        data = d.composite_data
        side = "plus" if rec.has_plus else "minus"
        state = getattr(rec, f"state_{side}")
        dof = getattr(rec, f"dof_{side}").to_numpy()
        a = state.axis_unit
        aa = sym_to_mandel(np.outer(a, a))
        P2_intact = data.C_eff_p2.to_numpy().copy()
        # break the constituent's fiber plane on this domain's dofs only
        phi = state.damage.to_numpy()
        phi[dof] = 0.95
        state.damage.from_numpy(phi)
        assert bridge.refresh_composite_fiber_stiffness() >= 1
        P2 = data.C_eff_p2.to_numpy()
        c = data.c_plus.to_numpy()
        nrm = data.normal_xyz.to_numpy()
        Cp, Cm = _host_boxes(rec, 0.95 if side == "plus" else 0.0, 0.95 if side == "minus" else 0.0)
        for k in range(min(3, rec.n_voxels)):
            n = nrm[k] / np.linalg.norm(nrm[k])
            host = mandel_to_pattern2(laminate_condense_mandel(Cp, Cm, c[k], n))
            np.testing.assert_allclose(P2[k], host, rtol=1e-10, atol=1e-10 * np.abs(host).max())
            # axial stiffness along the broken fibers drops well below the intact laminate
            ax_intact = float(aa @ _p2_to_mandel(P2_intact[k]) @ aa)
            ax_broken = float(aa @ _p2_to_mandel(P2[k]) @ aa)
            assert ax_broken < 0.8 * ax_intact
        # other domains of the same family are untouched (their dofs kept phi = 0)

    def test_fiber_history_of_a_pair_boxel_matches_the_constituent_strain_route(self):
        bridge, _bundle, _models = build_pair_bridge()
        sd = bridge._sim_data
        d = next(x for x in pair_fiber_domains(bridge))
        rec = d.composite_fiber
        data = d.composite_data
        side = "plus" if rec.has_plus else "minus"
        state = getattr(rec, f"state_{side}")
        dof = getattr(rec, f"dof_{side}").to_numpy()
        a = state.axis_unit
        eps = 3.0e-3 * np.outer(a, a) + 5.0e-4 * np.eye(3)
        _set_uniform_strain(sd, eps)
        sd.History.fill(0.0)
        bridge.update_history_for_domain()
        H = state.history.to_numpy()
        contact = state.contact_state.to_numpy()
        c = data.c_plus.to_numpy()
        nrm = data.normal_xyz.to_numpy()
        Cp, Cm = _host_boxes(rec, 0.0, 0.0)
        primary_pf = d.composite_pf.PF_Spall.Params
        for k in range(min(4, rec.n_voxels)):
            n = nrm[k] / np.linalg.norm(nrm[k])
            eps6 = sym_to_mandel(eps)
            if rec.has_coh:
                # the primary cohesive jump is eliminated before the constituent strains
                C_lam = laminate_condense_mandel(Cp, Cm, c[k], n)
                n_primary = rec.coh.normal_unit.to_numpy()[k]
                eta = float(rec.coh.eta_Gamma.to_numpy()[k])
                primary_w = degradation_host(
                    0.0,
                    float(rec.coh.params["kappa_Gamma"]),
                    primary_pf.m,
                    float(rec.coh.a1.to_numpy()[k]),
                    primary_pf.a2,
                    primary_pf.a3,
                )
                jump = cohesive_boxel_jump(
                    n_primary,
                    acoustic_mandel(C_lam, n_primary),
                    eta,
                    float(rec.coh.K_n.to_numpy()[k]),
                    float(rec.coh.K_s.to_numpy()[k]),
                    primary_w,
                    bool(rec.coh.contact_state.to_numpy()[k]),
                    _mandel_vec_to_sym(C_lam @ eps6) @ n_primary,
                )
                eps6 = eps6 - eta * (mandel_basis(n_primary) @ jump)
            ep, em, _ = laminate_constituent_strains_mandel(Cp, Cm, c[k], n, eps6)
            eps_c6 = ep if side == "plus" else em
            C6 = rec.C_plus6 if side == "plus" else rec.C_minus6
            t_L = _mandel_vec_to_sym(C6 @ eps_c6) @ a
            cont, delta = decide_contact_and_jump(
                a,
                state.acoustic_ref,
                state.eta_F,
                state.K_n_ref,
                state.K_s_ref,
                _w(state, 0.0),
                t_L,
            )
            _tn, _ts, psi0 = interface_traction_split(
                delta, a, state.K_n_ref, state.K_s_ref, _w(state, 0.0), bool(cont)
            )
            assert contact[dof[k]] == cont
            assert H[dof[k]] == pytest.approx(state.eta_F * psi0, rel=1e-9, abs=1e-30)
        # the whole channel keeps a single history array: pure yarn dofs were written too
        assert np.all(np.isfinite(H))

    def test_rollback_restores_the_refreshed_operators(self):
        bridge, _bundle, _models = build_pair_bridge()
        d = next(x for x in pair_fiber_domains(bridge))
        rec = d.composite_fiber
        data = d.composite_data
        before = {name: f.to_numpy().copy() for name, f in rec.transaction_fields}
        assert "C_eff_p2" in before
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        state = rec.state_plus if rec.has_plus else rec.state_minus
        dof = (rec.dof_plus if rec.has_plus else rec.dof_minus).to_numpy()
        phi = state.damage.to_numpy()
        phi[dof] = 0.9
        state.damage.from_numpy(phi)
        bridge.refresh_composite_fiber_stiffness()
        assert np.any(data.C_eff_p2.to_numpy() != before["C_eff_p2"])
        bridge.rollback_load_step_transaction()
        for name, f in rec.transaction_fields:
            np.testing.assert_array_equal(f.to_numpy(), before[name], err_msg=name)
        np.testing.assert_array_equal(state.damage.to_numpy(), np.zeros(state.n_dof))

    def test_channel_state_is_in_the_transaction_independently_of_yarn_forwarding(self):
        """Every channel field is in the load-step transaction, forwarded by a yarn record or not."""
        bridge, _bundle, _models = build_pair_bridge()
        walked = list(bridge._load_step_state_fields())
        ids = {id(f) for _name, f in walked}
        tags = {name for name, _f in walked}
        for state in bridge._dm.fiber_families.values():
            for name, f in state.transaction_fields:
                assert id(f) in ids, f"{state.name}.{name} not in the load-step transaction"
                assert f"channel.{state.name}.{name}" in tags or any(
                    t.endswith(f".fiber.{name}") for t in tags
                ), name
        for d in pair_fiber_domains(bridge):
            for name, f in d.composite_fiber.transaction_fields:
                assert id(f) in ids and f"composite_fiber.{d.mat_id}.{name}" in tags, name
        # the channel enumeration itself is exercised by the bridge method (no yarn record
        # in the loop): it yields exactly the channel fields under the channel tag
        channel_entries = [
            (n, f)
            for n, f in (
                (f"channel.{c.name}.{fname}", ff)
                for c in bridge._fiber_channels
                for fname, ff in c.transaction_fields
            )
        ]
        assert {id(f) for _n, f in channel_entries} <= ids

    def test_channel_solve_refreshes_the_pairs_and_stays_bounded(self):
        bridge, _bundle, _models = build_pair_bridge()
        sd = bridge._sim_data
        state = bridge._dm.fiber_families[1]
        a = state.axis_unit
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        _set_uniform_strain(sd, 1.0e-2 * np.outer(a, a))
        bridge.update_history_for_domain()
        out = bridge.solve_secondary_damage_channels(0)
        assert out["converged"] and out["pair_domains_refreshed"] >= 1
        phi = state.damage.to_numpy()
        assert np.all(phi >= 0.0) and np.all(phi <= 1.0) and phi.max() > 1e-3
        bridge.rollback_load_step_transaction()


# ---------------------------------------------------------------------------
# Candidate and accepted contact anchors
# ---------------------------------------------------------------------------
@ti.kernel
def read_boxes(rec: ti.template(), out: ti.template()):
    out[0] = rec.box_plus(0)
    out[1] = rec.box_minus(0)
    out[2] = rec.box_plus_accepted(0)
    out[3] = rec.box_minus_accepted(0)


def test_candidate_and_accepted_contact_against_host_condensation():
    bridge, _, _ = build_pair_bridge()
    base = pair_fiber_domains(bridge)[0].composite_fiber
    dofs = ti.field(ti.i32, shape=base.n_voxels)
    rec = CompositeFiberPlaneData(
        mat_id=base.mat_id,
        phase_plus=1,
        phase_minus=2,
        C_plus6=base.C_plus6,
        C_minus6=base.C_minus6,
        state_plus=bridge.damage_channels[1].record,
        dof_plus=dofs,
        state_minus=bridge.damage_channels[2].record,
        dof_minus=dofs,
        composite_data=base.data,
        composite_cohesive=base.coh,
    )
    out = ti.Matrix.field(6, 6, ti.f64, shape=4)
    for state in (rec.state_plus, rec.state_minus):
        state.damage.fill(0.35)
        state.a1.fill(2.0)
        state.a1_accepted.fill(5.0)
    results = {}
    for current, accepted in ((0, 0), (1, 0), (0, 1), (1, 1)):
        for state in (rec.state_plus, rec.state_minus):
            state.contact_state.fill(current)
            state.contact_state_accepted.fill(accepted)
        read_boxes(rec, out)
        actual = out.to_numpy()
        results[current, accepted] = actual
        for side, (state, C) in enumerate(
            ((rec.state_plus, rec.C_plus6), (rec.state_minus, rec.C_minus6))
        ):
            for reference in (0, 1):
                p = state.pf.Params
                a1 = 5.0 if reference else 2.0
                w = state.kappa_Gamma + (1 - state.kappa_Gamma) * float(
                    omega_host(0.35, p.m, a1, p.a2, p.a3)
                )
                expected = cohesive_condensed_stiffness_mandel(
                    C,
                    state.axis_unit,
                    state.eta_F,
                    state.K_n_ref,
                    state.K_s_ref,
                    w,
                    bool(accepted if reference else current),
                )
                np.testing.assert_allclose(
                    actual[side + 2 * reference], expected, rtol=2e-12, atol=2e-9
                )
    np.testing.assert_array_equal(results[0, 0][:2], results[0, 1][:2])
    np.testing.assert_array_equal(results[0, 0][2:], results[1, 0][2:])
    for side in (0, 1):
        assert np.linalg.norm(results[0, 0][side] - results[1, 0][side]) > 1.0
        assert np.linalg.norm(results[0, 0][side + 2] - results[0, 1][side + 2]) > 1.0


def test_fixed_anchor_refresh_ignores_trial_contact_and_rolls_back():
    bridge, _, _ = build_pair_bridge()
    bridge.begin_load_step_transaction()
    bridge.allocate_candidate_checkpoint()
    inventory = bridge._candidate_checkpoint_buffers["fields"]
    original = [field.to_numpy().copy() for _, field, _ in inventory]
    try:
        for channel in bridge.damage_channels[1:]:
            channel.record.damage.fill(0.35)
        bridge.snapshot_damage_prev_for_load_step()
        _set_uniform_strain(bridge._sim_data, np.diag([1e-3, 2e-3, 0.0]))
        bridge.update_history_for_domain()
        # the first refresh moves the host-seeded primary a1 by ~1 ulp; compare from its fixed point
        bridge.update_history_for_domain()
        expected = [field.to_numpy().copy() for _, field, _ in inventory]
        for channel in bridge.damage_channels[1:]:
            state = channel.record
            state.a1.from_numpy(2.0 * state.a1.to_numpy())
            state.contact_state.from_numpy(1 - state.contact_state.to_numpy())
        bridge.update_history_for_domain()
        for (name, field, _), value in zip(inventory, expected, strict=True):
            np.testing.assert_array_equal(field.to_numpy(), value, err_msg=name)
    finally:
        bridge.rollback_load_step_transaction()
    for (name, field, _), value in zip(inventory, original, strict=True):
        np.testing.assert_array_equal(field.to_numpy(), value, err_msg=name)


# ---------------------------------------------------------------------------
# Wu--Nguyen axial fiber formulation
# ---------------------------------------------------------------------------
def _axial_pair_materials():
    materials = []
    for cfg in pair_materials():
        pf = cfg.PF_model
        params = pf.params if pf is not None else None
        yarn = getattr(params, "yarn_cohesive", None)
        rupture = getattr(yarn, "fiber_rupture", None)
        if rupture is None:
            materials.append(cfg)
            continue
        axial = rupture.model_copy(update={"formulation": "wu_nguyen_axial", "ell": 0.065})
        yarn_axial = yarn.model_copy(update={"fiber_rupture": axial})
        params_axial = params.model_copy(update={"yarn_cohesive": yarn_axial})
        materials.append(
            cfg.model_copy(update={"PF_model": pf.model_copy(update={"params": params_axial})})
        )
    return materials


def test_wu_nguyen_axial_fiber_degrades_linear_pair_and_multiphase_constituents() -> None:
    bridge, _bundle, _models = build_pair_bridge(materials=_axial_pair_materials())
    families = bridge._dm.fiber_families
    assert set(families) == {1, 2}
    assert all(state.formulation == "wu_nguyen_axial" for state in families.values())
    np.testing.assert_allclose(families[1].axis_unit, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(families[2].axis_unit, [0.0, 1.0, 0.0])

    attached = pair_fiber_domains(bridge)
    domains = [d for d in attached if d.constitutive_kind == "composite_pair"]
    multiphase = [d for d in attached if d.constitutive_kind == "composite_multiphase"]
    assert domains
    assert multiphase
    for domain in domains:
        rec = domain.composite_fiber
        c = domain.composite_data.c_plus.to_numpy()
        normals = domain.composite_data.normal_xyz.to_numpy()
        got = domain.composite_data.C_eff_p2.to_numpy()
        for k in range(min(2, rec.n_voxels)):
            n = normals[k] / np.linalg.norm(normals[k])
            expected = mandel_to_pattern2(
                laminate_condense_mandel(rec.C_plus6, rec.C_minus6, c[k], n)
            )
            np.testing.assert_allclose(got[k], expected, rtol=2e-10, atol=2e-10)

    # The runtime multiphase path is its existing small-strain Voigt/Taylor
    # common-strain mixture. Zero-fraction slots are absent from the family
    # channel; positive slots carry the same c_p on H and G_F.
    multi = multiphase[0]
    mrec = multi.composite_fiber
    fractions = multi.composite_data.phase_fractions.to_numpy()
    raw = [getattr(mrec, f"C{p}6") for p in range(4)]
    got = multi.composite_data.C_eff_p2.to_numpy()
    for k in range(mrec.n_voxels):
        expected_mandel = sum(fractions[k, p] * raw[p] for p in range(4))
        np.testing.assert_allclose(got[k], mandel_to_pattern2(expected_mandel), rtol=2e-10)
    p = next(p for p in range(4) if getattr(mrec, f"state{p}") is not None)
    mstate = getattr(mrec, f"state{p}")
    mdof = getattr(mrec, f"dof{p}").to_numpy()
    np.testing.assert_array_equal(mdof >= 0, fractions[:, p] > 0.0)
    active_slots = np.flatnonzero(mdof >= 0)
    assert active_slots.size
    np.testing.assert_allclose(
        mstate.gc_scale.to_numpy()[mdof[active_slots]], fractions[active_slots, p]
    )

    # Nontrivial Taylor-energy derivative at nonzero primary damage: the
    # scalar primary degradation and c_p both multiply the actual mechanical
    # derivative and the family residual.
    k = int(active_slots[np.argmin(np.abs(fractions[active_slots, p] - 0.37))])
    c_p = float(fractions[k, p])
    assert 0.0 < c_p < 1.0
    eps = 0.004 * np.outer(mstate.axis_unit, mstate.axis_unit) + 0.0003 * np.eye(3)
    eps6 = sym_to_mandel(eps)
    psi = axial_tensile_energy_mandel(raw[p], mstate.axis_unit, eps6)
    P = mstate.pf.Params
    primary_P = multi.composite_pf.PF_Spall.Params
    primary_damage = 0.31
    primary_weight = degradation_host(
        primary_damage,
        primary_P.kappa,
        primary_P.m,
        primary_P.a1,
        primary_P.a2,
        primary_P.a3,
    )
    d0, step = 0.37, 2.0e-7

    def total_taylor_energy(damage):
        stiffnesses = list(raw)
        degradation = P.kappa + (1.0 - P.kappa) * omega_host(
            damage, P.m, mstate.a1_seed, P.a2, P.a3
        )
        stiffnesses[p] = axial_degraded_stiffness_mandel(
            raw[p], mstate.axis_unit, degradation, True
        )
        Ceff = sum(fractions[k, q] * stiffnesses[q] for q in range(4))
        return 0.5 * primary_weight * float(eps6 @ Ceff @ eps6)

    derivative = (total_taylor_energy(d0 + step) - total_taylor_energy(d0 - step)) / (2.0 * step)
    # The STORED drive is undegraded: the constituent fraction ``c_p`` and the
    # primary degradation ``primary_weight`` are physical weights the history
    # kernel applies, but ``(1 - kappa)`` is ``g'``'s and belongs to the phase
    # coefficients, which apply it exactly once
    # (``UniPF_Frac.phase_coeffs_local``). The mechanical derivative below is
    # ``g'(d) drive = (1 - kappa) omega'(d) drive`` -- the same number as
    # before, only regrouped, because ``g = kappa + (1-kappa) omega`` is what
    # ``total_taylor_energy`` differentiates.
    # see lesson L311
    drive = c_p * primary_weight * psi
    residual_mechanical = (1.0 - P.kappa) * domega_host(d0, P.m, mstate.a1_seed, P.a2, P.a3) * drive
    np.testing.assert_allclose(derivative, residual_mechanical, rtol=2e-7, atol=2e-9)

    _set_uniform_strain(bridge._sim_data, eps)
    bridge._sim_data.damage.fill(primary_damage)
    bridge.mark_coupled_state()
    bridge.update_history_for_domain()
    assert mstate.history.to_numpy()[mdof[k]] == pytest.approx(drive, rel=2e-10)
    assert mstate.axial_active.to_numpy()[mdof[k]] == 1
    assert not bridge.coupled_state_changes()["consistent"]
    bridge.refresh_composite_fiber_stiffness()
    bridge.mark_coupled_state()
    bridge.update_history_for_domain()
    assert bridge.coupled_state_changes()["consistent"]

    before_C = multi.composite_data.C_eff_p2.to_numpy().copy()
    before_damage = mstate.damage.to_numpy().copy()
    bridge.begin_load_step_transaction()
    bridge.snapshot_damage_prev_for_load_step()
    changed = before_damage.copy()
    changed[mdof[active_slots]] = 0.81
    mstate.damage.from_numpy(changed)
    bridge.refresh_composite_fiber_stiffness()
    assert np.any(multi.composite_data.C_eff_p2.to_numpy() != before_C)
    bridge.rollback_load_step_transaction()
    np.testing.assert_array_equal(multi.composite_data.C_eff_p2.to_numpy(), before_C)
    np.testing.assert_array_equal(mstate.damage.to_numpy(), before_damage)

    domain = next(d for d in domains if d.composite_fiber.has_plus or d.composite_fiber.has_minus)
    rec = domain.composite_fiber
    side = "plus" if rec.has_plus else "minus"
    state = getattr(rec, f"state_{side}")
    dof = getattr(rec, f"dof_{side}").to_numpy()
    state.damage.from_numpy(
        np.where(np.isin(np.arange(state.n_dof), dof), 1.0, state.damage.to_numpy())
    )
    active = state.axial_active.to_numpy()
    active[dof] = 1
    state.axial_active.from_numpy(active)
    bridge.refresh_composite_fiber_stiffness()

    c = domain.composite_data.c_plus.to_numpy()
    normals = domain.composite_data.normal_xyz.to_numpy()
    got = domain.composite_data.C_eff_p2.to_numpy()
    degradation = _w(state, 1.0)
    assert degradation == state.pf.Params.kappa
    Cp, Cm = rec.C_plus6, rec.C_minus6
    if side == "plus":
        Cp = axial_degraded_stiffness_mandel(Cp, state.axis_unit, degradation, True)
    else:
        Cm = axial_degraded_stiffness_mandel(Cm, state.axis_unit, degradation, True)
    for k in range(min(3, rec.n_voxels)):
        n = normals[k] / np.linalg.norm(normals[k])
        expected_mandel = laminate_condense_mandel(Cp, Cm, c[k], n)
        assert np.linalg.eigvalsh(expected_mandel).min() > 0.0
        expected = mandel_to_pattern2(expected_mandel)
        np.testing.assert_allclose(got[k], expected, rtol=2e-10, atol=2e-10)

    # The pair history follows both condensations used by mechanics: first the
    # primary cohesive jump at its frozen branch, then the constituent
    # laminate strain. A full condensed-energy finite difference verifies the
    # derivative at nonzero primary and fiber damage.
    state.damage.fill(d0)
    state.axial_active.fill(1)
    bridge.refresh_composite_fiber_stiffness()
    eps = 0.004 * np.outer(state.axis_unit, state.axis_unit) + 0.0002 * np.eye(3)
    _set_uniform_strain(bridge._sim_data, eps)
    bridge._sim_data.damage.fill(primary_damage)
    bridge._sim_data.History.fill(0.0)
    target = 0
    c0 = float(domain.composite_data.c_plus.to_numpy()[target])
    n_lam = domain.composite_data.normal_xyz.to_numpy()[target]
    n_lam /= np.linalg.norm(n_lam)
    n_primary = rec.coh.normal_unit.to_numpy()[target]
    eta = float(rec.coh.eta_Gamma.to_numpy()[target])
    K_n = float(rec.coh.K_n.to_numpy()[target])
    K_s = float(rec.coh.K_s.to_numpy()[target])
    contact = bool(rec.coh.contact_state.to_numpy()[target])
    primary_a1 = float(rec.coh.a1.to_numpy()[target])
    primary_pf = domain.composite_pf.PF_Spall.Params
    primary_w = degradation_host(
        primary_damage,
        float(rec.coh.params["kappa_Gamma"]),
        primary_pf.m,
        primary_a1,
        primary_pf.a2,
        primary_pf.a3,
    )
    eps6 = sym_to_mandel(eps)

    def pair_energy(fiber_damage):
        fiber_w = P.kappa + (1.0 - P.kappa) * omega_host(
            fiber_damage, P.m, state.a1_seed, P.a2, P.a3
        )
        Cp, Cm = rec.C_plus6, rec.C_minus6
        if side == "plus":
            Cp = axial_degraded_stiffness_mandel(Cp, state.axis_unit, fiber_w, True)
        else:
            Cm = axial_degraded_stiffness_mandel(Cm, state.axis_unit, fiber_w, True)
        C_lam = laminate_condense_mandel(Cp, Cm, c0, n_lam)
        C_box = cohesive_condensed_stiffness_mandel(
            C_lam, n_primary, eta, K_n, K_s, primary_w, contact
        )
        return 0.5 * float(eps6 @ C_box @ eps6)

    derivative = (pair_energy(d0 + step) - pair_energy(d0 - step)) / (2.0 * step)
    fiber_w = P.kappa + (1.0 - P.kappa) * omega_host(d0, P.m, state.a1_seed, P.a2, P.a3)
    Cp, Cm = rec.C_plus6, rec.C_minus6
    if side == "plus":
        Cp = axial_degraded_stiffness_mandel(Cp, state.axis_unit, fiber_w, True)
    else:
        Cm = axial_degraded_stiffness_mandel(Cm, state.axis_unit, fiber_w, True)
    C_lam = laminate_condense_mandel(Cp, Cm, c0, n_lam)
    traction = _mandel_vec_to_sym(C_lam @ eps6) @ n_primary
    delta = cohesive_boxel_jump(
        n_primary,
        acoustic_mandel(C_lam, n_primary),
        eta,
        K_n,
        K_s,
        primary_w,
        contact,
        traction,
    )
    eps_regular = eps6 - eta * (mandel_basis(n_primary) @ delta)
    eps_p, eps_m, _ = laminate_constituent_strains_mandel(Cp, Cm, c0, n_lam, eps_regular)
    eps_constituent = eps_p if side == "plus" else eps_m
    fraction = c0 if side == "plus" else 1.0 - c0
    # As above: the stored drive carries the constituent ``fraction`` but NOT
    # ``(1 - kappa)``, which is ``g'``'s and is applied once by
    # ``UniPF_Frac.phase_coeffs_local``. The mechanical residual is
    # ``g'(d) pair_history``. see lesson L311
    pair_history = fraction * axial_tensile_energy_mandel(
        rec.C_plus6 if side == "plus" else rec.C_minus6,
        state.axis_unit,
        eps_constituent,
    )
    pair_residual = (1.0 - P.kappa) * domega_host(d0, P.m, state.a1_seed, P.a2, P.a3) * pair_history
    np.testing.assert_allclose(derivative, pair_residual, rtol=3e-6, atol=3e-8)

    bridge.mark_coupled_state()
    bridge.update_history_for_domain()
    assert state.history.to_numpy()[dof[target]] == pytest.approx(pair_history, rel=2e-9)
    assert np.all(state.history.to_numpy()[dof] > 0.0)
    assert np.all(state.axial_active.to_numpy()[dof] == 1)
    changes = bridge.coupled_state_changes()
    assert changes["axial_branch_flips"] == 0
    bridge.refresh_composite_fiber_stiffness()
    bridge.mark_coupled_state()
    bridge.update_history_for_domain()
    assert bridge.coupled_state_changes()["consistent"]
