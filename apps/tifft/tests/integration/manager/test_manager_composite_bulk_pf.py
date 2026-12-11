"""``composite_boxel.bulk_pf`` through ``UnifiedSimManager`` on the ``planar_x`` lattice.

Pure phase-0 and phase-1 boxels with one column of 0|1 pair boxels, a local Chen-2021
interface with ``bulk_coupling: constituent_degradation`` and AT1 bulk damage. The bulk phase
solve is the route's own bounded FISTA (tisolvers ``FISTASolver``), not ``phi_solver``.

The independent check re-assembles the bulk residual on the host with
``CompositeBulkPFOperator.bulk_residual`` (NumPy closure, not the device kernels the route
certifies with) at the committed damage and the committed drive, and takes its natural map.
"""

from __future__ import annotations

import itertools
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from composite_boxel_decks import combo_params_payload
from pydantic import ValidationError

from nw_capabilities.experimental import ExperimentalOptionWarning
from ticonstit.PFF.UniPF_Frac import degradation_host
from tifft.domains.composite_boxel_fields import unravel_flat_indices
from tifft.domains.local_czm_fields import read_local_czm_constituent_degradation
from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager

pytest.importorskip("yaml")

_VOIGT = ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")
E_NU = {0: (100.0, 0.25), 1: (200.0, 0.30), 2: (50.0, 0.20), 3: (150.0, 0.28)}
GC = {0: 1.1e-2, 1: 1.7e-2, 2: 0.9e-2, 3: 1.4e-2}
INTERFACE = {
    "t0n": 5.0,
    "t0t": 5.0,
    "GIc": 10.0,
    "GIIc": 10.0,
    "eta_shape": 0.99,
    "residual": "nonlinear",
    "bulk_coupling": "constituent_degradation",
}


def _pf_model(i: int, drive: str) -> dict[str, Any]:
    params = {
        "model": "canonical",
        "Gc": GC[i],
        "ell": 1.0,
        "xi": 1.0,
        "a1": 2.0,
        "a2": -0.5,
        "kappa": 1e-4,
    }
    if drive == "amor":
        # The matched pair: modal-Amor mechanics (classical Amor on these isotropic phases).
        return {
            "pf_type": "modal_amor",
            "mechanical_degradation": "modal_amor",
            "combo_scalar_fallback": True,
            "params": params,
        }
    return {"pf_type": "spall", "params": params}


def _deck(
    out: Path, *, eps_xx: float = 1.5e-2, n_steps: int = 3, drive: str = "amor"
) -> dict[str, Any]:
    return {
        "name": "composite_bulk_pf",
        "allow_experimental": True,
        "grid": {"dims": [3, 2, 2], "spacing": 1.0},
        "physics": {
            "mechanics": {"formulation": "small_strain"},
            "damage": {"enabled": True, "model": "phase_field", "coupling": "staggered"},
        },
        "materials": [
            {
                "id": i,
                "type": "Elastic",
                "Elastic": {"E": E_NU[i][0], "nu": E_NU[i][1], "rho": 1.0},
                "PF_model": _pf_model(i, drive),
            }
            for i in range(4)
        ],
        "microstructure": combo_params_payload("planar_x"),
        "loading": {
            "control": "strain",
            "components": [
                {
                    "field": f,
                    "value": (
                        {
                            "type": "ramp",
                            "start": 0.0,
                            "end": eps_xx,
                            "t_start": 0.0,
                            "t_end": float(n_steps),
                        }
                        if f == "eps_xx"
                        else 0.0
                    ),
                }
                for f in _VOIGT
            ],
        },
        "solver": {
            "time": {"total": float(n_steps), "n_steps": n_steps, "dt": 1.0},
            "fft": {"backend": "pytorch"},
            "mechanical": {"linear_solver": "cg", "rtol": 1e-10},
            "damage": {"phi_solver": {"type": "fista"}},
        },
        "composite_boxel": {"interface": INTERFACE, "bulk_pf": {"drive": drive}},
        "output": {"directory": str(out), "format": "npz", "fields": ["stress", "damage"]},
    }


def _manager(deck: dict) -> UnifiedSimManager:
    return UnifiedSimManager(config=SimConfig.model_validate(deck))


def _host_natural_map(route, d: np.ndarray, lower: np.ndarray, slot=None) -> np.ndarray:
    drive = (route.slot_candidate if slot is None else slot).to_numpy()
    residual = route.operator.bulk_residual(d, drive)
    s_b = route.closure.residual_scale()
    return d - np.clip(d - residual / s_b, lower, 1.0)


def test_bulk_route_certifies_each_step_and_the_host_residual_agrees(tmp_path: Path) -> None:
    manager = _manager(_deck(tmp_path / "out"))
    route = manager.composite_bulk_pf
    assert route is not None
    lowers = [route.d_accepted.copy()]
    results = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalOptionWarning)
        for res in manager.strategy.execute():
            results.append(res)
            lowers.append(route.d_accepted.copy())
    assert len(results) == 3
    for res in results:
        pff = res.diagnostics["pff"]
        assert pff["stagger_converged"] and pff["passes"][-1]["passed"]
    # irreversibility: every committed field is at least its predecessor
    for before, after in itertools.pairwise(lowers):
        assert np.all(after >= before - 1e-15)
    d = lowers[-1]
    assert float(d.max()) > 1e-2, "the deck must damage"
    natural = _host_natural_map(route, d, lowers[-2])
    gate = route.config
    assert float(np.max(np.abs(natural))) <= 1.01 * gate.natural_map_max
    assert float(np.sqrt(np.mean(natural**2))) <= 1.01 * gate.natural_map_rms
    # the output damage covers every voxel, pair boxels included ...
    bridge = manager._bridge
    assert np.array_equal(np.asarray(results[-1].fields["damage"].to_numpy()), d)
    # ... and g_a(d) on each constituent of every pair record
    profiles = {int(p.phase_id): p for p in route.closure.profiles}
    for domain in bridge.local_czm_domains():
        local = domain.local_czm
        idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
        i, j, k = unravel_flat_indices(idx, route.dims)
        g_y, g_m = read_local_czm_constituent_degradation(local)
        for phase, got in ((int(local.yarn_phase_id), g_y), (int(local.matrix_phase_id), g_m)):
            p = profiles[phase]
            want = degradation_host(d[i, j, k], p.kappa, p.m, p.a1, p.a2, p.a3)
            np.testing.assert_allclose(np.asarray(got)[: idx.size], want, rtol=0, atol=1e-14)


def test_bulk_route_run_writes_the_manifest(tmp_path: Path) -> None:
    out = tmp_path / "out"
    manager = _manager(_deck(out, n_steps=1, eps_xx=5e-3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalOptionWarning)
        results = manager.run()
    assert results[0].diagnostics["pff"]["route"] == "composite_bulk_pf_picard"
    manifest = json.loads((out / "manifest.json").read_text())
    record = manifest["composite_bulk_pf"]
    assert record["steps"] == 1 and record["drive"] == "amor"
    assert len(record["profiles"]) == 4
    assert "composite_boxel.bulk_pf" in json.dumps(manifest["experimental_options"])


def test_bulk_route_refusals(tmp_path: Path) -> None:
    deck = _deck(tmp_path / "x")
    deck["allow_experimental"] = False
    with pytest.raises(ValidationError, match="allow_experimental"):
        SimConfig.model_validate(deck)
    deck = _deck(tmp_path / "x")
    deck["composite_boxel"]["interface"] = {**INTERFACE, "bulk_coupling": "none"}
    with pytest.raises(ValidationError, match="constituent_degradation"):
        SimConfig.model_validate(deck)
    deck = _deck(tmp_path / "x")
    deck["composite_boxel"]["bulk_pf"]["drive"] = "vol_plus"
    with pytest.raises(ValidationError, match="vol_plus' is refused"):
        SimConfig.model_validate(deck)
    deck = _deck(tmp_path / "x")
    for material in deck["materials"]:
        material["PF_model"] = _pf_model(int(material["id"]), "spall")
    with pytest.raises(ValidationError, match="modal_amor"):
        SimConfig.model_validate(deck)
    deck = _deck(tmp_path / "x")
    deck["solver"]["damage"]["kkt_tol"] = 1e-4
    with pytest.raises(ValidationError, match="kkt_tol"):
        SimConfig.model_validate(deck)
    deck = _deck(tmp_path / "x")
    deck["composite_boxel"]["bulk_pf"].update(coupling="schur", anderson={})
    with pytest.raises(ValidationError, match="Picard passes only"):
        SimConfig.model_validate(deck)
    deck = _deck(tmp_path / "x")
    deck["composite_boxel"]["bulk_pf"]["newton"] = {"trust_radius": 0.1}
    with pytest.raises(ValidationError, match="applies to schur/monolithic"):
        SimConfig.model_validate(deck)
    deck = _deck(tmp_path / "x")
    deck["physics"]["damage"]["enabled"] = False
    deck["physics"]["damage"]["model"] = "none"
    deck["solver"].pop("damage")
    with pytest.raises(ValidationError, match="bulk_pf requires"):
        SimConfig.model_validate(deck)


def test_cap_bounds_bulk_damage_where_the_interface_failed(tmp_path: Path) -> None:
    from tifft.Sim_managers.wiring.pf_czm_coupling import CapPolicy, build_cap_bounds

    k_cap = 0.5
    deck = _deck(tmp_path / "out")
    # A weak, brittle interface so z crosses k_cap within the schedule.
    deck["composite_boxel"]["interface"] = {
        **INTERFACE,
        "t0n": 0.3,
        "t0t": 0.3,
        "GIc": 1e-3,
        "GIIc": 1e-3,
    }
    deck["composite_boxel"]["cap"] = {"enabled": True, "k_cap": k_cap}
    manager = _manager(deck)
    route = manager.composite_bulk_pf
    lowers = [route.d_accepted.copy()]
    results = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalOptionWarning)
        for res in manager.strategy.execute():
            results.append(res)
            lowers.append(route.d_accepted.copy())
    last = results[-1].diagnostics["pff"]["passes"][-1]
    assert last["passed"] and last["bounds_stable"]
    assert last["cap"]["n_cap_active"] > 0, "the interface must fail somewhere"
    z = route.z_lattice()
    capped = route.pair_mask & (z > k_cap)
    d = lowers[-1]
    assert capped.any()
    assert float(d[capped].max()) <= k_cap
    # z is never capped
    assert float(z[capped].min()) > k_cap
    # the committed state is a bounded stationary point of the capped problem (host residual)
    bounds = build_cap_bounds(lowers[-2], z, route.pair_mask, CapPolicy(k_cap=k_cap))
    drive = route.slot_candidate.to_numpy()
    residual = route.operator.bulk_residual(d, drive)
    natural = d - np.clip(d - residual / route.closure.residual_scale(), bounds.lower, bounds.upper)
    assert float(np.max(np.abs(natural))) <= 1.01 * route.config.natural_map_max
    manifest_cap = route.summary()["cap"]
    assert manifest_cap == {"k_cap": k_cap, "scope": "composite"}


def _run_steps(manager):
    route = manager.composite_bulk_pf
    lowers = [route.d_accepted.copy()]
    results = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalOptionWarning)
        for res in manager.strategy.execute():
            results.append(res)
            lowers.append(route.d_accepted.copy())
    return route, lowers, results


def test_anderson_trials_reach_the_same_certified_state(tmp_path: Path) -> None:
    plain = _deck(tmp_path / "plain", drive="amor")
    _, lowers_p, _ = _run_steps(_manager(plain))
    accel = _deck(tmp_path / "aa", drive="amor")
    accel["composite_boxel"]["bulk_pf"]["anderson"] = {"depth": 3}
    route_a, lowers_a, results = _run_steps(_manager(accel))
    for res in results:
        assert res.diagnostics["pff"]["stagger_converged"]
    counts = route_a.summary()["anderson"]
    assert counts["trials"] > 0 and counts["retained"] > 0
    assert route_a.drive_kinds == {0: "amor", 1: "amor", 2: "amor", 3: "amor"}
    d_a, d_p = lowers_a[-1], lowers_p[-1]
    assert float(d_p.max()) > 1e-2
    # Both runs certify the same gates; their states agree to the gate's resolution.
    assert float(np.max(np.abs(d_a - d_p))) < 1e-3
    natural = _host_natural_map(route_a, d_a, lowers_a[-2])
    assert float(np.max(np.abs(natural))) <= 1.01 * route_a.config.natural_map_max


def test_anderson_with_the_cap_resets_its_window_on_a_cap_regime_change(tmp_path: Path) -> None:
    # A moderate interface: during step 1 its candidate damage z rises past k_cap and then
    # falls back below it as the bulk damage unloads it, so the cap active set changes
    # between passes and the Anderson window must be reset. With one law on both sides the
    # release comes on the pass where the interface branch changes too, which is logged as a
    # branch reset (the branch check comes first); the reason alone is pinned by the direct
    # tests below.
    k_cap = 0.6
    deck = _deck(tmp_path / "out", drive="amor")
    deck["composite_boxel"]["interface"] = {
        **INTERFACE,
        "t0n": 1.0,
        "t0t": 1.0,
        "GIc": 0.1,
        "GIIc": 0.1,
    }
    deck["solver"]["mechanical"]["newton_maxiter"] = 30
    deck["composite_boxel"]["cap"] = {"enabled": True, "k_cap": k_cap}
    deck["composite_boxel"]["bulk_pf"]["anderson"] = {"depth": 3}
    route, lowers, results = _run_steps(_manager(deck))
    passes = [p for r in results for p in r.diagnostics["pff"]["passes"]]
    regime_changes = [p for p in passes if not p["bounds_stable"] and "anderson" in p]
    assert regime_changes, "the cap active set must change between two passes"
    for p in regime_changes:
        assert p["anderson"]["history_action"] in (
            "reset:cap_regime_transition",
            "reset:branch_transition",
        )
        assert p["anderson"]["history_count"] == 0
    assert any(p["cap"]["n_cap_active"] > 0 for p in passes)
    for res in results:
        pff = res.diagnostics["pff"]
        last = pff["passes"][-1]
        if pff["committed_by"] == "ordinary":
            assert last["passed"] and last["bounds_stable"]
        else:
            assert last["anderson"]["committed"]
    slot = (
        route.anderson.slot_trial
        if results[-1].diagnostics["pff"]["committed_by"] == "anderson"
        else route.slot_candidate
    )
    natural = _host_natural_map_capped(route, lowers[-1], lowers[-2], k_cap, slot)
    assert float(np.max(np.abs(natural))) <= 1.01 * route.config.natural_map_max


def _host_natural_map_capped(route, d, d_prev, k_cap, slot):
    from tifft.Sim_managers.wiring.pf_czm_coupling import CapPolicy, build_cap_bounds

    bounds = build_cap_bounds(d_prev, route.z_lattice(), route.pair_mask, CapPolicy(k_cap=k_cap))
    residual = route.operator.bulk_residual(d, slot.to_numpy())
    return d - np.clip(d - residual / route.closure.residual_scale(), bounds.lower, bounds.upper)


@pytest.mark.parametrize("coupling", ["schur", "monolithic"])
def test_coupled_newton_reaches_the_picard_state(tmp_path: Path, coupling: str) -> None:
    # Pre-peak steps only: past the peak the unpreconditioned Newton direction blows up and the
    # line search stalls (documented limitation), so the schedule stops at eps_xx 7.5e-3.
    kw = {"drive": "amor", "eps_xx": 7.5e-3, "n_steps": 5}
    _, lowers_p, _ = _run_steps(_manager(_deck(tmp_path / "picard", **kw)))
    deck = _deck(tmp_path / coupling, **kw)
    deck["composite_boxel"]["bulk_pf"]["coupling"] = coupling
    route, lowers, results = _run_steps(_manager(deck))
    summary = route.summary()
    for res in results:
        pff = res.diagnostics["pff"]
        assert pff["route"] == f"composite_bulk_pf_{coupling}"
        assert pff["passes"][-1]["passed"]
    assert summary["newton"]["newton_steps"] > 0
    d = lowers[-1]
    assert float(d.max()) > 1e-2
    assert float(np.max(np.abs(d - lowers_p[-1]))) < 1e-3
    natural = _host_natural_map(route, d, lowers[-2], slot=route.coupled.slot_trial)
    assert float(np.max(np.abs(natural))) <= 1.01 * route.config.natural_map_max


def test_fiber_modal_family_runs_on_the_monolithic_route(tmp_path: Path) -> None:
    # Below the fiber strength: the AT1 threshold H_c = 3 G_F / (16 (1 - kappa) ell_F) is not
    # reached (max s / X_t < 1), so phi_F must stay exactly 0 while the tow's pure voxels run
    # the fiber-modal law and the bulk d there takes the open-complement drive.
    deck = _deck(tmp_path / "out", drive="amor", eps_xx=7.5e-3, n_steps=5)
    bulk = deck["composite_boxel"]["bulk_pf"]
    bulk["coupling"] = "monolithic"
    family = {
        "material_id": 1,
        "axis": "x",
        "X_t": 1.0,
        "G_F": 0.1,
        "isolated_voxels": "local_only",
    }
    bulk["fiber_modal"] = {"families": [family]}
    manager = _manager(deck)
    route, lowers, results = _run_steps(manager)
    assert route.drive_kinds[1] == "modal_amor_axial"
    assert manager._bridge.sim_data.materials[1].fiber_modal is route.fiber.families[0].law
    for res in results:
        pff = res.diagnostics["pff"]
        assert pff["passes"][-1]["passed"]
        fiber = pff["fiber"]["fiber_1"]
        assert fiber["max_s_over_X_t"] < 1.0 and fiber["phi_max"] == 0.0
    assert fiber["max_s_over_X_t"] > 0.5, "the load must reach the fiber"
    assert float(lowers[-1].max()) > 1e-2
    assert np.array_equal(route.fiber.families[0].accepted, np.zeros(4))


def test_fiber_modal_needs_the_monolithic_amor_route(tmp_path: Path) -> None:
    deck = _deck(tmp_path / "x", drive="amor")
    family = {"material_id": 1, "axis": "x", "X_t": 1.0, "G_F": 0.1}
    deck["composite_boxel"]["bulk_pf"]["fiber_modal"] = {"families": [family]}
    with pytest.raises(ValidationError, match="coupling='monolithic'"):
        SimConfig.model_validate(deck)


class _ListWindow:
    """An Anderson window kept as a list of observed pairs."""

    def __init__(self, n: int) -> None:
        self.pairs = [(np.zeros(2), np.zeros(2)) for _ in range(n)]

    def ops(self):
        from types import SimpleNamespace

        from tifft.Sim_managers.strategies.chen21_anderson import AndersonMixerOps

        def _unexpected(*_args):
            raise AssertionError("no trial is reached in these passes")

        return AndersonMixerOps(
            observe=lambda d_k, d_p: self.pairs.append((d_k, d_p)),
            # an unusable proposal keeps P without a trial
            propose=lambda: SimpleNamespace(usable=False, reason="unusable"),
            read_candidate=_unexpected,
            accept=_unexpected,
            discard_latest_observation=_unexpected,
            reset=self.pairs.clear,
            history_count=lambda: len(self.pairs),
        )


def _pass_with(*, z_before, z_after, branch_before: str, branch_after: str):
    """One ordinary pass whose cap bounds go from ``z_before`` to ``z_after`` (one pair voxel,
    k_cap = 0.6) and whose branch signature goes from ``branch_before`` to ``branch_after``."""
    from tifft.Sim_managers.strategies.chen21_anderson import (
        CandidateEvaluation,
        cap_signature_from_bounds,
        run_ordinary_pass_with_optional_acceleration,
    )
    from tifft.Sim_managers.wiring.composite_bulk_pf_route import _same_bounds
    from tifft.Sim_managers.wiring.pf_czm_coupling import CapPolicy, build_cap_bounds

    pair = np.array([True, False])
    d = np.zeros(2)
    policy = CapPolicy(k_cap=0.6)
    before = build_cap_bounds(d, np.asarray(z_before, float), pair, policy)
    after = build_cap_bounds(d, np.asarray(z_after, float), pair, policy)
    p_eval = CandidateEvaluation(
        candidate_id="P",
        d=d,
        drive=np.zeros(2),
        bounds=after,
        natural_map={"max": 1.0, "rms": 1.0},
        certificate={"mechanical": {"normalized_residual": 1.0}, "interface": {"passed": True}},
        mechanics_converged=True,
        install_diagnostics={},
        mechanics_diagnostics={},
        branch_signature=branch_after,
        cap_signature=cap_signature_from_bounds(after),
        checkpoint=None,
    )
    window = _ListWindow(2)
    outcome = run_ordinary_pass_with_optional_acceleration(
        None,
        window.ops(),
        enabled=True,
        d_k=d,
        d_P=d,
        P_eval=p_eval,
        phase_subproblem_converged=True,
        bounds_stable=_same_bounds(after, before),
        evaluation_seed=None,
        physical_anchor=None,
        target=0.0,
        candidate_id="P",
        physical_gate=lambda _ev: False,
        previous_branch=branch_before,
    )
    return outcome, window, before, after


def test_a_cap_regime_change_alone_resets_the_window_as_a_cap_regime_transition():
    # z of the pair voxel crosses k_cap = 0.6: the cap releases, the branch is unchanged
    outcome, window, before, after = _pass_with(
        z_before=[0.7, 0.0], z_after=[0.5, 0.0], branch_before="b0", branch_after="b0"
    )
    assert (before.n_active, after.n_active) == (1, 0)
    assert outcome.history_action == "reset:cap_regime_transition"
    assert outcome.eligibility_reason == "cap_regime_unstable"
    assert window.pairs == [] and outcome.history_count == 0
    assert not outcome.aa_attempted and outcome.retained == "P"


def test_a_cap_and_branch_change_in_one_pass_reset_the_window_as_a_branch_transition():
    # the branch check comes first, so a simultaneous cap release is logged as a branch reset
    outcome, window, before, after = _pass_with(
        z_before=[0.7, 0.0], z_after=[0.5, 0.0], branch_before="b0", branch_after="b1"
    )
    assert (before.n_active, after.n_active) == (1, 0)
    assert outcome.history_action == "reset:branch_transition"
    assert outcome.reason == "branch_transition"
    assert window.pairs == [] and outcome.history_count == 0


def test_a_stable_cap_and_branch_keep_the_window():
    outcome, window, _before, _after = _pass_with(
        z_before=[0.7, 0.0], z_after=[0.8, 0.0], branch_before="b0", branch_after="b0"
    )
    assert outcome.history_action == "observe"
    assert len(window.pairs) == 3
