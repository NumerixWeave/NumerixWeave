"""Composite boxels from body labels: interfaces between touching plies of one material.

The geometry is tiprpo's format version 2: an image of body (ply) ids and the phase of each
body. Two touching bodies of phase ``p`` meet at a same-phase pair element (pair code ``k`` of the
file's pair table, region ``n_phases + 1 + k``);
an interface takes the card of its body pair, else of its phase pair (``[p, p]`` included), else
the default. Pair elements of one material pair and one card share an integrator.

Closed forms (uniaxial strain along the stacking axis x, rollers on the lateral faces): every
ply carries the same axial stress ``sigma`` with ``eps = sigma / M``, ``M = C_xxxx`` of the ply in
the global frame, and each cut plane adds its normal separation ``s`` to the end displacement,
``U = sigma Phi + sum s``, ``Phi = sum h / M`` over the column. An elastic plane has
``s = sigma / K``; the plane that peaks follows the linear envelope
``sigma = t0 (sc - s) / (sc - s0)`` (``K = t0^2 / (2 (1 - eta) Gc)``, ``s0 = t0 / K``,
``sc = 2 Gc / t0``).
"""

import glob
import shutil
from pathlib import Path

import numpy as np
import pytest
from _helpers.composite_boxel_column import (
    WEAK,
    H,
    column_labels,
    composite_deck,
    stack_labels,
    uniaxial_strain_bcs,
    write_specimen,
)

pytest.importorskip("torch")

from tifem.Sim_managers.config.schema import SimConfig

E_PLY = 70.0e9
MID = {"t0n": 45.0e6, "t0t": 45.0e6, "GIc": 200.0, "GIIc": 200.0, "eta_shape": 0.99}
STRONG = {"t0n": 60.0e6, "t0t": 60.0e6, "GIc": 300.0, "GIIc": 300.0, "eta_shape": 0.99}


def _law(card):
    t0, G, eta = card["t0n"], card["GIc"], card["eta_shape"]
    K = t0**2 / (2.0 * (1.0 - eta) * G)
    return K, t0 / K, 2.0 * G / t0


def _manager(cfg):
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**cfg))


def _steps(out_dir):
    for step in sorted(glob.glob(str(Path(out_dir) / "step_*"))):
        yield Path(step).name, {p.stem: np.load(p) for p in Path(step).glob("*.npy")}


def _one_phase_deck(root, **kwargs):
    """Deck with the single isotropic card of phase 0 (every body is phase 0)."""
    return composite_deck(root, phases=(0,), moduli={0: E_PLY}, **kwargs)


# --------------------------------------------------------------------------- like plies


def test_like_plies_from_body_labels_match_the_alternating_label_deck(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """[0/0] as two bodies of phase 0 vs as phases 0 and 1 with identical cards.

    Same element geometry, same stiffness on both sides, same card: the two decks are the same
    problem and give the same outputs bit for bit (displacement, stress, interface damage at
    every step); the body deck peaks at the card strength and dissipates ``Gc`` at full
    separation.
    """
    _K, s0, sc = _law(WEAK)
    t0 = WEAK["t0n"]
    Phi = 6.0 * H / E_PLY
    table = [[0.0, 0.0], [0.25, t0 * Phi + s0], [0.75, sc], [1.0, 8.0e-6]]
    bcs = uniaxial_strain_bcs({"type": "tabular", "table": table})
    fields = ("displacement", "stress", "interface_z", "interface_body_plus")

    bodies_dir, phases_dir = tmp_path / "bodies", tmp_path / "phases"
    _mesh, geom = write_specimen(bodies_dir, column_labels(6, 2.75), body_phase=[0, 0])
    assert int(geom.mat_id[2]) == 2  # one phase: the pair (0, 0) is code 0, region 1 + 1 + 0
    manager = _manager(_one_phase_deck(bodies_dir, dirichlet=bcs, n_steps=20, output_fields=fields))
    manager.run()
    (pair,) = manager.strategy._mech_op.composite_integrators
    assert (pair.binding.plus_phase, pair.binding.minus_phase) == (0, 0)
    assert pair.binding.body_pairs == ((0, 1),)
    assert pair.binding.region == 2
    write_specimen(phases_dir, column_labels(6, 2.75))
    _manager(
        composite_deck(
            phases_dir,
            moduli={0: E_PLY, 1: E_PLY},
            dirichlet=bcs,
            n_steps=20,
            output_fields=fields[:3],
        )
    ).run()

    worst, U, sigma = 0.0, [0.0], [0.0]
    for (_name, body), (_, phase) in zip(
        _steps(bodies_dir / "out"), _steps(phases_dir / "out"), strict=True
    ):
        for key in fields[:3]:
            scale = max(np.abs(phase[key]).max(), 1e-300)
            worst = max(worst, np.abs(body[key] - phase[key]).max() / scale)
        np.testing.assert_array_equal(body["interface_body_plus"][2], 0)
        np.testing.assert_array_equal(np.delete(body["interface_body_plus"], 2, axis=0), -1)
        U.append(float(body["displacement"][:, 0].max()))
        sigma.append(float(body["stress"][5, :, 0].mean()))
    assert worst == 0.0, worst
    U, sigma = np.asarray(U), np.asarray(sigma)
    assert float(sigma.max()) == pytest.approx(t0, rel=1.0e-9)
    work = float(np.sum(0.5 * (sigma[1:] + sigma[:-1]) * np.diff(U)))
    assert work == pytest.approx(WEAK["GIc"], rel=1.0e-9), work


# --------------------------------------------------------------------------- mixed laminate


def _ti_voigt():
    E1, E2, nu12, nu23, G12 = 150.0e9, 20.0e9, 0.3, 0.4, 5.0e9
    S = np.zeros((6, 6))
    S[0, 0], S[1, 1], S[2, 2] = 1 / E1, 1 / E2, 1 / E2
    S[0, 1] = S[1, 0] = S[0, 2] = S[2, 0] = -nu12 / E1
    S[1, 2] = S[2, 1] = -nu23 / E2
    S[3, 3] = S[4, 4] = 1 / G12
    S[5, 5] = 2 * (1 + nu23) / E2
    return np.linalg.inv(S)  # Pattern-1, fibre along material axis 1


#: Fibre of phase 0 along global y (z-rotation), of phase 1 along global z (y-rotation).
FIBRE_Y = {"input_form": "euler_xyz", "ax": 0.0, "ay": 0.0, "az": float(np.pi / 2)}
FIBRE_Z = {"input_form": "euler_xyz", "ax": 0.0, "ay": float(np.pi / 2), "az": 0.0}
CARD_A = dict(WEAK, GIc=300.0, GIIc=300.0)  # bodies [0, 1]: the weakest, it peaks
CARD_B = MID  # phase pair [0, 1]: bodies [1, 2]
CARD_C = STRONG  # default: bodies [2, 3], a [1, 1] same-phase interface


def _laminate(root, table, n_steps, interface):
    """[0/0/90/90]: bodies 0..3 of phases (0, 0, 1, 1), each two elements thick, shifted by
    half an element so each boundary cuts an element at c = 1/2 (elements 2, 4, 6)."""
    write_specimen(root, stack_labels(8, (0.0, 2.5, 4.5, 6.5)), body_phase=[0, 0, 1, 1])
    C6 = _ti_voigt()
    cfg = composite_deck(
        root,
        moduli={0: 1.0, 1: 1.0},
        nu=0.25,
        dirichlet=uniaxial_strain_bcs({"type": "tabular", "table": table}),
        n_steps=n_steps,
        output_fields=(
            "displacement",
            "stress",
            "interface_z",
            "interface_s",
            "interface_body_plus",
            "interface_body_minus",
        ),
    )
    cfg["composite_boxel"]["interface"] = interface
    for card, fibre in zip(cfg["materials"], (FIBRE_Y, FIBRE_Z), strict=True):
        card["Elastic"] = {"model": "anisotropic", "C_voigt": C6.tolist(), "rho": 1000.0}
        card["orientation"] = {"palette": [fibre]}
    return cfg, C6


def test_a_mixed_laminate_takes_a_card_per_interface_and_one_integrator_per_card(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """[0/0/90/90] with a body-pair card, a phase-pair card and the default.

    Both fibre directions lie in the ply plane, so every ply has ``C_xxxx = C^mat_2222`` and
    ``Phi = 8 h / C^mat_2222``. Interface A (bodies 0|1) peaks at its strength at a step end and
    then softens on its envelope with ``U = sigma (Phi + 1/K_B + 1/K_C) + s_A``; B (bodies 1|2,
    phases 0|1) and C (bodies 2|3, phase 1 twice) stay elastic, each at ``s = sigma / K`` of its
    own card. The lateral stress tells the plies apart: ``sigma_yy = C^mat_1122 / C^mat_2222
    sigma`` in the fibre-y plies and ``C^mat_2233 / C^mat_2222 sigma`` in the fibre-z plies.
    """
    K_A, s0_A, sc_A = _law(CARD_A)
    K_B, _s0, _sc = _law(CARD_B)
    K_C, _s0, _sc = _law(CARD_C)
    t0 = CARD_A["t0n"]
    C6 = _ti_voigt()
    Phi = 8.0 * H / C6[1, 1]
    Phi_eff = Phi + 1.0 / K_B + 1.0 / K_C
    assert Phi_eff < (sc_A - s0_A) / t0  # no snap-back
    U_peak = t0 * (Phi_eff + 1.0 / K_A)
    interface = [
        dict(CARD_A, bodies=[1, 0]),
        dict(CARD_B, pair=[0, 1]),
        dict(CARD_C, pair="default"),
    ]
    cfg, C6 = _laminate(tmp_path, [[0.0, 0.0], [0.5, U_peak], [1.0, 1.5 * U_peak]], 4, interface)
    manager = _manager(cfg)
    manager.run()

    op = manager.strategy._mech_op
    groups = {i.binding.body_pairs: i for i in op.composite_integrators}
    assert sorted(groups) == [((0, 1),), ((1, 2),), ((2, 3),)]
    params = {pairs: integrator.params for pairs, integrator in groups.items()}
    assert params[((0, 1),)].t0n == CARD_A["t0n"] and params[((0, 1),)].GIc == CARD_A["GIc"]
    assert params[((1, 2),)].t0n == CARD_B["t0n"]
    assert params[((2, 3),)].t0n == CARD_C["t0n"]
    regions = {pairs: integrator.binding.region for pairs, integrator in groups.items()}
    # Two phases, pair table (0, 0), (0, 1), (1, 1): regions 3, 4, 5.
    assert regions == {((0, 1),): 3, ((1, 2),): 4, ((2, 3),): 5}
    flags = [name for name in op.trial_state_fields() if name.startswith("composite_local")]
    assert sorted(flags) == [
        "composite_local_failure_pair_0_0",
        "composite_local_failure_pair_0_1",
        "composite_local_failure_pair_1_1",
    ]

    steps = list(_steps(tmp_path / "out"))
    assert len(steps) == 4
    s_A, z_A = 0.0, 0.0
    for k, (_name, out) in enumerate(steps, start=1):
        U = float(out["displacement"][:, 0].max())
        if U_peak * (1 + 1e-12) >= U:
            sigma = U / (Phi_eff + 1.0 / K_A)
            s_A, z_A = sigma / K_A, 0.0
        else:
            s_A = (U - Phi_eff * t0 * sc_A / (sc_A - s0_A)) / (1.0 - Phi_eff * t0 / (sc_A - s0_A))
            sigma = t0 * (sc_A - s_A) / (sc_A - s0_A)
            q = s_A / s0_A
            z_A = (q - 1.0) / (CARD_A["eta_shape"] * q)
        stress = out["stress"]
        np.testing.assert_allclose(stress[..., 0], sigma, rtol=0, atol=1e-9 * t0)
        if k == 2:  # the peak, a step end
            assert float(stress[..., 0].max()) == pytest.approx(t0, rel=1e-9)
        np.testing.assert_allclose(out["interface_s"][2, :, 0], s_A, rtol=1e-9)
        np.testing.assert_allclose(out["interface_z"][2], z_A, rtol=1e-9, atol=1e-14)
        np.testing.assert_allclose(out["interface_s"][4, :, 0], sigma / K_B, rtol=1e-9)
        np.testing.assert_allclose(out["interface_s"][6, :, 0], sigma / K_C, rtol=1e-9)
        np.testing.assert_array_equal(out["interface_z"][[4, 6]], 0.0)
        for e in (0, 1, 3):  # fibre along y
            np.testing.assert_allclose(
                stress[e, :, 1], C6[0, 1] / C6[1, 1] * sigma, rtol=0, atol=1e-9 * t0
            )
        for e in (5, 7):  # fibre along z
            np.testing.assert_allclose(
                stress[e, :, 1], C6[1, 2] / C6[1, 1] * sigma, rtol=0, atol=1e-9 * t0
            )
    assert z_A > 0.0  # the last step is on the softening branch
    last = steps[-1][1]
    np.testing.assert_array_equal(last["interface_body_plus"][[2, 4, 6], 0], [0, 1, 2])
    np.testing.assert_array_equal(last["interface_body_minus"][[2, 4, 6], 0], [1, 2, 3])


# --------------------------------------------------------------------------- refusals


def _three_like_plies(root):
    """[0/0/0]: bodies 0, 1, 2 of phase 0; boundaries in elements 2 (c = 3/4) and 4 (c = 1/2)."""
    write_specimen(root, stack_labels(6, (0.0, 2.75, 4.5)), body_phase=[0, 0, 0])


def test_a_listed_body_pair_absent_from_the_geometry_is_refused_at_build(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    _three_like_plies(tmp_path)
    cfg = _one_phase_deck(tmp_path, dirichlet=uniaxial_strain_bcs(0.0))
    cfg["composite_boxel"]["interface"] = [
        dict(WEAK, bodies=[0, 1]),
        dict(MID, bodies=[2, 0]),
        dict(STRONG, pair="default"),
    ]
    with pytest.raises(
        RuntimeError,
        match=r"lists body pair\(s\) \[\[0, 2\]\] that no pair element of the geometry joins "
        r"\(body pairs present: \[\[0, 1\], \[1, 2\]\]\)",
    ):
        _manager(cfg)


def test_body_cards_need_a_body_labelled_geometry(tmp_path, fresh_taichi_cpu_runtime_per_test):
    write_specimen(tmp_path, column_labels(6, 2.75))
    cfg = composite_deck(tmp_path, dirichlet=uniaxial_strain_bcs(0.0))
    cfg["composite_boxel"]["interface"] = [dict(WEAK, bodies=[0, 1]), dict(MID, pair="default")]
    with pytest.raises(RuntimeError, match="no body labels \\(format version 1\\)"):
        _manager(cfg)


def test_an_interface_without_card_is_named_by_its_bodies(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    _three_like_plies(tmp_path)
    cfg = _one_phase_deck(tmp_path, dirichlet=uniaxial_strain_bcs(0.0))
    cfg["composite_boxel"]["interface"] = [dict(WEAK, bodies=[0, 1])]
    with pytest.raises(
        RuntimeError, match=r"no card for body pair \[1, 2\] \(phase pair \[0, 0\]\)"
    ):
        _manager(cfg)


def test_a_local_failure_names_the_body_pair(
    tmp_path, fresh_taichi_cpu_runtime_per_test, monkeypatch
):
    """The surface-jump Newton capped at one iteration fails on the softening plane only."""
    import tifem.FE_integrators.FE_integrator_Disp_CompositeBoxel as integrator_module

    real_solver = integrator_module.LocalCZMDeviceSolver
    monkeypatch.setattr(
        integrator_module,
        "LocalCZMDeviceSolver",
        lambda *args, **kwargs: real_solver(*args, max_iter=1, **kwargs),
    )
    _three_like_plies(tmp_path)
    cfg = _one_phase_deck(tmp_path, dirichlet=uniaxial_strain_bcs(4.0e-6))
    cfg["solver"]["time"]["cutback"] = {"enabled": False}
    cfg["composite_boxel"]["interface"] = [
        dict(WEAK, bodies=[0, 1]),
        dict(STRONG, pair=[0, 0]),
    ]
    with pytest.raises(RuntimeError, match=r"pair region 2 between body pair\(s\) \[0, 1\]"):
        _manager(cfg).run()


# --------------------------------------------------------------------------- restart

N_STEPS = 8
RESTART_STEP = 4


def _restart_deck(root, out, restart, *, weak=WEAK):
    cfg = _one_phase_deck(
        root,
        nu=0.25,
        dirichlet=uniaxial_strain_bcs(
            {
                "type": "tabular",
                "table": [[0.0, 0.0], [0.5, 5.0e-6], [0.75, 2.0e-6], [1.0, 6.0e-6]],
            }
        ),
        n_steps=N_STEPS,
        output_fields=("displacement", "stress", "interface_z", "interface_s"),
    )
    cfg["composite_boxel"]["interface"] = [dict(weak, bodies=[0, 1]), dict(MID, pair=[0, 0])]
    cfg["output"]["directory"] = str(root / out)
    cfg["restart"] = restart
    return cfg


def _outputs(out_dir: Path):
    return {
        step.name: {p.stem: np.load(p) for p in sorted(step.glob("*.npy"))}
        for step in sorted(out_dir.glob("step_*"))
    }


def test_restart_with_body_groups_continues_bitwise_and_names_the_body_pair(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """[0/0/0]: one phase pair (0, 0) split over two cards, so two groups; restart at step 4."""
    _three_like_plies(tmp_path)
    ckpt = tmp_path / "checkpoints"
    full = _manager(
        _restart_deck(
            tmp_path,
            "full",
            {"checkpoint_frequency": 1, "checkpoint_directory": str(ckpt), "keep_last": N_STEPS},
        )
    )
    full.run()
    reference = _outputs(tmp_path / "full")
    z_ckpt = reference[f"step_{RESTART_STEP:08d}"]["interface_z"]
    assert z_ckpt[2].min() > 0.0 and z_ckpt[4].max() == 0.0

    with np.load(ckpt / f"step_{RESTART_STEP:08d}" / "fields.npz") as archive:
        saved = {name: archive[name] for name in archive.files}
    assert saved["composite_interface_pair_0_0_bodies_0_1_z"].min() > 0.0
    assert saved["composite_interface_pair_0_0_bodies_1_2_z"].max() == 0.0
    assert saved["composite_interface_pair_0_0_bodies_0_1_q"].shape == (8, 6)

    restart = {"restart_from": str(ckpt), "restart_step": RESTART_STEP}
    resumed = _manager(_restart_deck(tmp_path, "resumed", dict(restart)))
    resumed.run()
    continued = _outputs(tmp_path / "resumed")
    assert sorted(continued) == [f"step_{s:08d}" for s in range(RESTART_STEP + 1, N_STEPS)]
    for step, arrays in continued.items():
        assert arrays.keys() == reference[step].keys()
        for name, array in arrays.items():
            np.testing.assert_array_equal(array, reference[step][name], err_msg=f"{step} {name}")

    shutil.rmtree(tmp_path / "resumed")
    manager = _manager(_restart_deck(tmp_path, "refused", dict(restart), weak=dict(WEAK, GIc=90.0)))
    with pytest.raises(
        (ValueError, RuntimeError),
        match=r"composite-boxel mismatch: body pair \[0, 1\]: the Chen interface card differs",
    ):
        manager.run()


def test_body_identity_mismatches_are_named():
    from tifem.Sim_managers.strategies._composite_checkpoint import identity_mismatch

    entry = {
        "group": "0_0_bodies_0_1",
        "plus_body": 0,
        "original_element_ids": "a",
        "geometry": "g",
        "chen_card": "c",
    }
    saved = {"pairs": {}, "phases": {}, "bodies": {"0_1": entry, "1_2": dict(entry)}}
    assert identity_mismatch(saved, saved) is None
    moved = {**saved, "bodies": {**saved["bodies"], "1_2": dict(entry, geometry="h")}}
    assert identity_mismatch(saved, moved) == (
        "body pair [1, 2]: the geometry (plus fraction, normal or cut area) differs"
    )
    fewer = {**saved, "bodies": {"0_1": entry}}
    assert identity_mismatch(saved, fewer) == (
        "body pairs differ: checkpoint [[0, 1], [1, 2]], this run [[0, 1]]"
    )
