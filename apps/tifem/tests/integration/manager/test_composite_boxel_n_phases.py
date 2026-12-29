"""Composite boxels with more than four materials: an 8-material, 12-ply laminate.

tiprpo's format version 2 stores the phase count and the pair table of the pairs that occur, so
a body-labelled geometry carries any number of phases (up to ``MAX_PHASES``). Runtime ids follow
from the table: pure phase ``p`` is region ``p``, multiphase ``n_phases``, pair code ``k`` region
``n_phases + 1 + k``. tifem takes one card per phase, pair cards for any phase pair and body
cards, and runs one integrator per pair code and resolved card.

The laminate is [0/45/-45/90/90/R/30/-30/60/60/R/0]: seven transversely isotropic ply
materials (one per fibre angle, the fibre in the y-z plane at the angle from y) and one
isotropic resin R, 8 materials, 12 bodies, 11 interfaces of which two join plies of one material
(90/90 and 60/60). Closed forms (uniaxial strain along the stacking axis x, rollers on the
lateral faces of a one-element cross-section, so only ``eps_xx`` is free): global x is every
ply's material axis 2, so every fibre ply has ``C_xxxx = C^mat_2222`` and ``C_xx yz-shear = 0``;
every interface opens normally with ``s = sigma / K``, and ``U = sigma Phi + sum s`` with
``Phi = sum h / M``. The weakest card peaks and softens on its envelope
``sigma = t0 (sc - s) / (sc - s0)``. The lateral stress of a ply at angle ``theta`` is
``(cos^2 C^mat_1122 + sin^2 C^mat_2233) eps`` along y and ``(sin^2 C^mat_1122 + cos^2
C^mat_2233) eps`` along z (rotation by hand, independent of the route's).
"""

import gc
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
from tiprpo.pre.microstructure.composite_boxel_bundle import KIND_PAIR

#: Fibre angle (degrees from y, in the y-z plane) of ply materials 0..6; material 7 is resin.
ANGLES = (0.0, 45.0, -45.0, 90.0, 30.0, -30.0, 60.0)
RESIN = 7
E_RESIN, NU_RESIN = 3.5e9, 0.35
#: [0/45/-45/90/90/R/30/-30/60/60/R/0]: the material of each body (ply).
BODY_PHASE = (0, 1, 2, 3, 3, RESIN, 4, 5, 6, 6, RESIN, 0)
N_ELEM = 24
#: Body k from x = 2k - 1/2 elements on: every boundary cuts element 2k - 1 at c = 1/2.
BOUNDS = (0.0, *(2.0 * k - 0.5 for k in range(1, 12)))
PAIR_ELEMENTS = tuple(range(1, 22, 2))
#: The 90/90 like-ply interface (bodies 3|4) is the weakest: it peaks and softens.
WEAKEST = (3, 4)
CARD_WEAK = {"t0n": 30.0e6, "t0t": 30.0e6, "GIc": 1500.0, "GIIc": 1500.0, "eta_shape": 0.99}


def _law(card):
    t0, G, eta = card["t0n"], card["GIc"], card["eta_shape"]
    K = t0**2 / (2.0 * (1.0 - eta) * G)
    return K, t0 / K, 2.0 * G / t0


def _ti_voigt():
    E1, E2, nu12, nu23, G12 = 150.0e9, 20.0e9, 0.3, 0.4, 5.0e9
    S = np.zeros((6, 6))
    S[0, 0], S[1, 1], S[2, 2] = 1 / E1, 1 / E2, 1 / E2
    S[0, 1] = S[1, 0] = S[0, 2] = S[2, 0] = -nu12 / E1
    S[1, 2] = S[2, 1] = -nu23 / E2
    S[3, 3] = S[4, 4] = 1 / G12
    S[5, 5] = 2 * (1 + nu23) / E2
    return np.linalg.inv(S)  # fibre along material axis 1


def _fibre(theta_deg):
    """Material axis 1 at ``theta`` from y in the y-z plane, material axis 2 along global x."""
    t = np.radians(theta_deg)
    return {"input_form": "two_vectors", "e1": [0.0, np.cos(t), np.sin(t)], "e2": [1, 0, 0]}


def _cards():
    """One body card per interface: the weakest, then strengths rising with the body pair."""
    cards = []
    for k in range(11):
        bodies = [k, k + 1]
        if tuple(bodies) == WEAKEST:
            cards.append(dict(CARD_WEAK, bodies=bodies[::-1]))
        else:
            t0 = 40.0e6 + 2.0e6 * k
            card = {"t0n": t0, "t0t": t0, "GIc": 1000.0, "GIIc": 1000.0, "eta_shape": 0.99}
            cards.append(dict(card, bodies=bodies))
    return cards


def _manager(cfg):
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**cfg))


def _outputs(out_dir: Path):
    return {
        step.name: {p.stem: np.load(p) for p in sorted(step.glob("*.npy"))}
        for step in sorted(Path(out_dir).glob("step_*"))
    }


def laminate_deck(root, table, n_steps, interface, *, out="out", fields=None):
    """The 8-material deck over the 12-ply specimen written under ``root``."""
    C6 = _ti_voigt()
    cfg = composite_deck(
        root,
        phases=tuple(range(8)),
        moduli=dict.fromkeys(range(8), 1.0),
        dirichlet=uniaxial_strain_bcs({"type": "tabular", "table": table}),
        n_steps=n_steps,
        output_fields=fields
        or (
            "displacement",
            "stress",
            "interface_z",
            "interface_s",
            "interface_body_plus",
            "interface_body_minus",
        ),
    )
    cfg["composite_boxel"]["interface"] = interface
    cfg["output"]["directory"] = str(Path(root) / out)
    for card in cfg["materials"]:
        if card["id"] == RESIN:
            card["Elastic"] = {"E": E_RESIN, "nu": NU_RESIN, "rho": 1000.0}
            continue
        card["Elastic"] = {"model": "anisotropic", "C_voigt": C6.tolist(), "rho": 1000.0}
        card["orientation"] = {"palette": [_fibre(ANGLES[card["id"]])]}
    return cfg


def write_laminate(root):
    return write_specimen(root, stack_labels(N_ELEM, BOUNDS), body_phase=list(BODY_PHASE))


def _closed_form():
    C6 = _ti_voigt()
    M_ply = C6[1, 1]
    lam = E_RESIN * NU_RESIN / ((1 + NU_RESIN) * (1 - 2 * NU_RESIN))
    mu = E_RESIN / (2 * (1 + NU_RESIN))
    M_resin = lam + 2 * mu
    resin_thickness = 2 * 2.0 * H  # two resin plies, two elements each
    Phi = (N_ELEM * H - resin_thickness) / M_ply + resin_thickness / M_resin
    K = {}
    for card in _cards():
        K[tuple(sorted(card["bodies"]))] = _law(card)[0]
    Phi_eff = Phi + sum(1.0 / k for pair, k in K.items() if pair != WEAKEST)
    return C6, M_resin, lam, K, Phi_eff


@pytest.mark.slow  # 11 pair groups and 7 anisotropic phases compile their own kernels
def test_eight_materials_twelve_plies_take_a_card_per_interface(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """Every interface elastic at ``sigma / K`` of its card but the weakest, which peaks at its
    strength at a step end and softens on its envelope; lateral stress per ply angle."""
    _mesh, geom = write_laminate(tmp_path)
    assert geom.n_phases == 8 and geom.n_pair_codes == 11
    np.testing.assert_array_equal(np.flatnonzero(geom.kind == KIND_PAIR), PAIR_ELEMENTS)
    C6, M_resin, lam, K, Phi_eff = _closed_form()
    K_A, s0_A, sc_A = _law(CARD_WEAK)
    t0 = CARD_WEAK["t0n"]
    assert Phi_eff < (sc_A - s0_A) / t0  # no snap-back
    U_peak = t0 * (Phi_eff + 1.0 / K_A)
    cfg = laminate_deck(tmp_path, [[0.0, 0.0], [0.5, U_peak], [1.0, 1.4 * U_peak]], 4, _cards())
    manager = _manager(cfg)
    manager.run()

    op = manager.strategy._mech_op
    integrators = {i.binding.body_pairs: i for i in op.composite_integrators}
    assert sorted(integrators) == [((k, k + 1),) for k in range(11)]
    for (pair,), integrator in integrators.items():
        b = integrator.binding
        assert b.region == geom.pair_region(b.pair_code)
        assert tuple(sorted((b.plus_phase, b.minus_phase))) == tuple(
            sorted((BODY_PHASE[pair[0]], BODY_PHASE[pair[1]]))
        )
        expected = CARD_WEAK["t0n"] if pair == WEAKEST else 40.0e6 + 2.0e6 * pair[0]
        assert integrator.params.t0n == expected
    regions = sorted(i.binding.region for i in op.composite_integrators)
    assert regions == list(range(9, 20))  # n_phases + 1 + code, 11 pair codes

    steps = list(_outputs(tmp_path / "out").items())
    assert len(steps) == 4
    weak_element = PAIR_ELEMENTS[WEAKEST[0]]
    z_A = 0.0
    for k, (_name, out) in enumerate(steps, start=1):
        U = float(out["displacement"][:, 0].max())
        if U_peak * (1 + 1e-12) >= U:
            sigma = U / (Phi_eff + 1.0 / K_A)
            s_A, z_A = sigma / K_A, 0.0
        else:
            s_A = (U - Phi_eff * t0 * sc_A / (sc_A - s0_A)) / (1.0 - Phi_eff * t0 / (sc_A - s0_A))
            sigma = t0 * (sc_A - s_A) / (sc_A - s0_A)
            q = s_A / s0_A
            z_A = (q - 1.0) / (CARD_WEAK["eta_shape"] * q)
        stress = out["stress"]
        np.testing.assert_allclose(stress[..., 0], sigma, rtol=0, atol=1e-9 * t0)
        if k == 2:  # the peak, a step end
            assert float(stress[..., 0].max()) == pytest.approx(t0, rel=1e-9)
        for body, element in enumerate(PAIR_ELEMENTS):
            pair = (body, body + 1)
            # Normal separation: the jump's x component times the normal's (+x or -x).
            s = out["interface_s"][element, :, 0] * geom.normal[element, 0]
            if pair == WEAKEST:
                np.testing.assert_allclose(s, s_A, rtol=1e-9)
                np.testing.assert_allclose(out["interface_z"][element], z_A, rtol=1e-9, atol=1e-14)
            else:
                np.testing.assert_allclose(s, sigma / K[pair], rtol=1e-9)
                np.testing.assert_array_equal(out["interface_z"][element], 0.0)
        for body, phase in enumerate(BODY_PHASE):
            element = 2 * body  # pure element of body k
            if phase == RESIN:
                yy = zz = lam / M_resin * sigma
            else:
                c, s = np.cos(np.radians(ANGLES[phase])), np.sin(np.radians(ANGLES[phase]))
                yy = (c * c * C6[1, 0] + s * s * C6[1, 2]) / C6[1, 1] * sigma
                zz = (s * s * C6[1, 0] + c * c * C6[1, 2]) / C6[1, 1] * sigma
            np.testing.assert_allclose(stress[element, :, 1], yy, rtol=0, atol=1e-9 * t0)
            np.testing.assert_allclose(stress[element, :, 2], zz, rtol=0, atol=1e-9 * t0)
    assert z_A > 0.0  # the last step is on the softening branch
    last = steps[-1][1]
    plus = last["interface_body_plus"][list(PAIR_ELEMENTS), 0]
    minus = last["interface_body_minus"][list(PAIR_ELEMENTS), 0]
    np.testing.assert_array_equal(
        np.sort(np.stack([plus, minus]), axis=0), [np.arange(11), np.arange(1, 12)]
    )
    assert weak_element == 7


# --------------------------------------------------------------------------- restart

N_STEPS = 6
RESTART_STEP = 3


@pytest.mark.slow  # 11 pair groups and 7 anisotropic phases compile their own kernels
def test_restart_of_the_eight_material_laminate_continues_bitwise(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """Checkpoint at step 3 (the weakest interface softening), resume, compare bit for bit."""
    write_laminate(tmp_path)
    _C6, _M, _lam, _K, Phi_eff = _closed_form()
    K_A, _s0, _sc = _law(CARD_WEAK)
    U_peak = CARD_WEAK["t0n"] * (Phi_eff + 1.0 / K_A)
    table = [[0.0, 0.0], [0.5, 1.2 * U_peak], [0.75, 0.5 * U_peak], [1.0, 1.4 * U_peak]]
    fields = ("displacement", "stress", "interface_z", "interface_s")
    ckpt = tmp_path / "checkpoints"

    def deck(out, restart):
        cfg = laminate_deck(tmp_path, table, N_STEPS, _cards(), out=out, fields=fields)
        cfg["restart"] = restart
        return cfg

    keep = {"checkpoint_frequency": 1, "checkpoint_directory": str(ckpt), "keep_last": N_STEPS}
    _manager(deck("full", keep)).run()
    # A fresh Taichi program for the resumed run: its kernels then match the first run's in the
    # offline cache (a second manager in one program gets other SNode ids and compiles anew).
    ti = fresh_taichi_cpu_runtime_per_test
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    reference = _outputs(tmp_path / "full")
    z = reference[f"step_{RESTART_STEP:08d}"]["interface_z"]
    assert z[PAIR_ELEMENTS[WEAKEST[0]]].min() > 0.0
    with np.load(ckpt / f"step_{RESTART_STEP:08d}" / "fields.npz") as archive:
        names = [n for n in archive.files if n.startswith("composite_interface_pair_")]
    assert len({n.rsplit("_", 1)[0] for n in names}) == 11  # one state per interface group

    restart = {"restart_from": str(ckpt), "restart_step": RESTART_STEP}
    _manager(deck("resumed", restart)).run()
    continued = _outputs(tmp_path / "resumed")
    assert sorted(continued) == [f"step_{s:08d}" for s in range(RESTART_STEP + 1, N_STEPS)]
    for step, arrays in continued.items():
        assert arrays.keys() == reference[step].keys()
        for name, array in arrays.items():
            np.testing.assert_array_equal(array, reference[step][name], err_msg=f"{step} {name}")
    shutil.rmtree(tmp_path / "resumed")


# --------------------------------------------------------------------------- refusals


def test_a_card_claiming_a_pair_region_of_the_geometry_is_refused_at_build(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """Version 1: region 4 is the pair (0, 1); version 2 with 8 phases: region 9 is code 0."""
    write_specimen(tmp_path / "v1", column_labels(6, 2.75))
    cfg = composite_deck(tmp_path / "v1", dirichlet=uniaxial_strain_bcs(0.0))
    cfg["materials"][0]["regions"] = [0, 4]
    with pytest.raises(RuntimeError, match=r"material 0 claims pair region\(s\) \[4\]"):
        _manager(cfg)
    cfg["materials"][0]["regions"] = [0]
    cfg["materials"][1]["regions"] = [1, 10]
    with pytest.raises(RuntimeError, match="claims region 10, the geometry file's region of"):
        _manager(cfg)

    write_laminate(tmp_path / "v2")
    cfg = laminate_deck(tmp_path / "v2", [[0.0, 0.0], [1.0, 0.0]], 1, WEAK)
    cfg["materials"][7]["regions"] = [7, 9]
    with pytest.raises(
        RuntimeError,
        match=r"material 7 claims pair region\(s\) \[9\] of the geometry file \(n_phases=8",
    ):
        _manager(cfg)


@pytest.mark.slow  # 11 pair groups and 7 anisotropic phases compile their own kernels
def test_phase_and_pair_cards_beyond_four_phases(tmp_path, fresh_taichi_cpu_runtime_per_test):
    """A phase-pair card of phases 4..7 is taken; a pair absent from the geometry is refused."""
    write_laminate(tmp_path)
    table = [[0.0, 0.0], [1.0, 1.0e-7]]
    interface = [dict(CARD_WEAK, pair=[7, 4]), dict(WEAK, pair=[6, 6]), dict(WEAK, pair="default")]
    manager = _manager(laminate_deck(tmp_path, table, 1, interface))
    manager.run()
    groups = {i.binding.body_pairs: i for i in manager.strategy._mech_op.composite_integrators}
    assert groups[((5, 6),)].params.t0n == CARD_WEAK["t0n"]  # resin 7 | 30-degree ply 4
    assert len(groups[((5, 6),)].binding.body_pairs) == 1
    assert sorted(len(i.binding.body_pairs) for i in groups.values()) == [1] * 11

    interface = [dict(CARD_WEAK, pair=[5, 7]), dict(WEAK, pair="default")]
    with pytest.raises(RuntimeError, match=r"lists phase pair\(s\) \[\[5, 7\]\] that no element"):
        _manager(laminate_deck(tmp_path, table, 1, interface))
    cfg = laminate_deck(tmp_path, table, 1, WEAK)
    del cfg["materials"][6]
    with pytest.raises(RuntimeError, match=r"no material card claims region\(s\) \[6\]"):
        _manager(cfg)
