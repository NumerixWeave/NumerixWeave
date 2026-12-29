"""``mesh.precrack_block``: a second cohesive block whose faces start fully failed.

Two separate columns of two unit HEX8 blocks each, built through the real mesh loader. The
interface of column A is the intact block, the interface of column B the pre-cracked one.
Pre-cracked faces carry no shear and no tension and keep the normal penalty in compression;
the intact faces behave as without the second block; the seeded and the evolved history
survive a checkpoint round trip, and a restart is refused when the interface of the run differs
from the one the checkpoint was written for.
"""

import json

import numpy as np
import pytest
import taichi as ti
from _helpers.roller_decks import (
    deck,
    elastic,
    fixed,
    mechanical,
    ramp,
    sim_of,
    unprojected_residual,
)

from tifem.Sim_managers.strategies.base import time_increment

# Column A at x in [0, 1], column B at x in [2, 3]. In each column the lower and the upper
# block have coincident nodes at z = 0.
_MESH = """*HEADING
Two columns of two unit HEX8 blocks, each bonded by one quad4 cohesive face.
*NODE
1, 0.0, 0.0, -1.0
2, 1.0, 0.0, -1.0
3, 1.0, 1.0, -1.0
4, 0.0, 1.0, -1.0
5, 0.0, 0.0, 0.0
6, 1.0, 0.0, 0.0
7, 1.0, 1.0, 0.0
8, 0.0, 1.0, 0.0
9, 0.0, 0.0, 0.0
10, 1.0, 0.0, 0.0
11, 1.0, 1.0, 0.0
12, 0.0, 1.0, 0.0
13, 0.0, 0.0, 1.0
14, 1.0, 0.0, 1.0
15, 1.0, 1.0, 1.0
16, 0.0, 1.0, 1.0
17, 2.0, 0.0, -1.0
18, 3.0, 0.0, -1.0
19, 3.0, 1.0, -1.0
20, 2.0, 1.0, -1.0
21, 2.0, 0.0, 0.0
22, 3.0, 0.0, 0.0
23, 3.0, 1.0, 0.0
24, 2.0, 1.0, 0.0
25, 2.0, 0.0, 0.0
26, 3.0, 0.0, 0.0
27, 3.0, 1.0, 0.0
28, 2.0, 1.0, 0.0
29, 2.0, 0.0, 1.0
30, 3.0, 0.0, 1.0
31, 3.0, 1.0, 1.0
32, 2.0, 1.0, 1.0
*ELEMENT, TYPE=C3D8
1, 1, 2, 3, 4, 5, 6, 7, 8
2, 9, 10, 11, 12, 13, 14, 15, 16
3, 17, 18, 19, 20, 21, 22, 23, 24
4, 25, 26, 27, 28, 29, 30, 31, 32
*ELEMENT, TYPE=S4
5, 5, 6, 7, 8
6, 9, 10, 11, 12
7, 21, 22, 23, 24
8, 25, 26, 27, 28
*ELSET, ELSET=REGION_1
1, 3
*ELSET, ELSET=REGION_2
2, 4
*ELSET, ELSET=COH
5
*ELSET, ELSET=COH_TOP
6
*ELSET, ELSET=COH_PRE
7
*ELSET, ELSET=COH_PRE_TOP
8
*NSET, NSET=bottom
1, 2, 3, 4, 17, 18, 19, 20
*NSET, NSET=top
13, 14, 15, 16, 29, 30, 31, 32
*NSET, NSET=everywhere
1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32
"""
# The same mesh with the faces of column B in an ``*ELEMENT`` section of their own, so the
# quad faces come as two cell blocks of one type.
_SPLIT_MESH = _MESH.replace(
    "6, 9, 10, 11, 12\n7, 21, 22, 23, 24\n",
    "6, 9, 10, 11, 12\n*ELEMENT, TYPE=S4\n7, 21, 22, 23, 24\n",
)
# The same mesh with the two interfaces exchanged under unchanged set names: COH is now the
# interface of column B and COH_PRE the interface of column A.
_EXCHANGED_FACES_MESH = _MESH.replace(
    "*ELSET, ELSET=COH\n5\n*ELSET, ELSET=COH_TOP\n6\n"
    "*ELSET, ELSET=COH_PRE\n7\n*ELSET, ELSET=COH_PRE_TOP\n8\n",
    "*ELSET, ELSET=COH\n7\n*ELSET, ELSET=COH_TOP\n8\n"
    "*ELSET, ELSET=COH_PRE\n5\n*ELSET, ELSET=COH_PRE_TOP\n6\n",
)
# The same mesh with both interfaces pre-cracked: one pair of face sets, no intact block.
_PRECRACK_ONLY_MESH = _MESH.replace(
    "*ELSET, ELSET=COH\n5\n*ELSET, ELSET=COH_TOP\n6\n"
    "*ELSET, ELSET=COH_PRE\n7\n*ELSET, ELSET=COH_PRE_TOP\n8\n",
    "*ELSET, ELSET=COH_PRE\n5, 7\n*ELSET, ELSET=COH_PRE_TOP\n6, 8\n",
)
# The same mesh with the interface of column A listed in the pre-crack sets as well.
_SHARED_FACE_MESH = _MESH.replace(
    "*ELSET, ELSET=COH_PRE\n7\n*ELSET, ELSET=COH_PRE_TOP\n8\n",
    "*ELSET, ELSET=COH_PRE\n5, 7\n*ELSET, ELSET=COH_PRE_TOP\n6, 8\n",
)
assert _MESH not in (_SPLIT_MESH, _EXCHANGED_FACES_MESH, _PRECRACK_ONLY_MESH, _SHARED_FACE_MESH)
# 0-based node ids.
A_LOWER, A_UPPER, A_TOP = np.arange(4, 8), np.arange(8, 12), np.arange(12, 16)
B_LOWER, B_UPPER, B_TOP = A_LOWER + 16, A_UPPER + 16, A_TOP + 16
A_UPPER_BLOCK, B_UPPER_BLOCK = np.arange(8, 16), np.arange(24, 32)
N_NODES = 32
INTACT, PRECRACKED = 0, 1  # rows of the cohesive element

E = 200.0e9
AREA = 1.0
SIGMA_N, SIGMA_S = 30.0e6, 60.0e6
G_IC, G_IIC = 280.0, 800.0
K_N, K_S = 1.0e14, 4.0e13
ONSET_N, ONSET_S = SIGMA_N / K_N, SIGMA_S / K_S
# An opening far past the final opening of every mode mix (at most 1.4e-4 here).
WIDE_OPENING = 1.0e3 * ONSET_N
VISCOSITIES = pytest.mark.parametrize(
    "eta_visc", [0.0, 1.0e-3], ids=["rate_independent", "viscous"]
)


def _cohesive_card(eta_visc=0.0):
    return {
        "id": 1,
        "regions": [9],
        "type": "Cohesive",
        "Cohesive": {
            "law": "bk",
            "sigma_n": SIGMA_N,
            "sigma_s": SIGMA_S,
            "G_Ic": G_IC,
            "G_IIc": G_IIC,
            "K_n": K_N,
            "K_s": K_S,
            "bk_eta": 1.45,
            "eta_visc": eta_visc,
        },
    }


def _raw(
    tmp_path,
    *,
    precrack=True,
    intact=True,
    eta_visc=0.0,
    dirichlet=None,
    mesh_text=_MESH,
    **solver,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh_file = tmp_path / "two_columns.inp"
    mesh_file.write_text(mesh_text, encoding="utf-8")
    raw = deck(
        tmp_path,
        rollers=None,
        dirichlet=dirichlet if dirichlet is not None else [fixed("bottom")],
        materials=[elastic(0, [1, 2], E, nu=0.0), _cohesive_card(eta_visc)],
        **solver,
    )
    raw["mesh"] = {
        "file": str(mesh_file),
        "element_type": "hex8",
        "dim": 3,
        "integration": "full",
        "cohesive_quadrature": "newton_cotes",
    }
    if intact:
        raw["mesh"]["cohesive_block"] = "COH"
    if precrack:
        raw["mesh"]["precrack_block"] = "COH_PRE"
    return raw


def _manager(raw):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**raw))


def _initialized(raw):
    manager = _manager(raw)
    manager.strategy.initialize()
    return manager


def _messages(error):
    """Messages of an exception and of everything it was raised from."""
    out, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        out.append(str(error))
        error = error.__cause__ or error.__context__
    return " | ".join(out)


def _move_upper_blocks(manager, shift):
    """Translate the upper block of both columns rigidly by ``shift``; the bulk stays unstrained."""
    u = np.zeros((N_NODES, 3))
    u[A_UPPER_BLOCK] = shift
    u[B_UPPER_BLOCK] = shift
    sim_of(manager).Displacement.from_numpy(u)


def _history(coh):
    return {
        name: np.asarray(getattr(coh, name).to_numpy(), dtype=np.float64)
        for name in (
            "max_delta",
            "damage",
            "opening_n",
            "opening_s",
            "max_delta_new",
            "damage_new",
            "opening_n_new",
            "opening_s_new",
        )
    }


# ----------------------------------------------------------------------------- seeding


@VISCOSITIES
def test_both_blocks_share_one_element_and_the_precrack_rows_start_failed(
    fresh_taichi_cpu_runtime_per_test, tmp_path, eta_visc
):
    manager = _manager(_raw(tmp_path, eta_visc=eta_visc))
    coh = sim_of(manager).cohesive_element

    assert coh.n_elements == 2
    np.testing.assert_array_equal(
        coh.connectivity.to_numpy(),
        [np.concatenate([A_LOWER, A_UPPER]), np.concatenate([B_LOWER, B_UPPER])],
    )
    history = _history(coh)
    # Damage is the seeded state; the opening history is an output and starts at zero.
    for name in ("max_delta", "max_delta_new"):
        np.testing.assert_array_equal(history[name], 0.0)
    for name in ("damage", "damage_new"):
        np.testing.assert_array_equal(history[name][INTACT], 0.0)
        np.testing.assert_array_equal(history[name][PRECRACKED], 1.0)


def test_a_run_without_precrack_block_keeps_one_block_and_a_virgin_history(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    manager = _manager(_raw(tmp_path, precrack=False))
    coh = sim_of(manager).cohesive_element

    assert coh.n_elements == 1
    np.testing.assert_array_equal(coh.connectivity.to_numpy(), [np.concatenate([A_LOWER, A_UPPER])])
    for values in _history(coh).values():
        np.testing.assert_array_equal(values, 0.0)


@VISCOSITIES
def test_precrack_block_alone_is_an_interface_of_failed_faces(
    fresh_taichi_cpu_runtime_per_test, tmp_path, eta_visc
):
    """No ``cohesive_block``: the mesh holds the pre-crack sets only, and every row is seeded."""
    manager = _initialized(
        _raw(tmp_path, intact=False, mesh_text=_PRECRACK_ONLY_MESH, eta_visc=eta_visc)
    )
    mesh = manager.components.mesh
    assert "COH" not in mesh.surfaces and "COH" not in mesh.El_dict

    coh = sim_of(manager).cohesive_element
    assert coh.n_elements == 2
    np.testing.assert_array_equal(
        coh.connectivity.to_numpy(),
        [np.concatenate([A_LOWER, A_UPPER]), np.concatenate([B_LOWER, B_UPPER])],
    )
    history = _history(coh)
    for name in ("max_delta", "max_delta_new"):
        np.testing.assert_array_equal(history[name], 0.0)
    for name in ("damage", "damage_new"):
        np.testing.assert_array_equal(history[name], 1.0)

    # Open and sliding: neither column carries anything.
    slide, opening, closing = 0.25 * ONSET_S, 0.5 * ONSET_N, -2.0 * ONSET_N
    _move_upper_blocks(manager, (slide, 0.0, opening))
    assert np.abs(unprojected_residual(manager)).max() <= 1e-12 * K_N * opening * AREA
    # Closed: the normal penalty on both columns, no shear.
    _move_upper_blocks(manager, (slide, 0.0, closing))
    force = unprojected_residual(manager)
    normal = K_N * closing * AREA
    for upper, lower in ((A_UPPER, A_LOWER), (B_UPPER, B_LOWER)):
        np.testing.assert_allclose(
            force[upper].sum(axis=0), [0.0, 0.0, normal], rtol=1e-9, atol=1e-12 * abs(normal)
        )
        np.testing.assert_allclose(
            force[lower].sum(axis=0), [0.0, 0.0, -normal], rtol=1e-9, atol=1e-12 * abs(normal)
        )
    assert np.abs(force[:, :2]).max() <= 1e-12 * abs(normal)


def test_face_sets_spread_over_two_cell_blocks_of_one_type_resolve_to_their_faces(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """The intact pair and the pre-cracked pair in separate ``*ELEMENT`` sections of the file."""
    manager = _initialized(_raw(tmp_path, mesh_text=_SPLIT_MESH))

    surfaces = manager.components.mesh.surfaces
    np.testing.assert_array_equal(surfaces["COH"], [A_LOWER])
    np.testing.assert_array_equal(surfaces["COH_TOP"], [A_UPPER])
    np.testing.assert_array_equal(surfaces["COH_PRE"], [B_LOWER])
    np.testing.assert_array_equal(surfaces["COH_PRE_TOP"], [B_UPPER])

    coh = sim_of(manager).cohesive_element
    np.testing.assert_array_equal(
        coh.connectivity.to_numpy(),
        [np.concatenate([A_LOWER, A_UPPER]), np.concatenate([B_LOWER, B_UPPER])],
    )
    history = _history(coh)
    np.testing.assert_array_equal(history["damage"][INTACT], 0.0)
    np.testing.assert_array_equal(history["damage"][PRECRACKED], 1.0)

    # Column A is bonded, column B carries nothing.
    slide, opening = 0.25 * ONSET_S, 0.5 * ONSET_N
    _move_upper_blocks(manager, (slide, 0.0, opening))
    force = unprojected_residual(manager)
    expected = np.array([K_S * slide * AREA, 0.0, K_N * opening * AREA])
    scale = np.abs(expected).max()
    np.testing.assert_allclose(force[A_UPPER].sum(axis=0), expected, rtol=1e-8, atol=1e-8 * scale)
    assert np.abs(force[16:]).max() <= 1e-12 * scale


def test_face_sets_are_read_from_the_face_blocks_alone(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    """``meshio.Mesh.cells_dict`` joins the blocks of every cell type, the volume cells included.

    Here it gives the type names without any rows, so the rows of the face sets can only have
    come from the quad blocks themselves.
    """
    import meshio

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory

    monkeypatch.setattr(
        meshio.Mesh,
        "cells_dict",
        property(lambda self: dict.fromkeys(block.type for block in self.cells)),
    )
    mesh = MeshFactory.create(SimConfig(**_raw(tmp_path, mesh_text=_SPLIT_MESH)))

    np.testing.assert_array_equal(mesh.surfaces["COH"], [A_LOWER])
    np.testing.assert_array_equal(mesh.surfaces["COH_TOP"], [A_UPPER])
    np.testing.assert_array_equal(mesh.surfaces["COH_PRE"], [B_LOWER])
    np.testing.assert_array_equal(mesh.surfaces["COH_PRE_TOP"], [B_UPPER])
    np.testing.assert_array_equal(
        mesh.El_dict["COH_PRE"]["connectivity"], [np.concatenate([B_LOWER, B_UPPER])]
    )


def test_face_pair_listed_in_both_blocks_of_the_file_is_refused(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """Assembled twice, the interface of column A would stay bonded in tension through its
    intact row and carry the penalty twice in compression."""
    with pytest.raises(Exception) as info:
        _initialized(_raw(tmp_path, mesh_text=_SHARED_FACE_MESH))

    assert (
        "1 face pair(s) are listed in both config.mesh.cohesive_block='COH' and "
        "config.mesh.precrack_block='COH_PRE'"
    ) in _messages(info.value)


def _second_cohesive_card():
    """Another law under id 2: twice the normal stiffness, a hundred times the mode I energy."""
    card = _cohesive_card()
    card["id"] = 2
    card["regions"] = [8]
    card["Cohesive"] = {**card["Cohesive"], "K_n": 2.0 * K_N, "G_Ic": 100.0 * G_IC}
    return card


def _two_card_raw(tmp_path, reverse, **kwargs):
    """``_raw`` with a second cohesive card, after the first or, with ``reverse``, before it."""
    raw = _raw(tmp_path, **kwargs)
    cards = [_cohesive_card(), _second_cohesive_card()]
    raw["materials"] = [raw["materials"][0], *(reversed(cards) if reverse else cards)]
    return raw


CARD_ORDERS = pytest.mark.parametrize(
    "reverse", [False, True], ids=["as_written", "cards_reversed"]
)


@CARD_ORDERS
def test_deck_with_two_cohesive_cards_runs_with_the_first_card(
    fresh_taichi_cpu_runtime_per_test, tmp_path, reverse
):
    """One compressive step: each column is two blocks and the penalty spring of the bound
    law in series, and the normal stiffness tells the two cards apart."""
    stroke = -1.0e-6
    dirichlet = [
        fixed("everywhere", ("x", "y")),
        fixed("bottom", ("z",)),
        fixed("top", ("z",), ramp(0.0, stroke)),
    ]
    manager = _initialized(
        _two_card_raw(tmp_path, reverse, dirichlet=dirichlet, rtol=1.0e-10, atol=1.0e-14)
    )
    sim = sim_of(manager)
    k_n = 2.0 * K_N if reverse else K_N
    assert sim.cohesive_element.n_elements == 2

    result = manager.strategy._advance_execution_step(0)
    assert result.converged
    u = np.asarray(sim.Displacement.to_numpy(), dtype=np.float64)
    reaction = unprojected_residual(manager)
    stress = stroke / (2.0 / E + 1.0 / k_n)
    for lower, upper, top in ((A_LOWER, A_UPPER, A_TOP), (B_LOWER, B_UPPER, B_TOP)):
        assert reaction[top, 2].sum() == pytest.approx(stress * AREA, rel=1e-5)
        jump = u[upper, 2].mean() - u[lower, 2].mean()
        assert jump == pytest.approx(stress / k_n, rel=1e-3)


@CARD_ORDERS
@pytest.mark.parametrize("written_reversed", [False, True], ids=["written", "written_reversed"])
def test_restart_of_a_deck_with_two_cohesive_cards_is_refused(
    fresh_taichi_cpu_runtime_per_test, tmp_path, written_reversed, reverse
):
    """The constitutive hash is the same for both orders of the cards and the interface law is
    not: a restart cannot tell which law the saved history belongs to.

    The run itself starts and writes its checkpoints; the restart is refused when the
    restarting run is set up, before a checkpoint is opened.
    """
    directory = tmp_path / "checkpoints"
    raw = _two_card_raw(tmp_path, written_reversed)
    raw["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": str(directory)}
    source = _initialized(raw)
    source.strategy._time = 1.0
    source.strategy._checkpoint_save(1)
    path = directory / "step_00000001"
    assert (path / "fields.npz").exists()
    # No card is named for the interface of a deck with several.
    saved = json.loads((path / "metadata.json").read_text())["identity"]["cohesive_interface"]
    assert "law" not in saved

    raw = _two_card_raw(tmp_path, reverse)
    raw["restart"] = {"restart_from": str(directory)}
    with pytest.raises(Exception) as info:
        _initialized(raw)

    text = _messages(info.value)
    assert "Cannot restart this run from a checkpoint" in text
    assert "the interface law among the Cohesive material cards with ids [1, 2]" in text


# ----------------------------------------------------------------------------- tractions


@VISCOSITIES
def test_precracked_faces_carry_no_shear_and_no_tension(
    fresh_taichi_cpu_runtime_per_test, tmp_path, eta_visc
):
    """Opening and sliding below the onset of the intact interface."""
    manager = _initialized(_raw(tmp_path, eta_visc=eta_visc))
    slide, opening = 0.25 * ONSET_S, 0.5 * ONSET_N
    _move_upper_blocks(manager, (slide, 0.0, opening))
    force = unprojected_residual(manager)

    # Intact: the undamaged penalty response, equal and opposite on the two faces. The slide
    # is a difference of coordinates of order one, hence the tolerance.
    expected = np.array([K_S * slide * AREA, 0.0, K_N * opening * AREA])
    scale = np.abs(expected).max()
    np.testing.assert_allclose(force[A_UPPER].sum(axis=0), expected, rtol=1e-8, atol=1e-8 * scale)
    np.testing.assert_allclose(force[A_LOWER].sum(axis=0), -expected, rtol=1e-8, atol=1e-8 * scale)
    # Pre-cracked: nothing on any node of column B.
    assert np.abs(force[16:]).max() <= 1e-12 * scale


@VISCOSITIES
def test_precracked_faces_keep_the_normal_penalty_in_compression(
    fresh_taichi_cpu_runtime_per_test, tmp_path, eta_visc
):
    manager = _initialized(_raw(tmp_path, eta_visc=eta_visc))
    slide, closing = 0.25 * ONSET_S, -2.0 * ONSET_N
    _move_upper_blocks(manager, (slide, 0.0, closing))
    force = unprojected_residual(manager)

    normal = K_N * closing * AREA
    shear = K_S * slide * AREA
    scale = abs(normal)
    # Intact: penalty in compression and the undamaged shear stiffness.
    np.testing.assert_allclose(
        force[A_UPPER].sum(axis=0), [shear, 0.0, normal], rtol=1e-8, atol=1e-8 * scale
    )
    # Pre-cracked: the same penalty in compression, no shear.
    np.testing.assert_allclose(
        force[B_UPPER].sum(axis=0), [0.0, 0.0, normal], rtol=1e-9, atol=1e-12 * scale
    )
    np.testing.assert_allclose(
        force[B_LOWER].sum(axis=0), [0.0, 0.0, -normal], rtol=1e-9, atol=1e-12 * scale
    )
    assert np.abs(force[16:, :2]).max() <= 1e-12 * scale


@pytest.mark.parametrize(
    "shift",
    [(0.25 * ONSET_S, 0.0, 0.5 * ONSET_N), (0.0, 0.0, 5.0 * ONSET_N)],
    ids=["below_onset", "past_onset"],
)
def test_intact_faces_respond_as_without_the_precrack_block(
    fresh_taichi_cpu_runtime_per_test, tmp_path, shift
):
    """Below and past onset, column A gives the forces of a run that has ``cohesive_block`` only."""
    forces = []
    for name, precrack in (("with", True), ("without", False)):
        manager = _initialized(_raw(tmp_path / name, precrack=precrack))
        _move_upper_blocks(manager, shift)
        forces.append(unprojected_residual(manager)[:16])
    scale = np.abs(forces[1]).max()
    assert scale > 0.0
    np.testing.assert_allclose(forces[0], forces[1], rtol=1e-12, atol=1e-12 * scale)


@VISCOSITIES
def test_committed_history_of_the_precrack_rows_stays_failed(
    fresh_taichi_cpu_runtime_per_test, tmp_path, eta_visc
):
    """Accepted steps in tension, shear and compression leave ``damage = 1`` on the seeded rows
    and do not touch the intact rows below their onset."""
    manager = _initialized(_raw(tmp_path, eta_visc=eta_visc))
    sim = sim_of(manager)
    coh = sim.cohesive_element
    # Largest effective opening of the first shift; the closed one adds only the slip.
    opened = np.hypot(0.25 * ONSET_S, 0.5 * ONSET_N)

    for shift in ((0.25 * ONSET_S, 0.0, 0.5 * ONSET_N), (0.25 * ONSET_S, 0.0, -2.0 * ONSET_N)):
        _move_upper_blocks(manager, shift)
        unprojected_residual(manager)
        mechanical(manager).commit_step(sim)
        history = _history(coh)
        np.testing.assert_array_equal(history["damage"][PRECRACKED], 1.0)
        # The opening is a difference of unit-sized coordinates: absolute rounding near 1e-16.
        np.testing.assert_allclose(history["max_delta"][PRECRACKED], opened, rtol=1e-10, atol=1e-15)
        np.testing.assert_array_equal(history["damage"][INTACT], 0.0)

    # A wide opening is recorded like any other history.
    _move_upper_blocks(manager, (0.0, 0.0, WIDE_OPENING))
    mechanical(manager).commit_step(sim)
    history = _history(coh)
    np.testing.assert_allclose(history["max_delta"][PRECRACKED], WIDE_OPENING, rtol=1e-10)
    np.testing.assert_array_equal(history["damage"][PRECRACKED], 1.0)


# ----------------------------------------------------------------------------- tangent


@pytest.mark.parametrize(
    "eta_visc",
    [0.0, 1.0e-30, 1.0e-3],
    ids=["rate_independent", "tiny_viscosity", "viscous"],
)
@pytest.mark.parametrize("tangent", ["assembled", "matrix_free"])
def test_tangent_of_the_precracked_faces(fresh_taichi_cpu_runtime_per_test, tangent, eta_visc):
    """Open or sliding: no stiffness. Closed: the normal penalty only. Both tangent forms.

    The element evaluates the law at a zero time step. There the viscous update keeps the
    committed damage and returns the secant at it, which for a failed face is the failed
    tangent; a blend towards the undamaged stiffness would leave ``K_n`` and ``K_s`` across
    the crack.
    """
    # Row 0 (intact): nodes 0-3 below, 4-7 above. Row 1 (pre-cracked): nodes 8-11 below,
    # 12-15 above. Every face is the unit square at z = 0.
    coh = _build(
        {"COH": _rows(1, 8), "PRE": _rows(1, 8, start=8)}, tangent=tangent, eta_visc=eta_visc
    )
    assert coh.matrix_free_tangent == (tangent == "matrix_free")
    square = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    upper = np.arange(12, 16)
    X, U, v, y = (ti.Vector.field(3, ti.f64, shape=16) for _ in range(4))
    X.from_numpy(np.tile(square, (4, 1)))

    def interface_stiffness(shift, direction):
        """Resultant on the upper pre-cracked face of ``K v`` for a unit jump of that face."""
        u = np.zeros((16, 3))
        u[upper] = shift
        U.from_numpy(u)
        if coh.matrix_free_tangent:
            jump = np.zeros((16, 3))
            jump[upper] = direction
            v.from_numpy(jump)
            y.fill(0.0)
            coh.Calc_Tangent_Points_Cohesive(X, U, 0.0)
            coh.tangent_matvec_accumulate(v, y)
            return y.to_numpy()[upper].sum(axis=0)
        coh.Calc_Element_Stiffness_Cohesive(X, U, 0.0)
        # Element DOFs of the four upper-face nodes (local nodes 4-7, three components each).
        dofs = np.arange(12, 24)
        block = coh.Ktangent.to_numpy()[PRECRACKED][np.ix_(dofs, dofs)]
        return (block @ np.tile(direction, 4)).reshape(4, 3).sum(axis=0)

    axes = np.eye(3)
    slide, opening, closing = 0.25 * ONSET_S, 0.5 * ONSET_N, -2.0 * ONSET_N
    none = 1e-12 * K_N * AREA
    for shift in ((0.0, 0.0, opening), (slide, 0.0, opening)):
        for axis in axes:
            assert np.abs(interface_stiffness(shift, axis)).max() <= none, (shift, axis)
    # Sliding at zero opening: no shear stiffness. (The normal direction is left out: zero
    # opening counts as closed.)
    for axis in axes[:2]:
        assert np.abs(interface_stiffness((slide, 0.0, 0.0), axis)).max() <= none, axis
    for shift in ((0.0, 0.0, closing), (slide, 0.0, closing)):
        for axis in axes[:2]:
            assert np.abs(interface_stiffness(shift, axis)).max() <= none, (shift, axis)
        np.testing.assert_allclose(
            interface_stiffness(shift, axes[2]),
            [0.0, 0.0, K_N * AREA],
            rtol=1e-9,
            atol=1e-9 * K_N,
        )


# ----------------------------------------------------------------------------- solve


@VISCOSITIES
@pytest.mark.parametrize("stroke", [-1.0e-6, 1.0e-6], ids=["compression", "tension"])
def test_uniaxial_step_through_both_columns(
    fresh_taichi_cpu_runtime_per_test, tmp_path, stroke, eta_visc
):
    """One quasi-static step with the top faces moved along z and every node guided in x, y.

    Compressed, both columns are two blocks and a penalty spring in series. Pulled, column A
    still is (the interface stays below onset), and column B opens freely and carries nothing.
    """
    dirichlet = [
        fixed("everywhere", ("x", "y")),
        fixed("bottom", ("z",)),
        fixed("top", ("z",), ramp(0.0, stroke)),
    ]
    manager = _initialized(
        _raw(tmp_path, eta_visc=eta_visc, dirichlet=dirichlet, rtol=1.0e-10, atol=1.0e-14)
    )
    sim = sim_of(manager)

    result = manager.strategy._advance_execution_step(0)
    assert result.converged
    u = np.asarray(sim.Displacement.to_numpy(), dtype=np.float64)
    np.testing.assert_allclose(u[np.concatenate([A_TOP, B_TOP]), 2], stroke, rtol=1e-12)
    reaction = unprojected_residual(manager)

    stress = stroke / (2.0 / E + 1.0 / K_N)  # two unit blocks and the interface in series
    bonded = stress * AREA
    jump_a = u[A_UPPER, 2].mean() - u[A_LOWER, 2].mean()
    jump_b = u[B_UPPER, 2].mean() - u[B_LOWER, 2].mean()
    assert reaction[A_TOP, 2].sum() == pytest.approx(bonded, rel=1e-6)
    assert jump_a == pytest.approx(stress / K_N, rel=1e-6)
    if stroke < 0.0:
        assert reaction[B_TOP, 2].sum() == pytest.approx(bonded, rel=1e-6)
        assert jump_b == pytest.approx(stress / K_N, rel=1e-6)
    else:
        assert abs(reaction[B_TOP, 2].sum()) <= 1e-6 * abs(bonded)
        assert jump_b == pytest.approx(stroke, rel=1e-6)

    history = _history(sim.cohesive_element)
    np.testing.assert_allclose(history["damage"][PRECRACKED], 1.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(history["damage"][INTACT], 0.0, rtol=0, atol=1e-14)


# ----------------------------------------------------------------------------- checkpoints


@VISCOSITIES
def test_checkpoint_round_trip_keeps_the_seeded_and_the_evolved_history(
    fresh_taichi_cpu_runtime_per_test, tmp_path, eta_visc
):
    directory = tmp_path / "checkpoints"
    raw = _raw(tmp_path, eta_visc=eta_visc)
    raw["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": str(directory)}
    source = _initialized(raw)
    sim = sim_of(source)
    coh = sim.cohesive_element

    # Evolved: the intact interface opened to twice its onset, which gives a damage near one
    # half. Seeded: column B stays closed. The commit runs with a time increment of 1, so the
    # viscous law (eta_visc = 1e-3) moves almost all the way to the rate-independent damage;
    # without one no time passes and the viscous damage would stay at 0.
    u = np.zeros((N_NODES, 3))
    u[A_UPPER_BLOCK, 2] = 2.0 * ONSET_N
    sim.Displacement.from_numpy(u)
    with time_increment(mechanical(source), 1.0):
        mechanical(source).commit_step(sim)
    expected = _history(coh)
    assert np.all((expected["damage"][INTACT] > 0.4) & (expected["damage"][INTACT] < 0.6))
    np.testing.assert_array_equal(expected["damage"][PRECRACKED], 1.0)
    np.testing.assert_array_equal(expected["max_delta"][PRECRACKED], 0.0)

    source.strategy._time = 1.0
    source.strategy._checkpoint_save(1)
    with np.load(directory / "step_00000001" / "fields.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["cohesive_max_delta"], expected["max_delta"])
        np.testing.assert_array_equal(archive["cohesive_damage"], expected["damage"])
        np.testing.assert_array_equal(archive["cohesive_opening_n"], expected["opening_n"])
        np.testing.assert_array_equal(archive["cohesive_opening_s"], expected["opening_s"])
    # The deck has one cohesive card; the identity names it and the restart below goes through.
    metadata = json.loads((directory / "step_00000001" / "metadata.json").read_text())
    assert metadata["identity"]["cohesive_interface"]["law"] == {"card": 1}

    raw["restart"] = {"restart_from": str(directory)}
    target = _initialized(raw)
    restored = sim_of(target).cohesive_element
    # Wipe the history, the seed included, so that everything read below comes from the file.
    assert np.all(expected["opening_n"][INTACT] > 0.0)
    for name in _history(restored):
        getattr(restored, name).fill(0.0)
    step, time, _dt = target.strategy._checkpoint_load()
    assert (step, time) == (1, 1.0)

    # The trial buffers follow the loaded history, so promoting them changes nothing.
    for name, values in _history(restored).items():
        np.testing.assert_array_equal(values, expected[name.removesuffix("_new")], err_msg=name)
    restored.commit_history()
    for name, values in _history(restored).items():
        np.testing.assert_array_equal(values, expected[name.removesuffix("_new")], err_msg=name)
    np.testing.assert_array_equal(
        sim_of(target).Displacement.to_numpy(), sim.Displacement.to_numpy()
    )


def test_checkpoint_of_a_cohesive_run_without_precrack_block_restarts(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """The interface history of a run with ``cohesive_block`` only is saved and restored too."""
    directory = tmp_path / "checkpoints"
    raw = _raw(tmp_path, precrack=False)
    raw["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": str(directory)}
    source = _initialized(raw)
    sim = sim_of(source)
    u = np.zeros((N_NODES, 3))
    u[A_UPPER_BLOCK, 2] = 2.0 * ONSET_N
    sim.Displacement.from_numpy(u)
    mechanical(source).commit_step(sim)
    expected = _history(sim.cohesive_element)
    assert expected["damage"].shape[0] == 1
    assert np.all((expected["damage"] > 0.4) & (expected["damage"] < 0.6))
    source.strategy._time = 1.0
    source.strategy._checkpoint_save(1)

    raw["restart"] = {"restart_from": str(directory)}
    target = _initialized(raw)
    restored = sim_of(target).cohesive_element
    np.testing.assert_array_equal(restored.damage.to_numpy(), 0.0)
    assert target.strategy._checkpoint_load()[:2] == (1, 1.0)
    for name, values in _history(restored).items():
        np.testing.assert_array_equal(values, expected[name.removesuffix("_new")])


def _saved_source(tmp_path):
    """Save step 1 of a run whose intact interface is damaged; return the checkpoint directory."""
    directory = tmp_path / "checkpoints"
    raw = _raw(tmp_path)
    raw["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": str(directory)}
    source = _initialized(raw)
    sim = sim_of(source)
    u = np.zeros((N_NODES, 3))
    u[A_UPPER_BLOCK, 2] = 2.0 * ONSET_N
    sim.Displacement.from_numpy(u)
    mechanical(source).commit_step(sim)
    assert np.all(sim.cohesive_element.damage.to_numpy()[INTACT] > 0.4)
    source.strategy._time = 1.0
    source.strategy._checkpoint_save(1)
    return directory


def _assert_restart_refused(
    tmp_path, directory, match, *, mesh_text=_MESH, precrack=True, **mesh_keys
):
    """Build a restart target, expect its load to raise, and check that nothing was loaded."""
    raw = _raw(tmp_path, mesh_text=mesh_text, precrack=precrack)
    raw["mesh"].update(mesh_keys)
    raw["restart"] = {"restart_from": str(directory)}
    target = _initialized(raw)
    sim = sim_of(target)
    before = _history(sim.cohesive_element)
    with pytest.raises(ValueError, match=match):
        target.strategy._checkpoint_load()
    for name, values in _history(sim.cohesive_element).items():
        np.testing.assert_array_equal(values, before[name])
    # The checkpoint holds the displacement that damaged the intact interface.
    np.testing.assert_array_equal(sim.Displacement.to_numpy(), 0.0)


@pytest.mark.parametrize(
    ("mesh_text", "mesh_keys"),
    [
        (_MESH, {"cohesive_block": "COH_PRE", "precrack_block": "COH"}),
        (_MESH, {"cohesive_quadrature": "gauss"}),
        (_EXCHANGED_FACES_MESH, {}),
    ],
    ids=["block_names_exchanged", "quadrature_rule", "faces_exchanged_under_the_same_names"],
)
def test_restart_refuses_a_different_interface_before_any_field_is_loaded(
    fresh_taichi_cpu_runtime_per_test, tmp_path, mesh_text, mesh_keys
):
    """Each change keeps the shape of the saved history, so only the identity can tell.

    Loaded all the same, the history of the damaged intact face and of the crack would land
    on other faces, or on other integration points.
    """
    directory = _saved_source(tmp_path)
    _assert_restart_refused(
        tmp_path, directory, "cohesive_interface", mesh_text=mesh_text, **mesh_keys
    )


def test_restart_refuses_a_checkpoint_that_does_not_identify_its_interface(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    directory = _saved_source(tmp_path)
    metadata_path = directory / "step_00000001" / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    saved = metadata["identity"].pop("cohesive_interface")
    assert [(block["role"], block["name"]) for block in saved["blocks"]] == [
        ("intact", "COH"),
        ("precracked", "COH_PRE"),
    ]
    digests = [block["connectivity"] for block in saved["blocks"]]
    assert all(digest.startswith("sha256:") for digest in digests)
    assert digests[0] != digests[1]
    assert saved["quadrature"] == "newton_cotes"
    assert saved["law"] == {"card": 1}
    metadata_path.write_text(json.dumps(metadata))

    _assert_restart_refused(tmp_path, directory, "cohesive_interface")


def test_restart_refuses_a_checkpoint_written_for_the_law_of_another_card(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """The constitutive hash lists every card under its id, in id order; which card the
    interface runs with is part of the interface identity."""
    directory = _saved_source(tmp_path)
    metadata_path = directory / "step_00000001" / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    assert metadata["identity"]["cohesive_interface"]["law"] == {"card": 1}
    metadata["identity"]["cohesive_interface"]["law"] = {"card": 2}
    metadata_path.write_text(json.dumps(metadata))

    _assert_restart_refused(tmp_path, directory, "cohesive_interface")


def test_restart_refuses_a_checkpoint_without_the_committed_opening(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """A checkpoint written before the committed opening names its history by omission."""
    directory = _saved_source(tmp_path)
    path = directory / "step_00000001"
    metadata = json.loads((path / "metadata.json").read_text())
    assert metadata["identity"]["cohesive_interface"]["history"] == [
        "max_delta",
        "damage",
        "opening_n",
        "opening_s",
    ]
    del metadata["identity"]["cohesive_interface"]["history"]
    (path / "metadata.json").write_text(json.dumps(metadata))
    with np.load(path / "fields.npz", allow_pickle=False) as data:
        arrays = {
            name: data[name] for name in data.files if not name.startswith("cohesive_opening")
        }
    np.savez(path / "fields.npz", **arrays)

    _assert_restart_refused(tmp_path, directory, "written by the current version")


@pytest.mark.parametrize(
    "missing", ["cohesive_damage", "cohesive_max_delta", "cohesive_opening_n", "cohesive_opening_s"]
)
def test_restart_refuses_a_checkpoint_without_the_interface_history(
    fresh_taichi_cpu_runtime_per_test, tmp_path, missing
):
    """A checkpoint that lacks one of the history fields is refused, not half restored."""
    directory = _saved_source(tmp_path)
    path = directory / "step_00000001"
    with np.load(path / "fields.npz", allow_pickle=False) as data:
        assert missing in data.files
        arrays = {name: data[name] for name in data.files if name != missing}
    np.savez_compressed(path / "fields.npz", **arrays)
    metadata_path = path / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["field_names"] = sorted(arrays)
    metadata["n_fields"] = len(arrays)
    del metadata["field_schema"][missing]
    metadata_path.write_text(json.dumps(metadata))

    _assert_restart_refused(
        tmp_path, directory, rf"Checkpoint field schema.*missing=\['{missing}'\]"
    )


def test_checkpoint_of_a_precrack_only_interface_restarts_and_is_told_from_an_intact_one(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    directory = tmp_path / "checkpoints"
    raw = _raw(tmp_path, intact=False, mesh_text=_PRECRACK_ONLY_MESH)
    raw["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": str(directory)}
    source = _initialized(raw)
    sim = sim_of(source)
    coh = sim.cohesive_element

    # Column A opened wide, column B closed.
    u = np.zeros((N_NODES, 3))
    u[A_UPPER_BLOCK, 2] = WIDE_OPENING
    u[B_UPPER_BLOCK, 2] = -2.0 * ONSET_N
    sim.Displacement.from_numpy(u)
    mechanical(source).commit_step(sim)
    expected = _history(coh)
    np.testing.assert_allclose(expected["max_delta"][0], WIDE_OPENING, rtol=1e-10)
    np.testing.assert_array_equal(expected["max_delta"][1], 0.0)
    np.testing.assert_array_equal(expected["damage"], 1.0)
    source.strategy._time = 1.0
    source.strategy._checkpoint_save(1)

    # The identity names the one block and its role.
    metadata = json.loads((directory / "step_00000001" / "metadata.json").read_text())
    saved = metadata["identity"]["cohesive_interface"]
    assert [(block["role"], block["name"]) for block in saved["blocks"]] == [
        ("precracked", "COH_PRE")
    ]

    raw["restart"] = {"restart_from": str(directory)}
    target = _initialized(raw)
    restored = sim_of(target).cohesive_element
    np.testing.assert_allclose(expected["opening_n"][0], WIDE_OPENING, rtol=1e-10)
    for name in _history(restored):
        getattr(restored, name).fill(0.0)
    assert target.strategy._checkpoint_load()[:2] == (1, 1.0)
    for name, values in _history(restored).items():
        np.testing.assert_array_equal(values, expected[name.removesuffix("_new")])

    # The same faces read as the intact block are another interface: same rows, same
    # connectivity, but they would start bonded.
    _assert_restart_refused(
        tmp_path,
        directory,
        "cohesive_interface",
        mesh_text=_PRECRACK_ONLY_MESH,
        precrack=False,
        cohesive_block="COH_PRE",
    )


# ----------------------------------------------------------------------------- cut-back


def test_rolled_back_step_leaves_no_rejected_opening_to_promote(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """The step snapshot holds the interface history, the staged trial included."""
    manager = _initialized(_raw(tmp_path))
    sim = sim_of(manager)
    coh = sim.cohesive_element
    assert manager.strategy._cohesive_element() is coh
    # An accepted state: the trial history equals the committed one.
    mechanical(manager).commit_step(sim)
    accepted = _history(coh)
    np.testing.assert_array_equal(accepted["damage_new"], accepted["damage"])
    np.testing.assert_array_equal(accepted["max_delta_new"], accepted["max_delta"])
    np.testing.assert_array_equal(accepted["damage"][INTACT], 0.0)

    snapshot = manager.strategy._step_snapshot(checked_material_trial=False)
    snapshot.take()
    # A trial that damages the intact interface and opens the crack.
    u = np.zeros((N_NODES, 3))
    u[A_UPPER_BLOCK, 2] = 2.0 * ONSET_N
    u[B_UPPER_BLOCK, 2] = WIDE_OPENING
    sim.Displacement.from_numpy(u)
    unprojected_residual(manager)
    staged = _history(coh)
    assert np.all(staged["damage_new"][INTACT] > 0.4)
    assert np.all(staged["max_delta_new"][PRECRACKED] > accepted["max_delta"][PRECRACKED])
    np.testing.assert_array_equal(staged["damage"], accepted["damage"])
    np.testing.assert_array_equal(staged["max_delta"], accepted["max_delta"])

    # The step is rejected; promoting the staged trial right away must change nothing.
    snapshot.restore()
    coh.commit_history()
    for name, values in _history(coh).items():
        np.testing.assert_array_equal(values, accepted[name])


def test_lagging_mixed_mode_opening_survives_a_rejected_trial_and_a_restart(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """A viscous point committed behind its target at a mixed-mode opening, then a rejected
    trial, a checkpoint and a restart: both history pairs come back as committed, and holding
    the opening books Y times the damage increment of the next step."""
    eta, dt = 1.0e-3, 1.0e-3
    directory = tmp_path / "checkpoints"
    raw = _raw(tmp_path, eta_visc=eta)
    raw["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": str(directory)}
    source = _initialized(raw)
    sim = sim_of(source)
    coh = sim.cohesive_element
    operator = mechanical(source)

    slide, opening = 0.8 * ONSET_S, 1.5 * ONSET_N
    u = np.zeros((N_NODES, 3))
    u[A_UPPER_BLOCK] = (slide, 0.0, opening)
    sim.Displacement.from_numpy(u)
    with time_increment(operator, dt):
        operator.commit_step(sim)
    committed = _history(coh)
    lag = coh.held_dissipation(sim.position, sim.Displacement, dt)
    assert lag > 0.0  # the damage lags its target
    assert 0.0 < committed["damage"][INTACT].min() < committed["damage"][INTACT].max() < 1.0
    np.testing.assert_allclose(committed["opening_n"][INTACT], opening, rtol=1e-9)
    np.testing.assert_allclose(committed["opening_s"][INTACT], slide, rtol=1e-9)

    # A trial at another mixity, staged and then rejected.
    snapshot = source.strategy._step_snapshot(checked_material_trial=False)
    snapshot.take()
    trial = u.copy()
    trial[A_UPPER_BLOCK] = (0.2 * slide, 0.0, 3.0 * opening)
    sim.Displacement.from_numpy(trial)
    with time_increment(operator, dt):
        unprojected_residual(source)
    staged = _history(coh)
    for name in ("damage", "opening_n", "opening_s"):
        assert np.all(staged[f"{name}_new"][INTACT] != committed[name][INTACT]), name
    snapshot.restore()
    np.testing.assert_array_equal(sim.Displacement.to_numpy(), u)

    source.strategy._time = 1.0
    source.strategy._checkpoint_save(1)
    raw["restart"] = {"restart_from": str(directory)}
    target = _initialized(raw)
    restored_sim = sim_of(target)
    restored = restored_sim.cohesive_element
    for name in _history(restored):
        getattr(restored, name).fill(0.0 if name.endswith("_new") else 7.0)
    assert target.strategy._checkpoint_load()[:2] == (1, 1.0)
    for name, values in _history(restored).items():
        np.testing.assert_array_equal(values, committed[name.removesuffix("_new")], err_msg=name)
    np.testing.assert_array_equal(restored_sim.Displacement.to_numpy(), u)

    # Hold the opening for one more step.
    X, U = restored_sim.position, restored_sim.Displacement
    grad = ti.Vector.field(3, ti.f64, shape=N_NODES)
    M = ti.field(ti.f64, shape=())
    restored.dissipation_accumulate(X, U, grad, M, dt)
    restored._force_pass1(X, U, dt)
    history = _history(restored)
    n, s = history["opening_n"], history["opening_s"]
    y = 0.5 * (K_N * np.maximum(n, 0.0) ** 2 + K_S * s**2)
    increment = history["damage_new"] - history["damage"]
    assert np.all(increment[INTACT] > 0.0)
    expected = float(np.sum(restored.quadrature_areas(X) * y * increment))
    assert M[None] == pytest.approx(expected, rel=1e-12)
    assert M[None] == pytest.approx(lag, rel=1e-12)


# ----------------------------------------------------------------------------- factory


def _law(eta_visc=0.0):
    from ticonstit.Cohesive import CohesiveLaw

    return CohesiveLaw(params=_cohesive_card(eta_visc)["Cohesive"], law_kind="bk")


def _build(
    blocks, *, precrack="PRE", intact="COH", tangent="assembled", eta_visc=0.0, materials=None
):
    """Run ``_build_cohesive_element`` on a mesh that holds ``blocks`` in ``El_dict`` only.

    ``materials`` are the built material objects by card id (default: one cohesive law, id 1).
    """
    from types import SimpleNamespace

    from tifem.Sim_managers.factories.component_factory import _build_cohesive_element

    mesh_cfg = SimpleNamespace(
        cohesive_block=intact,
        precrack_block=precrack,
        cohesive_quadrature="newton_cotes",
        cohesive_tangent=tangent,
    )
    mesh = SimpleNamespace(
        El_dict={name: {"connectivity": rows} for name, rows in blocks.items()},
        el_type_names=["hexahedron"],
        surfaces={},
    )
    sim = SimpleNamespace(cohesive_element=None)
    _build_cohesive_element(
        config=SimpleNamespace(mesh=mesh_cfg),
        sim=sim,
        mesh=mesh,
        materials={1: _law(eta_visc)} if materials is None else materials,
        ti_type=ti.f64,
    )
    return sim.cohesive_element


def _rows(n_elem, width, start=0):
    return np.arange(start, start + n_elem * width, dtype=np.int32).reshape(n_elem, width)


def test_factory_appends_the_precrack_rows_and_seeds_only_them(fresh_taichi_cpu_runtime_per_test):
    intact, failed = _rows(2, 8), _rows(3, 8, start=100)
    coh = _build({"COH": intact, "PRE": failed})

    np.testing.assert_array_equal(coh.connectivity.to_numpy(), np.vstack([intact, failed]))
    history = _history(coh)
    for name in ("max_delta", "max_delta_new"):
        np.testing.assert_array_equal(history[name], 0.0)
    for name in ("damage", "damage_new"):
        np.testing.assert_array_equal(history[name][:2], 0.0)
        np.testing.assert_array_equal(history[name][2:], 1.0)


def test_factory_refuses_blocks_of_different_face_types(fresh_taichi_cpu_runtime_per_test):
    with pytest.raises(RuntimeError, match="same face type"):
        _build({"COH": _rows(2, 16), "PRE": _rows(2, 8, start=100)})


def test_factory_names_a_precrack_block_missing_from_the_mesh(fresh_taichi_cpu_runtime_per_test):
    with pytest.raises(RuntimeError, match=r"config\.mesh\.precrack_block='PRE'"):
        _build({"COH": _rows(2, 8)})


def _assert_every_row_seeded(coh, rows):
    np.testing.assert_array_equal(coh.connectivity.to_numpy(), rows)
    history = _history(coh)
    for name in ("max_delta", "max_delta_new"):
        np.testing.assert_array_equal(history[name], 0.0)
    for name in ("damage", "damage_new"):
        np.testing.assert_array_equal(history[name], 1.0)


def test_factory_builds_the_interface_from_the_precrack_block_alone(
    fresh_taichi_cpu_runtime_per_test,
):
    failed = _rows(3, 8, start=100)
    _assert_every_row_seeded(_build({"PRE": failed}, intact=None), failed)


@pytest.mark.parametrize("width", [8, 16, 0])
def test_factory_accepts_an_intact_block_without_faces(fresh_taichi_cpu_runtime_per_test, width):
    """An intact block with no rows adds nothing, whatever column count it was stored with."""
    failed = _rows(3, 8, start=100)
    coh = _build({"COH": np.zeros((0, width), dtype=np.int32), "PRE": failed})
    _assert_every_row_seeded(coh, failed)


def test_factory_still_names_an_intact_block_missing_from_the_mesh(
    fresh_taichi_cpu_runtime_per_test,
):
    """Leaving ``cohesive_block`` out is how a pre-crack-only interface is asked for; a block
    that is named must be found."""
    with pytest.raises(RuntimeError, match=r"config\.mesh\.cohesive_block='COH'"):
        _build({"PRE": _rows(3, 8, start=100)})


def test_factory_refuses_an_interface_without_faces(fresh_taichi_cpu_runtime_per_test):
    with pytest.raises(RuntimeError, match="resolved to no faces"):
        _build({"PRE": np.zeros((0, 8), dtype=np.int32)}, intact=None)


@pytest.mark.parametrize(
    "as_listed_again",
    [
        lambda pair: pair,
        lambda pair: np.concatenate([np.roll(pair[:4], 1), np.roll(pair[4:], 1)]),
        lambda pair: np.concatenate([pair[4:], pair[:4]]),
    ],
    ids=["same_order", "starting_at_another_corner", "sides_exchanged"],
)
def test_factory_refuses_a_face_pair_listed_in_both_blocks(
    fresh_taichi_cpu_runtime_per_test, as_listed_again
):
    """A face pair is its eight nodes, in whatever order the second block writes them."""
    intact = _rows(2, 8)
    failed = np.vstack([_rows(1, 8, start=100), as_listed_again(intact[1])]).astype(np.int32)

    with pytest.raises(
        RuntimeError,
        match=r"1 face pair\(s\) are listed in both config\.mesh\.cohesive_block='COH' and "
        r"config\.mesh\.precrack_block='PRE' \(first: nodes \[8, 9, 10, 11, 12, 13, 14, 15\]\)",
    ):
        _build({"COH": intact, "PRE": failed})


def test_factory_accepts_blocks_that_share_nodes_but_no_face(fresh_taichi_cpu_runtime_per_test):
    """A crack front: the pre-cracked face shares an edge with the intact face next to it."""
    intact = np.array([[0, 1, 2, 3, 10, 11, 12, 13]], dtype=np.int32)
    failed = np.array([[1, 4, 5, 2, 11, 14, 15, 12]], dtype=np.int32)
    coh = _build({"COH": intact, "PRE": failed})

    np.testing.assert_array_equal(coh.connectivity.to_numpy(), np.vstack([intact, failed]))
    np.testing.assert_array_equal(coh.damage.to_numpy()[0], 0.0)
    np.testing.assert_array_equal(coh.damage.to_numpy()[1], 1.0)


@pytest.mark.parametrize("card_ids", [(1, 2), (2, 1)], ids=["as_written", "cards_reversed"])
def test_factory_binds_the_first_of_two_cohesive_laws(fresh_taichi_cpu_runtime_per_test, card_ids):
    materials = {card: _law() for card in card_ids}
    coh = _build({"PRE": _rows(3, 8)}, intact=None, materials=materials)

    assert coh.law is materials[card_ids[0]]
    np.testing.assert_array_equal(coh.damage.to_numpy(), 1.0)


def test_interface_identity_names_the_card_of_the_only_cohesive_law(
    fresh_taichi_cpu_runtime_per_test,
):
    """The card id comes from the built materials, wherever the card stands among them."""
    from types import SimpleNamespace

    from tifem.Sim_managers.strategies.checkpoint import _cohesive_interface_identity

    config = SimpleNamespace(
        mesh=SimpleNamespace(
            cohesive_block=None, precrack_block="PRE", cohesive_quadrature="newton_cotes"
        )
    )
    mesh = SimpleNamespace(El_dict={"PRE": {"connectivity": _rows(3, 8)}})
    law, other, bulk = _law(), _law(), object()

    for materials in ({0: bulk, 7: law}, {7: law, 0: bulk}):
        identity, unrecorded = _cohesive_interface_identity(config, mesh, materials)
        assert identity["law"] == {"card": 7}
        assert [block["role"] for block in identity["blocks"]] == ["precracked"]
        assert unrecorded == ()

    # With two cohesive laws no card is named, in either order, and the choice between them
    # is reported as state a checkpoint does not contain.
    identities = []
    for materials in ({1: law, 2: other, 0: bulk}, {2: other, 1: law, 0: bulk}):
        identity, unrecorded = _cohesive_interface_identity(config, mesh, materials)
        assert "law" not in identity
        assert len(unrecorded) == 1
        assert "Cohesive material cards with ids [1, 2]" in unrecorded[0]
        identities.append(identity)
    assert identities[0] == identities[1]

    # A run without an interface has neither.
    no_interface = SimpleNamespace(mesh=SimpleNamespace(cohesive_block=None, precrack_block=None))
    assert _cohesive_interface_identity(no_interface, mesh, {1: law, 2: other}) == (None, ())

    # An interface cannot have been built without a cohesive law.
    for materials in ({0: bulk}, None):
        with pytest.raises(ValueError, match="built cohesive material card"):
            _cohesive_interface_identity(config, mesh, materials)


# ----------------------------------------------------------------------------- element


def test_seed_failed_checks_its_arguments_and_leaves_other_rows_alone(
    fresh_taichi_cpu_runtime_per_test,
):
    coh = _build({"COH": _rows(4, 8)}, precrack=None)
    for values in _history(coh).values():
        np.testing.assert_array_equal(values, 0.0)

    with pytest.raises(ValueError, match="element indices"):
        coh.seed_failed([4])
    with pytest.raises(ValueError, match="element indices"):
        coh.seed_failed([-1])
    for values in _history(coh).values():
        np.testing.assert_array_equal(values, 0.0)

    coh.seed_failed([])
    for values in _history(coh).values():
        np.testing.assert_array_equal(values, 0.0)

    coh.seed_failed(np.array([3, 1, 3]))
    history = _history(coh)
    for name in ("max_delta", "max_delta_new"):
        np.testing.assert_array_equal(history[name], 0.0)
    for name in ("damage", "damage_new"):
        np.testing.assert_array_equal(history[name][[1, 3]], 1.0)
        np.testing.assert_array_equal(history[name][[0, 2]], 0.0)


def test_seed_failed_keeps_the_trial_update_staged_on_other_rows(
    fresh_taichi_cpu_runtime_per_test,
):
    coh = _build({"COH": _rows(4, 8)}, precrack=None)
    damage = np.zeros_like(coh.damage_new.to_numpy())
    damage[0] = 0.4
    opening = np.zeros_like(damage)
    opening[0] = 2.0e-7
    coh.damage_new.from_numpy(damage)
    coh.max_delta_new.from_numpy(opening)

    coh.seed_failed([1])

    history = _history(coh)
    np.testing.assert_array_equal(history["damage_new"][0], 0.4)
    np.testing.assert_array_equal(history["max_delta_new"][0], 2.0e-7)
    for name in ("damage", "max_delta"):
        np.testing.assert_array_equal(history[name][0], 0.0)
    for name in ("damage", "damage_new"):
        np.testing.assert_array_equal(history[name][1], 1.0)
        np.testing.assert_array_equal(history[name][2:], 0.0)
    for name in ("max_delta", "max_delta_new"):
        np.testing.assert_array_equal(history[name][1:], 0.0)
    # Promoting the staged trial keeps the staged row and the seeded row.
    coh.commit_history()
    np.testing.assert_array_equal(coh.damage.to_numpy()[:2, 0], [0.4, 1.0])


def _saved_with_regions(tmp_path, regions):
    """Save step 1 of a run with ``mesh.cohesive_regions``; return the checkpoint directory."""
    directory = tmp_path / "checkpoints"
    raw = _raw(tmp_path)
    raw["allow_experimental"] = True
    raw["mesh"]["cohesive_regions"] = regions
    raw["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": str(directory)}
    source = _initialized(raw)
    sim = sim_of(source)
    u = np.zeros((N_NODES, 3))
    u[A_UPPER_BLOCK, 2] = 2.0 * ONSET_N
    sim.Displacement.from_numpy(u)
    mechanical(source).commit_step(sim)
    source.strategy._time = 1.0
    source.strategy._checkpoint_save(1)
    return directory


_WEAK = {"name": "weak", "element_set": "COH", "scale": {"strength": 0.8}}


@pytest.mark.parametrize(
    "regions",
    [
        [{**_WEAK, "scale": {"strength": 0.6}}],  # same rows, other parameter values
        [{**_WEAK, "name": "other"}],  # same values, another region
        None,  # the regions removed
    ],
    ids=["other_values", "renamed", "removed"],
)
def test_restart_refuses_other_resolved_cohesive_regions(
    fresh_taichi_cpu_runtime_per_test, tmp_path, regions
):
    """The checkpoint holds the damage of rows whose law parameters came from the regions of
    the deck it was written with; a restart under other resolved regions would continue that
    damage with another law. The resolved parameter table and region assignment are part of
    the interface identity: the same regions restart, others are refused before any field is
    loaded."""
    directory = _saved_with_regions(tmp_path / "source", [_WEAK])
    metadata = json.loads((directory / "step_00000001" / "metadata.json").read_text())
    saved = metadata["identity"]["cohesive_interface"]["regions"]
    assert saved["parameters"].startswith("sha256:") and set(saved["rows"]) == {"weak"}

    raw = _raw(tmp_path / "same")
    raw["allow_experimental"] = True
    raw["mesh"]["cohesive_regions"] = [_WEAK]
    raw["restart"] = {"restart_from": str(directory)}
    assert _initialized(raw).strategy._checkpoint_load()[:2] == (1, 1.0)

    raw = _raw(tmp_path / "target")
    raw["allow_experimental"] = True
    if regions is not None:
        raw["mesh"]["cohesive_regions"] = regions
    raw["restart"] = {"restart_from": str(directory)}
    target = _initialized(raw)
    before = _history(sim_of(target).cohesive_element)
    with pytest.raises(ValueError, match="cohesive_interface"):
        target.strategy._checkpoint_load()
    for name, values in _history(sim_of(target).cohesive_element).items():
        np.testing.assert_array_equal(values, before[name])


def test_a_deck_without_regions_keeps_its_interface_identity(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """No regions: the identity has no regions entry (checkpoints of such decks unchanged)."""
    directory = _saved_source(tmp_path)
    metadata = json.loads((directory / "step_00000001" / "metadata.json").read_text())
    assert "regions" not in metadata["identity"]["cohesive_interface"]


def test_the_dissipation_energy_floor_leaves_out_the_precracked_faces(
    fresh_taichi_cpu_runtime, tmp_path
):
    """The energy floor of dissipation control is ``energy_floor_factor * sum G_Ic dA`` over
    the quadrature points that can still dissipate: a face that starts fully failed adds
    nothing (it used to count in the reference area of the whole interface)."""
    from tifem.Sim_managers.strategies._dissipation_control import energy_floor

    manager = _initialized(_raw(tmp_path / "run"))
    sim = manager.strategy._sim
    coh = sim.cohesive_element
    assert coh.reference_area(sim.position) == pytest.approx(2.0 * AREA, rel=1e-12)
    assert energy_floor(coh, sim.position, 1.0e-8) == pytest.approx(1.0e-8 * G_IC * AREA, rel=1e-12)
