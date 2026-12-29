"""``mesh.cohesive_regions``: parts of one cohesive interface with properties of their own.

Two separate columns of two unit HEX8 blocks, built through the real mesh loader; the
interface of each column is one quad4 cohesive face, column A first. Covered: the four
selectors and their membership rules, the refusals (unknown set, empty selection, overlap,
start damage on pre-cracked faces, replacement card of another family), the regional
parameters reaching the residual, the assembled and matrix-free tangents and the matrix of
the direct solve, and ``initial_damage: 1`` against ``mesh.precrack_block``. A two-region DCB
closes the file: the weak half of the width delaminates first.
"""

import numpy as np
import pytest
from _helpers.roller_decks import deck, elastic, fixed, mechanical, ramp, sim_of

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

# Column A at x in [0, 1], column B at x in [2, 3]; in each column the lower and the upper
# block have coincident nodes at z = 0. COH holds both interfaces (A first); COH_A / COH_B
# one each, and COH_PRE (with COH_INTACT) splits them as an intact and a pre-cracked block.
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
5, 7
*ELSET, ELSET=COH_TOP
6, 8
*ELSET, ELSET=COH_A
5
*ELSET, ELSET=COH_B_TOP
8
*ELSET, ELSET=COH_INTACT
5
*ELSET, ELSET=COH_INTACT_TOP
6
*ELSET, ELSET=COH_PRE
7
*ELSET, ELSET=COH_PRE_TOP
8
*NSET, NSET=bottom
1, 2, 3, 4, 17, 18, 19, 20
*NSET, NSET=top
13, 14, 15, 16, 29, 30, 31, 32
*NSET, NSET=a_upper_face
9, 10, 11, 12
*NSET, NSET=a_two_nodes
5, 6
*NSET, NSET=everywhere
1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32
"""
A, B = 0, 1  # rows of the cohesive element
N_NODES = 32
A_UPPER_BLOCK, B_UPPER_BLOCK = np.arange(8, 16), np.arange(24, 32)
A_UPPER, B_UPPER = np.arange(8, 12), np.arange(24, 28)

E = 200.0e9
SIGMA_N, SIGMA_S = 30.0e6, 60.0e6
G_IC, G_IIC = 280.0, 800.0
K_N, K_S = 1.0e14, 4.0e13
BK_ETA = 1.45
ONSET_N, ONSET_S = SIGMA_N / K_N, SIGMA_S / K_S
LAW = {
    "law": "bk",
    "sigma_n": SIGMA_N,
    "sigma_s": SIGMA_S,
    "G_Ic": G_IC,
    "G_IIc": G_IIC,
    "K_n": K_N,
    "K_s": K_S,
    "bk_eta": BK_ETA,
}
#: Factors of the scaled column, one per parameter, so a mix-up of two shows.
SCALE = {"sigma_n": 0.5, "sigma_s": 0.8, "G_Ic": 2.0, "G_IIc": 0.5, "K_n": 2.0, "K_s": 3.0}
SCALED_LAW = {**LAW, **{name: LAW[name] * f for name, f in SCALE.items()}}
BOX_A = {"min": [-0.5, -0.5, -0.5], "max": [1.5, 1.5, 0.5]}


def _card(law=None):
    return {"id": 1, "regions": [9], "type": "Cohesive", "Cohesive": dict(law or LAW)}


def _raw(
    tmp_path,
    regions=None,
    *,
    law=None,
    block="COH",
    precrack=None,
    linear_solver=None,
    preconditioner=None,
    bulk_modulus=E,
    **solver,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh_file = tmp_path / "two_columns.inp"
    mesh_file.write_text(_MESH, encoding="utf-8")
    raw = deck(
        tmp_path,
        rollers=None,
        dirichlet=solver.pop("dirichlet", [fixed("bottom")]),
        materials=[elastic(0, [1, 2], bulk_modulus, nu=0.0), _card(law)],
        **solver,
    )
    raw["mesh"] = {
        "file": str(mesh_file),
        "element_type": "hex8",
        "dim": 3,
        "integration": "full",
        "cohesive_quadrature": "newton_cotes",
        "cohesive_block": block,
    }
    if precrack is not None:
        raw["mesh"]["precrack_block"] = precrack
    for key, value in (("linear_solver", linear_solver), ("preconditioner", preconditioner)):
        if value is not None:
            raw["solver"]["mechanical"][key] = value
    if regions is not None:
        raw["mesh"]["cohesive_regions"] = regions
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
    out, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        out.append(str(error))
        error = error.__cause__ or error.__context__
    return " | ".join(out)


def _refusal(raw):
    with pytest.raises(Exception) as info:
        _initialized(raw)
    return _messages(info.value)


def _scaled_region(selector, name="weak"):
    return {"name": name, **selector, "scale": dict(SCALE)}


def _point(law):
    from ticonstit.Cohesive import CohesiveLaw

    return np.array([float(law[name]) for name in CohesiveLaw.POINT_PARAMS])


# ----------------------------------------------------------------------------- selection

SELECTORS = {
    "element_set_lower_face": {"element_set": "COH_A"},
    "element_set_upper_face": {"element_set": "COH_B_TOP"},
    "node_set_upper_face": {"node_set": "a_upper_face"},
    "box_centroid": {"box": BOX_A},
    "sphere_centroid": {"sphere": {"center": [2.5, 0.5, 0.0], "radius": 0.1}},
}
SELECTED = {
    "element_set_lower_face": [A],
    "element_set_upper_face": [B],
    "node_set_upper_face": [A],
    "box_centroid": [A],
    "sphere_centroid": [B],
}


@pytest.mark.parametrize("selector", sorted(SELECTORS))
def test_each_selector_picks_its_rows_and_only_they_get_the_scaled_law(tmp_path, selector):
    manager = _manager(_raw(tmp_path, [_scaled_region(SELECTORS[selector])]))
    coh = sim_of(manager).cohesive_element
    rows = SELECTED[selector]

    np.testing.assert_array_equal(coh.region_rows["weak"], rows)
    table = coh.law_params.to_numpy()
    for row in (A, B):
        expected = _point(SCALED_LAW if row in rows else LAW)
        np.testing.assert_array_equal(table[row], expected)


def test_node_set_needs_a_whole_face(tmp_path):
    """Two nodes of a face are not the face: the selection is empty and refused."""
    text = _refusal(_raw(tmp_path, [_scaled_region({"node_set": "a_two_nodes"}, "partial")]))
    assert "mesh.cohesive_regions[0] ('partial').node_set selects no element" in text


def test_box_and_sphere_test_the_centroid_on_the_boundary_inclusive(tmp_path):
    """The centroid of column A is (0.5, 0.5, 0); a box whose face passes through it holds A."""
    box = {"min": [0.5, 0.5, 0.0], "max": [0.5, 0.5, 0.0]}
    sphere = {"center": [0.5, 0.5, 1.0], "radius": 1.0}
    manager = _manager(
        _raw(
            tmp_path,
            [
                {"name": "point_box", "box": box, "scale": {"K_n": 2.0}},
                {"name": "touching_sphere", "sphere": sphere, "initial_damage": 0.25},
            ],
        )
    )
    rows = sim_of(manager).cohesive_element.region_rows
    np.testing.assert_array_equal(rows["point_box"], [A])
    np.testing.assert_array_equal(rows["touching_sphere"], [A])


# ----------------------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    ("selector", "expected"),
    [
        (
            {"element_set": "NOPE"},
            "mesh.cohesive_regions[0] ('weak').element_set: the mesh has no face set 'NOPE'",
        ),
        (
            {"node_set": "nope"},
            "mesh.cohesive_regions[0] ('weak').node_set: the mesh has no node set 'nope'",
        ),
        (
            {"box": {"min": [10, 10, 10], "max": [11, 11, 11]}},
            "mesh.cohesive_regions[0] ('weak').box selects no element",
        ),
        (
            {"sphere": {"center": [1.5, 0.5, 0.0], "radius": 0.5}},
            "mesh.cohesive_regions[0] ('weak').sphere selects no element",
        ),
    ],
    ids=["unknown_face_set", "unknown_node_set", "empty_box", "empty_sphere"],
)
def test_unknown_sets_and_empty_selections_are_refused_by_region_and_key(
    tmp_path, selector, expected
):
    region = {"name": "weak", "scale": {"strength": 0.5}, **selector}
    assert expected in _refusal(_raw(tmp_path, [region]))


def test_two_parameter_regions_on_one_element_are_refused(tmp_path):
    regions = [
        _scaled_region({"box": BOX_A}, "first"),
        {"name": "second", "element_set": "COH_A", "law": SCALED_LAW},
    ]
    text = _refusal(_raw(tmp_path, regions))
    assert (
        "mesh.cohesive_regions[1] ('second') and mesh.cohesive_regions[0] ('first') both set "
        "law parameters and share 1 element(s)"
    ) in text


def test_two_damage_regions_on_one_element_are_refused(tmp_path):
    regions = [
        {"name": "half", "box": BOX_A, "initial_damage": 0.5},
        {"name": "full", "element_set": "COH_A", "initial_damage": 1.0},
    ]
    text = _refusal(_raw(tmp_path, regions))
    assert "('full') and mesh.cohesive_regions[0] ('half') both set a start damage" in text


def test_a_parameter_region_and_a_damage_region_may_overlap(tmp_path):
    regions = [
        _scaled_region({"box": BOX_A}),
        {"name": "flaw", "element_set": "COH_A", "initial_damage": 0.5},
    ]
    coh = sim_of(_manager(_raw(tmp_path, regions))).cohesive_element
    np.testing.assert_array_equal(coh.law_params.to_numpy()[A], _point(SCALED_LAW))
    np.testing.assert_array_equal(coh.damage.to_numpy()[A], 0.5)
    np.testing.assert_array_equal(coh.damage.to_numpy()[B], 0.0)


def test_start_damage_on_precracked_faces_is_refused(tmp_path):
    raw = _raw(
        tmp_path,
        [{"name": "again", "element_set": "COH_PRE", "initial_damage": 1.0}],
        block="COH_INTACT",
        precrack="COH_PRE",
    )
    text = _refusal(raw)
    assert (
        "mesh.cohesive_regions[0] ('again').initial_damage: 1 selected element(s) belong to "
        "mesh.precrack_block" in text
    )


@pytest.mark.parametrize(
    ("change", "key"),
    [({"law": "bilinear"}, "law.law"), ({"eta_visc": 1.0e-3}, "law.eta_visc")],
    ids=["law_kind", "viscosity"],
)
def test_a_replacement_card_of_another_family_is_refused(tmp_path, change, key):
    region = {"name": "other", "box": BOX_A, "law": {**LAW, **change}}
    text = _refusal(_raw(tmp_path, [region]))
    assert f"mesh.cohesive_regions[0] ('other').{key}=" in text


def test_scaled_parameters_are_checked_like_a_law_card(tmp_path):
    """A stiffness that leaves no softening branch warns, naming nothing silently."""
    region = {"name": "brittle", "box": BOX_A, "scale": {"stiffness": 1.0e-4}}
    with pytest.warns(UserWarning, match="no softening branch"):
        _manager(_raw(tmp_path, [region]))


# ----------------------------------------------------------------------------- seams


def _set_jump(manager, jump_a, jump_b):
    u = np.zeros((N_NODES, 3))
    u[A_UPPER_BLOCK] = jump_a
    u[B_UPPER_BLOCK] = jump_b
    sim_of(manager).Displacement.from_numpy(u)


# Mixed-mode jumps past onset: column A softens under either law.
JUMP_A = (1.5 * ONSET_S, 0.4 * ONSET_S, 1.2 * ONSET_N)
JUMP_B = (0.6 * ONSET_S, 0.0, 1.5 * ONSET_N)


def _seams(manager):
    """Residual, interface tangent parts (direct-solve matrix) and secant moduli at the jumps."""
    op = mechanical(manager)
    sim = sim_of(manager)
    _set_jump(manager, JUMP_A, JUMP_B)
    _, eval_residual, _ = manager.strategy._newton_callbacks(None)
    eval_residual()
    residual = np.asarray(sim.Force.to_numpy(), dtype=np.float64).copy()
    op.update_operator(state=sim, policy={"force": True})
    blocks, conn = op.tangent_interface_parts()[0]
    coh = sim.cohesive_element
    coh.Calc_Secant_Points_Cohesive(sim.position, sim.Displacement, 0.0, 1.0e-3)
    return residual, np.asarray(blocks), conn, coh.secant_element_matrices()


@pytest.mark.parametrize("tangent", ["assembled", "matrix_free"])
def test_regional_parameters_reach_residual_tangent_direct_matrix_and_secant(tmp_path, tangent):
    """Bit for bit: column A of the regional deck is column A of a deck whose one law is the
    scaled law, and column B is column B of the plain deck."""

    def run(sub, regions, law=None):
        raw = _raw(tmp_path / sub, regions, law=law, linear_solver="direct", preconditioner="none")
        raw["mesh"]["cohesive_tangent"] = tangent
        return _seams(_initialized(raw))

    regional = run("regional", [_scaled_region({"element_set": "COH_A"})])
    scaled = run("scaled", None, law=SCALED_LAW)
    plain = run("plain", None)

    for row, nodes, reference in ((A, A_UPPER, scaled), (B, B_UPPER, plain)):
        np.testing.assert_array_equal(regional[0][nodes], reference[0][nodes])
        np.testing.assert_array_equal(regional[1][row], reference[1][row])
        np.testing.assert_array_equal(regional[3][row], reference[3][row])
    np.testing.assert_array_equal(regional[2], plain[2])
    # The scaled column is a different interface: the comparison is not vacuous.
    assert np.abs(scaled[1][A] - plain[1][A]).max() > 1.0e-3 * np.abs(plain[1][A]).max()


# ----------------------------------------------------------------------------- precrack


def _pull_columns(tmp_path, sub, *, block, precrack=None, regions=None):
    """Compress then open both columns by Dirichlet steps; returns displacement and damage.

    The blocks are stiff against the interface (E = 1e17 Pa on unit blocks), so the stroke
    reaches the interface and the softening column does not snap back under displacement
    control.
    """
    stroke = 4.0 * ONSET_N
    dirichlet = [
        fixed("everywhere", ("x", "y")),
        fixed("bottom", ("z",)),
        fixed("top", ("z",), ramp(-0.5 * stroke, stroke)),
    ]
    raw = _raw(
        tmp_path / sub,
        regions,
        block=block,
        precrack=precrack,
        dirichlet=dirichlet,
        n_steps=4,
        bulk_modulus=1.0e17,
        rtol=1.0e-10,
        atol=1.0e-12,
        linear_solver="direct",
        preconditioner="none",
    )
    manager = _manager(raw)
    manager.run()
    sim = sim_of(manager)
    return (
        np.asarray(sim.Displacement.to_numpy()),
        np.asarray(sim.cohesive_element.damage.to_numpy()),
        np.asarray(sim.cohesive_element.connectivity.to_numpy()),
    )


def test_initial_damage_one_equals_the_precrack_block_bit_for_bit(tmp_path):
    """Same faces, same row order (A intact first, B failed second), same seeding call: the
    two decks are the same computation, so the results agree to the last bit."""
    pre = _pull_columns(tmp_path, "precrack", block="COH_INTACT", precrack="COH_PRE")
    reg = _pull_columns(
        tmp_path,
        "region",
        block="COH",
        regions=[{"name": "delamination", "element_set": "COH_PRE", "initial_damage": 1.0}],
    )
    np.testing.assert_array_equal(reg[2], pre[2])
    np.testing.assert_array_equal(reg[1], pre[1])
    np.testing.assert_array_equal(reg[0], pre[0])
    # Column B started failed and column A was damaged by the opening.
    assert np.all(pre[1][B] == 1.0)
    assert pre[1][A].max() > 0.0


# ----------------------------------------------------------------------------- two-region DCB


def _dcb_mesh(path, *, length, a0, width, h, nl, nw):
    """A DCB through the real loader: two arms of one element layer, bonded from x = a0 on.

    Arms span y in [0, width] with ``nw`` columns; the bonded faces are COH (lower arm) and
    COH_top (upper arm). Node sets: clamp (x = length), mouth_top / mouth_bot (x = 0).
    """
    xs = np.linspace(0.0, length, nl + 1)
    ys = np.linspace(0.0, width, nw + 1)
    ids = {}
    lines = []
    nid = 0
    for arm, zs in (("bot", (-h, 0.0)), ("top", (0.0, h))):
        for k, z in enumerate(zs):
            for j, y in enumerate(ys):
                for i, x in enumerate(xs):
                    nid += 1
                    ids[arm, k, j, i] = nid
                    lines.append(f"{nid}, {float(x)!r}, {float(y)!r}, {float(z)!r}")
    hexes = {"bot": [], "top": []}
    eid = 0
    for arm in ("bot", "top"):
        for j in range(nw):
            for i in range(nl):
                eid += 1
                n = [
                    ids[arm, k, jj, ii]
                    for k in (0, 1)
                    for jj, ii in ((j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i))
                ]
                hexes[arm].append((eid, n))
    faces = {"bot": [], "top": []}
    for arm, k in (("bot", 1), ("top", 0)):
        for j in range(nw):
            for i in range(nl):
                if xs[i] < a0 - 1e-12:
                    continue
                eid += 1
                faces[arm].append(
                    (
                        eid,
                        [
                            ids[arm, k, jj, ii]
                            for jj, ii in ((j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i))
                        ],
                    )
                )

    def nset(name, pick):
        nodes = sorted(v for key, v in ids.items() if pick(*key))
        return f"*NSET, NSET={name}\n" + "\n".join(
            ", ".join(map(str, nodes[i : i + 12])) for i in range(0, len(nodes), 12)
        )

    def elset(name, rows):
        idx = [str(e) for e, _ in rows]
        return f"*ELSET, ELSET={name}\n" + "\n".join(
            ", ".join(idx[i : i + 12]) for i in range(0, len(idx), 12)
        )

    text = "\n".join(
        [
            "*HEADING",
            "DCB, two arms, bonded from a0 on",
            "*NODE",
            *lines,
            "*ELEMENT, TYPE=C3D8",
            *(", ".join(map(str, [e, *n])) for e, n in hexes["bot"] + hexes["top"]),
            "*ELEMENT, TYPE=S4",
            *(", ".join(map(str, [e, *n])) for e, n in faces["bot"] + faces["top"]),
            elset("REGION_1", hexes["bot"]),
            elset("REGION_2", hexes["top"]),
            elset("COH", faces["bot"]),
            elset("COH_TOP", faces["top"]),
            nset("clamp", lambda arm, k, j, i: i == nl),
            nset("mouth_top", lambda arm, k, j, i: arm == "top" and i == 0),
            nset("mouth_bot", lambda arm, k, j, i: arm == "bot" and i == 0),
        ]
    )
    path.write_text(text + "\n", encoding="utf-8")


def test_two_region_dcb_delaminates_the_weak_half_first(tmp_path):
    """A DCB whose interface is weaker (half the strength, a quarter of the toughness) on the
    half of the width y < w/2: under a growing mouth opening the weak half leads in damage,
    fails first, and at the end has failed over a longer length."""
    length, a0, width, h = 0.03, 0.01, 0.004, 0.002
    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh_file = tmp_path / "dcb.inp"
    _dcb_mesh(mesh_file, length=length, a0=a0, width=width, h=h, nl=15, nw=2)
    # Stiff arms (E = 1e13 Pa, as the DCB rig of the e2e tests) keep the displacement-
    # controlled path stable through the softening; the full mode-I opening is 1.9e-5 m on
    # the strong half and 9.3e-6 m on the weak one.
    opening = 4.0e-5
    raw = deck(
        tmp_path,
        rollers=None,
        dirichlet=[
            fixed("clamp"),
            fixed("mouth_top", ("z",), ramp(0.0, 0.5 * opening)),
            fixed("mouth_bot", ("z",), ramp(0.0, -0.5 * opening)),
            fixed("mouth_top", ("x", "y")),
            fixed("mouth_bot", ("x", "y")),
        ],
        materials=[elastic(0, [1, 2], 1.0e13, nu=0.0), _card({**LAW, "K_s": K_N})],
        n_steps=20,
        rtol=1.0e-7,
        atol=1.0e-10,
    )
    raw["solver"]["mechanical"].update(linear_solver="direct", preconditioner="none", maxiter=60)
    raw["mesh"] = {
        "file": str(mesh_file),
        "element_type": "hex8",
        "dim": 3,
        "integration": "full",
        "cohesive_quadrature": "newton_cotes",
        "cohesive_block": "COH",
        "cohesive_regions": [
            {
                "name": "weak_half",
                "box": {"min": [0.0, 0.0, -h], "max": [length, 0.5 * width, h]},
                "scale": {"strength": 0.5, "toughness": 0.25},
            }
        ],
    }
    manager = _manager(raw)
    coh = sim_of(manager).cohesive_element
    weak = np.zeros(coh.n_elements, dtype=bool)
    weak[coh.region_rows["weak_half"]] = True
    assert 0 < weak.sum() < coh.n_elements

    history = []
    original = manager.strategy._step

    def step():
        result = original()
        history.append(np.asarray(coh.damage.to_numpy(), dtype=np.float64).copy())
        return result

    manager.strategy._step = step
    manager.run()
    assert len(history) == 20

    peak_weak = np.array([d[weak].max() for d in history])
    peak_strong = np.array([d[~weak].max() for d in history])
    first_failure = next(k for k, d in enumerate(history) if (d >= 1.0).any())
    strong_failure = next((k for k, d in enumerate(history) if (d[~weak] >= 1.0).any()), None)
    # The weak half fails first, and while the strong half has not failed its damage leads.
    assert (history[first_failure][~weak] < 1.0).all()
    assert strong_failure is None or strong_failure > first_failure
    lead = slice(0, strong_failure)
    assert (peak_weak[lead] > peak_strong[lead]).all(), (peak_weak, peak_strong)
    failed_weak = int((history[-1][weak] >= 1.0).any(axis=1).sum())
    failed_strong = int((history[-1][~weak] >= 1.0).any(axis=1).sum())
    assert failed_weak > failed_strong
