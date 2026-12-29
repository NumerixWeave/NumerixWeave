"""Regional parameters and start damage of ``CohesiveInterface`` on a single-element patch.

Two unit quad4 faces side by side in one element block: row 0 keeps the law's parameters,
row 1 gets a ``mesh.cohesive_regions`` scale through the same resolver the component factory
uses. Under a monotone opening in pure mode I and in pure mode II, the peak traction of row 1
is the scaled strength and the work of separation is the scaled toughness of that mode,
while row 0 keeps the unscaled values. ``seed_damage`` starts a row on its secant.
"""

import gc

import numpy as np
import pytest
import taichi as ti

PARAMS = {
    "sigma_n": 30.0e6,
    "sigma_s": 60.0e6,
    "G_Ic": 280.0,
    "G_IIc": 800.0,
    "K_n": 1.0e14,
    "K_s": 4.0e13,
    "bk_eta": 1.45,
}
#: One factor per parameter, distinct per mode, so a mode or a parameter mix-up shows.
SCALE = {"sigma_n": 0.5, "sigma_s": 0.8, "G_Ic": 2.0, "G_IIc": 0.5, "K_n": 2.0, "K_s": 3.0}
SCALED = {**PARAMS, **{name: PARAMS[name] * f for name, f in SCALE.items()}}
MODES = {
    "mode_I": {"axis": 2, "sigma": "sigma_n", "G": "G_Ic", "K": "K_n"},
    "mode_II": {"axis": 0, "sigma": "sigma_s", "G": "G_IIc", "K": "K_s"},
}


@pytest.fixture(autouse=True)
def ti_scope():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _patch(regions=None, law_kind="bk"):
    """Two unit quad4 faces at x in [0, 1] (row 0) and x in [2, 3] (row 1), resolved regions."""
    from ticonstit.Cohesive import CohesiveLaw
    from tifem.Elements.CohesiveInterface import CohesiveInterface
    from tifem.Ref_elements.face_elements import FaceQuad4
    from tifem.Sim_managers.config.schema import CohesiveRegion
    from tifem.Sim_managers.factories.cohesive_regions import resolve_regions

    square = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    right = square + np.array([2.0, 0.0, 0.0])
    X = np.concatenate([square, square, right, right])
    conn = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]], dtype=np.int32)
    law = CohesiveLaw(params=PARAMS, law_kind=law_kind)
    resolved = resolve_regions(
        [CohesiveRegion(**r) for r in regions or []],
        law=law,
        connectivity=conn,
        coords=X,
        surfaces={},
        point_sets={},
        precracked_rows=np.zeros(0, dtype=np.int64),
    )
    elem = CohesiveInterface(
        2, face=FaceQuad4(rule="newton_cotes"), law=law, point_params=resolved.point_params
    )
    elem.set_connectivity(conn)
    for rows, damage in resolved.damage_seeds:
        elem.seed_damage(rows, damage)
    return elem, X


RIGHT_FACE = {"name": "weak", "box": {"min": [1.5, -1.0, -1.0], "max": [3.5, 2.0, 1.0]}}


class _Driver:
    """Node fields of the patch, allocated once (each allocation adds a Taichi SNode tree)."""

    def __init__(self, elem, X):
        self.elem = elem
        self.X = X
        self.fields = [ti.Vector.field(3, dtype=ti.f64, shape=X.shape[0]) for _ in range(3)]
        self.fields[0].from_numpy(X)

    def top_force(self, jumps, commit=True):
        """Total force on the upper face of each row for a uniform jump per row, ``(2, 3)``."""
        U = np.zeros_like(self.X)
        U[4:8] = jumps[0]
        U[12:16] = jumps[1]
        X, Uf, F = self.fields
        Uf.from_numpy(U)
        F.fill(0.0)
        self.elem.Calc_Inner_Force_Cohesive(X, Uf, F, dt=0.0, commit=commit)
        force = F.to_numpy()
        return np.array([force[4:8].sum(axis=0), force[12:16].sum(axis=0)])

    def curve(self, axis, breakpoints):
        """Monotone opening along ``axis`` through ``breakpoints``: openings, row tractions."""
        openings = np.unique(np.concatenate([[0.0], breakpoints]))
        tractions = []
        for delta in openings:
            jump = np.zeros(3)
            jump[axis] = delta
            tractions.append(self.top_force((jump, jump))[:, axis])
        return openings, np.asarray(tractions)


@pytest.mark.parametrize("mode", sorted(MODES))
def test_scale_sets_peak_traction_and_work_of_separation_per_mode(mode):
    """Bilinear in a pure mode: peak sigma at sigma / K, zero at 2 G / sigma. With the
    openings of both rows' corners among the samples the trapezoid rule is exact."""
    m = MODES[mode]
    elem, X = _patch([{**RIGHT_FACE, "scale": dict(SCALE)}])
    corners = []
    for p in (PARAMS, SCALED):
        onset, final = p[m["sigma"]] / p[m["K"]], 2.0 * p[m["G"]] / p[m["sigma"]]
        corners += [onset, final, 1.5 * final]
    samples = np.concatenate([corners, np.linspace(0.0, max(corners), 200)])
    openings, traction = _Driver(elem, X).curve(m["axis"], samples)

    # The element forms the jump as x_top - x_bot of current positions: at x = 3 a jump of
    # 4e-7 m keeps about nine digits, hence 1e-8 and not the f64 round-off.
    for row, p in enumerate((PARAMS, SCALED)):
        peak = traction[:, row].max()
        np.testing.assert_allclose(peak, p[m["sigma"]], rtol=1e-8, err_msg=f"row {row}")
        work = np.trapezoid(traction[:, row], openings)
        np.testing.assert_allclose(work, p[m["G"]], rtol=1e-8, err_msg=f"row {row}")
    # Fully open: neither row carries anything.
    assert np.abs(traction[-1]).max() <= 1e-9 * PARAMS[m["sigma"]]


def test_group_factors_scale_both_modes():
    elem, _ = _patch(
        [{**RIGHT_FACE, "scale": {"strength": 0.9, "toughness": 0.8, "stiffness": 1.5}}]
    )
    table = dict(zip(elem.law.POINT_PARAMS, elem.law_params.to_numpy()[1], strict=True))
    for names, f in (
        (("sigma_n", "sigma_s"), 0.9),
        (("G_Ic", "G_IIc"), 0.8),
        (("K_n", "K_s"), 1.5),
    ):
        for name in names:
            assert table[name] == PARAMS[name] * f
    assert table["bk_eta"] == PARAMS["bk_eta"]
    np.testing.assert_array_equal(elem.law_params.to_numpy()[0], elem.law.point_params())


def test_replacement_card_sets_every_parameter_of_its_rows():
    card = {**SCALED, "law": "bk", "bk_eta": 2.5}
    elem, _ = _patch([{**RIGHT_FACE, "law": card}])
    table = dict(zip(elem.law.POINT_PARAMS, elem.law_params.to_numpy()[1], strict=True))
    assert table == {name: float(card[name]) for name in elem.law.POINT_PARAMS}


def test_initial_damage_starts_the_rows_on_their_secant():
    """Below onset the traction is (1 - d) K delta; in contact the full penalty stays."""
    d = 0.3
    elem, X = _patch([{**RIGHT_FACE, "initial_damage": d}])
    assert elem.law_params is None  # a damage region alone leaves the law's parameters
    np.testing.assert_array_equal(elem.damage.to_numpy(), [[0.0] * 4, [d] * 4])
    np.testing.assert_array_equal(elem.damage_new.to_numpy(), [[0.0] * 4, [d] * 4])

    opening = 0.5 * PARAMS["sigma_n"] / PARAMS["K_n"]
    driver = _Driver(elem, X)
    force = driver.top_force(([0, 0, opening], [0, 0, opening]), commit=False)
    expected = [PARAMS["K_n"] * opening, (1 - d) * PARAMS["K_n"] * opening]
    np.testing.assert_allclose(force[:, 2], expected, rtol=1e-12)
    force = driver.top_force(([0, 0, -opening], [0, 0, -opening]), commit=False)
    np.testing.assert_allclose(force[:, 2], -PARAMS["K_n"] * opening, rtol=1e-12)


def test_seed_damage_refuses_values_outside_zero_one():
    elem, _ = _patch()
    with pytest.raises(ValueError, match=r"must lie in \[0, 1\]"):
        elem.seed_damage([0], 1.5)


def test_point_params_of_the_wrong_shape_are_refused():
    from ticonstit.Cohesive import CohesiveLaw
    from tifem.Elements.CohesiveInterface import CohesiveInterface
    from tifem.Ref_elements.face_elements import FaceQuad4

    law = CohesiveLaw(params=PARAMS, law_kind="bk")
    with pytest.raises(ValueError, match=r"point_params must have shape \(2, 7\)"):
        CohesiveInterface(2, face=FaceQuad4(), law=law, point_params=np.ones((3, 7)))
