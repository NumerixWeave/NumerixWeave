"""Check the curved-beam roller track refinement without a solver run."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def mesh():
    path = Path(__file__).resolve().parents[1] / "demos/30_curved_beam_four_point/gen_mesh.py"
    spec = importlib.util.spec_from_file_location("elbow", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("refine", [1, 2])
def test_default_leg_is_unchanged(mesh, refine):
    n = mesh.N_LEG * refine
    np.testing.assert_array_equal(
        mesh.leg_stations(refine, 1, 1), np.arange(n + 1) * (mesh.LEG_LENGTH / n)
    )


@pytest.mark.parametrize("support,load", [(4, 1), (1, 2), (4, 4)])
def test_only_roller_tracks_are_split(mesh, support, load):
    stations = mesh.leg_stations(1, support, load)
    step = np.diff(stations)
    x = (stations[1:] + stations[:-1]) * 500
    expected = np.where((x > 36) & (x < 39), 1 / support, np.where((x > 9) & (x < 12), 1 / load, 1))
    np.testing.assert_allclose(step * 1000, expected)
    assert np.isin(mesh.leg_stations(1, 1, 1), stations).all()
    beam = mesh.build(
        precrack_half_angle=3 * np.pi / 32, support_subdivisions=support, load_subdivisions=load
    )
    ins = beam["insertion"]
    assert ins.precrack.sum() == 12
    assert len(ins.cells) == (104 + 6 * (support + load - 2)) * mesh.N_WIDTH * mesh.N_PLY
    for side in ("outer", "inner"):
        left, right = (ins.points[beam["sets"][f"{side}_{leg}"]] for leg in ("left", "right"))
        np.testing.assert_allclose(
            np.sort(left * [-1, 1, 1], axis=0), np.sort(right, axis=0), atol=1e-15
        )
    nodes = ins.points[ins.cells]
    assert (np.linalg.det(nodes[:, [1, 3, 4]] - nodes[:, :1]) > 0).all()


@pytest.mark.parametrize("factor", [0, -1, 1.5])
def test_invalid_subdivision(mesh, factor):
    with pytest.raises(ValueError, match="positive integers"):
        mesh.build(support_subdivisions=factor)


def test_tracks_follow_the_roller_centres_and_stroke(mesh):
    import yaml

    rollers = yaml.safe_load(Path(mesh.__file__).with_name("config.yaml").read_text())["contact"][
        "rollers"
    ]
    deck = yaml.safe_load(Path(mesh.__file__).with_name("config_precrack.yaml").read_text())
    assert deck["solver"]["arc_length"]["lam_max"] == 0.13
    tracks = mesh.deck_tracks(deck)
    np.testing.assert_array_equal(tracks["support"], mesh.roller_tracks(rollers, 0.4)["support"])
    np.testing.assert_allclose(tracks["support"] * 1000, [36, 39])
    np.testing.assert_allclose(tracks["load"] * 1000, [9, 12])
    for r in rollers:
        if "travel" not in r:
            r["center"][2] += 0.002 * np.sqrt(2)
    shifted = mesh.roller_tracks(rollers, 0.4)
    np.testing.assert_allclose(shifted["support"] * 1000, [34, 37])
    longer = mesh.roller_tracks(rollers, 0.8)
    assert longer["support"][0] < shifted["support"][0]
    assert longer["load"][1] > shifted["load"][1]
