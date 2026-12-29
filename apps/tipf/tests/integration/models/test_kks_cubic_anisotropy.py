"""KKS with cubic anisotropy from a config, serially, against a NumPy reference.

- Stage 1 (the pair anisotropy and its derivative term) and stage 2 (the phase rates) on a
  perturbed three-phase state with a rotated crystal, against ``kks_cubic_reference``, which
  writes the law in the angle of the interface normal and continues the state past the walls.
- A symmetric domain against its half, for a zero-flux wall and a prescribed plane on each face.
- Zero strength gives the isotropic trajectory.
- The run entry point: the temperature stays uniform and the experimental option is recorded.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from kks_cubic_reference import model_reference, pair_index
from tipf_cubic_programs import PAIR_FIELDS, PHIS_DIRICHLET, ZETA, build, quantities, trajectory
from tipf_kks_slab_programs import QUANTITIES, Views

NAME = "cubic_case5_2d"
RTOL = 1.0e-10


#: Every face with its axis and side (0 at the minimum).
FACES = {"x_min": (0, 0), "x_max": (0, 1), "y_min": (1, 0), "y_max": (1, 1)}


def _stages(directory: Path, name: str = NAME, **overrides) -> tuple:
    """The perturbed ``phis``, the model and its fields after the two rate stages."""
    manager = build(name, directory, **overrides)
    views = Views(manager)
    views.perturb()
    phis = views.get(views.model.phis)
    views.model.compute_primary_terms()
    views.model.compute_phi_rate()
    return phis, views.model, quantities(views)


@pytest.mark.parametrize(
    ("name", "angle_deg"),
    [
        (NAME, 0.0),
        (NAME, 17.0),
        (NAME, -40.0),
        ("cubic_periodic_c_2d", 17.0),
        ("cubic_dirichlet_faces_2d", 0.0),
        ("cubic_dirichlet_faces_2d", 17.0),
    ],
)
def test_pair_fields_and_rates_match_the_reference(
    name: str, angle_deg: float, tmp_path: Path
) -> None:
    iso_phis, _, isotropic = _stages(tmp_path / "isotropic", name, zeta=None)
    phis, model, got = _stages(tmp_path / "cubic", name, angle_deg=angle_deg)
    assert np.array_equal(phis, iso_phis)
    mobility = isotropic["M_field"]
    want = model_reference(model, phis, mobility, ZETA, angle_deg)
    # The rates of a prescribed plane are never used.
    for face in PHIS_DIRICHLET.get(name, {}):
        want["phis_rates"][_plane(face)] = got["phis_rates"][_plane(face)] = 0.0
    for field in (*PAIR_FIELDS, "phis_rates"):
        scale = np.max(np.abs(want[field]))
        assert scale > 0.0
        np.testing.assert_allclose(
            got[field], want[field], rtol=0, atol=RTOL * scale, err_msg=field
        )
    # The anisotropy matters here, and equal strengths and angles make the pairs cancel.
    change = np.max(np.abs(got["phis_rates"] - isotropic["phis_rates"]))
    assert change > 1.0e-2 * np.max(np.abs(isotropic["phis_rates"]))
    total = np.abs(got["phis_rates"].sum(axis=-1))
    assert np.max(total) <= RTOL * np.max(np.abs(got["phis_rates"]))
    for a in range(3):
        for b in range(3):
            if a != b:
                scaled = mobility[..., a, b] * (2.0 - want["anisotropy"][..., pair_index(a, b)])
                np.testing.assert_allclose(got["M_field"][..., a, b], scaled, rtol=RTOL)


def _plane(face: str) -> tuple:
    """Index of the outermost cells at ``face``."""
    axis, side = FACES[face]
    return (slice(None),) * axis + (-side,)


def _start(manager, phis: np.ndarray, c: np.ndarray) -> Views:
    """Give a serial manager the state ``phis``, ``c``."""
    views = Views(manager)
    views.put(views.model.phis, phis)
    views.put(views.model.c, c)
    views.model.boundary.initial_writeback()
    return views


def _half(values: np.ndarray, face: str, cells: int) -> np.ndarray:
    """The ``cells`` planes of the full domain whose outer face ``face`` is its middle."""
    axis, side = FACES[face]
    kept = slice(-cells, None) if side == 0 else slice(0, cells)
    return values[(slice(None),) * axis + (kept,)]


@pytest.mark.parametrize("angle_deg", [0.0, 45.0])
@pytest.mark.parametrize("face", FACES)
def test_a_zero_flux_wall_is_a_mirror(face: str, angle_deg: float, tmp_path: Path) -> None:
    """Half of a symmetric domain runs as the full one does.

    Only for a crystal with an axis or a diagonal along the wall: at any other angle the mirror
    image has another crystal angle, so a full domain with one crystal is not symmetric.
    """
    axis, side = FACES[face]
    shape = (9, 8)
    x, y = np.meshgrid(*(np.arange(n, dtype=float) for n in shape), indexing="ij")
    weights = np.exp(
        np.stack([np.sin(0.9 * x + 0.5 * y), np.cos(0.6 * x - 0.8 * y), np.sin(0.7 * y)], axis=-1)
    )
    phis = weights / weights.sum(axis=-1, keepdims=True)
    # Near the equilibrium concentrations of the solids and the liquid.
    c = (phis @ np.array([0.009, 0.009, 0.954]))[..., None]
    full_shape = tuple(n * (1 + (d == axis)) for d, n in enumerate(shape))

    def mirrored(values: np.ndarray) -> np.ndarray:
        parts = (np.flip(values, axis), values)
        return np.concatenate(parts if side == 0 else parts[::-1], axis=axis)

    runs = {}
    for key, grid, state in (
        ("half", shape, (phis, c)),
        ("full", full_shape, (mirrored(phis), mirrored(c))),
    ):
        manager = build(NAME, tmp_path / key, shape=grid, angle_deg=angle_deg)
        views = _start(manager, *state)
        for step in range(5):
            manager._strategy.step(step)
        runs[key] = quantities(views)
        runs[key]["dt"] = np.asarray(float(views.model.dt[None]))
    assert runs["half"].pop("dt") == runs["full"].pop("dt")
    for name in (*QUANTITIES, *PAIR_FIELDS):
        want = _half(runs["full"][name], face, shape[axis])
        atol = RTOL * np.max(np.abs(runs["full"][name]))
        np.testing.assert_allclose(runs["half"][name], want, rtol=0, atol=atol, err_msg=name)
    # The flux towards the wall is not small there, so a wrong sign behind it would show.
    normal = runs["half"]["anisotropy_term"][..., axis]
    assert np.max(np.abs(normal[_plane(face)])) > 0.05 * np.max(np.abs(normal))


@pytest.mark.parametrize("angle_deg", [0.0, 17.0])
@pytest.mark.parametrize("face", FACES)
def test_a_prescribed_plane_is_the_middle_of_an_interface(
    face: str, angle_deg: float, tmp_path: Path
) -> None:
    """An interface cut along ``phis = (1/2, 1/2, 0)`` has the rates of the whole interface.

    One evaluation only. The state is odd about the plane, and the cells next to it read nothing
    behind it, so the crystal may have any angle.
    """
    axis, _ = FACES[face]
    cells, along = 8, 9
    n = np.arange(-(cells - 1), cells, dtype=float)[:, None]
    # The width of the interface varies along the plane.
    s = np.tanh(n / (3.0 + np.cos(0.7 * np.arange(along))))
    phis = np.stack([0.5 + 0.5 * s, 0.5 - 0.5 * s, np.zeros_like(s)], axis=-1)
    if axis == 1:
        phis = phis.transpose(1, 0, 2)
    half = _half(phis, face, cells)
    got = {}
    for key, state, prescribed in (
        ("full", phis, {}),
        ("half", half, {face: [0.5, 0.5, 0.0]}),
    ):
        manager = build(
            NAME,
            tmp_path / key,
            shape=state.shape[:2],
            angle_deg=angle_deg,
            phis_dirichlet=prescribed,
        )
        views = _start(manager, state, np.full((*state.shape[:2], 1), 0.009))
        views.model.compute_primary_terms()
        views.model.compute_phi_rate()
        got[key] = quantities(views)
    for name in (*PAIR_FIELDS, "phis_rates"):
        atol = RTOL * np.max(np.abs(got["full"][name]))
        want = _half(got["full"][name], face, cells).copy()
        if name == "phis_rates":  # never used on the plane
            want[_plane(face)] = got["half"][name][_plane(face)] = 0.0
        np.testing.assert_allclose(got["half"][name], want, rtol=0, atol=atol, err_msg=name)


def test_zero_strength_is_the_isotropic_trajectory(tmp_path: Path) -> None:
    cubic = trajectory(build(NAME, tmp_path / "cubic", zeta=0.0), 3)["steps"]
    isotropic = trajectory(build(NAME, tmp_path / "isotropic", zeta=None), 3)["steps"]
    np.testing.assert_allclose(cubic["anisotropy"], 1.0, rtol=1.0e-14)
    assert not cubic["anisotropy_term"].any()
    for name, want in isotropic.items():
        scale = np.max(np.abs(want))
        np.testing.assert_allclose(cubic[name], want, rtol=0, atol=1.0e-12 * scale, err_msg=name)


def test_run_records_the_option_and_keeps_the_temperature(tmp_path: Path) -> None:
    manager = build(NAME, tmp_path, n_steps=3)
    kernel = manager._legacy_model.anisotropy
    assert kernel.anisotropy.dtype == manager._legacy_model.dtype
    checked = manager._allocated_fields.values()
    assert any(f is kernel.anisotropy for f in checked)
    assert any(f is kernel.anisotropy_term for f in checked)
    manager.run()
    metadata = json.loads((tmp_path / NAME / "run_metadata.json").read_text())
    assert metadata["experimental_options"] == ["physics.anisotropy.kind='cubic'"]
    with np.load(tmp_path / NAME / "handoff_continuous.npz") as archive:
        assert np.all(archive["T"] == 900.0)
        assert np.isfinite(archive["phis"]).all()
        np.testing.assert_allclose(archive["phis"].sum(axis=-1), 1.0, rtol=1.0e-14)
