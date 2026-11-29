"""Issue #533: a HEX8 config that sets neither ``integration`` nor ``hourglass_control`` is well posed.

One warped HEX8 through ``UnifiedSimManager`` (small-strain elastic): the default element is the
2x2x2 rule, its Taichi tangent equals the host full-integration stiffness, and it has exactly the
six rigid zero-energy modes. The explicit legacy ``integration: reduced`` element on the same cell
has eighteen, and every one of its twelve spurious directions carries positive energy in the
default tangent.
"""

import numpy as np
import pytest
from _helpers.hourglass_hex8 import build_elastic_manager, elastic_config, element_stiffness
from _helpers.tiny_hex8_mesh import hex8_box

_NULL_RTOL = 1.0e-10


def _warped_cell():
    mesh = hex8_box((1, 1, 1), (1.0, 1.0, 1.0), {"x0": "x-"})
    rng = np.random.default_rng(533)
    mesh.XYZnp = mesh.XYZnp + 0.15 * rng.uniform(-1.0, 1.0, mesh.XYZnp.shape)
    return mesh


def _element_tangent(tmp_path, monkeypatch, mesh_overrides):
    """Config defaults with ``mesh_overrides``; returns (config mesh, nGP, 24x24 tangent, X)."""
    clamp = [{"field": "displacement", "region": "x0", "components": ["x", "y", "z"], "value": 0.0}]
    raw = elastic_config(tmp_path, "none", clamp)
    del raw["mesh"]["integration"]
    del raw["mesh"]["hourglass_control"]
    raw["mesh"].update(mesh_overrides)
    manager = build_elastic_manager(monkeypatch, _warped_cell(), raw)
    integ = manager.strategy.components.fe_operators["mechanical"].integrator
    integ.Calc_Element_Stiffness()
    conn = manager.ICON.to_numpy().astype(np.int64)
    X = manager.position.to_numpy()[conn[0]]  # (8, 3)
    return manager.config.mesh, int(manager.element.nGP), manager.Ktangent.to_numpy()[0], X


def _null_space(K):
    w, v = np.linalg.eigh(0.5 * (K + K.T))
    return v[:, w < _NULL_RTOL * w[-1]]


def _rigid_basis(X):
    """(24, 6) translations and infinitesimal rotations of the nodal positions ``X`` (8, 3)."""
    cols = []
    for i in range(3):
        t = np.zeros((8, 3))
        t[:, i] = 1.0
        cols.append(t.ravel())
    for axis in np.eye(3):
        cols.append(np.cross(axis, X).ravel())
    return np.linalg.qr(np.array(cols).T)[0]


@pytest.fixture(scope="module")
def tangents(tmp_path_factory):
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        out["default"] = _element_tangent(tmp_path_factory.mktemp("default"), mp, {})
        out["reduced"] = _element_tangent(
            tmp_path_factory.mktemp("reduced"), mp, {"integration": "reduced"}
        )
    return out


def test_default_hex8_is_full_integration_with_six_rigid_modes(tangents):
    """No key set: integration='full', 8 Gauss points, null space = the six rigid motions."""
    mesh, ngp, K, X = tangents["default"]
    assert (mesh.integration, mesh.hourglass_control) == ("full", "none")
    assert ngp == 8
    host = element_stiffness(X[None], "full")[0]
    assert np.abs(K - host).max() <= 1e-12 * np.abs(host).max()
    null = _null_space(K)
    assert null.shape[1] == 6
    rigid = _rigid_basis(X)
    # The null space spans exactly the rigid motions (principal angles at round-off).
    assert np.linalg.norm(null - rigid @ (rigid.T @ null)) <= 1e-8


def test_default_tangent_stiffens_every_hourglass_mode_of_the_unstabilised_element(tangents):
    """Explicit reduced HEX8 has 18 nulls; its 12 non-rigid ones carry energy under the default."""
    _, ngp_r, K_r, X = tangents["reduced"]
    _, _, K_d, _ = tangents["default"]
    assert ngp_r == 1
    null_r = _null_space(K_r)
    assert null_r.shape[1] == 18
    rigid = _rigid_basis(X)
    spurious = null_r - rigid @ (rigid.T @ null_r)
    q, s, _ = np.linalg.svd(spurious, full_matrices=False)
    hourglass = q[:, s > 1e-6]
    assert hourglass.shape[1] == 12
    energy = np.linalg.eigvalsh(hourglass.T @ K_d @ hourglass)
    assert energy.min() > 1e-6 * np.linalg.eigvalsh(K_d)[-1]
