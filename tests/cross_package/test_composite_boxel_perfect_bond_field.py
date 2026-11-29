"""Perfect-bond composite boxels through tifem's ``Elastic.model: field`` card.

tiprpo builds the voxel HEX8 mesh and the per-element geometry from a label
image, the demo-27 helper fills the field with ``ticonstit``'s laminate, and
tifem solves. References: the ticonstit point law element by element, the
closed-form laminate (series normal stiffness ``1/C_nn = sum c/C_nn``, and with
``nu = 0`` parallel in-plane moduli), and the closed-form displacement of a
laminate column under uniaxial stress.
"""

from __future__ import annotations

import gc
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

ti = pytest.importorskip("taichi")
pytest.importorskip("torch")
pytest.importorskip("meshio")

from ticonstit.CompositeBoxel import linear_composite_boxel, linear_voigt_mixture
from ticonstit.utils.elastic_tensor import (
    isotropic_C4_from_Ev,
    tensor4_to_voigt_pattern1,
)
from tiprpo.pre.mesh.voxel_hex8 import write_voxel_hex8_mesh
from tiprpo.pre.microstructure.composite_boxel_mesh import (
    composite_boxel_geometry,
    composite_boxel_hex8_mesh,
)

_REPO = Path(__file__).resolve().parents[2]
_HELPER = _REPO / "examples/fem/demos/27_composite_boxel_perfect_bond/perfect_bond.py"
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}
B = 4


def _helper():
    spec = importlib.util.spec_from_file_location("perfect_bond_demo27", _HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _centres(shape, h):
    axes = [(np.arange(n) + 0.5) * h for n in shape]
    return np.meshgrid(*axes, indexing="ij")


def test_field_equals_the_point_law_on_every_element():
    """Pair elements: ``linear_composite_boxel``; three-phase: Voigt mixture; pure: the phase."""
    pb = _helper()
    X, Y, Z = _centres((3 * B, 2 * B, 2 * B), 1.0 / B)
    labels = np.where(0.8 * X + 0.5 * Y + 0.3 * Z < 1.6, 0, 1).astype(np.int64)
    labels[B, 0, 0] = 2  # block (1, 0, 0) is cut by the plane: now three phases
    geom = composite_boxel_geometry(labels, B, 1.0)
    C4 = {
        0: isotropic_C4_from_Ev(100.0e9, 0.3),
        1: isotropic_C4_from_Ev(40.0e9, 0.2),
        2: isotropic_C4_from_Ev(10.0e9, 0.35),
    }
    field = pb.perfect_bond_field(geom, C4, n_gp=8)
    assert field.shape == (geom.n_elem, 8, 6, 6)
    assert np.all(field == field[:, :1])
    n_checked = {0: 0, 1: 0, 2: 0}
    for e in range(geom.n_elem):
        k = int(geom.kind[e])
        if k == 0:
            ref = tensor4_to_voigt_pattern1(C4[int(geom.mat_id[e])])
        elif k == 1:
            code = int(geom.pair_code[e])
            plus, minus = int(geom.pair_plus_phase[code]), int(geom.pair_minus_phase[code])
            res = linear_composite_boxel(C4[plus], C4[minus], geom.c_plus[e], geom.normal[e])
            ref = tensor4_to_voigt_pattern1(res.C_eff_tensor)
        else:
            mix = linear_voigt_mixture([C4[0], C4[1], C4[2]], geom.phase_fractions[e, :3])
            ref = tensor4_to_voigt_pattern1(mix)
        np.testing.assert_allclose(field[e, 0], ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max())
        n_checked[k] += 1
    assert all(v > 0 for v in n_checked.values()), n_checked


def test_laminate_closed_form_series_and_parallel():
    pb = _helper()
    labels = np.zeros((B, B, B), dtype=np.int64)
    labels[3:] = 1  # normal x, c_plus = 3/4 of phase 0
    geom = composite_boxel_geometry(labels, B, 1.0)
    c = float(geom.c_plus[0])
    assert c == 0.75
    # nu = 0.3: the normal stiffness C_nnnn is the series mean of lambda + 2 mu.
    E0, E1, nu = 100.0e9, 40.0e9, 0.3
    C4 = {0: isotropic_C4_from_Ev(E0, nu), 1: isotropic_C4_from_Ev(E1, nu)}
    C = pb.perfect_bond_field(geom, C4, n_gp=1)[0, 0]
    m = lambda E: E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))  # noqa: E731
    np.testing.assert_allclose(C[0, 0], 1.0 / (c / m(E0) + (1 - c) / m(E1)), rtol=1e-13)
    # nu = 0: every modulus is a series or a parallel mean.
    C4 = {0: isotropic_C4_from_Ev(E0, 0.0), 1: isotropic_C4_from_Ev(E1, 0.0)}
    C = pb.perfect_bond_field(geom, C4, n_gp=1)[0, 0]
    series = lambda a, b: 1.0 / (c / a + (1 - c) / b)  # noqa: E731
    parallel = lambda a, b: c * a + (1 - c) * b  # noqa: E731
    np.testing.assert_allclose(C[0, 0], series(E0, E1), rtol=1e-13)
    np.testing.assert_allclose(C[1, 1], parallel(E0, E1), rtol=1e-13)
    np.testing.assert_allclose(C[2, 2], parallel(E0, E1), rtol=1e-13)
    np.testing.assert_allclose(C[3, 3], series(E0 / 2, E1 / 2), rtol=1e-13)  # 12: normal shear
    np.testing.assert_allclose(C[4, 4], series(E0 / 2, E1 / 2), rtol=1e-13)  # 13: normal shear
    np.testing.assert_allclose(C[5, 5], parallel(E0 / 2, E1 / 2), rtol=1e-13)  # 23: in-plane
    off = C - np.diag(np.diag(C))
    assert np.abs(off).max() <= 1e-12 * np.abs(C).max()


@pytest.fixture
def _fresh_taichi():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()


def test_laminate_column_displacement_matches_the_closed_form(tmp_path, _fresh_taichi):
    """A 6x1x1 bar along x; element 2 is cut at c = 3/4 normal to the bar; nu = 0, rollers.

    Uniaxial stress ``sigma`` is uniform, so the end displacement is
    ``sigma h (2/E0 + (c/E0 + (1-c)/E1) + 3/E1)`` exactly.
    """
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.elastic_field import elastic_field_law
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    pb = _helper()
    h, E0, E1, sigma = 1.0e-3, 100.0e9, 40.0e9, 1.0e3
    labels = np.ones((6 * B, B, B), dtype=np.int64)
    labels[: 2 * B + 3] = 0
    mesh, geom = composite_boxel_hex8_mesh(labels, B, h)
    assert list(geom.kind) == [0, 0, 1, 0, 0, 0]
    path = write_voxel_hex8_mesh(tmp_path / "column.inp", mesh)
    force = sigma * h * h / 4.0  # four nodes on the 1x1 end face
    cfg = {
        "name": "perfect_bond_column",
        "mesh": {"file": str(path), "element_type": "hex8", "dim": 3, "integration": "full",
                 "scale_factor": 1.0},
        "physics": {"mechanics": {"enabled": True, "formulation": "small_strain",
                                  "analysis_type": "quasi_static"}},
        "materials": [{"id": 0, "regions": sorted(int(r) for r in np.unique(mesh.mat_id)),
                       "type": "Elastic",
                       "Elastic": {"model": "field",
                                   "C_voigt": tensor4_to_voigt_pattern1(
                                       isotropic_C4_from_Ev(E0, 0.0)).tolist(),
                                   "rho": 1.0}}],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "left", "components": ["x"], "value": 0.0},
                {"field": "displacement", "region": "front", "components": ["y"], "value": 0.0},
                {"field": "displacement", "region": "bottom", "components": ["z"], "value": 0.0},
            ],
            "loads": [{"type": "traction", "region": "right", "value": [force, 0.0, 0.0]}],
        },
        "solver": {"time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
                   "mechanical": {"type": "newton_krylov", "linear_solver": "cg",
                                  "preconditioner": "diagonal", "rtol": 1.0e-10, "atol": 1.0e-30,
                                  "maxiter": 10, "line_search": "none", "nk_eta_choice": "constant",
                                  "nk_eta_constant": 1.0e-13, "nk_krylov_maxiter": 20000}},
        "output": {"directory": str(tmp_path / "out"), "frequency": 1, "format": "npz",
                   "fields": ["displacement"]},
        "optimization": {"ti_type": "f64"},
    }  # fmt: skip
    manager = UnifiedSimManager(config=SimConfig(**cfg))
    law = elastic_field_law(manager)
    C4 = {0: isotropic_C4_from_Ev(E0, 0.0), 1: isotropic_C4_from_Ev(E1, 0.0)}
    law.set_C_voigt(pb.perfect_bond_field(geom, C4, n_gp=manager.element.nGP))
    res = manager.solve_static()
    assert res.converged, res
    U = manager.Displacement.to_numpy()
    X = manager.position.to_numpy()
    end = np.abs(X[:, 0] - 6 * h) < 1e-12
    c = 0.75
    expect = sigma * h * (2.0 / E0 + (c / E0 + (1.0 - c) / E1) + 3.0 / E1)
    rel = np.abs(U[end, 0] - expect).max() / expect
    # Measured 3.6e-16 (CPU f64); the Newton-Krylov solve is converged to rtol 1e-10.
    assert rel < 1.0e-9, rel
    # The cut element's axial stress equals the applied stress (uniform uniaxial stress).
    np.testing.assert_allclose(manager.Stress.to_numpy()[..., 0], sigma, rtol=1e-9)
