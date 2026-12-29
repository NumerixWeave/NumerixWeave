"""The explicit step of the 6-node wedge, ``C min_e h_e / c``, is below the exact limit.

``h_e = 2 c / omega_e`` comes from each free element's HRZ-lumped mass and table stiffness at
the worse of the Poisson ends 0 and 1/2 (``_table_cfl``). The exact limit ``2 / omega_max`` of
the assembled free mesh is computed here independently: the wedge's shape functions written
out by hand (``_helpers.wedge_mesh.shape``), its 6-point rule from the closed form, a dense
assembly and a full eigen decomposition.

* at ``C = 1`` the step is below the exact limit for regular, flat, tall, sheared,
  small-angle and randomly distorted wedges, at Poisson ratios 0, 0.3 and 0.45; the ratios
  are printed;
* one free element reaches the limit exactly at the Poisson end that bounds it;
* node counts without a known length raise instead of falling back to a node distance.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from _helpers import wedge_mesh as wm
from _helpers.law_package import law_packages

from ticonstit.user_law.element_table import ElementTable
from tifem.Sim_managers.strategies._stable_courant import element_courant
from tifem.Sim_managers.strategies._table_cfl import table_element_lengths
from tifem.Sim_managers.strategies.explicit_dynamic import _characteristic_lengths

WEDGE6_FILE = law_packages.root_of(law_packages.ELEMENT_PROJECT) / "elements/wedge6.json"

SHAPES = {
    "regular": {},
    "flat": {"size": (3.0, 3.0, 0.2)},
    "tall": {"size": (3.0, 3.0, 20.0)},
    "sheared": {"transform": lambda x: x + np.outer(x[:, 2], [0.9, 0.4, 0.0])},
    "small_angle": {"size": (3.0, 0.45, 2.0)},
    "distorted": {"perturb": 0.2, "seed": 5},
}
POISSON = (0.0, 0.3, 0.45)


@pytest.fixture(scope="module")
def table():
    return ElementTable.from_file(WEDGE6_FILE)


def _moduli(nu, young=1.0):
    return young * nu / ((1 + nu) * (1 - 2 * nu)), young / (2 * (1 + nu))


def _mesh(shape):
    kwargs = {"size": (3.0, 3.0, 2.0), **SHAPES[shape]}
    return wm.wedge_grid(3, 3, 2, **kwargs)[:2]


@pytest.mark.parametrize("shape", list(SHAPES))
def test_the_step_at_courant_one_is_below_the_exact_limit(table, shape):
    nodes, wedges = _mesh(shape)
    assert wm.volume(nodes, wedges).min() > 0.0
    h_min = float(table_element_lengths(nodes, wedges, table).min())
    ratios = []
    for nu in POISSON:
        lame, mu = _moduli(nu)
        wave_speed = math.sqrt(lame + 2.0 * mu)  # rho = 1
        dt = 1.0 * h_min / wave_speed
        ratios.append(dt * math.sqrt(wm.exact_frequency_sq(nodes, wedges, lame, mu)) / 2.0)
    print(f"RESULT {shape}: dt / (2 / omega_max) at nu {POISSON}: "
          + ", ".join(f"{r:.4f}" for r in ratios))  # fmt: skip
    assert max(ratios) < 1.0


def test_one_free_element_reaches_its_limit_at_the_bounding_poisson_end(table):
    nodes, wedges, _ = wm.wedge_grid(1, 1, 1, size=(1.0, 0.7, 0.4), perturb=0.1, seed=1)
    wedges = wedges[:1]
    used = np.unique(wedges)
    nodes, wedges = nodes[used], np.searchsorted(used, wedges)
    h = float(table_element_lengths(nodes, wedges, table)[0])
    ends = [wm.exact_frequency_sq(nodes, wedges, lame, mu) for lame, mu in ((0.0, 0.5), (1.0, 0.0))]
    # unit P-wave modulus at both ends, so c = 1
    assert h * math.sqrt(max(ends)) / 2.0 == pytest.approx(1.0, rel=1e-12)
    assert h * math.sqrt(min(ends)) / 2.0 < 1.0


def test_the_length_is_material_free_and_scales_with_the_element(table):
    nodes, wedges = _mesh("distorted")
    h = table_element_lengths(nodes, wedges, table)
    np.testing.assert_allclose(table_element_lengths(2.5 * nodes + 7.0, wedges, table), 2.5 * h,
                               rtol=1e-12)  # fmt: skip
    rotation = np.linalg.qr(np.random.default_rng(4).standard_normal((3, 3)))[0]
    rotation *= np.sign(np.linalg.det(rotation))
    np.testing.assert_allclose(table_element_lengths(nodes @ rotation.T, wedges, table), h,
                               rtol=1e-10)  # fmt: skip


def test_node_counts_without_a_length_raise():
    assert element_courant(6) == 1.0
    for nverts in (5, 6, 27):
        with pytest.raises(ValueError, match=f"no element length is known for {nverts}-node"):
            _characteristic_lengths(np.zeros((30, 3)), np.zeros((2, nverts), dtype=int))
    for nverts in (5, 9, 27, None):
        with pytest.raises(ValueError, match="no stable Courant number is known"):
            element_courant(nverts)
