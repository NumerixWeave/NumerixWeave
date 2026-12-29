"""Host parts of the largest stable Courant number: eigenvalue bound, majorant, start vector.

Numpy only. The operator of the bound is a dense ``M^-1/2 K M^-1/2`` of a small HEX8 block, so the
bound is compared with ``eigvalsh`` of the same matrix.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from _helpers.stable_courant_reference import SHEARED_MAP, block, scaled_stiffness

from ticonstit.user_law import CONTRACT
from ticonstit.utils.elastic_tensor import isotropic_C4, tensor4_to_mandel
from tifem.Ref_elements.HEX8 import hex8_gauss_rule, hex8_natural_gradients
from tifem.Sim_managers.strategies._stable_courant import (
    _device_room_for,
    element_courant,
    isotropic_majorant,
    largest_eigenvalue_bound,
    poisson_ends,
    pristine_isotropic_moduli,
    round_down,
    start_vector,
)


def _moduli(nu):
    """Lame constants for a unit P-wave modulus."""
    return nu / (1.0 - nu), (1.0 - 2.0 * nu) / (2.0 * (1.0 - nu))


def _hex8_operator(cells, nu, *, jitter=0.0, seed=0, rule=2, shape=None, moduli=None):
    points, conn = block("hex8", cells, jitter=jitter, seed=seed)
    if shape is not None:
        points = points @ shape
    gauss, weights = hex8_gauss_rule(rule)
    dN = hex8_natural_gradients(gauss)
    volume = sum(
        w * np.abs(np.linalg.det(np.einsum("eai,aj->eij", points[conn], g)))
        for g, w in zip(dN, weights, strict=True)
    )
    mass = np.bincount(conn.ravel(), np.repeat(volume / 8.0, 8), len(points))
    return points, scaled_stiffness(points, conn, dN, weights, mass, *(moduli or _moduli(nu)))


def _recurrence(A, q):
    """The three-term recurrence of ``largest_eigenvalue_bound`` on a dense matrix."""
    state = [np.zeros(len(q)), q / np.linalg.norm(q)]

    def advance(beta):
        if beta > 0.0:
            state[0], state[1] = state[1], state[0] / beta
        r = A @ state[1] - beta * state[0]
        alpha = float(r @ state[1])
        state[0] = r - alpha * state[1]
        return alpha, float(np.linalg.norm(state[0]))

    return advance


@pytest.mark.parametrize("nu", [0.3, 0.45])
def test_one_free_cube_is_stable_up_to_its_dilatation(nu):
    """``dt c / h <= sqrt((1 - nu) / (1 + nu))`` for one free cubic HEX8 element."""
    points, A = _hex8_operator((1, 1, 1), nu)
    bound, products = largest_eigenvalue_bound(_recurrence(A, start_vector(points).ravel()), len(A))
    assert products <= len(A)
    assert 2.0 / math.sqrt(bound) == pytest.approx(math.sqrt((1 - nu) / (1 + nu)), rel=1e-10)
    assert element_courant(8, nu) == pytest.approx(2.0 / math.sqrt(bound), rel=1e-10)


@pytest.mark.parametrize("nu", [0.3, 0.45])
@pytest.mark.parametrize("rule", [1, 2])
@pytest.mark.parametrize("cells", [(1, 1, 4), (4, 3, 3)])
def test_bound_lies_just_above_the_assembled_eigenvalue(cells, rule, nu):
    points, A = _hex8_operator(cells, nu, jitter=0.15, seed=1, rule=rule)
    exact = np.linalg.eigvalsh(A)[-1]
    bound, _ = largest_eigenvalue_bound(_recurrence(A, start_vector(points).ravel()), len(A))
    assert exact * (1.0 - 1e-12) <= bound <= 1.03 * exact


def test_bound_holds_for_few_steps_and_many_start_vectors():
    """The margin covers a Ritz value that has not converged: 16 of 240 steps, 200 starts."""
    _, A = _hex8_operator((4, 3, 3), 0.45, jitter=0.15, seed=2)
    exact = np.linalg.eigvalsh(A)[-1]
    rng = np.random.default_rng(0)
    short = 0
    for _ in range(200):
        q = rng.standard_normal(len(A))
        bound, products = largest_eigenvalue_bound(_recurrence(A, q), len(A), steps=16)
        assert products == 16
        assert bound >= exact
        gap = (math.log(1.648 * math.sqrt(len(A)) / 1e-6) / 31) ** 2
        short += bound * (1.0 - gap) < exact * (1.0 - 1e-6)
    # The Ritz value alone would have been too small.
    assert short > 100


def test_nonfinite_product_gives_no_finite_bound():
    assert largest_eigenvalue_bound(lambda beta: (math.nan, 1.0), 100)[0] == math.inf


@pytest.mark.parametrize("nu", [0.0, 0.3, 0.45])
@pytest.mark.parametrize("cells", [(1, 1, 1), (1, 1, 3), (2, 2, 1)])
def test_stable_courant_number_falls_less_than_the_shape_changes(cells, nu):
    """``r >= r_before / change`` for deformed HEX8 blocks, the rule that calls a measurement.

    ``change`` is the largest ``max(s1, scale) / s3`` of the stretches between the two meshes and
    ``scale`` the ratio of their smallest element lengths. The nodal masses and the Gauss weights
    stay those of the first mesh.
    """
    from tifem.Sim_managers.strategies.explicit_dynamic import _characteristic_lengths

    gauss, weights = hex8_gauss_rule(2)
    dN = hex8_natural_gradients(gauss)
    rng = np.random.default_rng(11)
    base, conn = block("hex8", cells)
    largest = 0.0
    for case in range(60):
        points = (base + rng.uniform(-0.15, 0.15, base.shape)) @ np.diag(rng.uniform(0.4, 1.6, 3))
        F = np.eye(3) + rng.uniform(-0.4, 0.4, (3, 3)) * (case % 3 != 0)
        # Every third case moves the nodes only.
        moved = points @ F.T + rng.uniform(-0.08, 0.08, base.shape) * (case % 3 != 1)
        J0, J1 = (np.einsum("eai,gaj->egij", p[conn], dN) for p in (points, moved))
        if min(np.linalg.det(J0).min(), np.linalg.det(J1).min()) < 0.005:
            continue
        volume = np.linalg.det(J0) @ weights
        mass = np.bincount(conn.ravel(), np.repeat(volume / 8.0, 8), len(points))
        h = [_characteristic_lengths(p, conn).min() for p in (points, moved)]
        courant = [
            2.0
            / math.sqrt(
                np.linalg.eigvalsh(
                    scaled_stiffness(points, conn, dN, weights, mass, *_moduli(nu), deformed=p)
                )[-1]
            )
            / length
            for p, length in zip((points, moved), h, strict=True)
        ]
        s = np.linalg.svd(J1 @ np.linalg.inv(J0), compute_uv=False)
        change = (np.maximum(s[..., 0], h[1] / h[0]) / s[..., 2]).max()
        assert courant[1] >= courant[0] / change
        largest = max(largest, courant[0] / courant[1])
    # The cases do lose stability.
    assert largest > 1.05


def test_isotropic_majorant():
    lame, mu = isotropic_majorant(isotropic_C4(1.2, 0.8))
    assert (lame, mu) == pytest.approx((1.2, 0.8), rel=1e-6)
    # Orthotropic with unequal shear moduli and normal-shear coupling.
    rng = np.random.default_rng(4)
    factor = rng.standard_normal((6, 6))
    voigt = factor @ factor.T + np.diag([6.0, 3.0, 4.0, 1.0, 2.0, 1.5])
    index = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    C4 = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(index):
        for b, (k, l) in enumerate(index):
            for p, q in {(i, j), (j, i)}:
                for r, s in {(k, l), (l, k)}:
                    C4[p, q, r, s] = voigt[a, b]
    lame, mu = isotropic_majorant(C4)
    difference = np.linalg.eigvalsh(
        tensor4_to_mandel(isotropic_C4(lame, mu)) - tensor4_to_mandel(C4)
    )
    largest = np.linalg.eigvalsh(tensor4_to_mandel(C4))[-1]
    assert difference[0] >= -1e-9 * largest
    # Touches the anisotropic stiffness, and stays within a factor 2 of its stiffest direction.
    assert difference[0] <= 1e-6 * largest
    assert lame + 2.0 * mu < 2.0 * largest


def test_moduli_of_a_user_law_come_from_its_elastic_row():
    young, nu, rho = 200.0e9, 0.3, 7850.0
    bulk, mu = young / (3.0 * (1.0 - 2.0 * nu)), young / (2.0 * (1.0 + nu))
    law = SimpleNamespace(
        contract=CONTRACT, rho=rho, resolved=SimpleNamespace(elastic_row=(bulk, mu))
    )
    speed = math.sqrt((bulk + 4.0 * mu / 3.0) / rho)
    lame = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    assert pristine_isotropic_moduli(law, None, speed) == pytest.approx((lame, mu), rel=1e-12)


def test_start_vector_follows_the_node_position_and_is_normal():
    rng = np.random.default_rng(7)
    points = np.vstack((rng.random((60000, 3)), [[0.0, 1.0, 2.0]]))
    values = start_vector(points, block=1000)
    order = rng.permutation(len(points))
    np.testing.assert_array_equal(start_vector(points[order]), values[order])
    np.testing.assert_array_equal(start_vector(np.array([[-0.0, 1.0, 2.0]]))[0], values[-1])
    assert np.abs(values.mean(axis=0)).max() < 0.02
    np.testing.assert_allclose(np.cov(values.T), np.eye(3), atol=0.03)
    # A regular grid: neighbours differ in a few position bits only.
    grid = np.stack(np.meshgrid(*[1e-3 * np.arange(30.0)] * 3, indexing="ij"), -1).reshape(-1, 3)
    values = start_vector(grid)
    assert abs(np.corrcoef(values[1:, 0], values[:-1, 0])[0, 1]) < 0.03


def test_poisson_ends_bound_every_ratio_in_between():
    def largest(moduli):
        return np.linalg.eigvalsh(
            _hex8_operator((1, 1, 1), None, shape=SHEARED_MAP, moduli=moduli)[1]
        )[-1]

    ends = max(largest(end) for end in poisson_ends(1.0))
    for nu in np.linspace(0.0, 0.499, 12):
        assert largest(_moduli(nu)) <= ends * (1.0 + 1e-12)


@pytest.mark.parametrize(
    ("arch", "memory", "room"),
    [
        ("cpu", None, True),
        ("cuda", None, False),
        ("cuda", (8 << 30, 16 << 30), True),
        ("cuda", (1 << 30, 16 << 30), False),
    ],
)
def test_room_on_the_device(monkeypatch, arch, memory, room):
    """Unknown free CUDA memory counts as no room."""
    from tifem.Sim_managers.strategies import _initial_state

    monkeypatch.setattr("tisolvers.utils.snode_trees.snode_trees_in_use", lambda: 0)
    monkeypatch.setattr(_initial_state, "_runtime_arch", lambda: arch)
    monkeypatch.setattr(_initial_state, "_cuda_memory_info", lambda: memory)
    assert _device_room_for(1000) is room


def test_ratio_is_rounded_down():
    assert round_down(0.7971) == 408 / 512
    assert round_down(408 / 512) == 408 / 512
    assert round_down(math.inf) == math.inf
    assert round_down(1e-4) == 1e-4


@pytest.mark.parametrize(
    ("nverts", "nu", "value"), [(4, 0.3, 0.5), (10, 0.3, 1.0), (20, 0.3, 1.0), (8, 0.0, 0.76)]
)
def test_single_element_values(nverts, nu, value):
    assert element_courant(nverts, nu) == value
