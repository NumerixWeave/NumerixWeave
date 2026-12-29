"""The slab backward-Euler residual and Jacobian products against dense NumPy references.

A halo refresh missing from a perturbed evaluation gives a wrong Jacobian, and Newton can
still reach the right solution with it, so comparing solutions cannot show the fault. These
tests compare ``J v`` itself, row by row, for both products the inner solvers use:

- the residual on every owned row, at a random iterate, equals the reference; padding rows
  are zero;
- both products equal the exact Jacobian product up to the finite-difference error;
- with the refresh of the perturbed evaluation left out, the rows next to a cut are wrong by
  far more than that error, and every other row is still right.

The R = 3 cases carry the ``slow`` marker.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
from binary_ac_reference import BackwardEulerReference, face_policy
from tipf_implicit_slab_programs import IMPLICIT_SCENARIOS, rank_residual_and_products
from tipf_slab_programs import ti_init_kwargs

from tidist.testing import run_ranks

RANKS = [2, pytest.param(3, marks=pytest.mark.slow)]
#: Relative error of a forward difference of size 1e-7 in f64, with room for round-off.
JVP_RTOL = 1.0e-6

_RESULTS: dict[tuple[int, bool], list[dict]] = {}


@pytest.fixture(scope="module")
def products(tmp_path_factory):
    def get(ranks: int, skip_perturbed: bool) -> list[dict]:
        key = (ranks, skip_perturbed)
        if key not in _RESULTS:
            _RESULTS[key] = run_ranks(
                ranks,
                functools.partial(rank_residual_and_products, skip_perturbed=skip_perturbed),
                list(IMPLICIT_SCENARIOS),
                str(tmp_path_factory.mktemp("jacobian")),
                ti_init_kwargs=ti_init_kwargs("f64"),
                timeout=600,
            )
        return _RESULTS[key]

    yield get
    _RESULTS.clear()


def _stack(per_rank: list[dict], name: str, key: str) -> np.ndarray:
    return np.concatenate([r[name][key] for r in per_rank], axis=0)


def _reference(per_rank: list[dict], name: str) -> BackwardEulerReference:
    shape, kinds = IMPLICIT_SCENARIOS[name]
    constants = per_rank[0][name]["constants"]
    assert all(r[name]["constants"] == constants for r in per_rank)
    start = _stack(per_rank, name, "start")
    return BackwardEulerReference(shape, face_policy(kinds, len(shape)), start, **constants)


def _rows_at_a_cut(per_rank: list[dict], name: str) -> np.ndarray:
    """Mask of the global x planes with a neighbour plane owned by another rank."""
    shape, kinds = IMPLICIT_SCENARIOS[name]
    owner = np.concatenate([np.full(len(r[name]["start"]), k) for k, r in enumerate(per_rank)])
    periodic = face_policy(kinds, len(shape))["x_min"][0] == "periodic"
    left, right = np.roll(owner, 1), np.roll(owner, -1)
    if not periodic:
        left[0], right[-1] = owner[0], owner[-1]
    return (left != owner) | (right != owner)


@pytest.mark.parametrize("ranks", RANKS)
@pytest.mark.parametrize("name", list(IMPLICIT_SCENARIOS))
def test_residual_and_products_match_the_dense_reference(name: str, ranks: int, products) -> None:
    per_rank = products(ranks, False)
    reference = _reference(per_rank, name)
    w, v = per_rank[0][name]["w"], per_rank[0][name]["v"]

    expected = reference.residual(w)
    np.testing.assert_allclose(
        _stack(per_rank, name, "residual"), expected, rtol=0, atol=1e-12 * np.abs(expected).max()
    )
    for r in per_rank:
        assert np.all(r[name]["padding"] == 0.0)

    first_iterate = reference.free * reference.phi_n
    exact = reference.jacobian_product(first_iterate, v)
    # The coupling across a cut is large enough for the comparison to see it.
    assert reference.dt * reference.mobility * reference.kappa > 0.05
    for krylov in ("gmres", "fgmres"):
        np.testing.assert_allclose(
            _stack(per_rank, name, krylov),
            exact,
            rtol=0,
            atol=JVP_RTOL * np.abs(exact).max(),
            err_msg=krylov,
        )


@pytest.mark.parametrize("ranks", RANKS)
@pytest.mark.parametrize("name", list(IMPLICIT_SCENARIOS))
def test_a_perturbed_evaluation_without_a_refresh_misses_the_cut(
    name: str, ranks: int, products
) -> None:
    per_rank = products(ranks, True)
    reference = _reference(per_rank, name)
    v = per_rank[0][name]["v"]
    exact = reference.jacobian_product(reference.free * reference.phi_n, v)
    at_cut = _rows_at_a_cut(per_rank, name)
    limit = JVP_RTOL * np.abs(exact).max()
    for krylov in ("gmres", "fgmres"):
        assert {r[name][f"{krylov}_skipped"] for r in per_rank} == {1}
        error = np.abs(_stack(per_rank, name, krylov) - exact)
        assert error[at_cut].max() > 1.0e3 * limit, krylov
        if not at_cut.all():
            assert error[~at_cut].max() <= limit, krylov
