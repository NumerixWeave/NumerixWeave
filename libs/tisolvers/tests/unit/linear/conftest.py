"""Layouts shared by the Krylov solver unit tests."""

import pytest

from tisolvers.linear import LayoutSpec


@pytest.fixture(scope="module")
def small_layout_scalar2d():
    return LayoutSpec(ndim=2, dims=(32, 24), kind="scalar")


@pytest.fixture(scope="module")
def small_layout_vec2d():
    return LayoutSpec(ndim=2, dims=(32, 24), kind="vector", vec_dim=2)


@pytest.fixture(scope="module")
def small_layout_mat2d():
    return LayoutSpec(ndim=2, dims=(16, 16), kind="matrix", mat_dim=2)


@pytest.fixture(scope="module")
def small_layout_scalar3d():
    return LayoutSpec(ndim=3, dims=(16, 16, 16), kind="scalar")
