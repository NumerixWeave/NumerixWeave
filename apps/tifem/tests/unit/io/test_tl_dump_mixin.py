"""``_TLDumpMixin.collect_element_dump`` refreshes the TL scratch once and returns the requested subset.

The integrator is a host-side stub; the kernels are mocks.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from tifem.FE_integrators._tl_dump_mixin import _TLDumpMixin

_VALUES = {"PK2": 11.0, "C_PK2": 22.0, "F": 33.0}


class _StubIntegrator(_TLDumpMixin):
    def __init__(self, NELM: int = 2, nGP: int = 8) -> None:
        self.NELM = NELM
        self.float_ti = "f64"
        self.Sim = MagicMock()
        self.Sim.element.nGP = nGP
        self._tl_Spk2 = MagicMock()
        self._tl_Spk2.to_numpy = MagicMock(return_value=np.full((NELM, nGP, 3, 3), 11.0))
        self._tl_Cmat = MagicMock()
        self._tl_Cmat.to_numpy = MagicMock(return_value=np.full((NELM, nGP, 6, 6), 22.0))
        self._F_dump_field = MagicMock()
        self._F_dump_field.to_numpy = MagicMock(return_value=np.full((NELM, nGP, 3, 3), 33.0))
        self._element_dump_scratch_allocated = True
        self._tl_store_cmat_kernel = MagicMock()
        self.compute_F_calls = 0

    def _compute_F_at_GP(self) -> None:  # type: ignore[override]
        self.compute_F_calls += 1


@pytest.fixture
def stub() -> _StubIntegrator:
    return _StubIntegrator()


@pytest.mark.parametrize("name", ["PK1", "C_PK1", "sigma"])
def test_rejects_derived_and_unknown_quantities(stub, name):
    with pytest.raises(ValueError, match="unknown quantities"):
        stub.collect_element_dump([name])


def test_empty_request_skips_refresh(stub):
    assert stub.collect_element_dump([]) == {}
    stub._tl_store_cmat_kernel.assert_not_called()


@pytest.mark.parametrize(
    "requested", [["F"], ["PK2"], ["C_PK2"], ["PK2", "C_PK2"], ["F", "PK2", "C_PK2"]]
)
def test_returns_requested_subset_after_one_refresh(stub, requested):
    out = stub.collect_element_dump(requested)
    assert set(out) == set(requested)
    for name in requested:
        np.testing.assert_array_equal(out[name], _VALUES[name])
    stub._tl_store_cmat_kernel.assert_called_once()
    assert stub.compute_F_calls == int("F" in requested)


def test_refresh_runs_before_read(stub):
    order: list[str] = []
    stub._tl_store_cmat_kernel = MagicMock(side_effect=lambda: order.append("refresh"))
    read = stub._tl_Spk2.to_numpy
    stub._tl_Spk2.to_numpy = lambda: order.append("read") or read()
    stub.collect_element_dump(["PK2"])
    assert order == ["refresh", "read"]


def test_F_needs_scratch_but_stress_does_not(stub):
    stub._element_dump_scratch_allocated = False
    assert set(stub.collect_element_dump(["PK2", "C_PK2"])) == {"PK2", "C_PK2"}
    with pytest.raises(RuntimeError, match="not allocated"):
        stub.collect_element_dump(["F"])


def test_scratch_setup_is_noop_on_empty_mesh_and_when_allocated(stub):
    class _EmptyStub(_TLDumpMixin):
        NELM = 0
        float_ti = "f64"
        Sim = MagicMock()
        Sim.element.nGP = 0  # type: ignore[attr-defined]

    es: Any = _EmptyStub()
    es._setup_element_dump_scratch()
    assert getattr(es, "_F_dump_field", None) is None
    assert es._element_dump_scratch_allocated is False

    before = stub._F_dump_field
    stub._setup_element_dump_scratch()
    assert stub._F_dump_field is before
