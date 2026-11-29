"""``tifem.utils.sync_audit`` counts host-device transfers (to_numpy / from_numpy / copy_from) while enabled."""

import numpy as np
import pytest
import taichi as ti

from tifem.utils.sync_audit import (
    disable_sync_audit,
    enable_sync_audit,
    get_hotspots,
    get_sync_counts,
    get_sync_report,
    reset_sync_counts,
)


@pytest.fixture(autouse=True)
def _reset_audit_state():
    disable_sync_audit()
    reset_sync_counts()
    yield
    disable_sync_audit()
    reset_sync_counts()


@pytest.fixture
def ti_field():
    return ti.field(dtype=ti.f64, shape=(10,))


@ti.kernel
def _fill_field(field: ti.template(), value: float):
    for i in field:
        field[i] = value


def test_counts_each_transfer_kind(ti_field):
    other = ti.field(dtype=ti.f64, shape=(10,))
    enable_sync_audit()
    enable_sync_audit()
    arr = np.ones(10)
    for _ in range(3):
        ti_field.to_numpy()
    ti_field.from_numpy(arr)
    ti_field.from_numpy(arr)
    ti_field.copy_from(other)
    _fill_field(ti_field, 5.0)
    assert get_sync_counts() == {"to_numpy": 3, "from_numpy": 2, "copy_from": 1}

    reset_sync_counts()
    assert len(get_sync_counts()) == 0


def test_disabled_audit_counts_nothing(ti_field):
    enable_sync_audit()
    disable_sync_audit()
    disable_sync_audit()
    ti_field.to_numpy()
    ti_field.from_numpy(np.ones(10))
    assert len(get_sync_counts()) == 0


def test_audit_preserves_field_data(ti_field):
    enable_sync_audit()
    ti_field.fill(42.0)
    np.testing.assert_allclose(ti_field.to_numpy(), 42.0)
    ti_field.from_numpy(np.arange(10, dtype=np.float64))
    np.testing.assert_allclose(ti_field.to_numpy(), np.arange(10))


def test_report_and_hotspots(ti_field):
    enable_sync_audit()
    assert "No synchronization calls detected" in get_sync_report()
    assert "Total sync calls: 0" in get_sync_report()

    for _ in range(5):
        ti_field.to_numpy()
    for _ in range(3):
        ti_field.from_numpy(np.ones(10))

    report = get_sync_report(verbose=False)
    assert "Total sync calls: 8" in report
    assert "to_numpy" in report
    assert "from_numpy" in report
    assert "Detailed call sites:" in get_sync_report(verbose=True)
    assert [h[2] for h in get_hotspots(top_n=2)] == [5, 3]


def test_verbose_report_names_calling_test_file(ti_field):
    enable_sync_audit()
    ti_field.to_numpy()
    assert "test_sync_audit.py" in get_sync_report(verbose=True)
