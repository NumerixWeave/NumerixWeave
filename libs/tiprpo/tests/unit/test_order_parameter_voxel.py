"""``order_parameter_voxel``: continuous-field ``.npz`` reader with a ``schema_version`` guard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tiprpo.pre.microstructure import order_parameter_voxel


def _write_valid_npz(
    path: Path,
    *,
    schema_version: int = 1,
    phis_dtype: np.dtype | None = None,
    include_c: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    rng = np.random.default_rng(0)
    phis_dtype = phis_dtype or np.float32
    phis = rng.random((8, 8, 3)).astype(phis_dtype)
    phis = phis / phis.sum(axis=-1, keepdims=True)
    arrays: dict[str, np.ndarray] = {
        "schema_version": np.array(schema_version, dtype=np.int32),
        "phis": phis,
        "dims": np.array([8, 8], dtype=np.int32),
    }
    c = None
    if include_c:
        c = rng.random((8, 8, 1)).astype(phis_dtype)
        arrays["c"] = c
    np.savez(path, **arrays)
    return phis, c


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_round_trip_preserves_values_and_floating_dtype(tmp_path: Path, dtype) -> None:
    """Unlike ``voxel_file``, continuous fields are never cast to an integer dtype."""
    npz_path = tmp_path / "state.npz"
    phis_written, c_written = _write_valid_npz(npz_path, phis_dtype=dtype, include_c=True)

    result = order_parameter_voxel(npz_path, fields=("phis", "c"))

    assert set(result) == {"phis", "c"}
    assert result["phis"].dtype == dtype
    assert result["c"].dtype == dtype
    np.testing.assert_array_equal(result["phis"], phis_written)
    np.testing.assert_array_equal(result["c"], c_written)


def test_default_fields_load_phis(tmp_path: Path) -> None:
    npz_path = tmp_path / "state.npz"
    _write_valid_npz(npz_path)

    result = order_parameter_voxel(str(npz_path))

    assert set(result) == {"phis"}
    assert result["phis"].shape == (8, 8, 3)


def test_newer_schema_version_names_the_supported_one(tmp_path: Path) -> None:
    npz_path = tmp_path / "future.npz"
    _write_valid_npz(npz_path, schema_version=2)

    with pytest.raises(ValueError, match="schema_version=2") as exc_info:
        order_parameter_voxel(npz_path, fields=("phis",))

    assert "schema_version=1" in str(exc_info.value)
    assert "newer version" in str(exc_info.value)


def test_non_positive_schema_version_is_older_or_invalid(tmp_path: Path) -> None:
    npz_path = tmp_path / "bad_version.npz"
    _write_valid_npz(npz_path, schema_version=0)

    with pytest.raises(ValueError, match="schema_version") as exc_info:
        order_parameter_voxel(npz_path, fields=("phis",))

    assert "older or invalid" in str(exc_info.value)
    assert "newer version" not in str(exc_info.value)


def test_missing_schema_version_is_actionable(tmp_path: Path) -> None:
    npz_path = tmp_path / "no_version.npz"
    np.savez(npz_path, phis=np.zeros((8, 8, 3), dtype=np.float32))

    with pytest.raises(ValueError, match="schema_version") as exc_info:
        order_parameter_voxel(npz_path, fields=("phis",))

    assert "older tipf" in str(exc_info.value)


def test_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"does_not_exist\.npz"):
        order_parameter_voxel(tmp_path / "does_not_exist.npz")


def test_non_npz_path(tmp_path: Path) -> None:
    npy_path = tmp_path / "state.npy"
    np.save(npy_path, np.zeros((4, 4, 3), dtype=np.float32))
    with pytest.raises(ValueError, match=r"\.npz"):
        order_parameter_voxel(npy_path)


def test_missing_requested_field(tmp_path: Path) -> None:
    npz_path = tmp_path / "no_c.npz"
    _write_valid_npz(npz_path)
    with pytest.raises(ValueError, match="'c'"):
        order_parameter_voxel(npz_path, fields=("phis", "c"))
