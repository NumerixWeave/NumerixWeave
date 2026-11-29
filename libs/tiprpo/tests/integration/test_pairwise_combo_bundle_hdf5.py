"""Composite-boxel bundle assembly writes a validated HDF5 bundle and runs from a YAML config."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tiprpo.pre.microstructure.composite_boxel_bundle import (
    assemble_composite_boxel_bundle,
    assemble_from_config,
    main,
)

h5py = pytest.importorskip("h5py")
yaml = pytest.importorskip("yaml")

FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "_fixtures" / "composite_boxel"
FRACTION_ATOL = 1e-15


def _params_payload(name: str, bundle_path: Path | None = None) -> dict:
    directory = FIXTURE_ROOT / name
    manifest = yaml.safe_load((directory / "manifest.yaml").read_text(encoding="utf-8"))
    meta = yaml.safe_load((directory / "meta.yaml").read_text(encoding="utf-8"))
    payload = {
        "type": "composite_boxel_bundle",
        "params": {
            "phase_ids": [0, 1, 2, 3],
            "fine_phase_labels": {
                "path": str(directory / "labels.npz"),
                "dataset": "phases",
                "axis_order": "xyz",
            },
            "block_shape": list(meta["block_shape_xyz"]),
            "pair_results": [
                {
                    "plus_phase": entry["plus_phase"],
                    "minus_phase": entry["minus_phase"],
                    "path": str(directory / entry["path"]),
                }
                for entry in manifest["pairs"]
            ],
        },
    }
    if bundle_path is not None:
        payload["params"]["write_validated_bundle"] = str(bundle_path)
    return payload


def _expected(name: str) -> dict:
    return json.loads((FIXTURE_ROOT / name / "expected.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["multiphase_junction", "planar_x"])
def test_validated_bundle_roundtrip(tmp_path: Path, name: str) -> None:
    """The written bundle carries exactly what the assembler returned."""
    from tiprpo.pre.microstructure import CompositeBoxelBundleParams

    bundle_path = tmp_path / f"{name}_bundle.h5"
    params = CompositeBoxelBundleParams.model_validate(_params_payload(name, bundle_path)["params"])
    assembled = assemble_composite_boxel_bundle(params)
    assert bundle_path.is_file()

    with h5py.File(bundle_path, "r") as hdf:
        version = hdf["schema/version"][()]
        if isinstance(version, bytes):
            version = version.decode("utf-8")
        assert str(version) == "1"
        rid = np.asarray(hdf["coarse/runtime_material_id"][...])
        kind = np.asarray(hdf["coarse/kind"][...])
        pair_code = np.asarray(hdf["coarse/pair_code"][...])
        fractions = np.asarray(hdf["coarse/physical_phase_fractions"][...])
        c_plus = np.asarray(hdf["coarse/c_plus"][...])
        normal = np.asarray(hdf["coarse/normal_xyz"][...])
        assert rid.dtype == np.int32
        assert kind.dtype == np.uint8
        assert pair_code.dtype == np.uint8
        assert fractions.dtype == np.float64
        assert c_plus.dtype == np.float64
        assert normal.dtype == np.float64
        np.testing.assert_array_equal(rid, assembled.runtime_material_id)
        np.testing.assert_array_equal(kind, assembled.kind)
        np.testing.assert_array_equal(pair_code, assembled.pair_code)
        np.testing.assert_allclose(
            fractions, assembled.physical_phase_fractions, rtol=0.0, atol=FRACTION_ATOL
        )
        assert int(hdf["diagnostics/count_pure"][()]) == assembled.audit["count_pure"]
        assert int(hdf["diagnostics/count_pair"][()]) == assembled.audit["count_pair"]
        assert int(hdf["diagnostics/count_multiphase"][()]) == assembled.audit["count_multiphase"]
        assert int(hdf["diagnostics/count_invalid_pair_fallback"][()]) == 0
        assert "axis_conversion" in hdf.attrs
        assert "labels_sha256" in hdf.attrs
        assert tuple(hdf.attrs["fine_shape_xyz"]) == assembled.fine_shape_xyz
        assert tuple(hdf.attrs["coarse_shape_xyz"]) == assembled.coarse_shape_xyz
        assert tuple(hdf.attrs["block_shape_xyz"]) == assembled.block_shape


def test_cli_writes_bundle_and_prints_audit(tmp_path: Path, capsys) -> None:
    bundle_path = tmp_path / "planar_x_bundle.h5"
    config_path = tmp_path / "pair_bundle.yaml"
    payload = {
        "microstructure": _params_payload("planar_x", bundle_path),
    }
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    rc = main(["--config", str(config_path)])
    assert rc == 0
    assert bundle_path.is_file()
    printed = json.loads(capsys.readouterr().out)
    assert printed["count_pair"] == 4
    assert printed["count_pure"] == 8
    assert printed["count_multiphase"] == 0
    assert printed["counts_by_pair"]["0_1"] == 4
    assert "labels" in printed["source_hashes"]
    assert "axis_conversion" in printed

    via_helper = assemble_from_config(config_path)
    np.testing.assert_array_equal(
        via_helper.runtime_material_id,
        np.asarray(_expected("planar_x")["runtime_material_id_xyz"]),
    )
