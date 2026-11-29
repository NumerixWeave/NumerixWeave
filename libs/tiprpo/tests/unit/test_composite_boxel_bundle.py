"""Composite-boxel bundle: ``CompositeBoxelBundleParams`` validation and the assembler on the L0 fixtures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pydantic
import pytest

from tiprpo.pre.microstructure import (
    CompositeBoxelBundleParams,
    MicrostructureConfig,
)
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    BundleAssemblyError,
    assemble_composite_boxel_bundle,
)

h5py = pytest.importorskip("h5py")
yaml = pytest.importorskip("yaml")

FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "_fixtures" / "composite_boxel"

FRACTION_ATOL = 1e-15


def _load_yaml(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _params_for_fixture(
    name: str,
    **overrides,
) -> CompositeBoxelBundleParams:
    directory = FIXTURE_ROOT / name
    manifest = _load_yaml(directory / "manifest.yaml")
    meta = _load_yaml(directory / "meta.yaml")
    payload = {
        "phase_ids": [0, 1, 2, 3],
        "fine_phase_labels": {
            "path": directory / "labels.npz",
            "dataset": "phases",
            "axis_order": "xyz",
        },
        "block_shape": list(meta["block_shape_xyz"]),
        "pair_results": [
            {
                "plus_phase": entry["plus_phase"],
                "minus_phase": entry["minus_phase"],
                "path": directory / entry["path"],
            }
            for entry in manifest["pairs"]
        ],
    }
    payload.update(overrides)
    return CompositeBoxelBundleParams.model_validate(payload)


def _expected(name: str) -> dict:
    path = FIXTURE_ROOT / name / "expected.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_matches_expected(bundle, expected: dict, *, n_block: int) -> None:
    rid = np.asarray(expected["runtime_material_id_xyz"], dtype=np.int32)
    np.testing.assert_array_equal(bundle.runtime_material_id, rid)
    if "runtime_material_id_sha256" in expected:
        digest = hashlib.sha256(
            np.ascontiguousarray(bundle.runtime_material_id, dtype=np.int32).tobytes()
        ).hexdigest()
        assert digest == expected["runtime_material_id_sha256"]

    if "kind_xyz" in expected:
        np.testing.assert_array_equal(bundle.kind, np.asarray(expected["kind_xyz"], dtype=np.uint8))
    if "pair_code_xyz" in expected:
        np.testing.assert_array_equal(
            bundle.pair_code, np.asarray(expected["pair_code_xyz"], dtype=np.uint8)
        )
    if "phase_counts_xyz" in expected:
        counts = np.asarray(expected["phase_counts_xyz"], dtype=np.int64)
        np.testing.assert_array_equal(bundle.phase_counts, counts)
        np.testing.assert_allclose(
            bundle.physical_phase_fractions,
            counts.astype(np.float64) / float(n_block),
            rtol=0.0,
            atol=FRACTION_ATOL,
        )
    if "kind_counts" in expected:
        assert bundle.audit["count_pure"] == expected["kind_counts"]["pure"]
        assert bundle.audit["count_pair"] == expected["kind_counts"]["pair"]
        assert bundle.audit["count_multiphase"] == expected["kind_counts"]["multiphase"]


class TestCompositeBoxelBundleSchema:
    def test_accepts_frozen_yaml_keys(self, tmp_path: Path) -> None:
        cfg = MicrostructureConfig(
            type="composite_boxel_bundle",
            params={
                "phase_ids": [0, 1, 2, 3],
                "fine_phase_labels": {
                    "path": str(tmp_path / "labels.npz"),
                    "dataset": "phases",
                    "axis_order": "xyz",
                },
                "block_shape": [4, 4, 4],
                "pair_results": [
                    {
                        "plus_phase": 0,
                        "minus_phase": 1,
                        "path": str(tmp_path / "combo_0_to_1.h5"),
                    }
                ],
                "phase_fraction_tol": 1.0e-12,
                "pair_fraction_tol": 1.0e-8,
                "normal_norm_tol": 1.0e-8,
                "invalid_pair_policy": "error",
                "multiphase_policy": "voigt",
                "write_validated_bundle": str(tmp_path / "bundle.h5"),
            },
        )
        assert cfg.type == "composite_boxel_bundle"
        assert cfg.params.phase_ids == (0, 1, 2, 3)
        assert cfg.params.invalid_pair_policy == "error"
        assert cfg.params.multiphase_policy == "voigt"

    def test_rejects_unknown_key(self, tmp_path: Path) -> None:
        with pytest.raises(pydantic.ValidationError):
            MicrostructureConfig(
                type="composite_boxel_bundle",
                params={
                    "phase_ids": [0, 1, 2, 3],
                    "fine_phase_labels": {"path": str(tmp_path / "l.npz")},
                    "block_shape": [2, 2, 2],
                    "pair_results": [],
                    "phase_fractions": "silent-forbidden",
                },
            )

    def test_duplicate_pair_fails(self, tmp_path: Path) -> None:
        with pytest.raises(pydantic.ValidationError, match="duplicate"):
            MicrostructureConfig(
                type="composite_boxel_bundle",
                params={
                    "phase_ids": [0, 1, 2, 3],
                    "fine_phase_labels": {"path": str(tmp_path / "l.npz")},
                    "block_shape": [2, 2, 2],
                    "pair_results": [
                        {
                            "plus_phase": 0,
                            "minus_phase": 1,
                            "path": str(tmp_path / "a.h5"),
                        },
                        {
                            "plus_phase": 0,
                            "minus_phase": 1,
                            "path": str(tmp_path / "b.h5"),
                        },
                    ],
                },
            )

    def test_reversed_duplicate_pair_fails(self, tmp_path: Path) -> None:
        with pytest.raises(pydantic.ValidationError, match="reversed-duplicate"):
            MicrostructureConfig(
                type="composite_boxel_bundle",
                params={
                    "phase_ids": [0, 1, 2, 3],
                    "fine_phase_labels": {"path": str(tmp_path / "l.npz")},
                    "block_shape": [2, 2, 2],
                    "pair_results": [
                        {
                            "plus_phase": 0,
                            "minus_phase": 1,
                            "path": str(tmp_path / "a.h5"),
                        },
                        {
                            "plus_phase": 1,
                            "minus_phase": 0,
                            "path": str(tmp_path / "b.h5"),
                        },
                    ],
                },
            )

    def test_rejects_non_voigt_multiphase_policy(self, tmp_path: Path) -> None:
        with pytest.raises(pydantic.ValidationError):
            MicrostructureConfig(
                type="composite_boxel_bundle",
                params={
                    "phase_ids": [0, 1, 2, 3],
                    "fine_phase_labels": {"path": str(tmp_path / "l.npz")},
                    "block_shape": [2, 2, 2],
                    "pair_results": [],
                    "multiphase_policy": "reuss",
                },
            )

    def test_rejects_wrong_phase_ids(self, tmp_path: Path) -> None:
        with pytest.raises(pydantic.ValidationError, match="phase_ids"):
            CompositeBoxelBundleParams.model_validate(
                {
                    "phase_ids": [1, 2, 3, 4],
                    "fine_phase_labels": {"path": str(tmp_path / "l.npz")},
                    "block_shape": [2, 2, 2],
                    "pair_results": [],
                }
            )


class TestAssemblerFixtures:
    def test_axis_order_sentinel(self) -> None:
        expected = _expected("axis_order_sentinel")
        bundle = assemble_composite_boxel_bundle(_params_for_fixture("axis_order_sentinel"))
        _assert_matches_expected(bundle, expected, n_block=1)
        np.testing.assert_array_equal(bundle.runtime_material_id, 0)
        assert bundle.audit["count_pure"] == 24
        assert bundle.audit["count_pair"] == 0

        with h5py.File(FIXTURE_ROOT / "axis_order_sentinel" / "combo_0_to_1.h5", "r") as hdf:
            vol_frac_zyx = np.asarray(hdf["combi/vol_frac"][...], dtype=np.float64)
        vol_frac_xyz = vol_frac_zyx.transpose(2, 1, 0)
        np.testing.assert_array_equal(vol_frac_xyz, np.asarray(expected["vol_frac_xyz_expected"]))
        # Digit codes are not physical fractions and must not drive classification.
        assert float(vol_frac_xyz.max()) > 1.0
        assert bundle.audit["count_pair"] == 0

    def test_four_phase_slabs(self) -> None:
        expected = _expected("four_phase_slabs")
        bundle = assemble_composite_boxel_bundle(_params_for_fixture("four_phase_slabs"))
        _assert_matches_expected(bundle, expected, n_block=8)
        assert bundle.audit["count_pure"] == 18
        assert bundle.audit["count_pair"] == 6
        assert bundle.audit["count_multiphase"] == 0
        for key, example in expected["example_per_pair"].items():
            cx, cy, cz = example["coarse_xyz"]
            assert bundle.runtime_material_id[cx, cy, cz] == example["runtime_material_id"]
            np.testing.assert_allclose(bundle.c_plus[cx, cy, cz], 0.5, rtol=0.0, atol=FRACTION_ATOL)
            np.testing.assert_allclose(
                bundle.normal_xyz[cx, cy, cz],
                example["normal_xyz"],
                rtol=0.0,
                atol=FRACTION_ATOL,
            )
            assert bundle.audit["counts_by_pair"][key] == 1

    def test_multiphase_junction_ignores_contaminated_pair_file(self) -> None:
        expected = _expected("multiphase_junction")
        bundle = assemble_composite_boxel_bundle(_params_for_fixture("multiphase_junction"))
        _assert_matches_expected(bundle, expected, n_block=8)

        with h5py.File(FIXTURE_ROOT / "multiphase_junction" / "combo_0_to_1.h5", "r") as hdf:
            vf = np.asarray(hdf["combi/vol_frac"][...])
            cm = np.asarray(hdf["combi/combimat"][...])

        for item in expected["pair_contamination"]:
            cx, cy, cz = item["coarse_xyz"]
            assert cm[cz, cy, cx] == 2
            np.testing.assert_allclose(vf[cz, cy, cx], 0.5, rtol=0.0, atol=FRACTION_ATOL)
            assert bundle.runtime_material_id[cx, cy, cz] == 10
            assert bundle.kind[cx, cy, cz] == 2
            assert bundle.pair_code[cx, cy, cz] == 255

        for example in expected["example_per_pair"].values():
            cx, cy, cz = example["coarse_xyz"]
            assert bundle.runtime_material_id[cx, cy, cz] == example["runtime_material_id"]
            np.testing.assert_allclose(
                bundle.c_plus[cx, cy, cz],
                example["c_plus_exact"],
                rtol=0.0,
                atol=FRACTION_ATOL,
            )

    def test_planar_x_omits_unused_pairs(self) -> None:
        expected = _expected("planar_x")
        params = _params_for_fixture("planar_x")
        assert len(params.pair_results) == 1
        bundle = assemble_composite_boxel_bundle(params)
        _assert_matches_expected(bundle, expected, n_block=16)
        for pb in expected["pair_boxels"]:
            cx, cy, cz = pb["coarse_xyz"]
            assert bundle.runtime_material_id[cx, cy, cz] == 4
            np.testing.assert_allclose(bundle.c_plus[cx, cy, cz], 0.5, rtol=0.0, atol=FRACTION_ATOL)
            np.testing.assert_allclose(
                bundle.normal_xyz[cx, cy, cz],
                [1.0, 0.0, 0.0],
                rtol=0.0,
                atol=FRACTION_ATOL,
            )
        assert bundle.audit["counts_by_pair"]["0_1"] == 4
        assert bundle.audit["counts_by_pair"]["0_2"] == 0

    def test_planar_oblique_uses_integer_three_quarter_fraction(self) -> None:
        expected = _expected("planar_oblique")
        bundle = assemble_composite_boxel_bundle(_params_for_fixture("planar_oblique"))
        _assert_matches_expected(bundle, expected, n_block=8)
        for pb in expected["pair_boxels"]:
            cx, cy, cz = pb["coarse_xyz"]
            counts = pb["counts"]
            c_plus = counts["0"] / (counts["0"] + counts["1"])
            np.testing.assert_allclose(c_plus, 0.75, rtol=0.0, atol=FRACTION_ATOL)
            np.testing.assert_allclose(
                bundle.c_plus[cx, cy, cz], c_plus, rtol=0.0, atol=FRACTION_ATOL
            )
            assert bundle.c_plus[cx, cy, cz] != 0.5
            np.testing.assert_allclose(
                bundle.normal_xyz[cx, cy, cz],
                expected["normal_plus_to_minus_xyz"],
                rtol=0.0,
                atol=FRACTION_ATOL,
            )
        np.testing.assert_allclose(
            bundle.audit["pair_fraction_min"], 0.75, rtol=0.0, atol=FRACTION_ATOL
        )
        np.testing.assert_allclose(
            bundle.audit["pair_fraction_max"], 0.75, rtol=0.0, atol=FRACTION_ATOL
        )
        np.testing.assert_allclose(
            bundle.audit["max_fraction_mismatch"], 0.0, rtol=0.0, atol=FRACTION_ATOL
        )
        np.testing.assert_allclose(
            bundle.audit["normal_norm_min"], 1.0, rtol=0.0, atol=FRACTION_ATOL
        )
        np.testing.assert_allclose(
            bundle.audit["normal_norm_max"], 1.0, rtol=0.0, atol=FRACTION_ATOL
        )
        np.testing.assert_allclose(
            bundle.audit["normal_norm_mean"], 1.0, rtol=0.0, atol=FRACTION_ATOL
        )

    def test_missing_occurring_pair_is_an_error(self, tmp_path: Path) -> None:
        src = FIXTURE_ROOT / "four_phase_slabs"
        labels = tmp_path / "labels.npz"
        labels.write_bytes((src / "labels.npz").read_bytes())
        params = CompositeBoxelBundleParams.model_validate(
            {
                "phase_ids": [0, 1, 2, 3],
                "fine_phase_labels": {"path": labels, "dataset": "phases"},
                "block_shape": [2, 2, 2],
                "pair_results": [
                    {
                        "plus_phase": 0,
                        "minus_phase": 1,
                        "path": src / "combo_0_to_1.h5",
                    }
                ],
            }
        )
        with pytest.raises(BundleAssemblyError, match="occurring pair"):
            assemble_composite_boxel_bundle(params)

    def test_invalid_pair_policy_voigt_reclassifies(self, tmp_path: Path) -> None:
        src = FIXTURE_ROOT / "planar_x"
        labels = tmp_path / "labels.npz"
        labels.write_bytes((src / "labels.npz").read_bytes())
        pair_path = tmp_path / "combo_0_to_1.h5"
        with h5py.File(src / "combo_0_to_1.h5", "r") as src_h5:
            vf = np.asarray(src_h5["combi/vol_frac"][...], dtype=np.float64)
            nrm = np.asarray(src_h5["combi/normal"][...], dtype=np.float64)
            cm = np.asarray(src_h5["combi/combimat"][...], dtype=np.uint8)
        vf[0, 0, 1] = 0.25
        with h5py.File(pair_path, "w") as dst:
            dst.create_dataset("combi/vol_frac", data=vf)
            dst.create_dataset("combi/normal", data=nrm)
            dst.create_dataset("combi/combimat", data=cm)

        error_params = _params_for_fixture("planar_x")
        error_params = error_params.model_copy(
            update={
                "fine_phase_labels": error_params.fine_phase_labels.model_copy(
                    update={"path": labels}
                ),
                "pair_results": [
                    error_params.pair_results[0].model_copy(update={"path": pair_path})
                ],
                "invalid_pair_policy": "error",
            }
        )
        with pytest.raises(BundleAssemblyError, match="vol_frac"):
            assemble_composite_boxel_bundle(error_params)

        voigt_params = error_params.model_copy(update={"invalid_pair_policy": "voigt"})
        bundle = assemble_composite_boxel_bundle(voigt_params)
        assert bundle.runtime_material_id[1, 0, 0] == 10
        assert bundle.kind[1, 0, 0] == 2
        assert bundle.pair_code[1, 0, 0] == 255
        assert bundle.audit["count_invalid_pair_fallback"] == 1
        assert bundle.audit["count_pair"] == 3
        assert bundle.runtime_material_id[1, 1, 0] == 4


# Coarse pair boxel (cx,cy,cz)=(1,0,0) is stored zyx[z=0,y=0,x=1] in planar_x.
_PLANAR_X_PAIR_ZYX = (0, 0, 1)
_PLANAR_X_PAIR_XYZ = (1, 0, 0)

_BAD_NORMALS = (
    pytest.param(np.array([0.0, 0.0, 0.0]), id="zero"),
    pytest.param(np.array([np.nan, 0.0, 0.0]), id="nonfinite"),
    pytest.param(np.array([1.3, 0.0, 0.0]), id="gross"),
)


def _write_planar_x_pair_with_normal(tmp_path: Path, normal_xyz: np.ndarray) -> Path:
    """Copy planar_x pair HDF5 and overwrite the (1,0,0) pair-cell normal."""
    src = FIXTURE_ROOT / "planar_x" / "combo_0_to_1.h5"
    pair_path = tmp_path / "combo_0_to_1.h5"
    with h5py.File(src, "r") as src_h5:
        vf = np.asarray(src_h5["combi/vol_frac"][...], dtype=np.float64)
        nrm = np.asarray(src_h5["combi/normal"][...], dtype=np.float64)
        cm = np.asarray(src_h5["combi/combimat"][...], dtype=np.uint8)
    nrm[_PLANAR_X_PAIR_ZYX] = np.asarray(normal_xyz, dtype=np.float64)
    with h5py.File(pair_path, "w") as dst:
        dst.create_dataset("combi/vol_frac", data=vf)
        dst.create_dataset("combi/normal", data=nrm)
        dst.create_dataset("combi/combimat", data=cm)
    return pair_path


def _planar_x_params_with_pair(pair_path: Path, *, invalid_pair_policy: str):
    params = _params_for_fixture("planar_x")
    return params.model_copy(
        update={
            "pair_results": [params.pair_results[0].model_copy(update={"path": pair_path})],
            "invalid_pair_policy": invalid_pair_policy,
        }
    )


class TestPairNormals:
    @pytest.mark.parametrize("normal", _BAD_NORMALS)
    def test_invalid_normal_error_policy(self, tmp_path: Path, normal: np.ndarray) -> None:
        pair_path = _write_planar_x_pair_with_normal(tmp_path, normal)
        params = _planar_x_params_with_pair(pair_path, invalid_pair_policy="error")
        with pytest.raises(BundleAssemblyError, match="normal="):
            assemble_composite_boxel_bundle(params)

    def test_invalid_normal_voigt_fallback(self, tmp_path: Path) -> None:
        pair_path = _write_planar_x_pair_with_normal(tmp_path, np.zeros(3))
        params = _planar_x_params_with_pair(pair_path, invalid_pair_policy="voigt")
        bundle = assemble_composite_boxel_bundle(params)
        cx, cy, cz = _PLANAR_X_PAIR_XYZ
        assert bundle.runtime_material_id[cx, cy, cz] == 10
        assert bundle.kind[cx, cy, cz] == 2
        assert bundle.pair_code[cx, cy, cz] == 255
        assert bundle.audit["count_invalid_pair_fallback"] == 1
        assert bundle.audit["count_pair"] == 3
        assert bundle.runtime_material_id[1, 1, 0] == 4

    def test_small_normal_drift_is_unitized(self, tmp_path: Path) -> None:
        n_src = np.array([1.0 + 1.0e-9, 0.0, 0.0], dtype=np.float64)
        assert abs(float(np.linalg.norm(n_src)) - 1.0) < 1.0e-8
        pair_path = _write_planar_x_pair_with_normal(tmp_path, n_src)
        params = _planar_x_params_with_pair(pair_path, invalid_pair_policy="error")
        bundle = assemble_composite_boxel_bundle(params)
        cx, cy, cz = _PLANAR_X_PAIR_XYZ
        n_out = bundle.normal_xyz[cx, cy, cz]
        n_unit = n_src / np.linalg.norm(n_src)
        np.testing.assert_allclose(n_out, n_unit, rtol=0.0, atol=FRACTION_ATOL)
        np.testing.assert_allclose(np.linalg.norm(n_out), 1.0, rtol=0.0, atol=FRACTION_ATOL)
        assert bundle.runtime_material_id[cx, cy, cz] == 4
        assert bundle.kind[cx, cy, cz] == 1


class TestLabelRange:
    def test_labels_outside_phase_ids_fail(self, tmp_path: Path) -> None:
        src = FIXTURE_ROOT / "planar_x"
        with np.load(src / "labels.npz") as archive:
            labels = np.array(archive["phases"], copy=True)
        labels[0, 0, 0] = 4
        labels_path = tmp_path / "labels.npz"
        np.savez(labels_path, phases=labels)
        params = _params_for_fixture("planar_x")
        params = params.model_copy(
            update={
                "fine_phase_labels": params.fine_phase_labels.model_copy(
                    update={"path": labels_path}
                )
            }
        )
        with pytest.raises(BundleAssemblyError, match="outside phase_ids"):
            assemble_composite_boxel_bundle(params)
