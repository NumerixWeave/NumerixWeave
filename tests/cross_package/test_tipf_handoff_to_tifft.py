"""tipf handoff -> tiprpo readers -> tifft microstructure factory.

Every reader test runs twice: on a serial run, and on the same config run as an x_slab
decomposition on two loopback ranks, whose rank 0 streams the handoff shards into the same
single-file archives. The distributed archives must equal the serial ones exactly.
"""

from __future__ import annotations

import gc
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _src in (
    _REPO_ROOT / "apps" / "tipf" / "src",
    _REPO_ROOT / "apps" / "tifft" / "src",
    _REPO_ROOT / "libs" / "tiprpo" / "src",
    _REPO_ROOT,
):
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

from tifft.Sim_managers.factories import MicrostructureFactory
from tipf.Sim_managers.config.schema import SimConfig
from tipf.Sim_managers.handoff import CONTINUOUS_FILENAME, LABEL_FILENAME
from tipf.Sim_managers.unified_manager import UnifiedSimManager
from tiprpo.pre.microstructure import MicrostructureConfig, order_parameter_voxel
from tiprpo.pre.microstructure.generators import voxel_file
from tools.migrate_tipf_case import migrate


@dataclass(frozen=True)
class HandoffResult:
    output_dir: Path
    label_path: Path
    continuous_path: Path
    pvd_path: Path
    n_phases: int


def _legacy_tiny_01a_config(tmp_path: Path, *, x_slab: bool = False) -> SimConfig:
    """Build a tiny 2-D three-phase KKS config with both handoff channels.

    ``x_slab`` adds the experimental x-slab decomposition (cut along x, one slab per rank).
    """
    legacy: dict[str, Any] = {
        "time_step": 1.0e-9,
        "number_of_steps": 200,
        "showFrameFrequency": 200,
        "space_step": 1.0e-9,
        "physical_domain": (31.0e-9, 31.0e-9),
        "number_of_cells_in_the_interface": 4,
        "dimensions": 2,
        "time_factor": 1.0e-5,
        "length_factor": 1.0e-9,
        "energy_factor": 1.0e9,
        "interface_energy_12": 1.0,
        "interface_energy_13": 1.0,
        "interface_energy_23": 1.0,
        "mobility_12": 1.0e-14,
        "mobility_13": 1.0e-12,
        "mobility_23": 1.0e-12,
        "gas_constant": 8.31446,
        "molar_volume": 1.0e-5,
        "diffusion_phase_1_species_11": 1.0e-12,
        "diffusion_phase_2_species_11": 1.0e-12,
        "diffusion_phase_3_species_11": 1.0e-10,
        "solvent_melting_temp": 1000.0,
        "number_of_phases": 3,
        "number_of_species": 1,
        "slope_phase_1_specie_1": -10000.0,
        "slope_phase_2_specie_1": -10000.0,
        "slope_phase_3_specie_1": -105.0,
        "Newton_solve_iterations": 100,
        "Newton_norm_tolarence": 1.0e-6,
        "Newton_res_tolarence": 1.0e-6,
        "stencil": 3,
        "Initialization_case": "CASE_2",
        "Antitrapping_correction_phases_12": 0,
        "Antitrapping_correction_phases_13": 1,
        "Antitrapping_correction_phases_23": 1,
        "Mobility_correction_phases_12": 0,
        "Mobility_correction_phases_13": 1,
        "Mobility_correction_phases_23": 1,
        "Boundary_conditions": "neumann",
        "folder_path": "test_case",
    }
    nested = migrate(legacy, verbose=False)
    nested["name"] = "tipf_to_tifft_handoff"
    nested.setdefault("output", {})
    nested["output"]["directory"] = str(tmp_path)
    nested["output"]["handoff"] = "both"
    if x_slab:
        nested["parallel"] = {"decomposition": "x_slab"}
        nested["allow_experimental"] = True
    return SimConfig.model_validate(nested)


def _rank_x_slab_run(ctx: Any, directory: str) -> None:
    """One rank of the x-slab run (a :func:`tidist.testing.run_ranks` program)."""
    from tipf.parallel.launch import run_x_slab

    run_x_slab(_legacy_tiny_01a_config(Path(directory), x_slab=True), context=ctx)


def _x_slab_refusals() -> tuple[str, ...]:
    from tipf.parallel.admission import x_slab_refusals

    try:
        cfg = _legacy_tiny_01a_config(Path("/nonexistent"), x_slab=True)
    except ValueError as exc:  # the schema refuses an unsupported x_slab config
        return (str(exc),)
    return x_slab_refusals(cfg)


@pytest.fixture(scope="module", autouse=True)
def taichi_initialized():
    try:
        import taichi as ti
    except ImportError:
        yield None
        return

    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield ti
    gc.collect()
    ti.reset()


def _result(tmp_path: Path, cfg: SimConfig) -> HandoffResult:
    out_dir = tmp_path / cfg.name
    label_path = out_dir / LABEL_FILENAME
    continuous_path = out_dir / CONTINUOUS_FILENAME
    pvd_path = out_dir / f"{cfg.name}.pvd"
    assert label_path.exists(), f"missing label handoff: {label_path}"
    assert continuous_path.exists(), f"missing continuous handoff: {continuous_path}"
    assert pvd_path.exists(), f"missing VTI manifest: {pvd_path}"
    return HandoffResult(out_dir, label_path, continuous_path, pvd_path, cfg.materials.n_phases)


@pytest.fixture(scope="module")
def serial_result(tmp_path_factory, taichi_initialized) -> HandoffResult:
    if taichi_initialized is None:
        pytest.skip("taichi not installed")

    tmp_path = tmp_path_factory.mktemp("tipf_handoff")
    cfg = _legacy_tiny_01a_config(tmp_path)
    manager = UnifiedSimManager(cfg)
    manager.run()
    return _result(tmp_path, cfg)


@pytest.fixture(scope="module")
def x_slab_result(tmp_path_factory, taichi_initialized) -> HandoffResult:
    if taichi_initialized is None:
        pytest.skip("taichi not installed")
    refusals = _x_slab_refusals()
    if refusals:
        pytest.skip(f"x_slab does not run this config here: {refusals}")
    from tidist.testing import run_ranks

    tmp_path = tmp_path_factory.mktemp("tipf_handoff_x_slab")
    # The ranks initialise Taichi as the serial run does (taichi_initialized).
    run_ranks(
        2,
        _rank_x_slab_run,
        str(tmp_path),
        ti_init_kwargs={"default_fp": taichi_initialized.f64},
        timeout=900,
    )
    return _result(tmp_path, _legacy_tiny_01a_config(tmp_path, x_slab=True))


@pytest.fixture(params=["serial", "x_slab"])
def handoff_result(request) -> HandoffResult:
    return request.getfixturevalue(f"{request.param}_result")


@pytest.mark.integration
def test_x_slab_handoff_archives_equal_the_serial_ones(
    serial_result: HandoffResult, x_slab_result: HandoffResult
) -> None:
    for name in (LABEL_FILENAME, CONTINUOUS_FILENAME):
        with (
            np.load(serial_result.output_dir / name) as serial,
            np.load(x_slab_result.output_dir / name) as distributed,
        ):
            assert sorted(distributed.files) == sorted(serial.files)
            for key in serial.files:
                assert distributed[key].dtype == serial[key].dtype, key
                np.testing.assert_array_equal(distributed[key], serial[key], err_msg=key)


@pytest.mark.integration
def test_phase_label_voxel_round_trips_through_tifft_factory(
    handoff_result: HandoffResult,
) -> None:
    labels_from_tiprpo = voxel_file(handoff_result.label_path)
    cfg = MicrostructureConfig.model_validate(
        {"type": "voxel_file", "params": {"path": str(handoff_result.label_path)}}
    )
    labels_from_tifft = MicrostructureFactory.build(cfg)

    assert labels_from_tiprpo.dtype == np.int32
    np.testing.assert_array_equal(labels_from_tifft, labels_from_tiprpo)
    assert set(np.unique(labels_from_tifft).tolist()) <= set(range(handoff_result.n_phases))


@pytest.mark.integration
def test_volume_fraction_conserved_between_label_and_continuous_handoffs(
    handoff_result: HandoffResult,
) -> None:
    labels = voxel_file(handoff_result.label_path)
    phis = order_parameter_voxel(handoff_result.continuous_path, fields=("phis",))["phis"]
    labels_from_phis = np.argmax(phis, axis=-1).astype(np.int32)

    np.testing.assert_array_equal(labels, labels_from_phis)
    label_counts = np.bincount(labels.ravel(), minlength=handoff_result.n_phases)
    continuous_counts = np.bincount(labels_from_phis.ravel(), minlength=handoff_result.n_phases)
    np.testing.assert_array_equal(label_counts, continuous_counts)


@pytest.mark.integration
def test_grid_metadata_dims_and_implicit_spacing_origin_convention(
    handoff_result: HandoffResult,
) -> None:
    labels = voxel_file(handoff_result.label_path)
    fields = order_parameter_voxel(handoff_result.continuous_path, fields=("phis", "dims"))
    phis = fields["phis"]
    dims = fields["dims"]

    np.testing.assert_array_equal(dims, np.array(labels.shape, dtype=np.int32))
    assert tuple(phis.shape[:-1]) == tuple(labels.shape)

    with np.load(handoff_result.label_path) as label_archive:
        assert "spacing" not in label_archive
        assert "origin" not in label_archive
    with np.load(handoff_result.continuous_path) as continuous_archive:
        assert "spacing" not in continuous_archive
        assert "origin" not in continuous_archive


@pytest.mark.integration
def test_vti_manifest_artifact_references_existing_output(
    handoff_result: HandoffResult,
) -> None:
    tree = ET.parse(handoff_result.pvd_path)
    datasets = tree.findall(".//DataSet")
    assert datasets, f"manifest has no DataSet entries: {handoff_result.pvd_path}"

    referenced = [entry.attrib["file"] for entry in datasets]
    assert any(path.endswith((".vti", ".pvti")) for path in referenced)
    for rel_path in referenced:
        assert (handoff_result.output_dir / rel_path).exists(), (
            f"manifest references missing output file: {rel_path}"
        )
        if rel_path.endswith(".pvti"):
            # An x-slab step: the index names one piece per rank.
            pieces = ET.parse(handoff_result.output_dir / rel_path).findall(".//Piece")
            assert pieces
            for piece in pieces:
                assert (handoff_result.output_dir / piece.attrib["Source"]).exists()
