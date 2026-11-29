"""Handoff archives report the time step the run actually integrated.

``handoff_continuous.npz`` / ``handoff_label.npz`` carry ``dt`` (the model's
clamped ``model.dt[None]`` in ``cfg.time.dt`` units), ``t`` (the strategy's
final ``StepResult.t``, rescaled) and ``configured_dt`` (the requested
``cfg.time.dt``). Binary Allen-Cahn integrates in ``cfg.time.dt`` units; KKS
in ``t / t_f``. The expected Binary clamp is derived from the documented CFL
formulas, never read back from the strategy.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.migrate_tipf_case import migrate

from tipf.Sim_managers.config.schema import SimConfig
from tipf.Sim_managers.handoff import (
    CONTINUOUS_FILENAME,
    LABEL_FILENAME,
    dump_continuous_handoff,
    dump_label_handoff,
)
from tipf.Sim_managers.unified_manager import UnifiedSimManager
from tiprpo.pre.microstructure.generators import voxel_file

_FACES_2D = ("x_min", "x_max", "y_min", "y_max")

# Binary Allen-Cahn on the 12x6 fixture grid (dx = 1 in length-factor units,
# L = 1e-12, gamma = 1, delta = 2 -> kappa = 12, W = 1.5): the diffusive bound
# dx^2 / (8 L kappa) ~ 1.04e10 dominates the reaction bound 1 / (2 L W) ~ 3.3e11.
_BINARY_DT_UNCLAMPED = 5.0e9
_BINARY_DT_CLAMPED = 5.0e10

# KKS (t_f = 1e-5 s): the species bound dx^2 / (4 D_max) = 2.5e-4 model units
# = 2.5e-9 s. 1e-9 s stays below it; 1e-8 s is clamped 4x.
_KKS_DT_UNCLAMPED = 1.0e-9
_KKS_DT_CLAMPED = 1.0e-8

_N_STEPS = 4
_METADATA_KEYS = ("step", "t", "dt", "configured_dt")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _RecordingStrategy:
    """Forward ``step`` to the real strategy and keep every ``StepResult``."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.results: list[Any] = []

    def step(self, step_index: int) -> Any:
        result = self._inner.step(step_index)
        self.results.append(result)
        return result


def _base_nested(source: dict[str, Any], *, tmp_path: Path, name: str, dt: float) -> dict:
    nested = migrate(copy.deepcopy(source), verbose=False)
    nested["name"] = name
    nested.setdefault("output", {})
    nested["output"].update(
        {
            "directory": str(tmp_path),
            "handoff": "both",
            "format": "npz",
            "frequency": _N_STEPS,
        }
    )
    nested["time"]["n_steps"] = _N_STEPS
    nested["time"]["dt"] = float(dt)
    return nested


def _binary_config(
    source: dict[str, Any], *, tmp_path: Path, name: str, kind: str, dt: float
) -> SimConfig:
    """Schema-v2 2-D periodic Binary Allen-Cahn config for one strategy."""
    nested = _base_nested(source, tmp_path=tmp_path, name=name, dt=dt)
    nested["physics"]["model"] = "binary_allen_cahn"
    # The migrated legacy dict carries the KKS-only ``initial_condition``
    # (CASE_2); Binary AC accepts only its own IC vocabulary.
    nested["physics"].pop("initial_condition", None)
    nested["bc"] = {"fields": {"phis": {face: {"kind": "periodic"} for face in _FACES_2D}}}
    nested["solver"] = {"kind": kind}
    nested["materials"].update(
        {
            "n_phases": 1,
            "n_species": 0,
            "interactions": {"01": {"interface_energy": 1.0, "mobility": 1.0e-12}},
            "phase_species": {},
        }
    )
    nested["output"]["fields"] = ["phis"]
    return SimConfig.model_validate(nested)


def _kks_config(source: dict[str, Any], *, tmp_path: Path, name: str, dt: float) -> SimConfig:
    """Schema-v2 2-D three-phase KKS config (explicit strategy)."""
    return SimConfig.model_validate(_base_nested(source, tmp_path=tmp_path, name=name, dt=dt))


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as archive:
        return {key: np.array(archive[key]) for key in archive}


def _run_recorded(cfg: SimConfig) -> tuple[UnifiedSimManager, list[Any], dict, dict]:
    manager = UnifiedSimManager(cfg)
    recorder = _RecordingStrategy(manager._strategy)
    manager._strategy = recorder
    manager.run()
    out_dir = Path(cfg.output.directory) / cfg.name
    return (
        manager,
        recorder.results,
        _load(out_dir / CONTINUOUS_FILENAME),
        _load(out_dir / LABEL_FILENAME),
    )


def _binary_cfl_bound(cfg: SimConfig, dx: float) -> float:
    """Documented Binary Allen-Cahn clamp: min(diffusive, reaction) bound in 2-D."""
    gamma = cfg.materials.interactions["01"].interface_energy
    mobility = cfg.materials.interactions["01"].mobility
    delta = 0.5 * cfg.grid.n_cells_interface * dx
    kappa = 6.0 * gamma * delta
    well = 3.0 * gamma / delta
    dt_diffusive = dx**2 / (4.0 * cfg.grid.dims * mobility * kappa)
    dt_reaction = 1.0 / (mobility * 2.0 * well)
    return min(dt_diffusive, dt_reaction)


def _assert_time_metadata(
    archive: dict[str, np.ndarray],
    *,
    results: list[Any],
    model: Any,
    time_scale: float,
    cfg: SimConfig,
    clamped: bool,
) -> None:
    for key in _METADATA_KEYS:
        assert key in archive, f"missing {key!r}; keys={sorted(archive)}"
    assert archive["t"].dtype == np.float64
    assert archive["dt"].dtype == np.float64
    assert archive["configured_dt"].dtype == np.float64
    assert int(archive["step"]) == _N_STEPS - 1
    assert len(results) == _N_STEPS

    dt_model = float(model.dt[None])
    t_archive = float(archive["t"])
    dt_archive = float(archive["dt"])
    configured = cfg.time.dt

    # Effective dt: the model's clamped working step, in cfg.time.dt units.
    assert dt_archive == dt_model * time_scale
    assert all(r.dt == dt_model for r in results), "strategy dt drifted from model.dt"
    # t: the strategy's own end-of-run time (its final StepResult.t), rescaled;
    # it also equals the accumulated per-step dt.
    assert t_archive == results[-1].t * time_scale
    assert t_archive == pytest.approx(sum(r.dt for r in results) * time_scale, rel=1e-12)
    assert float(archive["configured_dt"]) == configured

    if clamped:
        assert dt_archive < configured
        # Discriminator: the pre-fix value n_steps * cfg.time.dt is wrong here.
        assert t_archive != pytest.approx(_N_STEPS * configured, rel=1e-6)
    else:
        assert dt_archive == pytest.approx(configured, rel=1e-12)
        assert t_archive == pytest.approx(_N_STEPS * configured, rel=1e-12)


# ---------------------------------------------------------------------------
# Binary Allen-Cahn: all three strategies, with and without the clamp
# ---------------------------------------------------------------------------


class TestBinaryAllenCahnHandoffTimeMetadata:
    @pytest.mark.parametrize(
        ("kind", "clamped"),
        [
            ("explicit_fd", False),
            ("explicit_fd", True),
            ("implicit_fd", True),
            ("imex_fd", True),
        ],
    )
    def test_archives_report_effective_dt_and_strategy_time(
        self,
        minimal_config_dict: dict[str, Any],
        tmp_path: Path,
        skip_if_no_taichi: None,
        kind: str,
        clamped: bool,
    ) -> None:
        """Both archives carry the final ``StepResult.t`` and the model's clamped ``dt``.

        When the configured step exceeds the CFL bound, ``dt`` equals the clamp
        derived from the config constants and ``t != n_steps * cfg.time.dt``.
        """
        dt = _BINARY_DT_CLAMPED if clamped else _BINARY_DT_UNCLAMPED
        cfg = _binary_config(
            minimal_config_dict,
            tmp_path=tmp_path,
            name=f"binary_{kind}_{'clamped' if clamped else 'unclamped'}",
            kind=kind,
            dt=dt,
        )
        manager, results, continuous, label = _run_recorded(cfg)
        model = manager._legacy_model
        assert not hasattr(model, "t_f"), "Binary Allen-Cahn integrates in cfg time units"

        _assert_time_metadata(
            continuous, results=results, model=model, time_scale=1.0, cfg=cfg, clamped=clamped
        )
        for key in _METADATA_KEYS:
            assert label[key] == continuous[key], key

        expected_dt = min(dt, _binary_cfl_bound(cfg, float(model.dx)))
        assert float(continuous["dt"]) == pytest.approx(expected_dt, rel=1e-12)
        assert (expected_dt < dt) is clamped

        # The label archive stays voxel_file-compatible: "phase" is still the
        # preferred key and the reader ignores the metadata scalars.
        assert "phase" in label
        np.testing.assert_array_equal(
            voxel_file(Path(cfg.output.directory) / cfg.name / LABEL_FILENAME),
            np.argmax(continuous["phis"], axis=-1).astype(np.int32),
        )


# ---------------------------------------------------------------------------
# KKS: the archive is in cfg.time.dt units (t_f rescaling), not model units
# ---------------------------------------------------------------------------


class TestKKSHandoffTimeMetadata:
    @pytest.mark.parametrize("clamped", (False, True), ids=("unclamped", "clamped"))
    def test_archives_rescale_nondimensional_time_to_configured_units(
        self,
        minimal_config_dict: dict[str, Any],
        tmp_path: Path,
        skip_if_no_taichi: None,
        clamped: bool,
    ) -> None:
        """KKS ``t`` / ``dt`` are the nondimensional ``StepResult`` values times ``t_f``."""
        dt = _KKS_DT_CLAMPED if clamped else _KKS_DT_UNCLAMPED
        cfg = _kks_config(
            minimal_config_dict,
            tmp_path=tmp_path,
            name=f"kks_{'clamped' if clamped else 'unclamped'}",
            dt=dt,
        )
        manager, results, continuous, label = _run_recorded(cfg)
        model = manager._legacy_model
        t_f = float(model.t_f)
        assert t_f != 1.0

        _assert_time_metadata(
            continuous, results=results, model=model, time_scale=t_f, cfg=cfg, clamped=clamped
        )
        for key in _METADATA_KEYS:
            assert label[key] == continuous[key], key
        # Discriminator: writing the model's nondimensional step verbatim.
        assert not np.isclose(float(continuous["dt"]), float(model.dt[None]))


# ---------------------------------------------------------------------------
# Archive layout stays backward compatible for direct writer callers
# ---------------------------------------------------------------------------


class TestHandoffArchiveBackwardCompatibility:
    def test_bare_label_writer_keeps_phase_only_layout(self, tmp_path: Path) -> None:
        """``dump_label_handoff(path, phis)`` still writes exactly ``{"phase"}``."""
        phis = np.random.default_rng(0).random((5, 4, 3))
        path = tmp_path / LABEL_FILENAME
        dump_label_handoff(path, phis)
        assert set(_load(path)) == {"phase"}

    def test_continuous_writer_omits_configured_dt_unless_given(self, tmp_path: Path) -> None:
        """``configured_dt`` is an additive key; ``schema_version`` stays 1."""
        phis = np.random.default_rng(1).random((5, 4, 3))
        path = tmp_path / CONTINUOUS_FILENAME
        dump_continuous_handoff(path, phis, step=2, t=3.0, dt=1.0)
        archive = _load(path)
        assert set(archive) == {"schema_version", "dims", "phis", "step", "t", "dt"}
        assert int(archive["schema_version"]) == 1

        dump_continuous_handoff(path, phis, step=2, t=3.0, dt=1.0, configured_dt=4.0)
        archive = _load(path)
        assert float(archive["configured_dt"]) == 4.0
        assert int(archive["schema_version"]) == 1
