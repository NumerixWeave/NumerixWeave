"""The woven/fibre orientation demo (06) runs through ``UnifiedSimManager.run()`` and the per-tow
orientation reaches the output (warp != weft; dumped P matches the oriented oracle).

Kernel-level oriented HGO / Hill checks live in test_stateless_oriented_route.py and
test_history_oriented_hill.py.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
import yaml

from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager


# Independent symbolic oracle from libs/ticonstit/tests/_helpers (not a package; loaded by path).
def _load_aniso_oracle():
    here = os.path.dirname(__file__)
    ref_path = os.path.abspath(
        os.path.join(
            here,
            "..",
            "..",
            "..",
            "..",
            "..",
            "libs",
            "ticonstit",
            "tests",
            "_helpers",
            "aniso_sym_ref.py",
        )
    )
    spec = importlib.util.spec_from_file_location("_aniso_sym_ref_woven", ref_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_oracle_mod = _load_aniso_oracle()
SymOrientedMaterial = _oracle_mod.SymOrientedMaterial
R_from_axis_angle = _oracle_mod.R_from_axis_angle

_DEMO_DIR = (
    Path(__file__).resolve().parents[5]
    / "examples"
    / "fft"
    / "demos"
    / "06_woven_fibre_orientation"
)

# The warp / weft tow rotations the demo config uses (braid +/-25 deg about z, crimp +/-8 deg about x).
_R_WARP = R_from_axis_angle([0, 0, 1], np.deg2rad(25.0)) @ R_from_axis_angle(
    [1, 0, 0], np.deg2rad(8.0)
)
_R_WEFT = R_from_axis_angle([0, 0, 1], np.deg2rad(-25.0)) @ R_from_axis_angle(
    [1, 0, 0], np.deg2rad(-8.0)
)

# HGO fibre tow parameters (match the demo's stiff tows).
_HGO_NEO = {"mu": 1.0, "kappa": 10.0}
_HGO_FIB = {"a0": [1.0, 0.0, 0.0], "k1": 50.0, "k2": 8.0}


def _resolve_demo_config(name: str) -> SimConfig:
    """Load a demo YAML and resolve the microstructure path to absolute."""
    raw = yaml.safe_load((_DEMO_DIR / name).read_text(encoding="utf-8"))
    params = raw.get("microstructure", {}).get("params", {})
    p = params.get("path")
    if p and not Path(p).is_absolute():
        params["path"] = str((_DEMO_DIR / p).resolve())
    return SimConfig(**raw)


class TestWovenFibreDemo:
    def test_woven_fibre_demo_runs_end_to_end(self):
        """Converges, warp and weft tows differ in mean PK1, and the dumped P matches the
        oriented HGO oracle at the converged F (output snapshot uses the solve's rotation)."""
        config = _resolve_demo_config("config.yaml")
        manager = UnifiedSimManager(config=config)
        results = manager.run()

        # (a) the finite-strain solve converged.
        assert len(results) >= 1
        mech = results[-1].diagnostics.get("mech", {})
        assert mech.get("converged") is True, f"demo did not converge: {mech}"

        # Read the dumped chunk (P / F / phase_indicator) for the last step.
        out_dir = Path(config.output.directory)
        chunk = sorted((out_dir / "_chunks").glob("step_*"))[-1]
        meta = chunk / "meta.json"
        assert meta.exists(), "demo produced no output chunk"
        P = np.fromfile(chunk / "P.bin", dtype=np.float64).reshape(*config.grid.dims, 3, 3)
        F = np.fromfile(chunk / "F.bin", dtype=np.float64).reshape(*config.grid.dims, 3, 3)
        ph = np.fromfile(chunk / "phase_indicator.bin", dtype=np.int32).reshape(*config.grid.dims)
        assert set(np.unique(ph)) == {0, 1, 2}, "expected matrix/warp/weft phases"

        # (b) oriented anisotropy is visible: warp and weft mean PK1 differ.
        P_warp = P[ph == 1].mean(axis=0)
        P_weft = P[ph == 2].mean(axis=0)
        assert np.max(np.abs(P_warp - P_weft)) > 1e-3, (
            "warp and weft tows produced identical mean stress — the per-tow "
            "orientation is not reflected in the output (off-axis load expected "
            "to make +theta and -theta tows respond asymmetrically)"
        )

        # (c) the dumped P matches the oriented HGO oracle at the converged F for
        # both tow families (output snapshot is orientation-consistent).
        params = {**_HGO_NEO, "fibers": [dict(_HGO_FIB)]}
        for pid, R in ((1, _R_WARP), (2, _R_WEFT)):
            orc = SymOrientedMaterial("hgo", params, R=R, tension_only=True)
            idx = next(i for i in np.ndindex(*config.grid.dims) if ph[i] == pid)
            P_o, _ = orc.eval_pk1(F[idx])
            np.testing.assert_allclose(
                P[idx],
                P_o,
                rtol=1e-9,
                atol=1e-9,
                err_msg=(
                    f"demo output P at {('warp', 'weft')[pid - 1]} voxel {idx} "
                    "does not match the oriented HGO oracle at the converged F "
                    "(output-snapshot orientation seam regressed)"
                ),
            )

    def test_woven_hill_demo_runs_end_to_end(self):
        """The Hill variant (MINRES, plastic-cache snapshot) converges and shows the tow orientation."""
        config = _resolve_demo_config("config_hill.yaml")
        manager = UnifiedSimManager(config=config)
        results = manager.run()

        # (a) the finite-strain plastic solve converged (MINRES path).
        assert len(results) >= 1
        mech = results[-1].diagnostics.get("mech", {})
        assert mech.get("converged") is True, f"Hill demo did not converge: {mech}"

        # (b) the woven phases are present in the dumped output.
        out_dir = Path(config.output.directory)
        chunk = sorted((out_dir / "_chunks").glob("step_*"))[-1]
        assert (chunk / "meta.json").exists(), "Hill demo produced no output chunk"
        P = np.fromfile(chunk / "P.bin", dtype=np.float64).reshape(*config.grid.dims, 3, 3)
        ph = np.fromfile(chunk / "phase_indicator.bin", dtype=np.int32).reshape(*config.grid.dims)
        assert set(np.unique(ph)) == {0, 1, 2}, "expected matrix/warp/weft phases"

        # (c) oriented anisotropy is visible in the output: warp vs weft mean PK1
        # differ (the per-tow orientation reaches the dumped plastic stress).
        P_warp = P[ph == 1].mean(axis=0)
        P_weft = P[ph == 2].mean(axis=0)
        assert np.max(np.abs(P_warp - P_weft)) > 1e-3, (
            "oriented-Hill warp and weft tows produced identical mean stress — "
            "the per-tow orientation is not reflected in the output"
        )


def test_cufft_fields_refuses_cpu(monkeypatch):
    monkeypatch.delenv("TI_ARCH", raising=False)
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    raw = _resolve_demo_config("config.yaml").model_dump()
    raw["solver"]["fft"]["mechanical_backend"] = "cufft_fields"
    with pytest.raises(ValueError, match="Taichi CUDA"):
        UnifiedSimManager(config=SimConfig.model_validate(raw))


@pytest.mark.gpu
@pytest.mark.parametrize("preconditioner", ["none", "reference_green"])
def test_cufft_fields_runs_woven_hgo_through_manager(
    require_cufft, tmp_path, monkeypatch, preconditioner
):
    from tifft.Math.fft_pytorch import FFT3D_PyTorch
    from tifft.Sim_managers.wiring.reference_green import ReferenceGreenPreconditioner

    ti.reset()
    ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False, fast_math=False)
    resolve = _resolve_demo_config
    apply = ReferenceGreenPreconditioner.apply
    applications = []

    def config(name):
        raw = resolve(name).model_dump()
        raw["solver"]["fft"].pop("backend", None)
        raw["solver"]["mechanical"]["preconditioner"] = preconditioner
        raw["solver"]["fft"].pop("mechanical_backend", None)
        raw["output"]["directory"] = str(tmp_path / "out")
        return SimConfig.model_validate(raw)

    def refuse_legacy_fft(*args, **kwargs):
        pytest.fail("mechanical field route called the Torch FFT")

    def observed_apply(self, z, r):
        apply(self, z, r)
        assert self.field_apply_calls == self.apply_calls
        applications.append(self.field_apply_calls)

    monkeypatch.setattr(ReferenceGreenPreconditioner, "apply", observed_apply)
    monkeypatch.setitem(globals(), "_resolve_demo_config", config)
    monkeypatch.setattr(FFT3D_PyTorch, "_do_fft", staticmethod(refuse_legacy_fft))
    TestWovenFibreDemo().test_woven_fibre_demo_runs_end_to_end()
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["fft_backend_selection"] == "default"
    assert manifest["mechanical_backend"] == "cufft_fields"
    assert manifest["cufft_fields"]["fence_mode"] in {"fenced", "unfenced"}
    assert bool(applications) == (preconditioner == "reference_green")
