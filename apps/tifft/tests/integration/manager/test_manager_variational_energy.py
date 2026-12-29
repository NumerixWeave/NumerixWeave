"""``solver.route: variational_energy`` through the manager on the ComBo ``planar_x`` lattice.

The sub-threshold V0 step is checked against an independent solve: below the AT1 onset the
damage stays 0, so the energy minimizer is the linear-elastic periodic solution, which the
residual route computes with its own FFT-Galerkin CG solve on the same lattice (perfectly
bonded laminate pair boxels). The route needs ``ti.init(fast_math=False)``; each test
re-initializes Taichi that way.
"""

import gc
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import taichi as ti
import torch
from composite_boxel_decks import combo_params_payload
from pydantic import ValidationError

from nw_capabilities.experimental import ExperimentalOptionWarning
from tifft.capabilities import runner
from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager

yaml = pytest.importorskip("yaml")

# Weak enough to open under the test load (the x-normal traction is about 0.2 MPa).
INTERFACE = {"t0n_MPa": 0.05, "t0t_MPa": 0.05, "GIc_N_per_mm": 1.0e-3, "GIIc_N_per_mm": 1.0e-3}


@pytest.fixture(autouse=True)
def _exact_taichi():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, fast_math=False, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)


_VOIGT = ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")
E_NU = {0: (100.0, 0.25), 1: (200.0, 0.30), 2: (50.0, 0.20), 3: (150.0, 0.28)}
GC = {0: 1.1e-2, 1: 1.7e-2, 2: 0.9e-2, 3: 1.4e-2}


def _deck(out: Path, *, eps_xx: float, n_steps: int, energy: dict | None) -> dict[str, Any]:
    ramp = {"type": "ramp", "start": 0.0, "end": eps_xx, "t_start": 0.0, "t_end": float(n_steps)}
    deck: dict[str, Any] = {
        "name": "variational_energy",
        # canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
        "allow_pfczm_nonconvex_onset": True,
        "allow_experimental": True,
        "grid": {"dims": [3, 2, 2], "spacing": 1.0},
        "physics": {
            "mechanics": {"formulation": "small_strain"},
            "damage": {"enabled": True, "model": "phase_field", "coupling": "staggered"},
        },
        "materials": [
            {
                "id": i,
                "type": "Elastic",
                "Elastic": {"E": E_NU[i][0], "nu": E_NU[i][1], "rho": 1.0},
                "PF_model": {
                    "pf_type": "spall",
                    "params": {
                        "model": "canonical",
                        "Gc": GC[i],
                        "ell": 1.0,
                        # the quadratic AT1 law the constituent closure requires
                        "xi": 1.0,
                        "a1": 2.0,
                        "a2": -0.5,
                        "kappa": 1e-4,
                    },
                },
            }
            for i in range(4)
        ],
        "microstructure": combo_params_payload("planar_x"),
        "loading": {
            "control": "strain",
            "components": [{"field": f, "value": ramp if f == "eps_xx" else 0.0} for f in _VOIGT],
        },
        "solver": {
            "time": {"total": float(n_steps), "n_steps": n_steps, "dt": 1.0},
            "fft": {"backend": "pytorch"},
            "mechanical": {"linear_solver": "cg", "rtol": 1e-10},
            "damage": {"phi_solver": {"type": "fista"}},
        },
        "output": {"directory": str(out), "format": "npz", "fields": ["damage", "strain"]},
    }
    if energy is not None:
        deck["solver"]["route"] = "variational_energy"
        deck["solver"]["variational_energy"] = energy
    return deck


def _run(deck: dict) -> tuple[UnifiedSimManager, list]:
    manager = UnifiedSimManager(config=SimConfig.model_validate(deck))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalOptionWarning)
        return manager, list(manager.strategy.execute())


def test_v0_below_onset_matches_the_residual_route_elastic_solution(tmp_path: Path) -> None:
    # Energy route (phase solver: none, the route minimizes d itself) at eps_xx = 1e-3.
    energy = {
        "profile": "V0_bulk_variational",
        "mechanical_tolerance": 1e-11,
        "rms_tolerance": 1e-11,
    }
    manager, results = _run(_deck(tmp_path / "e", eps_xx=1e-3, n_steps=1, energy=energy))
    row = results[-1].diagnostics["energy"]
    assert row["certificate_status"] == "accepted"
    assert row["curvature"]["status"] == "no_negative_curvature_detected"
    assert row["history_generation"] == 1 and row["damage_max"] == 0.0
    eps_energy = results[-1].fields["strain"]
    assert manager.variational_energy.summary()["accepted_targets"] == 1

    # Reference: the residual route, damage off (no phase solver), CG mechanics at rtol 1e-12.
    lin = _deck(tmp_path / "r", eps_xx=1e-3, n_steps=1, energy=None)
    lin["physics"]["damage"] = {"enabled": False, "model": "none"}
    lin["solver"].pop("damage")
    for m in lin["materials"]:
        m.pop("PF_model")
    lin["output"]["fields"] = ["strain", "stress"]
    lin["solver"]["mechanical"]["rtol"] = 1e-12
    _, ref = _run(lin)
    eps_ref = ref[-1].fields["strain"].to_numpy()
    assert eps_ref.shape == eps_energy.shape
    # Heterogeneous field (eps_xx 1.38e-3 / 1.0e-3 / 0.62e-3 along x); agreement 1.1e-12.
    assert float(np.ptp(eps_ref[..., 0, 0])) > 5e-4
    np.testing.assert_allclose(eps_energy, eps_ref, rtol=0.0, atol=1e-10)


def test_v1_interface_route_certifies_and_commits_each_step(tmp_path: Path) -> None:
    energy = {"profile": "V1_equal_gc_interface", "interface": INTERFACE}
    manager, results = _run(_deck(tmp_path / "v1", eps_xx=2e-3, n_steps=2, energy=energy))
    assert [r.diagnostics["energy"]["history_generation"] for r in results] == [1, 2]
    for res in results:
        row = res.diagnostics["energy"]
        assert row["certificate_status"] == "accepted"
        assert row["curvature"]["status"] == "no_negative_curvature_detected"
    eps_v1 = results[-1].fields["strain"]
    np.testing.assert_allclose(eps_v1.mean(axis=(0, 1, 2))[0, 0], 2e-3, rtol=0, atol=1e-12)
    assert manager.variational_energy.summary()["profile"] == "V1_equal_gc_interface"
    # The open interface changes the boxel strains against the perfectly bonded V0 state.
    _, v0 = _run(
        _deck(tmp_path / "v0", eps_xx=2e-3, n_steps=2, energy={"profile": "V0_bulk_variational"})
    )
    assert float(np.max(np.abs(eps_v1 - v0[-1].fields["strain"]))) > 1e-5


def test_v0_damage_grows_irreversibly_past_onset_and_both_optimizers_agree(
    tmp_path: Path,
) -> None:
    # eps_xx 1e-2 then 2e-2 is past the AT1 onset of these phases: d reaches 0.81, then 0.96.
    damage = {}
    for method in ("plbfgs", "trust_region"):
        energy = {"profile": "V0_bulk_variational", "method": method}
        _, results = _run(_deck(tmp_path / method, eps_xx=2e-2, n_steps=2, energy=energy))
        rows = [r.diagnostics["energy"] for r in results]
        assert all(r["certificate_status"] == "accepted" for r in rows)
        d0, d1 = (r.fields["damage"] for r in results)
        assert rows[0]["damage_max"] > 0.5 and rows[1]["damage_max"] > rows[0]["damage_max"]
        assert np.all(d1 >= d0) and float(d1.max()) <= 1.0
        damage[method] = (d0, d1)
    # Two different tisolvers optimizers reach the same certified states (measured 8e-10).
    for a, b in zip(damage["plbfgs"], damage["trust_region"], strict=True):
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-7)


def test_route_and_block_go_together(tmp_path: Path) -> None:
    deck = _deck(tmp_path / "x", eps_xx=1e-3, n_steps=1, energy=None)
    deck["solver"]["route"] = "variational_energy"
    with pytest.raises(ValidationError, match="go together"):
        SimConfig.model_validate(deck)
    deck = _deck(
        tmp_path / "x", eps_xx=1e-3, n_steps=1, energy={"profile": "V1_equal_gc_interface"}
    )
    with pytest.raises(ValidationError, match="needs an explicit interface"):
        SimConfig.model_validate(deck)
    deck = _deck(tmp_path / "x", eps_xx=1e-3, n_steps=1, energy={"profile": "V0_bulk_variational"})
    deck["composite_boxel"] = {}
    with pytest.raises(ValidationError, match="owns the pair mechanics"):
        SimConfig.model_validate(deck)


def test_route_refuses_fast_math(tmp_path: Path) -> None:
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, fast_math=True, log_level=ti.WARN)
    deck = _deck(tmp_path / "f", eps_xx=1e-3, n_steps=1, energy={"profile": "V0_bulk_variational"})
    with pytest.raises(ValueError, match="fast_math=False"):
        UnifiedSimManager(config=SimConfig.model_validate(deck))


def test_the_capability_runner_runs_the_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    energy = {"profile": "V0_bulk_variational"}
    deck = _deck(Path("results"), eps_xx=1e-3, n_steps=1, energy=energy)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(deck), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TI_BACKEND", "cpu")
    gc.collect()
    ti.reset()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ExperimentalOptionWarning)
            assert runner.main(["config.yaml", "--backend", "cpu", "--default-fp", "f64"]) == 0
    finally:
        torch.use_deterministic_algorithms(False)
    assert (tmp_path / "results/manifest.json").is_file()


@pytest.mark.gpu
@pytest.mark.parametrize("dims", [(3, 2, 2), (5, 4, 7)])
def test_field_compatible_projector_matches_full_complex(
    require_cufft, tmp_path, monkeypatch, dims
):
    from tifft.Sim_managers.wiring.energy_mechanical_projector import SymmetricCompatibleProjector

    ti.reset()
    ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False, fast_math=False)
    deck = _deck(tmp_path / "oracle", eps_xx=1e-3, n_steps=1, energy=None)
    deck["grid"]["dims"] = dims
    deck["physics"]["damage"] = {"enabled": False, "model": "none"}
    deck["solver"].pop("damage")
    for mat in deck["materials"]:
        mat.pop("PF_model")
    # The macroscopic geometry fixture is fixed to (3, 2, 2); use a simple cell for
    # the second test, which exercises mixed odd/even Fourier dimensions.
    if dims != (3, 2, 2):
        deck["materials"] = deck["materials"][:2]
        deck["microstructure"] = {
            "type": "random_spheres",
            "params": {
                "nphases": 2,
                "volume_fraction": 0.2,
                "r_min": 1.0,
                "r_max": 1.5,
                "seed": 11,
            },
        }
    manager = UnifiedSimManager(config=SimConfig.model_validate(deck))
    sd = manager._bridge.sim_data
    projector = SymmetricCompatibleProjector(sd)
    x, y, yy = (ti.Matrix.field(3, 3, ti.f64, shape=dims) for _ in range(3))
    input_values = np.random.default_rng(622).normal(size=(*dims, 3, 3)) + np.eye(3)
    x.from_numpy(input_values)
    projector.project(y, x)
    expected = y.to_numpy()
    assert np.max(np.abs(expected - input_values)) > 1e-2

    def refuse(*args, **kwargs):
        pytest.fail("field-native compatible projector used a staged FFT")

    monkeypatch.setattr(sd.fft, "fft_tensor", refuse)
    monkeypatch.setattr(sd.fft, "ifft_tensor", refuse)
    sd.enable_mechanical_field_fft()
    sd._energy_field_fft_enabled = True
    sd.energy_cufft_calls = 0
    try:
        projector.project(y, x)
        got = y.to_numpy()
        np.testing.assert_allclose(got, expected, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(got.mean(axis=(0, 1, 2)), 0.0, atol=2e-12)
        projector.project(yy, y)
        np.testing.assert_allclose(yy.to_numpy(), got, rtol=2e-12, atol=2e-12)
        assert sd.energy_cufft_calls == 4
    finally:
        sd.close_mechanical_field_fft()


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("case", "expected_runs"),
    [
        (test_v0_below_onset_matches_the_residual_route_elastic_solution, 1),
        (test_v1_interface_route_certifies_and_commits_each_step, 2),
        (test_v0_damage_grows_irreversibly_past_onset_and_both_optimizers_agree, 2),
    ],
    ids=["v0", "v1", "v0-damage"],
)
def test_variational_certificate_with_field_cufft(
    require_cufft, tmp_path, monkeypatch, case, expected_runs
):
    from tifft.SimManager.SimData import SimData

    ti.reset()
    ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False, fast_math=False)
    baseline_validate = SimConfig.model_validate
    initialize = UnifiedSimManager.__init__
    field_sim_data = []

    def refuse(*args, **kwargs):
        pytest.fail("variational field path used a staged FFT")

    def validate(cls, deck, *a, **kw):
        if deck["solver"].get("route") == "variational_energy":
            deck["solver"]["fft"].pop("backend", None)
        return baseline_validate(deck, *a, **kw)

    def checked_initialize(manager, *a, **kw):
        initialize(manager, *a, **kw)
        if manager.config.solver.route != "variational_energy":
            return
        sd: SimData = manager._bridge.sim_data
        field_sim_data.append(sd)
        for name in ("fft_tensor", "ifft_tensor", "fft3d", "ifft3d", "transform_complex"):
            monkeypatch.setattr(sd.fft, name, refuse)

    monkeypatch.setattr(SimConfig, "model_validate", classmethod(validate))
    monkeypatch.setattr(UnifiedSimManager, "__init__", checked_initialize)
    try:
        case(tmp_path)
        assert len(field_sim_data) == expected_runs
        assert all(sd.energy_cufft_calls > 0 for sd in field_sim_data)
        assert all(sd.phase_cufft_calls > 0 for sd in field_sim_data)
    finally:
        for sd in field_sim_data:
            sd.close_phase_field_fft()
            sd.close_mechanical_field_fft()
