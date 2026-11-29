"""Generated plasticity laws on the live tifft routes, from a material card.

- Small-strain J2 (``J2RadialReturn``, reads ``eval_components``): the one-voxel candidate
  stress of SwiftVoce and of ZerilliArmstrong (BCC, ``C4 = 0``, at the voxel temperature)
  matches an independent bisection radial return (same budget as the PowerLawSimp oracle of
  ``test_small_strain_plasticity_live_routing``: rtol 2e-7, atol 3e-5).
- Small-strain Hill48 (separable static-yield adapter) and finite-strain J2 (Hencky): a
  SwiftVoce card without the Voce term runs exactly like the typed PowerLawSimp card with the
  same flow stress (rtol 1e-10).
"""

import math

import numpy as np
import pytest
import taichi as ti

from tifft.domains import MaterialDomainManager
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    CriterionConfig,
    MaterialConfig,
)
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.SimManager.SimData import SimData

_K = 10_000.0
_G = 5_000.0
_SWIFT_VOCE = {"sigma0": 100.0, "Q_inf": 50.0, "b": 20.0, "K": 200.0, "n": 0.4, "p0": 1.0e-3}
_ZERILLI_ARMSTRONG = {
    "C0": 40.0,
    "C1": 100.0,
    "C2": 0.0,
    "C3": 3.0e-3,
    "C4": 0.0,
    "C5": 200.0,
    "n": 1.0,
}
_POWER = {"sigma0": 100.0, "K": 200.0, "n": 1.0, "p0": 1.0e-3}
_SWIFT_AS_POWER = {**_POWER, "Q_inf": 0.0, "b": 1.0}
_HILL = {"F": 0.7, "G": 0.45, "H": 0.6, "L": 1.4, "M": 1.2, "N": 1.6}


def _config(law, plastic, criterion=None):
    return MaterialConfig(
        id=0,
        type=law,
        Elastic=BulkShearElasticParams(K=_K, G=_G),
        Plastic=dict(plastic),
        Criterion=None if criterion is None else CriterionConfig(model=criterion, params=_HILL),
    )


def _sim_data(cfg, formulation="small_strain"):
    dims = (1, 1, 1)
    domains = MaterialDomainManager(phases=np.zeros(dims, dtype=np.int32), materials=[cfg])
    domains.build_domains()
    domains.build_pff_dof_map()
    domains.build_plastic_dof_map()
    if formulation == "small_strain":
        materials = MaterialFactory.create([cfg], ti_type=ti.f64)
        gops = GOps(dims, 1, 1.0, freq="Standard", ndim=3, default_fp=ti.f64)
    else:
        materials = MaterialFactory.create([cfg], ti_type=ti.f64, formulation=formulation)
        gops = GOps(
            dims, 1, 1.0, freq="Standard", ndim=3, default_fp=ti.f64, formulation=formulation
        )
    return SimData(
        steps=2,
        dx=1.0,
        ndim=3,
        dims=dims,
        Solver="Basic",
        domain_manager=domains,
        materials=materials,
        GOps=gops,
        default_fp=ti.f64,
        torch_device="cpu",
    )


def _response(sd, strain, dt=0.25):
    sd.set_time_increment(dt)
    field = np.zeros((1, 1, 1, 3, 3), dtype=np.float64)
    field[0, 0, 0] = strain
    sd.strain.from_numpy(field)
    sd.Calc_Stress(sd.res1, sd.res2)
    ti.sync()
    assert sd.local_constitutive_failed[None] == 0
    return sd.res1.detach().cpu().numpy()[0, 0, 0].copy()


def _voigt(tensor):
    return tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]


def _radial_return(deps, flow):
    """Independent bisection J2 radial return from a stress-free, virgin state."""
    lame = _K - 2.0 * _G / 3.0
    C = np.zeros((6, 6))
    C[:3, :3] = lame
    C[np.arange(3), np.arange(3)] += 2.0 * _G
    C[3:, 3:] = np.eye(3) * 2.0 * _G
    trial = C @ deps
    dev = trial.copy()
    dev[:3] -= trial[:3].mean()
    q = math.sqrt(1.5 * (dev[:3] @ dev[:3] + 2.0 * dev[3:] @ dev[3:]))
    if q <= flow(0.0):
        return trial, 0.0
    lo, hi = 0.0, q / (3.0 * _G)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if q - 3.0 * _G * mid - flow(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    dp = 0.5 * (lo + hi)
    return trial - dp * (C @ (1.5 * dev / q)), dp


def _swift_voce_flow(_temperature):
    c = _SWIFT_VOCE
    return lambda p: (
        c["sigma0"]
        + c["Q_inf"] * (1.0 - math.exp(-c["b"] * p))
        + c["K"] * ((p + c["p0"]) ** c["n"] - c["p0"] ** c["n"])
    )


def _zerilli_armstrong_flow(temperature):
    c = _ZERILLI_ARMSTRONG
    static = c["C0"] + c["C1"] * math.exp(-c["C3"] * temperature)
    return lambda p: static + c["C5"] * max(p, 1.0e-12) ** c["n"]


@pytest.mark.parametrize(
    ("law", "plastic", "flow"),
    [
        ("SwiftVoce", _SWIFT_VOCE, _swift_voce_flow),
        ("ZerilliArmstrong", _ZERILLI_ARMSTRONG, _zerilli_armstrong_flow),
    ],
    ids=["SwiftVoce", "ZerilliArmstrong"],
)
def test_small_strain_j2_matches_independent_radial_return(law, plastic, flow):
    sd = _sim_data(_config(law, plastic))
    temperature = float(sd.temperature_t.to_numpy().reshape(-1)[0])
    strain = np.diag([0.02, -0.004, 0.0])
    stress = _response(sd, strain)
    expected, peeq = _radial_return(_voigt(strain), flow(temperature))
    assert peeq > 1.0e-3
    np.testing.assert_allclose(_voigt(stress), expected, rtol=2e-7, atol=3e-5)
    assert sd.peeq_new[0] == pytest.approx(peeq, rel=1e-6)


@pytest.mark.parametrize(
    ("formulation", "criterion"),
    [("small_strain", "hill48"), ("finite_strain", None)],
    ids=["small_strain_hill48", "finite_strain_j2"],
)
def test_separable_route_runs_like_the_typed_power_law(formulation, criterion):
    strain = np.diag([0.02, -0.004, 0.0])
    if formulation == "finite_strain":
        strain = np.eye(3) + np.array(
            [[0.055, 0.08, 0.02], [0.015, -0.035, 0.045], [0.01, 0.025, 0.015]]
        )
    results = {}
    for law, plastic in (("SwiftVoce", _SWIFT_AS_POWER), ("PowerLawSimp", _POWER)):
        sd = _sim_data(_config(law, plastic, criterion), formulation)
        results[law] = _response(sd, strain)
        if formulation == "finite_strain":
            results[law + "_history"] = sd.ep_new.to_numpy().reshape(-1)[0]
        else:
            results[law + "_history"] = sd.peeq_new.to_numpy().reshape(-1)[0]
    assert results["PowerLawSimp_history"] > 1.0e-3
    scale = np.abs(results["PowerLawSimp"]).max()
    np.testing.assert_allclose(
        results["SwiftVoce"], results["PowerLawSimp"], rtol=1e-10, atol=1e-12 * scale
    )
    assert results["SwiftVoce_history"] == pytest.approx(results["PowerLawSimp_history"], rel=1e-10)
