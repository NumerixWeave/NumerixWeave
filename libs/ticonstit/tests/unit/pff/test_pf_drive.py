"""Configurable PF driving force: drive resolution rules, term toggles, stored vs full plastic
work, the EOS cold energy against quadrature, the EOS path integral on a load-unload path, the
plastic-work increments, pressure-dependence traits and the builder threading."""

import gc

import numpy as np
import pytest
import taichi as ti

from ticonstit.EOS.EOS_functions import EOS_functions
from ticonstit.PFF.pf_drive import PFDrive, PFDriveSpec, resolve_pf_drive_spec

_STEEL_EOS = {"rho0": 7850.0, "C0": 4570.0, "S1": 1.49, "Gamma0": 1.67}
_K_VOL = 7850.0 * 4570.0**2


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield
    gc.collect()
    ti.reset()


def _resolve(driver, raw=None, *, plastic=True, pressure_dependent=False, eos=False):
    return resolve_pf_drive_spec(
        driver,
        raw,
        has_plasticity=plastic,
        pressure_dependent_plasticity=pressure_dependent,
        has_eos=eos,
    )


# ---------------------------------------------------------------------------
# Resolution rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("driver", "kwargs", "expected"),
    [
        ("shear", {}, (False, True)),
        ("spall", {}, (True, False)),
        ("shear", {"plastic": False}, (True, False)),
        ("spall", {"plastic": False, "pressure_dependent": True}, (True, False)),
        ("shear", {"plastic": False, "eos": True}, (True, False)),
    ],
)
def test_defaults(driver, kwargs, expected):
    """With plasticity: shear plastic-only, spall elastic-only; no plasticity: elastic-only."""
    spec = _resolve(driver, **kwargs)
    assert (spec.elastic, spec.plastic) == expected
    assert spec.plastic_work == "stored"


def test_explicit_combination_and_eos_energy():
    spec = _resolve("shear", {"elastic": True, "plastic": True, "plastic_work": "full"})
    assert (spec.elastic, spec.plastic, spec.plastic_work) == (True, True, "full")
    assert _resolve("spall", {"eos_energy": "full"}, eos=True).eos_energy == "full"
    assert _resolve("spall").eos_energy is None
    assert _resolve("shear", eos=True).eos_energy is None
    gtn = _resolve("spall", {"plastic": True}, pressure_dependent=True)
    assert (gtn.elastic, gtn.plastic) == (True, True)


@pytest.mark.parametrize(
    ("raw", "plastic", "expected"),
    [
        (None, True, "full"),  # EOS + plasticity: the full EOS path integral
        (None, False, "cold"),  # EOS without plasticity: no heating to misread
        ({"eos_energy": "cold"}, True, "cold"),  # explicit value wins
        ({"eos_energy": "full"}, False, "full"),
        ({"elastic": True}, True, "full"),  # other keys do not touch the default
    ],
)
def test_eos_energy_default(raw, plastic, expected):
    """Spall with an EOS: ``full`` with plasticity, ``cold`` without; explicit always wins."""
    assert _resolve("spall", raw, plastic=plastic, eos=True).eos_energy == expected
    # no EOS: no EOS energy at all, whatever the plasticity
    assert _resolve("spall", plastic=plastic).eos_energy is None


@pytest.mark.parametrize(
    ("driver", "raw", "kwargs", "match"),
    [
        ("shear", {"plastic": True}, {"plastic": False}, "needs a plasticity model"),
        ("spall", {"elastic": False}, {"plastic": False}, "leaves no drive term"),
        ("spall", {"plastic": True}, {}, "pressure-dependent plasticity"),
        ("spall", {"elastic": False}, {}, "both false"),
        ("shear", {"elastic": False, "plastic": False}, {}, "both false"),
        ("shear", {"eos_energy": "cold"}, {"eos": True}, "spall driver only"),
        ("spall", {"eos_energy": "cold"}, {}, "requires an EOS"),
        ("spall", {"eos_energy": "hot"}, {"eos": True}, "'cold' or 'full'"),
        ("shear", {"plastic_work": "half"}, {}, "'stored' or 'full'"),
        ("shear", {"elastc": True}, {}, "unknown key"),
        ("shear", {"plastic": "yes"}, {}, "must be a bool"),
        ("bulk", None, {}, "driver must be one of"),
    ],
)
def test_validation_errors(driver, raw, kwargs, match):
    with pytest.raises(ValueError, match=match):
        _resolve(driver, raw, **kwargs)


# ---------------------------------------------------------------------------
# Kernel helpers
# ---------------------------------------------------------------------------


def _combine(drive, psi_e, W_p):
    out = ti.field(ti.f64, shape=())

    @ti.kernel
    def run(a: ti.f64, b: ti.f64):
        out[None] = drive.combine(a, b)

    run(psi_e, W_p)
    return out[None]


@pytest.mark.parametrize(
    ("elastic", "plastic", "work", "expected"),
    [
        (True, False, "stored", 3.0),
        (False, True, "stored", 0.1 * 50.0),
        (False, True, "full", 50.0),
        (True, True, "stored", 3.0 + 0.1 * 50.0),
        (True, True, "full", 53.0),
    ],
)
def test_combine_toggles_and_fraction(elastic, plastic, work, expected):
    """``e psi_e + p f W_p`` with f = 1 - chi (stored, chi = 0.9) or 1 (full)."""
    drive = PFDrive(PFDriveSpec("shear", elastic, plastic, work), taylor_quinney=0.9)
    assert _combine(drive, 3.0, 50.0) == pytest.approx(expected, rel=1e-14)


def test_stored_without_taylor_quinney_equals_full():
    drive = PFDrive(PFDriveSpec("shear", False, True, "stored"))
    assert drive.work_fraction == 1.0
    assert _combine(drive, 3.0, 50.0) == pytest.approx(50.0, rel=1e-14)


def test_pfdrive_rejects_missing_eos_inputs():
    with pytest.raises(ValueError, match="EOS object"):
        PFDrive(PFDriveSpec("spall", True, False, "stored", "full"))
    eos = EOS_functions(_STEEL_EOS, "Gruneisen", float_ti=ti.f64)
    with pytest.raises(ValueError, match="K_vol"):
        PFDrive(PFDriveSpec("spall", True, False, "stored", "cold"), eos=eos)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        PFDrive(PFDriveSpec("shear", False, True), taylor_quinney=1.5)


# ---------------------------------------------------------------------------
# EOS energies
# ---------------------------------------------------------------------------


def _cold_energy(drive, lnJ_values):
    n = len(lnJ_values)
    x = ti.field(ti.f64, shape=n)
    out = ti.field(ti.f64, shape=n)
    x.from_numpy(np.asarray(lnJ_values, dtype=float))

    @ti.kernel
    def run():
        for i in range(n):
            out[i] = drive.eos_cold_energy(x[i])

    run()
    return out.to_numpy()


def _path_integral(drive, lnJ_path, energy):
    """Running ``sum eos_full_increment`` along ``lnJ_path`` at a fixed internal energy."""
    n = len(lnJ_path)
    x = ti.field(ti.f64, shape=n)
    out = ti.field(ti.f64, shape=n)
    x.from_numpy(np.asarray(lnJ_path, dtype=float))

    @ti.kernel
    def run(E: ti.f64):
        ti.loop_config(serialize=True)
        acc = 0.0
        out[0] = 0.0
        for i in range(1, n):
            acc += drive.eos_full_increment(x[i - 1], x[i], E)
            out[i] = acc

    run(energy)
    return out.to_numpy()


def _cold_pressure_np(lnJ):
    """Tensile cold branch p = K_vol (1/J - 1) (negative in tension)."""
    return _K_VOL * (np.exp(-lnJ) - 1.0)


def test_cold_energy_matches_quadrature_of_cold_pressure():
    """K_vol (ln J + 1/J - 1) = -int_0^{ln J} p_c d ln J' (fine trapezoid), zero in compression."""
    eos = EOS_functions(_STEEL_EOS, "Gruneisen", float_ti=ti.f64)
    drive = PFDrive(PFDriveSpec("spall", True, False, "stored", "cold"), K_vol=_K_VOL, eos=eos)
    lnJ = np.array([0.0, 1e-4, 1e-3, 0.01, 0.05, 0.2, -0.01, -0.1])
    got = _cold_energy(drive, lnJ)
    for x, g in zip(lnJ, got, strict=True):
        if x <= 0.0:
            assert g == 0.0
            continue
        s = np.linspace(0.0, x, 20001)
        ref = -np.trapezoid(_cold_pressure_np(s), s)
        assert g == pytest.approx(ref, rel=1e-8)
    # small-strain limit K/2 ln^2 J
    assert got[1] == pytest.approx(0.5 * _K_VOL * 1e-8, rel=1e-3)


def test_eos_path_integral_load_unload():
    """E = 0: the path sum tracks the cold closed form, unloading releases it back to ~0.

    Compression adds nothing; a positive internal energy (thermal pressure) lowers the tension.
    """
    eos = EOS_functions(_STEEL_EOS, "Gruneisen", float_ti=ti.f64)
    drive = PFDrive(PFDriveSpec("spall", True, False, "stored", "full"), eos=eos)
    cold = PFDrive(PFDriveSpec("spall", True, False, "stored", "cold"), K_vol=_K_VOL, eos=eos)
    up = np.linspace(0.0, 0.02, 401)
    down = np.linspace(0.02, -0.01, 601)[1:]
    path = np.concatenate([up, down])
    psi = _path_integral(drive, path, 0.0)
    peak = len(up) - 1
    ref_peak = _cold_energy(cold, [0.02])[0]
    assert psi[peak] == pytest.approx(ref_peak, rel=1e-6)
    np.testing.assert_allclose(psi[:peak], _cold_energy(cold, up[:peak]), rtol=1e-5, atol=1e-6)
    assert abs(psi[-1]) <= 1e-6 * ref_peak
    assert np.max(psi) == pytest.approx(ref_peak, rel=1e-6)
    hot = _path_integral(drive, up, 1.0e8)
    assert 0.0 < hot[-1] < psi[peak]


# ---------------------------------------------------------------------------
# Plastic-work increments
# ---------------------------------------------------------------------------


def test_plastic_work_increments():
    from ticonstit.PFF.pf_drive import (
        plastic_work_dev_increment,
        plastic_work_vol_tensile_increment,
    )

    out = ti.field(ti.f64, shape=4)

    @ti.kernel
    def run():
        # effective flow stress 800 MPa, d eps_p = 1e-3, J = 1.01
        out[0] = plastic_work_dev_increment(1e-3, 800e6, 1.01)
        out[1] = plastic_work_vol_tensile_increment(200e6, 0.5, 2e-3, 1.0)
        out[2] = plastic_work_vol_tensile_increment(-200e6, 0.5, 2e-3, 1.0)
        out[3] = plastic_work_vol_tensile_increment(200e6, 0.5, 0.0, 1.0)

    run()
    got = out.to_numpy()
    assert got[0] == pytest.approx(1.01 * 1e-3 * 800e6, rel=1e-14)
    assert got[1] == pytest.approx(400e6 * 2e-3, rel=1e-14)
    assert got[2] == 0.0
    assert got[3] == 0.0  # isochoric flow does no volumetric work


# ---------------------------------------------------------------------------
# Model traits and builder threading
# ---------------------------------------------------------------------------


def test_effective_flow_stress_is_undegraded_and_matches_the_return_map():
    """``effective_flow_stress`` is the flow stress a yielding radial return converges to,
    independent of the PF damage passed to the return map (so W_p,dev is undegraded)."""
    from ticonstit.Mat_Obj_builder import build_material

    spall = {"model": "zhang_spall_pfczm", "Gf": 2.7e3, "ft": 0.85e9, "b": 5e-4}
    model = build_material(
        _jc_material(
            {"asb": {"Gc": 1e3, "ell": 5e-4, "xi": 1.0, "a1": 1.0, "a2": 0.0}, "spall": spall}
        )
    )
    out = ti.field(ti.f64, shape=4)

    @ti.kernel
    def run():
        D = ti.Vector([0.0, 0.0, 0.0, 1.0e4, 0.0, 0.0])  # pure shear rate [1/s]
        s0 = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        for k in ti.static(range(2)):
            d = 0.5 * k
            _s, p, e, _t, _vm, _pl = model.Closest_Point_Projection(D, s0, 0.0, 293.0, 1e-6, d_s=d)
            out[2 * k] = model.effective_flow_stress(p, e, 293.0, 1.0)
            out[2 * k + 1] = p

    run()
    got = out.to_numpy()
    assert got[1] > 0.0 and got[3] > 0.0
    assert got[0] > 792e6 and got[2] > 792e6
    # same flow-stress law at each converged state; damage only shifts the converged peeq
    assert got[0] == pytest.approx(got[2], rel=0.05)


def test_pressure_dependent_plasticity_is_a_model_property():
    from ticonstit.bricks.generalized_gtn_behaviour import GeneralizedAnisotropicGTNBehaviour
    from ticonstit.EVP_Uni import constitutive_model as evp
    from ticonstit.GTN_Uni import constitutive_model as gtn
    from ticonstit.Mat_Obj_builder import material_plasticity_traits

    assert evp.pressure_dependent_plasticity is False
    assert gtn.pressure_dependent_plasticity is True
    assert GeneralizedAnisotropicGTNBehaviour.pressure_dependent_plasticity is True
    assert material_plasticity_traits({"type": "JohnsonCook"}) == (True, False)
    assert material_plasticity_traits({"type": "Elastic"}) == (False, False)
    assert material_plasticity_traits({"type": "JohnsonCook", "GTN": {}}) == (True, True)


def _jc_material(pf_params, *, eos=False, qt=0.9):
    m = {
        "id": 0,
        "type": "JohnsonCook",
        "Elastic": {"E": 210e9, "nu": 0.3, "rho": 7850.0},
        "Plastic": {
            "A": 792e6,
            "B": 510e6,
            "n": 0.26,
            "C": 0.014,
            "m": 1.03,
            "edot0": 1.0,
            "T_ref": 293.0,
            "T_melt": 1793.0,
        },
        "Thermal": {"specific_heat": 450.0, "QT_factor": qt},
        "PF_model": {"pf_type": "coupled", "params": pf_params},
    }
    if eos:
        m["EOS"] = {
            "eos_type": "Gruneisen",
            "params": {"rho0": 7850.0, "C0": 4570.0, "S1": 1.49, "Gamma0": 1.67},
        }
    return m


def test_builder_attaches_resolved_drives():
    from ticonstit.Mat_Obj_builder import build_material

    spall = {"model": "zhang_spall_pfczm", "Gf": 2.7e3, "ft": 0.85e9, "b": 5e-4}
    model = build_material(
        _jc_material(
            {
                "asb": {"Gc": 1e3, "ell": 5e-4, "xi": 1.0, "a1": 1.0, "a2": 0.0},
                "spall": {**spall, "volumetric_tangent": "eos"},
            },
            eos=True,
        )
    )
    asb, sp = model.PF_ASB.drive, model.PF_Spall.drive
    assert (asb.elastic, asb.plastic, asb.work_fraction) == (False, True, pytest.approx(0.1))
    # EOS + plasticity: the full EOS path integral by default, which needs no K_vol
    assert (sp.elastic, sp.plastic, sp.eos_energy) == (True, False, "full")
    assert sp.K_vol is None and sp.eos is not None

    cold = build_material(
        _jc_material(
            {
                "asb": {"Gc": 1e3, "ell": 5e-4, "xi": 1.0, "a1": 1.0, "a2": 0.0},
                "spall": {**spall, "volumetric_tangent": "eos", "drive": {"eos_energy": "cold"}},
            },
            eos=True,
        )
    )
    assert cold.PF_Spall.drive.eos_energy == "cold"
    assert cold.PF_Spall.drive.K_vol == pytest.approx(_K_VOL, rel=1e-12)

    full = build_material(
        _jc_material(
            {
                "asb": {
                    "Gc": 1e3,
                    "ell": 5e-4,
                    "xi": 1.0,
                    "a1": 1.0,
                    "a2": 0.0,
                    "drive": {"elastic": True, "plastic_work": "full"},
                },
                "spall": {
                    **spall,
                    "volumetric_tangent": "elastic_bulk",
                    "drive": {"eos_energy": "cold"},
                },
            },
            eos=True,
        )
    )
    assert (full.PF_ASB.drive.elastic, full.PF_ASB.drive.work_fraction) == (True, 1.0)
    # cold energy uses the calibration modulus: elastic K here
    assert full.PF_Spall.drive.K_vol == pytest.approx(210e9 / (3 * (1 - 0.6)), rel=1e-12)

    with pytest.raises(ValueError, match="pressure-dependent"):
        build_material(
            _jc_material(
                {
                    "asb": {"Gc": 1e3, "ell": 5e-4, "xi": 1.0, "a1": 1.0, "a2": 0.0},
                    "spall": {**spall, "drive": {"plastic": True}},
                }
            )
        )
