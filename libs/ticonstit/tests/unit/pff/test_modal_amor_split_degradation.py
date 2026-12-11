"""Split traceful/deviatoric degradation of modal-Amor: traceful open modes keep
``g(phi)``, the traceless complement carries ``g_dev = kappa + (1-kappa) omega**beta``.

Everything is derived from one stored energy
``psi = g psi_traceful_open + g_dev psi_traceless + psi_closed``: the stress is its
strain gradient, the tangent the stress gradient, and the crack drive its phi
derivative folded onto the single history scalar; ``beta = 1`` is the single-``g``
model bit for bit."""

from __future__ import annotations

import gc
import math

import numpy as np
import pytest
import taichi as ti

from ticonstit.PFF.decomposition_adapter import MODAL_AMOR
from ticonstit.PFF.ModalAmorDamage import ModalAmorDamage, ModalAmorModes
from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
from ticonstit.PFF.UniPF_Frac import (
    DEV_OMEGA_FLOOR,
    UniPF_Frac,
    degradation_dev_host,
    degradation_host,
    dev_drive_ratio_host,
    dev_drive_ratio_max_host,
    omega_host,
)
from ticonstit.utils.elastic_tensor import (
    isotropic_C4_from_KG,
    modal_amor_basis_from_c4,
    orthotropic_C4_from_engineering_constants,
)

K_ISO = 120.0e9
MU_ISO = 45.0e9
F64_RTOL = 1.0e-10

# 30% faster / 30% slower deviatoric degradation.
BETA_FASTER = 1.3
BETA_SLOWER = 0.7

# A genuinely anisotropic carrier (a transversely-isotropic tow), so the tests
# exercise more than the single hydrostatic traceful mode of the isotropic
# limit.
CARBON_TOW = {
    "E1": 230.0e9,
    "E2": 15.0e9,
    "E3": 15.0e9,
    "nu12": 0.2,
    "nu13": 0.2,
    "nu23": 0.35,
    "G12": 15.0e9,
    "G13": 15.0e9,
    "G23": 5.5e9,
}

# Mixed probe: tensile trace (opens the traceful mode) AND shear (populates
# the traceless modes).  Both branches must be non-zero or a two-function test
# degenerates into a one-function test that passes for the wrong reason.
MIXED_STRAIN = np.array(
    [
        [6.0e-4, 2.0e-4, -1.0e-4],
        [2.0e-4, 1.0e-4, 3.0e-4],
        [-1.0e-4, 3.0e-4, -2.0e-4],
    ]
)

PF_BASE = {"Gc": 2.7e3, "ell": 1.0e-5, "xi": 1.0, "a1": 1.0, "a2": 0.0, "kappa": 1.0e-6}


def _pf_params(beta: float) -> dict:
    params = dict(PF_BASE)
    params["dev_degradation_beta"] = beta
    return params


def _symmetric_probe(rng: np.random.Generator, scale: float = 1.0e-3) -> np.ndarray:
    eps = rng.normal(scale=scale, size=(3, 3))
    return 0.5 * (eps + eps.T)


def _mandel_strain(eps: np.ndarray) -> np.ndarray:
    root2 = np.sqrt(2.0)
    return np.array(
        [
            eps[0, 0],
            eps[1, 1],
            eps[2, 2],
            root2 * eps[0, 1],
            root2 * eps[0, 2],
            root2 * eps[1, 2],
        ]
    )


def _traceful_clearance(basis, eps: np.ndarray) -> float:
    """Smallest ``|v_a . eps_M|`` over the TRACEFUL modes.

    The tangent jumps exactly on those modal surfaces (``c_a = 0``), never on
    ``tr eps = 0``, so a finite-difference probe must clear every one of them
    by more than the stencil half-width.  Traceless modes never switch, so
    they impose no clearance -- which is precisely why the second degradation
    function can be attached to them without adding a new non-smooth surface.
    """
    coefficients = np.asarray(basis.weighted_modes) @ _mandel_strain(eps)
    if not basis.traceful_indices:  # pragma: no cover - always >= 1 for SPD C
        return np.inf
    return float(min(abs(coefficients[a]) for a in basis.traceful_indices))


@pytest.fixture(scope="module")
def split_env(taichi_initialized, bit_identity_init_kwargs):
    """Module-scoped Taichi program plus a ``(C4, beta) -> probe`` factory; fields are placed once."""
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **bit_identity_init_kwargs)

    eps_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    deps_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    phi_field = ti.field(dtype=ti.f64, shape=())
    sigma_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    action_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    tangent_field = ti.Vector.field(81, dtype=ti.f64, shape=())
    # (psi_plus, psi_minus, psi_traceful_open, psi_traceless, psi_closed)
    energy_field = ti.Vector.field(5, dtype=ti.f64, shape=())
    # (g, g_dev, drive_ratio, psi_drive_instant, psi_drive_instant_dev)
    drive_field = ti.Vector.field(5, dtype=ti.f64, shape=())
    # Scalar characteristic-function probe: inputs (d, H), outputs
    # (K_mass, omega, domega, ddomega).
    scalar_in = ti.Vector.field(2, dtype=ti.f64, shape=())
    scalar_out = ti.Vector.field(4, dtype=ti.f64, shape=())

    def build(C4, beta, *, force_single_g=False):
        modes = ModalAmorModes(modal_amor_basis_from_c4(C4), ti_type=ti.f64)
        pf = UniPF_Frac(
            _pf_params(beta),
            decomp_adapter=MODAL_AMOR(StrainEnergyDecomposition(ti_type=ti.f64), modes),
            drive_mode="vol+",
            ti_type=ti.f64,
        )
        dev = None
        if pf.has_dev_degradation and not force_single_g:
            dev = pf.degradation_dev
        model = ModalAmorDamage(modes, pf.degradation, dev_degradation=dev, ti_type=ti.f64)

        @ti.kernel
        def evaluate():
            sigma, tangent, psi_plus, psi_minus = model.eval_small_strain(
                eps_field[None], phi_field[None]
            )
            sigma_field[None] = sigma
            tangent_field[None] = tangent
            action_field[None] = model.apply_tangent(
                eps_field[None], phi_field[None], deps_field[None]
            )
            eps_mandel = modes.mandel_from_tensor(eps_field[None])
            traceful_open, traceless, closed = modes.energy_parts_dev(eps_mandel)
            energy_field[None] = ti.Vector(
                [psi_plus, psi_minus, traceful_open, traceless, closed], dt=ti.f64
            )
            g, g_dev = model.degradation_pair(phi_field[None])
            strain6 = ti.Vector(
                [
                    eps_field[None][0, 0],
                    eps_field[None][1, 1],
                    eps_field[None][2, 2],
                    eps_field[None][0, 1],
                    eps_field[None][0, 2],
                    eps_field[None][1, 2],
                ],
                dt=ti.f64,
            )
            drive_field[None] = ti.Vector(
                [
                    g,
                    g_dev,
                    pf.dev_drive_ratio(phi_field[None]),
                    pf.psi_drive_instant(0.0, 0.0, strain6, 1.0),
                    pf.psi_drive_instant_dev(0.0, 0.0, strain6, 1.0, phi_field[None]),
                ],
                dt=ti.f64,
            )

        def probe(eps, phi, deps=None):
            eps_field[None] = np.asarray(eps, dtype=np.float64)
            deps_field[None] = np.zeros((3, 3)) if deps is None else np.asarray(deps, float)
            phi_field[None] = float(phi)
            evaluate()
            return {
                "sigma": sigma_field[None].to_numpy(),
                "tangent": tangent_field[None].to_numpy().reshape(3, 3, 3, 3),
                "action": action_field[None].to_numpy(),
                "energy": energy_field[None].to_numpy(),
                "drive": drive_field[None].to_numpy(),
            }

        @ti.kernel
        def evaluate_scalars():
            d = scalar_in[None][0]
            H = scalar_in[None][1]
            # The REAL phase tangent the solver and the Lipschitz bound use --
            # never a Python re-derivation that could drift from ticonstit.
            K_mass, _a0, _k0, _s0 = pf.phase_tangent_coeffs(d, H)
            scalar_out[None] = ti.Vector(
                [K_mass, pf.omega(d), pf.domega(d), pf.ddomega(d)], dt=ti.f64
            )

        def scalars(d, H=0.0):
            scalar_in[None] = np.array([float(d), float(H)])
            evaluate_scalars()
            return scalar_out[None].to_numpy()

        probe.pf = pf
        probe.model = model
        probe.basis = modes.basis
        probe.scalars = scalars
        probe.phase_tangent = lambda d, H: float(scalars(d, H)[0])
        probe.domega = lambda d: float(scalars(d)[2])
        return probe

    yield build
    gc.collect()
    ti.reset()


def _host_psi(probe, eps, phi):
    """Host reconstruction of ``psi(eps, phi)`` from the DEVICE energy parts.

    ``g`` and ``g_dev`` come from the NumPy twins; a separate test pins those
    twins against the device pair, so an FD check built on them is a check of
    the device model, not of a parallel host model.
    """
    params = probe.pf.Params
    _, _, traceful_open, traceless, closed = probe(eps, phi)["energy"]
    g = float(degradation_host(phi, params.kappa, params.m, params.a1, params.a2, params.a3))
    g_dev = float(
        degradation_dev_host(
            phi,
            params.kappa,
            params.m,
            params.a1,
            params.a2,
            params.a3,
            params.dev_degradation_beta,
        )
    )
    return g * traceful_open + g_dev * traceless + closed


# ---------------------------------------------------------------------------
# beta = 1 identity
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_beta_one_is_bit_identical_to_the_single_degradation_model(split_env):
    """beta = 1 reproduces the single-g stress, tangent and energies bit for bit."""
    C4 = orthotropic_C4_from_engineering_constants(**CARBON_TOW)
    identity = split_env(C4, 1.0)
    single_g = split_env(C4, 1.0, force_single_g=True)

    assert identity.pf.has_dev_degradation is False
    assert identity.model.has_dev_degradation is False
    assert identity.model.dev_degradation is None

    rng = np.random.default_rng(20260902)
    for _ in range(24):
        eps = _symmetric_probe(rng)
        deps = _symmetric_probe(rng)
        phi = float(rng.uniform(0.0, 1.0))
        left = identity(eps, phi, deps)
        right = single_g(eps, phi, deps)
        for key in ("sigma", "tangent", "action", "energy", "drive"):
            assert np.array_equal(left[key], right[key]), key


@pytest.mark.unit
@pytest.mark.parametrize("beta", [BETA_FASTER, BETA_SLOWER])
def test_beta_one_degradation_pair_collapses_and_non_unit_beta_does_not(split_env, beta):
    """g_dev equals g only at beta = 1."""
    C4 = isotropic_C4_from_KG(K_ISO, MU_ISO)
    identity = split_env(C4, 1.0)
    split = split_env(C4, beta)

    for phi in (0.05, 0.25, 0.5, 0.75, 0.95):
        g_id, g_dev_id, ratio_id, _, _ = identity(MIXED_STRAIN, phi)["drive"]
        assert g_dev_id == g_id
        assert ratio_id == 1.0

        params = split.pf.Params
        g, g_dev, ratio, _, _ = split(MIXED_STRAIN, phi)["drive"]
        assert g_dev != g
        assert g == pytest.approx(
            degradation_host(phi, params.kappa, params.m, params.a1, params.a2, params.a3),
            rel=F64_RTOL,
        )
        assert g_dev == pytest.approx(
            degradation_dev_host(
                phi, params.kappa, params.m, params.a1, params.a2, params.a3, beta
            ),
            rel=F64_RTOL,
        )
        assert ratio == pytest.approx(
            dev_drive_ratio_host(
                phi, params.kappa, params.m, params.a1, params.a2, params.a3, beta
            ),
            rel=F64_RTOL,
        )


# ---------------------------------------------------------------------------
# Direction of the knob
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_beta_direction_is_faster_above_one_and_slower_below(split_env):
    """beta > 1 degrades the deviatoric branch faster, beta < 1 slower."""
    C4 = isotropic_C4_from_KG(K_ISO, MU_ISO)
    faster = split_env(C4, BETA_FASTER)
    slower = split_env(C4, BETA_SLOWER)

    for phi in (0.05, 0.2, 0.4, 0.6, 0.8, 0.95):
        g_f, g_dev_f, _, _, _ = faster(MIXED_STRAIN, phi)["drive"]
        g_s, g_dev_s, _, _, _ = slower(MIXED_STRAIN, phi)["drive"]
        assert g_dev_f < g_f, phi
        assert g_dev_s > g_s, phi
        # Same traceful branch under both variants: only the deviatoric one moves.
        assert g_f == g_s

    for phi, expected in ((0.0, 1.0), (1.0, PF_BASE["kappa"])):
        for probe in (faster, slower):
            g, g_dev, _, _, _ = probe(MIXED_STRAIN, phi)["drive"]
            assert g == pytest.approx(expected, rel=F64_RTOL, abs=1e-15)
            assert g_dev == pytest.approx(expected, rel=F64_RTOL, abs=1e-15)


@pytest.mark.unit
@pytest.mark.parametrize("beta", [BETA_FASTER, BETA_SLOWER])
def test_only_traceless_modes_change_weight(split_env, beta):
    """beta reweights only the traceless energy, never the traceful one."""
    C4 = isotropic_C4_from_KG(K_ISO, MU_ISO)
    single_g = split_env(C4, 1.0)
    split = split_env(C4, beta)
    phi = 0.42

    dev = MIXED_STRAIN - np.trace(MIXED_STRAIN) / 3.0 * np.eye(3)
    base = single_g(dev, phi)
    out = split(dev, phi)
    assert base["energy"][2] == pytest.approx(0.0, abs=1e-18)  # no traceful energy
    g, g_dev, _, _, _ = out["drive"]
    np.testing.assert_allclose(out["sigma"], (g_dev / g) * base["sigma"], rtol=F64_RTOL)

    hydro = 5.0e-4 * np.eye(3)
    base_h = single_g(hydro, phi)
    out_h = split(hydro, phi)
    assert base_h["energy"][3] == pytest.approx(0.0, abs=1e-18)  # no traceless energy
    np.testing.assert_allclose(out_h["sigma"], base_h["sigma"], rtol=F64_RTOL, atol=1e-12)


# ---------------------------------------------------------------------------
# Stress and tangent from one energy
# ---------------------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize("beta", [BETA_FASTER, BETA_SLOWER])
@pytest.mark.parametrize("carrier", ["isotropic", "orthotropic"])
def test_stress_is_the_strain_gradient_of_the_two_function_energy(split_env, beta, carrier):
    """sigma = d psi/d eps for the two-function energy."""
    C4 = (
        isotropic_C4_from_KG(K_ISO, MU_ISO)
        if carrier == "isotropic"
        else orthotropic_C4_from_engineering_constants(**CARBON_TOW)
    )
    probe = split_env(C4, beta)
    phi = 0.37
    out = probe(MIXED_STRAIN, phi)
    assert out["energy"][2] > 0.0, "traceful-open branch empty: test would be vacuous"
    assert out["energy"][3] > 0.0, "traceless branch empty: test would be vacuous"

    step = 1.0e-9
    assert _traceful_clearance(probe.basis, MIXED_STRAIN) > 1.0e2 * step
    numerical = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            bump = np.zeros((3, 3))
            bump[i, j] += 0.5 * step
            bump[j, i] += 0.5 * step
            numerical[i, j] = (
                _host_psi(probe, MIXED_STRAIN + bump, phi)
                - _host_psi(probe, MIXED_STRAIN - bump, phi)
            ) / (2.0 * step)
    scale = float(np.max(np.abs(out["sigma"])))
    assert np.max(np.abs(numerical - out["sigma"])) / scale < 1.0e-6


@pytest.mark.unit
@pytest.mark.parametrize("beta", [1.0, BETA_FASTER, BETA_SLOWER])
def test_apply_tangent_matches_the_assembled_r4_and_the_stress_gradient(split_env, beta):
    """apply_tangent equals the assembled tangent and the stress gradient."""
    C4 = orthotropic_C4_from_engineering_constants(**CARBON_TOW)
    probe = split_env(C4, beta)
    rng = np.random.default_rng(884422)

    for _ in range(8):
        eps = _symmetric_probe(rng)
        deps = _symmetric_probe(rng)
        phi = float(rng.uniform(0.05, 0.95))
        out = probe(eps, phi, deps)
        reference = np.einsum("ijkl,kl->ij", out["tangent"], 0.5 * (deps + deps.T))
        np.testing.assert_allclose(out["action"], reference, rtol=F64_RTOL, atol=1e-18)

    phi = 0.37
    step = 1.0e-9
    assert _traceful_clearance(probe.basis, MIXED_STRAIN) > 1.0e2 * step
    tangent = probe(MIXED_STRAIN, phi)["tangent"]
    for k in range(3):
        for l in range(3):
            bump = np.zeros((3, 3))
            bump[k, l] += 0.5 * step
            bump[l, k] += 0.5 * step
            numerical = (
                probe(MIXED_STRAIN + bump, phi)["sigma"] - probe(MIXED_STRAIN - bump, phi)["sigma"]
            ) / (2.0 * step)
            scale = float(np.max(np.abs(tangent[:, :, k, l]))) or 1.0
            assert np.max(np.abs(numerical - tangent[:, :, k, l])) / scale < 1.0e-6


# ---------------------------------------------------------------------------
# Crack drive
# ---------------------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize("beta", [1.0, BETA_FASTER, BETA_SLOWER])
def test_effective_drive_reproduces_the_two_function_phi_derivative(split_env, beta):
    """The effective drive times omega'(phi) is d psi/d phi of the two-function energy."""
    C4 = orthotropic_C4_from_engineering_constants(**CARBON_TOW)
    probe = split_env(C4, beta)
    params = probe.pf.Params
    phi = 0.37
    out = probe(MIXED_STRAIN, phi)
    assert out["energy"][2] > 0.0 and out["energy"][3] > 0.0

    _, _, ratio, psi_plus_drive, psi_eff_drive = out["drive"]
    assert omega_host(phi, params.m, params.a1, params.a2, params.a3) > params.kappa, (
        "probe must sit ABOVE the residual-stiffness clamp or this asserts the clamp"
    )
    traceful_open, traceless = out["energy"][2], out["energy"][3]
    assert psi_eff_drive == pytest.approx(traceful_open + ratio * traceless, rel=F64_RTOL)
    if beta == 1.0:
        assert psi_eff_drive == pytest.approx(psi_plus_drive, rel=F64_RTOL)
    else:
        assert abs(psi_eff_drive - psi_plus_drive) > 1.0e-6 * abs(psi_plus_drive)

    step = 1.0e-7
    d_psi_d_phi = (
        _host_psi(probe, MIXED_STRAIN, phi + step) - _host_psi(probe, MIXED_STRAIN, phi - step)
    ) / (2.0 * step)
    d_omega = (
        omega_host(phi + step, params.m, params.a1, params.a2, params.a3)
        - omega_host(phi - step, params.m, params.a1, params.a2, params.a3)
    ) / (2.0 * step)
    predicted = (1.0 - params.kappa) * float(d_omega) * psi_eff_drive
    assert predicted == pytest.approx(d_psi_d_phi, rel=1.0e-5)


@pytest.mark.unit
@pytest.mark.parametrize("beta", [BETA_FASTER, BETA_SLOWER])
def test_effective_drive_is_phi_dependent_only_through_the_traceless_branch(split_env, beta):
    """The drive depends on phi only through the traceless branch."""
    C4 = isotropic_C4_from_KG(K_ISO, MU_ISO)
    probe = split_env(C4, beta)

    hydro = 5.0e-4 * np.eye(3)
    drives = [probe(hydro, phi)["drive"] for phi in (0.1, 0.5, 0.9)]
    for drive in drives:
        assert drive[4] == pytest.approx(drives[0][4], rel=F64_RTOL)
        assert drive[4] == pytest.approx(drive[3], rel=F64_RTOL)

    mixed = [probe(MIXED_STRAIN, phi)["drive"][4] for phi in (0.1, 0.5, 0.9)]
    assert max(mixed) - min(mixed) > 1.0e-6 * abs(mixed[0])


# ---------------------------------------------------------------------------
# Properties independent of beta
# ---------------------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize("beta", [1.0, BETA_FASTER, BETA_SLOWER])
@pytest.mark.parametrize("carrier", ["isotropic", "orthotropic"])
def test_hydrostatic_closure_is_independent_of_beta(split_env, beta, carrier):
    """Hydrostatic tension/compression closure is unchanged by beta."""
    C4 = (
        isotropic_C4_from_KG(K_ISO, MU_ISO)
        if carrier == "isotropic"
        else orthotropic_C4_from_engineering_constants(**CARBON_TOW)
    )
    probe = split_env(C4, beta)
    pressure = 3.0e-4

    tension = probe(pressure * np.eye(3), 0.4)["energy"]
    assert tension[1] == 0.0
    assert tension[0] > 0.0

    compression = probe(-pressure * np.eye(3), 0.4)["energy"]
    total = compression[0] + compression[1]
    assert compression[1] > 0.0
    assert compression[0] <= 1.0e-20 * total
    assert compression[3] <= 1.0e-20 * total


@pytest.mark.unit
@pytest.mark.parametrize("beta", [1.0, BETA_FASTER, BETA_SLOWER])
def test_energy_partition_and_positivity_are_independent_of_beta(split_env, beta):
    """Energy partition and non-negativity hold for every beta."""
    C4 = orthotropic_C4_from_engineering_constants(**CARBON_TOW)
    probe = split_env(C4, beta)
    rng = np.random.default_rng(3141592)
    for _ in range(12):
        eps = _symmetric_probe(rng)
        psi_plus, psi_minus, traceful_open, traceless, closed = probe(eps, 0.5)["energy"]
        assert psi_plus >= 0.0 and psi_minus >= 0.0
        assert traceful_open >= 0.0 and traceless >= 0.0 and closed >= 0.0
        assert traceful_open + traceless == pytest.approx(psi_plus, rel=F64_RTOL)
        assert closed == pytest.approx(psi_minus, rel=F64_RTOL, abs=1e-18)
        total = 0.5 * float(np.einsum("ij,ijkl,kl->", eps, C4, eps))
        assert psi_plus + psi_minus == pytest.approx(total, rel=F64_RTOL)


# ---------------------------------------------------------------------------
# Fail-closed surface
# ---------------------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_non_positive_or_non_finite_beta_is_rejected(bad):
    with pytest.raises(ValueError, match="dev_degradation_beta"):
        UniPF_Frac(
            _pf_params(bad),
            decomp_adapter=None,
            drive_mode="vol+",
            ti_type=ti.f64,
        )


@pytest.mark.unit
def test_dev_degradation_must_be_callable():
    basis = modal_amor_basis_from_c4(isotropic_C4_from_KG(K_ISO, MU_ISO))
    with pytest.raises(TypeError, match="dev_degradation"):
        ModalAmorDamage(basis, lambda phi: 1.0 - phi, dev_degradation=0.5)


# ---------------------------------------------------------------------------
# Residual-stiffness clamp on the drive ratio
# ---------------------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize("beta", [BETA_FASTER, BETA_SLOWER])
def test_drive_ratio_is_clamped_at_the_residual_stiffness_floor(split_env, beta):
    """The drive ratio is clamped at the residual-stiffness floor near phi = 1."""
    C4 = isotropic_C4_from_KG(K_ISO, MU_ISO)
    probe = split_env(C4, beta)
    params = probe.pf.Params
    ceiling = dev_drive_ratio_max_host(params.kappa, beta)

    for phi in (0.0, 0.25, 0.5, 0.9, 0.99, 0.999, 1.0):
        ratio = probe(MIXED_STRAIN, phi)["drive"][2]
        assert math.isfinite(ratio)
        # beta >= 1 is unclamped and reaches exactly 0 at phi = 1 (the exact
        # value); beta < 1 is clamped and stays strictly positive.
        assert 0.0 <= ratio <= ceiling * (1.0 + 1.0e-12), (phi, ratio, ceiling)
        if beta < 1.0:
            assert ratio > 0.0, (phi, ratio)

    # WHERE the ceiling is attained differs by sign of the exponent: for
    # beta < 1 the ratio grows with damage and saturates at the clamp; for
    # beta > 1 it DECAYS with damage and is largest on the pristine material.
    attains_at = 1.0 if beta < 1.0 else 0.0
    assert probe(MIXED_STRAIN, attains_at)["drive"][2] == pytest.approx(ceiling, rel=F64_RTOL)

    if beta < 1.0:
        # A larger residual stiffness = a shallower dead state = a lower cap.
        assert dev_drive_ratio_max_host(1.0e-3, beta) < dev_drive_ratio_max_host(1.0e-6, beta)
        assert dev_drive_ratio_max_host(0.0, beta) == pytest.approx(
            beta * DEV_OMEGA_FLOOR ** (beta - 1.0), rel=F64_RTOL
        )
    else:
        # beta >= 1 has a non-negative exponent: no divergence, cap is at d = 0.
        assert dev_drive_ratio_max_host(1.0e-3, beta) == pytest.approx(beta, rel=F64_RTOL)


@pytest.mark.unit
@pytest.mark.parametrize("beta", [BETA_FASTER, BETA_SLOWER])
def test_history_and_phase_mass_stay_bounded_at_a_dead_voxel(split_env, beta):
    """History and phase mass stay bounded at a fully damaged voxel."""
    C4 = isotropic_C4_from_KG(K_ISO, MU_ISO)
    probe = split_env(C4, beta)
    params = probe.pf.Params
    ceiling = dev_drive_ratio_max_host(params.kappa, beta)

    out = probe(MIXED_STRAIN, 1.0)
    psi_plus = out["energy"][0]
    psi_eff = out["drive"][4]
    assert math.isfinite(psi_eff)
    assert psi_eff <= ceiling * psi_plus * (1.0 + 1.0e-12)

    K_mass = probe.phase_tangent(1.0, psi_eff)
    assert math.isfinite(K_mass)
    geometric = 2.0 * (1.0 - params.xi) * params.Gc / (params.c_alpha * params.ell)
    assert K_mass <= geometric + 2.0 * ceiling * psi_plus * (1.0 + 1.0e-9)


@pytest.mark.unit
def test_faster_deviatoric_degradation_is_never_clamped(split_env):
    """beta > 1 never reaches the clamp."""
    probe = split_env(isotropic_C4_from_KG(K_ISO, MU_ISO), BETA_FASTER)
    params = probe.pf.Params
    assert probe.pf.dev_degradation_clamped is False

    for phi in (0.9, 0.99, 1.0 - 1.0e-9):
        omega = float(omega_host(phi, params.m, params.a1, params.a2, params.a3))
        exact = BETA_FASTER * omega ** (BETA_FASTER - 1.0)
        assert probe(MIXED_STRAIN, phi)["drive"][2] == pytest.approx(exact, rel=F64_RTOL)
    assert probe(MIXED_STRAIN, 1.0)["drive"][2] == 0.0


@pytest.mark.unit
def test_slower_deviatoric_clamp_is_conservative_and_below_the_fracture_term(split_env):
    """The beta < 1 clamp under-estimates the drive and stays below the fracture term."""
    probe = split_env(isotropic_C4_from_KG(K_ISO, MU_ISO), BETA_SLOWER)
    params = probe.pf.Params
    floor = max(params.kappa, DEV_OMEGA_FLOOR)
    assert probe.pf.dev_degradation_clamped is True

    for phi in (0.1, 0.4, 0.7):
        omega = float(omega_host(phi, params.m, params.a1, params.a2, params.a3))
        assert omega > floor
        exact = BETA_SLOWER * omega ** (BETA_SLOWER - 1.0)
        assert probe(MIXED_STRAIN, phi)["drive"][2] == pytest.approx(exact, rel=F64_RTOL)

    fracture_term = params.Gc / (params.c_alpha * params.ell)
    for phi_dead in (1.0 - 1.0e-9, 1.0):
        omega = float(omega_host(phi_dead, params.m, params.a1, params.a2, params.a3))
        assert omega < floor
        clamped = probe(MIXED_STRAIN, phi_dead)["drive"][2]
        if omega > 0.0:
            assert clamped < BETA_SLOWER * omega ** (BETA_SLOWER - 1.0)
        source = abs(probe.domega(phi_dead)) * clamped * probe(MIXED_STRAIN, phi_dead)["energy"][3]
        assert source < 1.0e-6 * fracture_term


@pytest.mark.unit
@pytest.mark.parametrize("beta", [BETA_FASTER, BETA_SLOWER])
def test_non_unit_beta_without_a_splitting_adapter_is_rejected(beta):
    from ticonstit.PFF.decomposition_adapter import SPALL

    with pytest.raises(ValueError, match="psi_drive_parts_instant"):
        UniPF_Frac(
            _pf_params(beta),
            decomp_adapter=SPALL(StrainEnergyDecomposition(ti_type=ti.f64), use_EOS=False),
            drive_mode="vol+",
            ti_type=ti.f64,
        )
