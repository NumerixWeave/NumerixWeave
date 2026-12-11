"""``ModalAmorDamage`` and its host precompute ``modal_amor_basis_from_c4``: the
stiffness-eigenmode tension/compression split, its numerical policy, and the
NumPy host twins of the split, against NumPy oracles (f64, ``rtol=1e-10``)."""

from __future__ import annotations

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.energy_oracles import strain_energy

from ticonstit.PFF.ModalAmorDamage import (
    mandel_from_tensor_host,
    mandel_from_tensor_host_batch,
    modal_amor_closed_flags_host,
    modal_amor_closed_flags_host_batch,
    modal_amor_closed_mask_host_batch,
    modal_amor_split_host,
    modal_amor_split_host_batch,
    tensor_from_mandel_host,
    tensor_from_mandel_host_batch,
)
from ticonstit.PFF.SEdecomposition import (
    amor_crack_driving_energy_host,
    volumetric_energy_compressive_host,
)
from ticonstit.utils.elastic_tensor import (
    MANDEL_HYDROSTATIC,
    ModalAmorBasis,
    bulk_modulus_from_tensor4,
    contract_C4,
    contract_voigt_pattern2,
    isotropic_C4_from_KG,
    mandel_to_tensor4,
    modal_amor_basis_from_c4,
    orthotropic_C4_from_engineering_constants,
    shear_modulus_from_tensor4,
    tensor4_to_mandel,
    tensor4_to_voigt_pattern2,
    voigt_pattern2_to_tensor4,
)

K_ISO = 120.0e9
MU_ISO = 45.0e9
F64_RTOL = 1.0e-10


@ti.data_oriented
class _LinearDegradation:
    """``g(phi) = 1 - phi``: exact endpoints ``g(0) = 1`` and ``g(1) = 0``.

    A residual-stiffness family (``kappa + (1-kappa)(1-phi)^2``) never reaches
    either endpoint exactly, which would make the ``C+`` / ``C-`` extraction
    below approximate instead of exact.
    """

    @ti.func
    def degradation(self, phi):
        return 1.0 - phi


def _random_rotation(seed: int) -> np.ndarray:
    """Deterministic proper rotation from a QR of a Gaussian matrix."""
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def _rotate_c4(C4: np.ndarray, R: np.ndarray) -> np.ndarray:
    return np.einsum("ia,jb,kc,ld,abcd->ijkl", R, R, R, R, C4)


def _orthonormal6(seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(6, 6)))
    return q * np.sign(np.diag(r))


def _c4_from_mandel_spectrum(eigenvalues: np.ndarray, basis6: np.ndarray) -> np.ndarray:
    """Synthesise a Mandel-SPD ``C4`` with a prescribed spectrum."""
    mandel = basis6 @ np.diag(np.asarray(eigenvalues, dtype=np.float64)) @ basis6.T
    return mandel_to_tensor4(0.5 * (mandel + mandel.T))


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


def _traceful_clearance(basis: ModalAmorBasis, eps: np.ndarray) -> float:
    """Smallest ``|v_a . eps_M|`` over the TRACEFUL modes.

    The tangent jumps exactly on those modal surfaces (``c_a = 0``), not on
    ``tr eps = 0``, so a finite-difference probe must keep every one of them
    clear by more than the stencil half-width.
    """
    coefficients = np.asarray(basis.weighted_modes) @ _mandel_strain(eps)
    if not basis.traceful_indices:  # pragma: no cover - always >= 1 for SPD C
        return np.inf
    return float(min(abs(coefficients[a]) for a in basis.traceful_indices))


@pytest.fixture(scope="module")
def modal_env():
    """Module-scoped Taichi program plus a per-basis response factory.

    Fields are placed ONCE (this suite never re-places root SNodes mid-test);
    each ``build`` call only adds a kernel, which Taichi compiles lazily.
    """
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    from ticonstit.PFF.ModalAmorDamage import ModalAmorDamage

    eps_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    deps_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    phi_field = ti.field(dtype=ti.f64, shape=())
    sigma_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    action_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    tangent_field = ti.Vector.field(81, dtype=ti.f64, shape=())
    energy_field = ti.Vector.field(2, dtype=ti.f64, shape=())
    degradation = _LinearDegradation()

    def build(basis):
        model = ModalAmorDamage(basis, degradation.degradation, ti_type=ti.f64)

        @ti.kernel
        def evaluate():
            sigma, tangent, psi_plus, psi_minus = model.eval_small_strain(
                eps_field[None], phi_field[None]
            )
            sigma_field[None] = sigma
            tangent_field[None] = tangent
            energy_field[None] = ti.Vector([psi_plus, psi_minus], dt=ti.f64)
            action_field[None] = model.apply_tangent(
                eps_field[None], phi_field[None], deps_field[None]
            )

        def response(eps, phi, deps=None):
            eps_field[None] = np.asarray(eps, dtype=np.float64)
            deps_field[None] = np.zeros((3, 3)) if deps is None else np.asarray(deps, float)
            phi_field[None] = float(phi)
            evaluate()
            return (
                sigma_field[None].to_numpy(),
                tangent_field[None].to_numpy().reshape(3, 3, 3, 3),
                action_field[None].to_numpy(),
                energy_field[None].to_numpy(),
            )

        return response

    yield build
    gc.collect()
    ti.reset()


# ---------------------------------------------------------------------------
# Isotropic limits
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_isotropic_limit_reduces_to_amor(modal_env):
    """Isotropic C: one hydrostatic mode plus a five-fold deviatoric space reproduce Amor, not Miehe."""
    C4 = isotropic_C4_from_KG(K_ISO, MU_ISO)
    basis = modal_amor_basis_from_c4(C4)
    assert basis.cluster_sizes == (1, 5)
    assert basis.traceful_indices == (0,)
    assert basis.eigenvalues[0] == pytest.approx(3.0 * K_ISO, rel=F64_RTOL)
    assert basis.eigenvalues[5] == pytest.approx(2.0 * MU_ISO, rel=F64_RTOL)

    response = modal_env(basis)
    rng = np.random.default_rng(20260901)
    for _ in range(8):
        eps = _symmetric_probe(rng)
        _, _, _, energies = response(eps, 0.35)
        trace = float(np.trace(eps))
        dev = eps - trace / 3.0 * np.eye(3)
        amor_plus = 0.5 * K_ISO * max(trace, 0.0) ** 2 + MU_ISO * float(np.sum(dev * dev))
        amor_minus = 0.5 * K_ISO * min(trace, 0.0) ** 2
        assert energies[0] == pytest.approx(amor_plus, rel=F64_RTOL)
        assert energies[1] == pytest.approx(amor_minus, rel=F64_RTOL, abs=1.0e-18)


@pytest.mark.unit
def test_traceless_modes_are_always_degraded(modal_env):
    """A purely deviatoric state puts all its energy in psi+ and none in psi-."""
    basis = modal_amor_basis_from_c4(isotropic_C4_from_KG(K_ISO, MU_ISO))
    response = modal_env(basis)
    dev = np.array(
        [[6.0e-4, 2.0e-4, -1.0e-4], [2.0e-4, -4.0e-4, 3.0e-4], [-1.0e-4, 3.0e-4, -2.0e-4]]
    )
    dev = dev - np.trace(dev) / 3.0 * np.eye(3)
    _, _, _, energies = response(dev, 0.5)
    assert energies[1] == 0.0
    assert energies[0] == pytest.approx(MU_ISO * float(np.sum(dev * dev)), rel=F64_RTOL)


@pytest.mark.unit
def test_full_sixfold_degeneracy_is_one_eigenspace(modal_env):
    """3K = 2 mu gives one six-fold cluster with exactly one traced mode."""
    mu = 45.0e9
    K = 2.0 * mu / 3.0
    C4 = isotropic_C4_from_KG(K, mu)
    basis = modal_amor_basis_from_c4(C4)
    assert basis.cluster_sizes == (6,)
    assert len(basis.traceful_indices) == 1
    assert basis.eigenvalues[0] == pytest.approx(2.0 * mu, rel=F64_RTOL)

    response = modal_env(basis)
    rng = np.random.default_rng(7)
    for _ in range(5):
        eps = _symmetric_probe(rng)
        _, _, _, energies = response(eps, 0.25)
        trace = float(np.trace(eps))
        dev = eps - trace / 3.0 * np.eye(3)
        assert energies[0] == pytest.approx(
            0.5 * K * max(trace, 0.0) ** 2 + mu * float(np.sum(dev * dev)), rel=F64_RTOL
        )
        assert energies[1] == pytest.approx(
            0.5 * K * min(trace, 0.0) ** 2, rel=F64_RTOL, abs=1.0e-18
        )


# ---------------------------------------------------------------------------
# Partition, tangent and invariances
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_completeness_energy_partition_and_psd_projectors(modal_env):
    """Intact response at g=1, energy partition, non-negative halves and PSD C+/C- projectors."""
    C4 = orthotropic_C4_from_engineering_constants(
        230.0e9, 15.0e9, 15.0e9, 0.2, 0.2, 0.3, 15.0e9, 15.0e9, 5.8e9
    )
    basis = modal_amor_basis_from_c4(C4)
    response = modal_env(basis)
    rng = np.random.default_rng(4242)
    for _ in range(8):
        eps = _symmetric_probe(rng)
        sigma_intact, tangent_intact, _, _ = response(eps, 0.0)
        np.testing.assert_allclose(sigma_intact, contract_C4(C4, eps), rtol=F64_RTOL)

        _, tangent_closed, _, energies = response(eps, 1.0)
        assert energies[0] >= 0.0
        assert energies[1] >= 0.0
        assert energies[0] + energies[1] == pytest.approx(
            0.5 * strain_energy(C4, eps), rel=F64_RTOL
        )

        C_minus = tensor4_to_mandel(tangent_closed)
        C_plus = tensor4_to_mandel(tangent_intact) - C_minus
        assert float(np.min(np.linalg.eigvalsh(0.5 * (C_plus + C_plus.T)))) >= -1.0e-6
        assert float(np.min(np.linalg.eigvalsh(0.5 * (C_minus + C_minus.T)))) >= -1.0e-6


@pytest.mark.unit
def test_tangent_matches_centered_finite_differences(modal_env):
    """The 81-entry tangent is d sigma/d eps, apply_tangent agrees, and C is major-symmetric."""
    C4 = orthotropic_C4_from_engineering_constants(
        180.0e9, 22.0e9, 14.0e9, 0.24, 0.19, 0.31, 12.0e9, 9.0e9, 5.2e9
    )
    basis = modal_amor_basis_from_c4(C4)
    response = modal_env(basis)
    rng = np.random.default_rng(99)
    step = 1.0e-6
    checked = 0
    while checked < 5:
        eps = _symmetric_probe(rng)
        # Keep every traceful modal surface clear by >> the stencil width.
        if _traceful_clearance(basis, eps) < 1.0e3 * step * float(
            np.sqrt(np.max(basis.eigenvalues))
        ):
            continue
        checked += 1
        phi = 0.37
        deps = _symmetric_probe(rng, scale=1.0)
        deps /= np.linalg.norm(deps)
        _, tangent, action, _ = response(eps, phi, deps)

        numeric = np.zeros((3, 3, 3, 3))
        for k in range(3):
            for l in range(3):
                direction = np.zeros((3, 3))
                direction[k, l] += 0.5
                direction[l, k] += 0.5
                plus = response(eps + step * direction, phi)[0]
                minus = response(eps - step * direction, phi)[0]
                numeric[:, :, k, l] = (plus - minus) / (2.0 * step)
        scale = float(np.max(np.abs(tangent)))
        assert float(np.max(np.abs(tangent - numeric))) <= 1.0e-8 * scale
        np.testing.assert_allclose(
            action, np.einsum("ijkl,kl->ij", tangent, deps), rtol=1.0e-11, atol=1.0e-6 * scale
        )
        np.testing.assert_allclose(tangent, tangent.transpose(2, 3, 0, 1), rtol=1.0e-12)


@pytest.mark.unit
def test_rotational_covariance_of_energies_and_stress(modal_env):
    """Rotating C and eps together leaves the energies fixed and rotates the stress."""
    C4 = orthotropic_C4_from_engineering_constants(
        230.0e9, 15.0e9, 15.0e9, 0.2, 0.2, 0.3, 15.0e9, 15.0e9, 5.8e9
    )
    R = _random_rotation(11)
    base = modal_env(modal_amor_basis_from_c4(C4))
    rotated = modal_env(modal_amor_basis_from_c4(_rotate_c4(C4, R)))
    rng = np.random.default_rng(5150)
    for _ in range(6):
        eps = _symmetric_probe(rng)
        sigma, _, _, energies = base(eps, 0.4)
        sigma_r, _, _, energies_r = rotated(R @ eps @ R.T, 0.4)
        assert energies_r[0] == pytest.approx(energies[0], rel=1.0e-11)
        assert energies_r[1] == pytest.approx(energies[1], rel=1.0e-11, abs=1.0e-9)
        np.testing.assert_allclose(sigma_r, R @ sigma @ R.T, rtol=1.0e-11, atol=1.0e-4)


def _relabel(basis: ModalAmorBasis, permutation, signs) -> ModalAmorBasis:
    """Rebuild a basis with permuted and sign-flipped modes (same physics)."""
    permutation = list(permutation)
    signs = np.asarray(signs, dtype=np.float64).reshape(6, 1)
    modes = np.asarray(basis.modes)[permutation] * signs
    weighted = np.asarray(basis.weighted_modes)[permutation] * signs
    eigenvalues = np.asarray(basis.eigenvalues)[permutation]
    inverse = {old: new for new, old in enumerate(permutation)}
    return ModalAmorBasis(
        C_mandel=np.asarray(basis.C_mandel),
        eigenvalues=eigenvalues,
        modes=modes,
        weighted_modes=weighted,
        traces=modes @ MANDEL_HYDROSTATIC,
        traceful_indices=tuple(sorted(inverse[a] for a in basis.traceful_indices)),
        cluster_sizes=basis.cluster_sizes,
        symmetrized=basis.symmetrized,
        skew_ratio=basis.skew_ratio,
        reconstruction_residual=basis.reconstruction_residual,
        tolerances=dict(basis.tolerances),
    )


@pytest.mark.unit
def test_mode_sign_flip_and_permutation_invariance(modal_env):
    """Sign-flipped and permuted modes give the same stress, tangent and energies."""
    C4 = orthotropic_C4_from_engineering_constants(
        230.0e9, 15.0e9, 15.0e9, 0.2, 0.2, 0.3, 15.0e9, 15.0e9, 5.8e9
    )
    basis = modal_amor_basis_from_c4(C4)
    relabelled = _relabel(basis, (3, 1, 0, 5, 4, 2), (-1.0, 1.0, -1.0, -1.0, 1.0, -1.0))
    reference = modal_env(basis)
    shuffled = modal_env(relabelled)
    rng = np.random.default_rng(606)
    for _ in range(5):
        eps = _symmetric_probe(rng)
        sigma, tangent, _, energies = reference(eps, 0.45)
        sigma_s, tangent_s, _, energies_s = shuffled(eps, 0.45)
        np.testing.assert_allclose(sigma_s, sigma, rtol=1.0e-12, atol=1.0e-6)
        np.testing.assert_allclose(tangent_s, tangent, rtol=1.0e-12, atol=1.0e-3)
        assert energies_s[0] == pytest.approx(energies[0], rel=1.0e-12)
        assert energies_s[1] == pytest.approx(energies[1], rel=1.0e-12, abs=1.0e-12)


# ---------------------------------------------------------------------------
# Basis construction policy
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_repeated_eigenspace_basis_fixing_is_invariant(modal_env):
    """Basis fixing removes the within-eigenspace ambiguity of a repeated eigenvalue."""
    C4 = isotropic_C4_from_KG(K_ISO, MU_ISO)
    rotated_c4 = _rotate_c4(C4, _random_rotation(31))
    basis = modal_amor_basis_from_c4(C4)
    rotated_basis = modal_amor_basis_from_c4(rotated_c4)
    assert len(rotated_basis.traceful_indices) == len(basis.traceful_indices) == 1

    reference = modal_env(basis)
    alternative = modal_env(rotated_basis)
    rng = np.random.default_rng(808)
    for _ in range(5):
        eps = _symmetric_probe(rng)
        sigma, tangent, _, energies = reference(eps, 0.55)
        sigma_alt, tangent_alt, _, energies_alt = alternative(eps, 0.55)
        np.testing.assert_allclose(sigma_alt, sigma, rtol=1.0e-10, atol=1.0e-3)
        np.testing.assert_allclose(tangent_alt, tangent, rtol=1.0e-10, atol=1.0e0)
        assert energies_alt[0] == pytest.approx(energies[0], rel=1.0e-10)
        assert energies_alt[1] == pytest.approx(energies[1], rel=1.0e-10, abs=1.0e-9)


@pytest.mark.unit
@pytest.mark.parametrize("multiplicity", [2, 5, 6])
def test_near_degenerate_cluster_reconstructs_within_tolerance(multiplicity):
    """A cluster spread at the permitted width merges and still reconstructs C."""
    scale = 1.0e11
    rtol = 1.0e-10
    # 0.95 of the permitted width: full width sits exactly on the clustering
    # comparison and the raw eigh scale differs from ``scale`` in the last bit.
    spread = 0.95 * rtol * scale
    eigenvalues = np.full(6, scale)
    eigenvalues[:multiplicity] = np.linspace(scale, scale - spread, multiplicity)
    if multiplicity < 6:
        eigenvalues[multiplicity:] = np.linspace(0.4 * scale, 0.2 * scale, 6 - multiplicity)
    C4 = _c4_from_mandel_spectrum(eigenvalues, _orthonormal6(multiplicity + 100))

    basis = modal_amor_basis_from_c4(C4)
    assert basis.cluster_sizes[0] == multiplicity
    assert basis.reconstruction_residual <= basis.tolerances["reconstruction_rtol"]
    reconstructed = np.asarray(basis.weighted_modes).T @ np.asarray(basis.weighted_modes)
    target = tensor4_to_mandel(C4)
    assert float(np.linalg.norm(reconstructed - target)) <= basis.tolerances[
        "reconstruction_rtol"
    ] * float(np.linalg.norm(target))


@pytest.mark.unit
def test_cluster_width_is_complete_linkage_not_a_gap_chain():
    """A chain of small gaps does not merge a range wider than the cluster tolerance."""
    scale = 1.0e11
    rtol = 1.0e-10
    gap = 0.6 * rtol * scale
    eigenvalues = scale - gap * np.arange(6.0)
    basis = modal_amor_basis_from_c4(
        _c4_from_mandel_spectrum(eigenvalues, _orthonormal6(77)), eigenvalue_rtol=rtol
    )
    assert max(basis.cluster_sizes) <= 2
    assert sum(basis.cluster_sizes) == 6


def _basis6_with_trace(target_trace: float, seed: int) -> np.ndarray:
    """Orthonormal Mandel 6-basis whose FIRST vector has ``m . h = target``."""
    h_hat = MANDEL_HYDROSTATIC / np.linalg.norm(MANDEL_HYDROSTATIC)
    raw = np.random.default_rng(seed).normal(size=6)
    perpendicular = raw - (raw @ h_hat) * h_hat
    perpendicular /= np.linalg.norm(perpendicular)
    sin_theta = target_trace / np.sqrt(3.0)
    mode = np.sqrt(1.0 - sin_theta**2) * perpendicular + sin_theta * h_hat
    columns = [mode]
    for column in np.eye(6):
        candidate = column - sum((column @ c) * c for c in columns)
        norm = np.linalg.norm(candidate)
        if norm > 1.0e-8:
            columns.append(candidate / norm)
        if len(columns) == 6:
            break
    return np.stack(columns, axis=1)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("trace_target", "expect_traceful"),
    [(2.0e-10, True), (0.5e-10, False)],
)
def test_trace_threshold_follows_the_traceless_override(
    modal_env, trace_target: float, expect_traceful: bool
):
    """Modes just above trace_atol are traceful; just below, traceless and always degraded."""
    eigenvalues = np.array([9.0e10, 7.0e10, 6.0e10, 5.0e10, 4.0e10, 3.0e10])
    basis6 = _basis6_with_trace(trace_target, seed=5)
    C4 = _c4_from_mandel_spectrum(eigenvalues, basis6)
    basis = modal_amor_basis_from_c4(C4)

    traces = np.asarray(basis.traces)
    candidate = int(np.argmin(np.abs(np.abs(traces) - trace_target)))
    assert abs(float(traces[candidate])) == pytest.approx(trace_target, rel=1.0e-6)
    assert (candidate in basis.traceful_indices) is expect_traceful

    # Drive that mode alone, with a coefficient that closes it if it counts.
    mode = np.asarray(basis.modes)[candidate]
    sign = -1.0 if float(traces[candidate]) > 0.0 else 1.0
    amplitude = 1.0e-3 * sign
    root2 = np.sqrt(2.0)
    eps = (
        np.array(
            [
                [mode[0], mode[3] / root2, mode[4] / root2],
                [mode[3] / root2, mode[1], mode[5] / root2],
                [mode[4] / root2, mode[5] / root2, mode[2]],
            ]
        )
        * amplitude
    )
    _, _, _, energies = modal_env(basis)(eps, 0.5)
    total = 0.5 * eigenvalues[candidate] * amplitude**2
    if expect_traceful:
        assert energies[1] == pytest.approx(total, rel=1.0e-9)
    else:
        # Other traceful modes pick up roundoff-level coefficients from the
        # single-mode drive; their energy is >20 orders below the total.
        assert energies[1] <= 1.0e-20 * total
        assert energies[0] == pytest.approx(total, rel=1.0e-9)


@pytest.mark.unit
def test_trace_equal_to_threshold_is_traceless():
    """A mode whose trace equals trace_atol is traceless."""
    eigenvalues = np.array([9.0e10, 7.0e10, 6.0e10, 5.0e10, 4.0e10, 3.0e10])
    C4 = _c4_from_mandel_spectrum(eigenvalues, _basis6_with_trace(1.0e-9, seed=5))
    loose = modal_amor_basis_from_c4(C4)
    traces = np.abs(np.asarray(loose.traces))
    candidate = int(np.argmin(np.abs(traces - 1.0e-9)))
    exact = float(traces[candidate])
    tight = modal_amor_basis_from_c4(C4, trace_atol=exact)
    assert candidate in loose.traceful_indices
    assert candidate not in tight.traceful_indices


@pytest.mark.unit
def test_pattern2_conversion_reproduces_the_stored_stress_action(modal_env):
    """A Pattern-2 stiffness lifted to a 4-tensor reproduces the stored stress action."""
    C4 = orthotropic_C4_from_engineering_constants(
        200.0e9, 18.0e9, 12.0e9, 0.22, 0.18, 0.29, 11.0e9, 8.5e9, 4.9e9
    )
    pattern2 = tensor4_to_voigt_pattern2(C4)
    np.testing.assert_allclose(voigt_pattern2_to_tensor4(pattern2), C4, rtol=1.0e-14, atol=0.0)

    basis = modal_amor_basis_from_c4(voigt_pattern2_to_tensor4(pattern2))
    np.testing.assert_allclose(
        np.asarray(basis.C_mandel),
        np.asarray(modal_amor_basis_from_c4(C4).C_mandel),
        rtol=1.0e-14,
    )

    response = modal_env(basis)
    rng = np.random.default_rng(3131)
    for _ in range(5):
        eps = _symmetric_probe(rng)
        sigma, _, _, _ = response(eps, 0.0)
        np.testing.assert_allclose(sigma, contract_voigt_pattern2(pattern2, eps), rtol=F64_RTOL)


@pytest.mark.unit
def test_hydrostatic_closure_holds_for_any_spd_stiffness(modal_env):
    """Hydrostatic tension opens every traceful mode and compression closes them, for any SPD C."""
    cases = {
        "isotropic": isotropic_C4_from_KG(K_ISO, MU_ISO),
        "orthotropic": orthotropic_C4_from_engineering_constants(
            230.0e9, 15.0e9, 15.0e9, 0.2, 0.2, 0.3, 15.0e9, 15.0e9, 5.8e9
        ),
        "triclinic": _c4_from_mandel_spectrum(
            np.array([9.0e10, 7.5e10, 6.1e10, 5.2e10, 4.3e10, 3.4e10]), _orthonormal6(2026)
        ),
    }
    for name, C4 in cases.items():
        basis = modal_amor_basis_from_c4(C4)
        response = modal_env(basis)
        for pressure in (1.0e-3, 5.0e-4):
            _, _, _, tension = response(pressure * np.eye(3), 0.5)
            assert tension[1] == 0.0, name
            _, _, _, compression = response(-pressure * np.eye(3), 0.5)
            total = 0.5 * strain_energy(C4, -pressure * np.eye(3))
            assert compression[1] == pytest.approx(total, rel=F64_RTOL), name
            assert compression[0] <= 1.0e-20 * total, name


@pytest.mark.unit
def test_absolute_svd_rank_filter_accepts_ordinary_stiffnesses():
    """The absolute SVD rank cutoff accepts a sweep of random SPD stiffnesses."""
    rng = np.random.default_rng(4219)
    for _ in range(300):
        root = rng.normal(size=(6, 6))
        mandel = root @ root.T + 6.0 * np.eye(6)
        basis = modal_amor_basis_from_c4(mandel_to_tensor4(mandel))
        assert basis.reconstruction_residual <= basis.tolerances["reconstruction_rtol"]
        assert 1 <= basis.n_traceful <= 6


@pytest.mark.unit
def test_traced_mode_keeps_positive_trace_and_ordering_is_deterministic():
    """Traced modes keep a positive trace; ordering is descending and deterministic."""
    C4 = orthotropic_C4_from_engineering_constants(
        230.0e9, 15.0e9, 15.0e9, 0.2, 0.2, 0.3, 15.0e9, 15.0e9, 5.8e9
    )
    basis = modal_amor_basis_from_c4(C4)
    traces = np.asarray(basis.traces)
    assert all(float(traces[a]) > 0.0 for a in basis.traceful_indices)
    eigenvalues = np.asarray(basis.eigenvalues)
    assert np.all(np.diff(eigenvalues) <= 0.0)
    offset = 0
    for size in basis.cluster_sizes:
        block = np.abs(traces[offset : offset + size])
        assert np.all(np.diff(block) <= 1.0e-12)
        offset += size
    repeat = modal_amor_basis_from_c4(C4)
    np.testing.assert_array_equal(np.asarray(repeat.modes), np.asarray(basis.modes))


@pytest.mark.unit
def test_spd_and_symmetry_violations_fail_closed():
    """Non-SPD, non-finite, wrong-shape and skewed stiffnesses raise; ill-conditioned SPD builds."""
    basis6 = _orthonormal6(12)
    with pytest.raises(ValueError, match="not Mandel-SPD"):
        modal_amor_basis_from_c4(
            _c4_from_mandel_spectrum(np.array([1e10, 1e10, 1e10, 1e10, 1e10, -1.0e4]), basis6)
        )
    # An explicit floor is honoured, but the DEFAULT floor is 0.0: strict
    # positivity only, never a "small enough to be zero" band.
    positive = _c4_from_mandel_spectrum(np.array([1e10, 1e10, 1e10, 1e10, 1e10, 1e3]), basis6)
    with pytest.raises(ValueError, match="not Mandel-SPD"):
        modal_amor_basis_from_c4(positive, lambda_min_floor=1.0e4)
    assert modal_amor_basis_from_c4(positive).n_traceful >= 1
    with pytest.raises(ValueError, match="must be finite"):
        bad = isotropic_C4_from_KG(K_ISO, MU_ISO).copy()
        bad[0, 0, 0, 0] = np.nan
        modal_amor_basis_from_c4(bad)
    with pytest.raises(ValueError, match="shape"):
        modal_amor_basis_from_c4(np.zeros((6, 6)))

    # Major-symmetry violation -> nonsymmetric Mandel.
    skewed = isotropic_C4_from_KG(K_ISO, MU_ISO).copy()
    skewed[0, 0, 1, 1] += 1.0e-3 * skewed[0, 0, 0, 0]
    with pytest.raises(ValueError, match="not symmetric"):
        modal_amor_basis_from_c4(skewed)

    # Ill-conditioned but strictly positive: accepted, not repaired.
    conditioned = modal_amor_basis_from_c4(
        _c4_from_mandel_spectrum(np.array([1e11, 1e11, 1e11, 1e11, 1e11, 1e2]), basis6)
    )
    # cond(C) ~ 1e9, so the smallest eigenvalue is only resolved to ~n*eps*|C|.
    assert float(np.min(conditioned.eigenvalues)) == pytest.approx(1e2, rel=1.0e-5)


@pytest.mark.unit
def test_symmetrization_is_recorded_and_relative():
    """Removed skew is reported and its budget is relative to the stiffness scale."""
    C4 = isotropic_C4_from_KG(K_ISO, MU_ISO)
    clean = modal_amor_basis_from_c4(C4)
    assert clean.symmetrized is False
    assert clean.skew_ratio == 0.0

    skewed = C4.copy()
    skewed[0, 0, 1, 1] += 1.0e-12 * skewed[0, 0, 0, 0]
    nudged = modal_amor_basis_from_c4(skewed)
    assert nudged.symmetrized is True
    assert 0.0 < nudged.skew_ratio <= nudged.tolerances["symmetry_rtol"]

    rescaled = modal_amor_basis_from_c4(skewed * 1.0e-9)
    assert rescaled.symmetrized is True
    assert rescaled.skew_ratio == pytest.approx(nudged.skew_ratio, rel=1.0e-9)


@pytest.mark.unit
def test_basis_is_immutable():
    basis = modal_amor_basis_from_c4(isotropic_C4_from_KG(K_ISO, MU_ISO))
    with pytest.raises(AttributeError):
        basis.eigenvalues = np.zeros(6)
    with pytest.raises(ValueError):
        np.asarray(basis.modes)[0, 0] = 1.0


# ---------------------------------------------------------------------------
# Closed-branch equality convention
# ---------------------------------------------------------------------------
def _host_closed_flags(basis: ModalAmorBasis, eps_mandel: np.ndarray) -> np.ndarray:
    """Independent (non-Taichi) reimplementation of ``ModalAmorDamage.closed_flags``.

    Deliberately re-derives the ``<=`` closed-branch rule rather than importing
    ``closed_flags`` itself, so this oracle does not share a bug
    with the device kernel it is checking.

    The coefficients are summed from separately rounded products, not with ``@``:
    a BLAS dot may fuse a multiply with the running sum (OpenBLAS on Linux arm64
    does, Accelerate on macOS does not), and then ``a*b - b*a`` returns the rounding
    error of ``a*b`` instead of zero, which moves an equality case off the branch.
    """
    coefficients = (np.asarray(basis.weighted_modes) * eps_mandel).sum(axis=1)
    traces = np.asarray(basis.traces)
    flags = np.zeros(6)
    for a in basis.traceful_indices:
        if traces[a] * coefficients[a] <= 0.0:
            flags[a] = 1.0
    return flags


def _host_tangent_mandel(basis: ModalAmorBasis, flags: np.ndarray, g: float) -> np.ndarray:
    weighted = np.asarray(basis.weighted_modes)
    out = g * np.asarray(basis.C_mandel)
    for a in basis.traceful_indices:
        if flags[a] > 0.0:
            out = out + (1.0 - g) * np.outer(weighted[a], weighted[a])
    return out


@pytest.mark.unit
def test_closed_flag_equality_branch_at_zero_strain(modal_env):
    """At eps = 0 every traceful mode classifies closed (the <= branch)."""
    C4 = isotropic_C4_from_KG(K_ISO, MU_ISO)
    basis = modal_amor_basis_from_c4(C4)
    response = modal_env(basis)
    phi = 0.4
    g = 1.0 - phi
    _, tangent, _, energies = response(np.zeros((3, 3)), phi)

    # eps = 0 -> every energy term is exactly zero too.
    assert energies[0] == 0.0
    assert energies[1] == 0.0

    flags = _host_closed_flags(basis, np.zeros(6))
    assert all(flags[a] > 0.0 for a in basis.traceful_indices)  # every one CLOSED
    reference_mandel = _host_tangent_mandel(basis, flags, g)
    reference = mandel_to_tensor4(reference_mandel)
    scale = float(np.max(np.abs(reference)))
    np.testing.assert_allclose(tangent, reference, rtol=1.0e-9, atol=1.0e-6 * scale)

    # The hydrostatic mode has eigenvalue lambda_0 = 3K (in Mandel/modal
    # terms), but its unit mode vector is m_0 = (1,1,1,0,0,0)/sqrt(3), so the
    # R4 tensor entry it contributes is lambda_0 * m_0[0]^2 = 3K * (1/3) = K:
    # the max-entry signal is (1-g)*K, not (1-g)*3K.  Still enormous.
    g_c_only = mandel_to_tensor4(g * np.asarray(basis.C_mandel))
    signal = float(np.max(np.abs(tangent - g_c_only)))
    assert signal == pytest.approx((1.0 - g) * K_ISO, rel=1.0e-6)


@pytest.mark.unit
def test_closed_flag_equality_branch_at_zeroed_traceful_coefficient(modal_env):
    """A bit-exact zero modal coefficient classifies closed away from eps = 0."""
    C4 = orthotropic_C4_from_engineering_constants(
        230.0e9, 15.0e9, 15.0e9, 0.2, 0.2, 0.3, 15.0e9, 15.0e9, 5.8e9
    )
    basis = modal_amor_basis_from_c4(C4)
    assert len(basis.traceful_indices) >= 2  # driven mode plus a witness mode
    weighted = np.asarray(basis.weighted_modes)
    driven = basis.traceful_indices[0]
    row = weighted[driven]
    normal_nonzero = [i for i in range(3) if row[i] != 0.0]
    assert len(normal_nonzero) >= 2
    p, q = normal_nonzero[0], normal_nonzero[1]
    eps_mandel = np.zeros(6)
    eps_mandel[p] = row[q]
    eps_mandel[q] = -row[p]
    # Unfused products (see _host_closed_flags): np.dot may use FMA and return the
    # rounding error of row[p]*row[q] instead of zero.
    coeff_driven = float((row * eps_mandel).sum())
    assert coeff_driven == 0.0  # bit-exact by construction, not merely tiny

    flags = _host_closed_flags(basis, eps_mandel)
    assert flags[driven] > 0.0  # the equality convention: CLOSED
    # At least one OTHER traceful mode carries a genuinely nonzero coefficient
    # (this strain is not accidentally the trivial eps=0 point in disguise).
    other = [a for a in basis.traceful_indices if a != driven]
    assert any(abs(float(np.dot(weighted[a], eps_mandel))) > 1.0 for a in other)

    eps = np.diag(eps_mandel[:3])  # normal-only strain: exact round trip
    response = modal_env(basis)
    phi = 0.5
    g = 1.0 - phi
    _, tangent, _, _ = response(eps, phi)

    reference_mandel = _host_tangent_mandel(basis, flags, g)
    reference = mandel_to_tensor4(reference_mandel)
    scale = float(np.max(np.abs(reference)))
    np.testing.assert_allclose(tangent, reference, rtol=1.0e-9, atol=1.0e-6 * scale)


@pytest.mark.unit
def test_direct_sum_psi_plus_pins_against_quadratic_form_subtraction(modal_env):
    """psi+ is a direct modal sum: it never goes negative where total - psi- does."""
    C4 = isotropic_C4_from_KG(K_ISO, MU_ISO)
    basis = modal_amor_basis_from_c4(C4)
    response = modal_env(basis)
    rng = np.random.default_rng(20260902)
    saw_negative_oracle = False
    for _ in range(400):
        p = float(rng.uniform(1.0e-3, 1.0e4))
        eps = -p * np.eye(3)
        _, _, _, energies = response(eps, 0.5)
        psi_plus, psi_minus = float(energies[0]), float(energies[1])
        psi_total_quadratic = 0.5 * strain_energy(C4, eps)

        assert psi_plus >= 0.0
        assert psi_plus <= 1.0e-20 * psi_total_quadratic

        oracle = psi_total_quadratic - psi_minus
        assert abs(psi_plus - oracle) <= 1.0e-12 * psi_total_quadratic

        if oracle < 0.0:
            saw_negative_oracle = True
            assert psi_plus >= 0.0 > oracle

    # The witness needs the device psi- to round above the host quadratic form for some sample,
    # which depends on the device arithmetic: the 400 samples produce sign flips on arm64 CPU
    # but none on CUDA, which contracts the modal sums into multiply-adds. The per-sample
    # checks above (psi+ >= 0, tiny, and matching the subtraction) hold everywhere; the
    # existence of a flip is only required where it was established.
    if ti.lang.impl.current_cfg().arch == ti.arm64:
        assert saw_negative_oracle, (
            "expected at least one sampled hydrostatic-compression pressure to "
            "expose the quadratic-form-subtraction sign flip this test pins against"
        )


@pytest.mark.unit
def test_reconstruction_raise_is_reachable_and_exercised():
    """A zero reconstruction budget makes ordinary stiffnesses raise."""
    for C4 in (
        isotropic_C4_from_KG(K_ISO, MU_ISO),
        orthotropic_C4_from_engineering_constants(
            230.0e9, 15.0e9, 15.0e9, 0.2, 0.2, 0.3, 15.0e9, 15.0e9, 5.8e9
        ),
    ):
        basis = modal_amor_basis_from_c4(C4)
        assert basis.reconstruction_residual > 0.0
        with pytest.raises(ValueError, match="reconstruction"):
            modal_amor_basis_from_c4(C4, reconstruction_rtol=0.0, reconstruction_atol=0.0)


@pytest.mark.unit
def test_cluster_rank_raise_is_reachable():
    """svd_rank_rtol = 1 trips the cluster-rank check."""
    C4 = isotropic_C4_from_KG(K_ISO, MU_ISO)
    modal_amor_basis_from_c4(C4)  # default budget: builds cleanly
    with pytest.raises(ValueError, match="cluster rank"):
        modal_amor_basis_from_c4(C4, svd_rank_rtol=1.0)


@pytest.mark.unit
@pytest.mark.parametrize("multiplicity", [2, 3, 5])
def test_clustered_eigenvalue_is_the_arithmetic_mean_not_the_max(multiplicity):
    """A clustered eigenvalue is the mean of its members, not the max."""
    scale = 1.0e11
    rtol = 1.0e-10
    spread = 0.6 * rtol * scale  # inside the cluster width; not the 0.95-edge case
    eigenvalues_in = np.full(6, scale)
    eigenvalues_in[:multiplicity] = np.linspace(scale, scale - spread, multiplicity)
    if multiplicity < 6:
        eigenvalues_in[multiplicity:] = np.linspace(0.4 * scale, 0.2 * scale, 6 - multiplicity)
    basis6 = _orthonormal6(multiplicity + 900)
    C4 = _c4_from_mandel_spectrum(eigenvalues_in, basis6)

    C_mandel_raw = tensor4_to_mandel(C4)
    C_mandel_sym = 0.5 * (C_mandel_raw + C_mandel_raw.T)
    raw_values = np.sort(np.linalg.eigvalsh(C_mandel_sym))[::-1]
    cluster_members = raw_values[:multiplicity]
    expected_mean = float(np.mean(cluster_members))
    expected_max = float(np.max(cluster_members))
    max_minus_mean = expected_max - expected_mean
    assert max_minus_mean > 1.0  # spread is genuinely nonzero, well above f64 noise

    basis = modal_amor_basis_from_c4(C4)
    assert basis.cluster_sizes[0] == multiplicity
    # Absolute comparisons, not pytest.approx's default *relative* tolerance:
    # at scale=1e11 a few-ULP relative budget (~1e-6 * scale ~ 1e5) would
    # swallow the whole (few-unit) mean/max spread and pass either way.
    assert abs(basis.eigenvalues[0] - expected_mean) < 1.0e-3
    assert abs(basis.eigenvalues[0] - expected_max) > 0.3 * max_minus_mean


# ---------------------------------------------------------------------------
# NumPy host twins of the split
# ---------------------------------------------------------------------------

HOST_STRAINS = (
    ("tension", np.diag([1.2e-3, 3.0e-4, -2.0e-4])),
    ("compression", np.diag([-1.1e-3, -4.0e-4, -6.0e-4])),
    (
        "pure_shear",
        np.array([[0.0, 7.0e-4, -3.0e-4], [7.0e-4, 0.0, 5.0e-4], [-3.0e-4, 5.0e-4, 0.0]]),
    ),
    (
        "mixed",
        np.array([[9.0e-4, -6.0e-4, 3.0e-4], [-6.0e-4, -2.0e-4, 1.5e-4], [3.0e-4, 1.5e-4, 4.0e-4]]),
    ),
    ("zero", np.zeros((3, 3))),
)


def _host_carriers():
    return {
        "isotropic": isotropic_C4_from_KG(K_ISO, MU_ISO),
        "orthotropic": orthotropic_C4_from_engineering_constants(
            350.0e9, 210.0e9, 190.0e9, 0.21, 0.19, 0.24, 95.0e9, 88.0e9, 76.0e9
        ),
    }


@pytest.mark.unit
@pytest.mark.parametrize("carrier", sorted(_host_carriers()))
def test_host_twin_matches_the_device_split(modal_env, carrier):
    C4 = _host_carriers()[carrier]
    basis = modal_amor_basis_from_c4(C4)
    device = modal_env(basis)
    for _name, eps in HOST_STRAINS:
        for g in (0.0, 0.25, 0.6, 1.0):
            ref_sigma, ref_tangent, _, ref_energy = device(eps, 1.0 - g)
            sigma, tangent_mandel, psi_plus, psi_minus = modal_amor_split_host(basis, eps, g)
            scale = max(float(np.max(np.abs(ref_sigma))), 1.0)
            assert np.max(np.abs(sigma - ref_sigma)) / scale < F64_RTOL
            assert psi_plus == pytest.approx(ref_energy[0], rel=F64_RTOL, abs=1.0e-18)
            assert psi_minus == pytest.approx(ref_energy[1], rel=F64_RTOL, abs=1.0e-18)
            tscale = max(float(np.max(np.abs(ref_tangent))), 1.0)
            assert (
                np.max(np.abs(mandel_to_tensor4(tangent_mandel) - ref_tangent)) / tscale < F64_RTOL
            )


@pytest.mark.unit
@pytest.mark.parametrize("carrier", sorted(_host_carriers()))
def test_host_twin_partitions_the_energy_and_is_intact_at_unit_g(carrier):
    basis = modal_amor_basis_from_c4(_host_carriers()[carrier])
    C_hat = mandel_to_tensor4(np.asarray(basis.C_mandel, dtype=np.float64))
    for _name, eps in HOST_STRAINS:
        _sigma, _tangent, psi_plus, psi_minus = modal_amor_split_host(basis, eps, 0.3)
        assert psi_plus >= 0.0
        assert psi_minus >= 0.0
        assert psi_plus + psi_minus == pytest.approx(
            0.5 * strain_energy(C_hat, eps), rel=1.0e-11, abs=1.0e-18
        )
    rng = np.random.default_rng(20260917)
    for _ in range(4):
        eps = _symmetric_probe(rng)
        sigma, tangent_mandel, _plus, _minus = modal_amor_split_host(basis, eps, 1.0)
        intact = np.einsum("ijkl,kl->ij", C_hat, eps)
        assert np.max(np.abs(sigma - intact)) / max(float(np.max(np.abs(intact))), 1.0) < F64_RTOL
        assert (
            np.max(np.abs(mandel_to_tensor4(tangent_mandel) - C_hat))
            / max(float(np.max(np.abs(C_hat))), 1.0)
            < F64_RTOL
        )


@pytest.mark.unit
def test_isotropic_host_twin_reduces_to_the_classical_amor_host_drive():
    """The modal psi+/psi- equal the closed-form Amor host twins on an isotropic carrier."""
    C4 = isotropic_C4_from_KG(K_ISO, MU_ISO)
    basis = modal_amor_basis_from_c4(C4)
    K = bulk_modulus_from_tensor4(C4)
    mu = shear_modulus_from_tensor4(C4)
    for _name, eps in HOST_STRAINS:
        _sigma, _tangent, psi_plus, psi_minus = modal_amor_split_host(basis, eps, 0.42)
        voigt = np.array([eps[0, 0], eps[1, 1], eps[2, 2], eps[0, 1], eps[0, 2], eps[1, 2]])
        assert psi_plus == pytest.approx(
            amor_crack_driving_energy_host(K, mu, voigt), rel=1.0e-11, abs=1.0e-18
        )
        assert psi_minus == pytest.approx(
            volumetric_energy_compressive_host(K, voigt), rel=1.0e-11, abs=1.0e-18
        )


@pytest.mark.unit
def test_host_traceless_modes_are_never_closed():
    basis = modal_amor_basis_from_c4(isotropic_C4_from_KG(K_ISO, MU_ISO))
    traceless = [a for a in range(6) if a not in basis.traceful_indices]
    assert traceless
    rng = np.random.default_rng(9)
    for _ in range(8):
        flags = modal_amor_closed_flags_host(basis, _symmetric_probe(rng))
        assert not flags[traceless].any()


@pytest.mark.unit
@pytest.mark.parametrize("carrier", sorted(_host_carriers()))
def test_batch_twin_matches_the_scalar_twin_row_by_row(carrier):
    basis = modal_amor_basis_from_c4(_host_carriers()[carrier])
    rng = np.random.default_rng(20260918)
    raw = rng.normal(scale=1.0e-3, size=(24, 3, 3))
    eps = np.concatenate(
        [0.5 * (raw + np.swapaxes(raw, 1, 2)), np.stack([e for _n, e in HOST_STRAINS])], axis=0
    )
    k = eps.shape[0]
    g = np.random.default_rng(3).uniform(0.0, 1.0, size=k)
    g[:4] = (0.0, 0.25, 0.6, 1.0)
    sigma, tangent, psi_plus, psi_minus = modal_amor_split_host_batch(basis, eps, g)
    flags = modal_amor_closed_flags_host_batch(basis, eps)
    mask = modal_amor_closed_mask_host_batch(basis, eps)
    assert sigma.shape == (k, 3, 3) and tangent.shape == (k, 6, 6)
    seen = set()
    for i in range(k):
        s_i, t_i, p_i, m_i = modal_amor_split_host(basis, eps[i], g[i])
        assert np.max(np.abs(sigma[i] - s_i)) / max(float(np.max(np.abs(s_i))), 1.0) < F64_RTOL
        assert np.max(np.abs(tangent[i] - t_i)) / max(float(np.max(np.abs(t_i))), 1.0) < F64_RTOL
        assert psi_plus[i] == pytest.approx(p_i, rel=F64_RTOL, abs=1.0e-18)
        assert psi_minus[i] == pytest.approx(m_i, rel=F64_RTOL, abs=1.0e-18)
        f_i = modal_amor_closed_flags_host(basis, eps[i])
        np.testing.assert_array_equal(flags[i], f_i)
        assert int(mask[i]) == sum(1 << a for a in range(6) if f_i[a])
        seen.add(int(mask[i]))
    assert len(seen) >= 2, "the fixture must exercise more than one closed set"


@pytest.mark.unit
def test_mandel_round_trip_is_an_involution_and_symmetrises():
    rng = np.random.default_rng(5)
    raw = rng.normal(size=(7, 3, 3))
    sym = 0.5 * (raw + np.swapaxes(raw, 1, 2))
    back = tensor_from_mandel_host_batch(mandel_from_tensor_host_batch(raw))
    assert back == pytest.approx(sym, rel=F64_RTOL, abs=0.0)
    for i in range(raw.shape[0]):
        np.testing.assert_allclose(
            mandel_from_tensor_host_batch(raw)[i], mandel_from_tensor_host(raw[i]), rtol=0, atol=0
        )
        assert tensor_from_mandel_host(mandel_from_tensor_host(sym[i])) == pytest.approx(
            sym[i], rel=F64_RTOL, abs=0.0
        )
