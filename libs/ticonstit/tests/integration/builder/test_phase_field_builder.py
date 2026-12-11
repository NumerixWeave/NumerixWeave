"""``PF_model`` builder routing: spectral and modal-Amor drives are one strain-driven
model, and the modal-Amor drive and mechanics share one stiffness-eigenmode basis."""

import gc

import numpy as np
import pytest
import taichi as ti

from ticonstit.utils.elastic_tensor import (
    isotropic_C4_from_KG,
    orthotropic_C4_from_engineering_constants,
    tensor4_to_voigt_pattern1,
)

K_ISO = 17.3e3
MU_ISO = 8.0e3
_C4_ORTHO = orthotropic_C4_from_engineering_constants(
    230.0e3, 15.0e3, 15.0e3, 0.2, 0.2, 0.3, 15.0e3, 15.0e3, 5.8e3
)
C_VOIGT_ORTHO = tensor4_to_voigt_pattern1(_C4_ORTHO).tolist()


def _material(
    elastic: dict,
    *,
    pf_type: str,
    mechanical_degradation: str,
    dev_degradation_beta: float | None = None,
) -> dict:
    params: dict = {"model": "at2_miehe", "Gc": 4.7, "ell": 0.125, "kappa": 1.0e-6}
    if dev_degradation_beta is not None:
        params["dev_degradation_beta"] = dev_degradation_beta
    return {
        "id": 0,
        "type": "Elastic",
        "Elastic": elastic,
        "PF_model": {
            "pf_type": pf_type,
            "mechanical_degradation": mechanical_degradation,
            "params": params,
        },
    }


@pytest.fixture(scope="module")
def builder_env():
    """One Taichi program plus the shared probe fields for the whole module."""
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)

    from ticonstit.Mat_Obj_builder import build_material

    eps_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    voigt_field = ti.Vector.field(6, dtype=ti.f64, shape=())
    phi_field = ti.field(dtype=ti.f64, shape=())
    out_field = ti.Vector.field(2, dtype=ti.f64, shape=())

    def build(material: dict):
        return build_material(material, family="evp", ti_type=ti.f64)

    def energies(model, eps: np.ndarray, phi: float):
        """Return ``(mechanical psi_plus, drive psi_plus)`` for one state."""
        pf_model = model.StressModel.PF_model[0]

        @ti.kernel
        def evaluate():
            # Distinct names: Taichi materialises ``_`` as a real local, so
            # reusing it across differently-typed slots is a type error.
            sigma, tangent, psi_plus, psi_minus = model.eval_spectral_pf(
                eps_field[None], phi_field[None]
            )
            drive = pf_model.psi_drive_instant(0.0, 0.0, voigt_field[None], 1.0)
            out_field[None] = ti.Vector([psi_plus, drive], dt=ti.f64)
            # Consume the unused returns so Taichi does not prune the call.
            out_field[None] += ti.Vector(
                [0.0 * sigma[0, 0] + 0.0 * tangent[0] + 0.0 * psi_minus, 0.0], dt=ti.f64
            )

        eps_field[None] = np.asarray(eps, dtype=np.float64)
        voigt_field[None] = np.array(
            [eps[0, 0], eps[1, 1], eps[2, 2], eps[0, 1], eps[0, 2], eps[1, 2]]
        )
        phi_field[None] = float(phi)
        evaluate()
        return float(out_field[None][0]), float(out_field[None][1])

    drive_field = ti.Vector.field(3, dtype=ti.f64, shape=())

    def dev_drives(pf_model, eps: np.ndarray, phi: float):
        """Return ``(raw psi_plus drive, effective split drive, ratio)``."""

        @ti.kernel
        def evaluate():
            raw = pf_model.psi_drive_instant(0.0, 0.0, voigt_field[None], 1.0)
            effective = pf_model.psi_drive_instant_dev(
                0.0, 0.0, voigt_field[None], 1.0, phi_field[None]
            )
            drive_field[None] = ti.Vector(
                [raw, effective, pf_model.dev_drive_ratio(phi_field[None])], dt=ti.f64
            )

        voigt_field[None] = np.array(
            [eps[0, 0], eps[1, 1], eps[2, 2], eps[0, 1], eps[0, 2], eps[1, 2]]
        )
        phi_field[None] = float(phi)
        evaluate()
        return tuple(float(x) for x in drive_field[None])

    yield build, energies, dev_drives
    gc.collect()
    ti.reset()


@pytest.mark.integration
def test_builder_routes_modal_amor_to_one_strain_driven_model(builder_env):
    """One ``vol+`` model whose MODAL_AMOR basis reconstructs the stiffness."""
    from ticonstit.PFF.decomposition_adapter import MODAL_AMOR

    build, _energies, _dev_drives = builder_env
    model = build(
        _material(
            {"model": "anisotropic", "C_voigt": C_VOIGT_ORTHO, "rho": 1.0},
            pf_type="modal_amor",
            mechanical_degradation="modal_amor",
        )
    )
    pf_models = model.StressModel.PF_model
    assert len(pf_models) == 1
    assert pf_models[0].drive_mode == "vol+"
    assert isinstance(pf_models[0].decomp, MODAL_AMOR)
    basis = pf_models[0].decomp.modes.basis
    assert basis.reconstruction_residual <= basis.tolerances["reconstruction_rtol"]


@pytest.mark.integration
def test_drive_and_mechanics_share_one_immutable_basis(builder_env):
    """The builder injects the same basis object into drive and mechanics; their psi+ agree."""
    build, energies, _dev_drives = builder_env
    model = build(
        _material(
            {"model": "anisotropic", "C_voigt": C_VOIGT_ORTHO, "rho": 1.0},
            pf_type="modal_amor",
            mechanical_degradation="modal_amor",
        )
    )
    drive_basis = model.StressModel.PF_model[0].decomp.modes.basis
    assert model.modal_amor_basis is drive_basis
    assert model.modal_amor_pf.basis is drive_basis
    assert model.modal_amor_pf.modes is model.StressModel.PF_model[0].decomp.modes

    rng = np.random.default_rng(2026)
    for _ in range(4):
        eps = rng.normal(scale=1.0e-3, size=(3, 3))
        eps = 0.5 * (eps + eps.T)
        mechanical, drive = energies(model, eps, 0.3)
        assert drive == pytest.approx(mechanical, rel=1.0e-12)


@pytest.mark.integration
def test_modal_amor_accepts_the_anisotropic_carrier_the_miehe_arm_rejects(builder_env):
    """An anisotropic stiffness is rejected by the spectral split and accepted by modal_amor."""
    build, _energies, _dev_drives = builder_env
    anisotropic = {"model": "anisotropic", "C_voigt": C_VOIGT_ORTHO, "rho": 1.0}
    with pytest.raises(ValueError, match="stateless isotropic"):
        build(_material(anisotropic, pf_type="spectral", mechanical_degradation="spectral"))
    model = build(_material(anisotropic, pf_type="modal_amor", mechanical_degradation="modal_amor"))
    assert model.mechanical_degradation == "modal_amor"
    assert model.uses_spectral_mechanical_split is True


@pytest.mark.integration
def test_isotropic_carrier_builds_the_amor_limit(builder_env):
    """An isotropic carrier reduces to the Amor split 1/2 K <tr eps>_+^2 + mu ||dev eps||^2."""
    build, energies, _dev_drives = builder_env
    E = 9.0 * K_ISO * MU_ISO / (3.0 * K_ISO + MU_ISO)
    nu = (3.0 * K_ISO - 2.0 * MU_ISO) / (2.0 * (3.0 * K_ISO + MU_ISO))
    model = build(
        _material(
            {"E": E, "nu": nu, "rho": 1.0},
            pf_type="modal_amor",
            mechanical_degradation="modal_amor",
        )
    )
    eps = np.array([[9.0e-4, 2.0e-4, 0.0], [2.0e-4, -3.0e-4, 1.0e-4], [0.0, 1.0e-4, -1.0e-4]])
    mechanical, drive = energies(model, eps, 0.2)
    trace = float(np.trace(eps))
    dev = eps - trace / 3.0 * np.eye(3)
    K = float(isotropic_C4_from_KG(K_ISO, MU_ISO)[0, 0, 0, 0] - 4.0 * MU_ISO / 3.0)
    amor = 0.5 * K * max(trace, 0.0) ** 2 + MU_ISO * float(np.sum(dev * dev))
    assert mechanical == pytest.approx(amor, rel=1.0e-10)
    assert drive == pytest.approx(amor, rel=1.0e-10)


@pytest.mark.integration
def test_modal_amor_fails_closed_on_unsupported_carriers(builder_env):
    """Plastic, EOS-coupled and basis-less modal_amor builds raise."""
    from ticonstit.Mat_Obj_builder import _build_pf_models

    build, _energies, _dev_drives = builder_env
    plastic = _material(
        {"E": 20.8e3, "nu": 0.3, "rho": 1.0},
        pf_type="modal_amor",
        mechanical_degradation="modal_amor",
    )
    plastic["type"] = "PowerLaw"
    with pytest.raises(ValueError):
        build(plastic)

    eos_coupled = _material(
        {"E": 20.8e3, "nu": 0.3, "rho": 1.0},
        pf_type="modal_amor",
        mechanical_degradation="modal_amor",
    )
    eos_coupled["EOS"] = {"eos_type": "MieGruneisen", "params": {}}
    with pytest.raises(ValueError):
        build(eos_coupled)

    with pytest.raises(ValueError, match="requires a precomputed ModalAmorBasis"):
        _build_pf_models(
            {
                "pf_type": "modal_amor",
                "params": {"Gc": 4.7, "ell": 0.125, "xi": 1.0, "a1": 1.0, "a2": 0.0},
            },
            use_eos=False,
            elastic_E=20.8e3,
            elastic_K=17.3e3,
            eos_Kvol=None,
            ti_type=ti.f64,
        )


# Split traceful/deviatoric degradation.
@pytest.mark.integration
def test_builder_leaves_the_split_degradation_off_by_default(builder_env):
    """Without ``dev_degradation_beta`` no second degradation is attached."""
    build, _energies, _dev_drives = builder_env
    model = build(
        _material(
            {"model": "anisotropic", "C_voigt": C_VOIGT_ORTHO, "rho": 1.0},
            pf_type="modal_amor",
            mechanical_degradation="modal_amor",
        )
    )
    assert model.has_dev_degradation is False
    assert model.dev_degradation_beta == 1.0
    assert model.modal_amor_pf.has_dev_degradation is False
    assert model.modal_amor_pf.dev_degradation is None
    assert model.StressModel.PF_model[0].has_dev_degradation is False


@pytest.mark.integration
@pytest.mark.parametrize("beta", [1.3, 0.7])
def test_builder_threads_dev_degradation_beta_into_both_halves(builder_env, beta):
    """``dev_degradation_beta`` reaches both the mechanical evaluator and the PF drive."""
    build, _energies, dev_drives = builder_env
    model = build(
        _material(
            {"model": "anisotropic", "C_voigt": C_VOIGT_ORTHO, "rho": 1.0},
            pf_type="modal_amor",
            mechanical_degradation="modal_amor",
            dev_degradation_beta=beta,
        )
    )
    pf_model = model.StressModel.PF_model[0]
    assert model.has_dev_degradation is True
    assert model.dev_degradation_beta == pytest.approx(beta)
    assert pf_model.has_dev_degradation is True
    assert model.modal_amor_pf.has_dev_degradation is True
    assert model.modal_amor_pf.dev_degradation == pf_model.degradation_dev
    assert pf_model.Params.dev_degradation_beta == pytest.approx(beta)

    eps = np.array(
        [[6.0e-4, 2.0e-4, -1.0e-4], [2.0e-4, 1.0e-4, 3.0e-4], [-1.0e-4, 3.0e-4, -2.0e-4]]
    )
    raw, effective, ratio = dev_drives(pf_model, eps, 0.4)
    assert ratio != pytest.approx(1.0)
    assert effective != pytest.approx(raw, rel=1.0e-9)
    # psi_eff = psi_traceful_open + ratio * psi_traceless, so the effective
    # drive sits on the ratio's side of the raw psi_plus.
    assert (effective > raw) is (ratio > 1.0)


@pytest.mark.integration
def test_builder_routes_spectral_to_single_strain_driven_model(builder_env):
    """The spectral route is one ``vol+`` PF model whose drive equals ``spectral_psi_plus``."""
    from ticonstit.Mat_Obj_builder import _build_pf_models
    from ticonstit.PFF.decomposition_adapter import SPECTRAL

    models = _build_pf_models(
        {
            "pf_type": "spectral",
            "params": {"Gc": 4.7, "ell": 0.125, "a1": 1.0, "a2": 0.0, "xi": 1.0},
        },
        use_eos=False,
        elastic_E=20.8e3,
        elastic_K=17.3e3,
        eos_Kvol=None,
        ti_type=ti.f64,
    )
    assert len(models) == 1
    model = models[0]
    assert model.drive_mode == "vol+"
    assert isinstance(model.decomp, SPECTRAL)

    strain = ti.Vector.field(6, dtype=ti.f64, shape=())
    strain[None] = ti.Vector([1.0e-3, -2.0e-4, 0.0, 3.0e-4, 0.0, 0.0], dt=ti.f64)

    @ti.kernel
    def evaluate() -> ti.types.vector(2, ti.f64):
        direct = model.decomp.decomp.spectral_psi_plus(17.3e3, 8.0e3, strain[None])
        routed = model.psi_drive_instant(17.3e3, 8.0e3, strain[None], 1.0)
        return ti.Vector([direct, routed], dt=ti.f64)

    direct, routed = evaluate()
    assert direct > 0.0
    assert routed == pytest.approx(direct, rel=1.0e-12)
