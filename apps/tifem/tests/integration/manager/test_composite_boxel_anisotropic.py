"""Composite boxels with anisotropic phases, one fixed orientation per phase.

Rotation convention (``ticonstit.orientation``): ``R`` maps material to global coordinates, its
columns are the material axes in the global frame, and the global stiffness is
``C_ijkl = R_ia R_jb R_kc R_ld C^mat_abcd``. The tests build that tensor here, from the
engineering constants and explicit rotation matrices, independently of the route's ticonstit
calls.

The transversely isotropic (TI) phase has its fibre along material axis 1: ``E1 = 150 GPa``,
``E2 = E3 = 20 GPa``, ``nu12 = 0.3``, ``nu23 = 0.4``, ``G12 = 5 GPa``.
"""

import glob
from pathlib import Path

import numpy as np
import pytest
from _helpers.composite_boxel_column import (
    WEAK,
    H,
    column_labels,
    composite_deck,
    simple_shear_bcs,
    uniaxial_strain_bcs,
    write_specimen,
)

pytest.importorskip("torch")

from tifem.Sim_managers.config.schema import SimConfig

C = 0.75
E_ISO = 70.0e9
MID = {"t0n": 45.0e6, "t0t": 45.0e6, "GIc": 200.0, "GIIc": 200.0, "eta_shape": 0.99}
_VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _ti_voigt(E1=150.0e9, E2=20.0e9, nu12=0.3, nu23=0.4, G12=5.0e9):
    """Pattern-1 Voigt stiffness of the TI phase (fibre along material axis 1)."""
    G23 = E2 / (2.0 * (1.0 + nu23))
    S = np.zeros((6, 6))
    S[0, 0] = 1.0 / E1
    S[1, 1] = S[2, 2] = 1.0 / E2
    S[0, 1] = S[1, 0] = S[0, 2] = S[2, 0] = -nu12 / E1
    S[1, 2] = S[2, 1] = -nu23 / E2
    # Engineering-shear compliance; its inverse has the tensor components C_ijkl as entries,
    # which is the Pattern-1 (tensorial, no shear doubling) matrix.
    S[3, 3] = 1.0 / G12  # 12
    S[4, 4] = 1.0 / G12  # 13
    S[5, 5] = 1.0 / G23  # 23
    return np.linalg.inv(S)


def _iso_voigt(E, nu):
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    C6 = np.zeros((6, 6))
    C6[:3, :3] = lam
    C6[np.arange(3), np.arange(3)] = lam + 2 * mu
    C6[3, 3] = C6[4, 4] = C6[5, 5] = mu
    return C6


def _c4(C6):
    C4 = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(_VOIGT):
        for b, (k, l) in enumerate(_VOIGT):
            for p, q in {(i, j), (j, i)}:
                for r, s in {(k, l), (l, k)}:
                    C4[p, q, r, s] = C6[a, b]
    return C4


def _rotated(C6, R):
    """Global-frame 4-tensor, written out as four index loops (no shared helper)."""
    C = _c4(C6)
    out = np.zeros((3, 3, 3, 3))
    for i, j, k, l in np.ndindex(3, 3, 3, 3):
        acc = 0.0
        for a, b, c, d in np.ndindex(3, 3, 3, 3):
            acc += R[i, a] * R[j, b] * R[k, c] * R[l, d] * C[a, b, c, d]
        out[i, j, k, l] = acc
    return out


def _rz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _euler_xyz(ax, ay, az):
    """``R = Rz Ry Rx`` (extrinsic x-y-z), built here from the elementary rotations."""
    cx, sx, cy, sy = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    return _rz(az) @ Ry @ Rx


def _aniso_card(deck, phase, C6, orientation=None):
    card = next(c for c in deck["materials"] if c["id"] == phase)
    card["Elastic"] = {"model": "anisotropic", "C_voigt": C6.tolist(), "rho": 1000.0}
    if orientation is not None:
        card["orientation"] = {"palette": [orientation]}
    return deck


def _manager(cfg):
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**cfg))


def _steps(out_dir):
    for step in sorted(glob.glob(str(Path(out_dir) / "step_*"))):
        yield {p.stem: np.load(p) for p in Path(step).glob("*.npy")}


def _stress_tensor_from_voigt(eps_v):
    eps = np.zeros((*eps_v.shape[:-1], 3, 3))
    for a, (i, j) in enumerate(_VOIGT):
        eps[..., i, j] = eps[..., j, i] = eps_v[..., a]
    return eps


def _sigma_voigt(C4, eps_v):
    sig = np.einsum("ijkl,...kl->...ij", C4, _stress_tensor_from_voigt(eps_v))
    return np.stack([sig[..., i, j] for i, j in _VOIGT], axis=-1)


def test_rotated_ti_laminate_matches_the_numpy_oracle(tmp_path, fresh_taichi_cpu_runtime_per_test):
    """A general rotation of the TI phase: pure and cut elements against the host references.

    One step from rest into softening on a 4-element column (phase 0 TI rotated by extrinsic
    Euler angles (0.3, 0.5, 0.7), phase 1 isotropic, element 1 cut at c = 0.75). The rotated
    phase couples normal and shear strains, so every Gauss point carries a general strain.
    Pure TI elements: ``sigma = C_global : eps`` at each Gauss point. Cut element: the host
    oracle ``ticonstit.CompositeLocalCZM.solve_local_czm`` at the Gauss-point strain with the
    stiffnesses built in this test.
    """
    from ticonstit.CohesiveChen2021 import resolve_chen2021_params
    from ticonstit.CompositeLocalCZM import solve_local_czm

    angles = (0.3, 0.5, 0.7)
    R = _euler_xyz(*angles)
    C0 = _rotated(_ti_voigt(), R)
    C1 = _c4(_iso_voigt(E_ISO, 0.25))
    write_specimen(tmp_path, column_labels(4, 1.0 + C))
    cfg = composite_deck(
        tmp_path,
        nu=0.25,
        moduli={0: 100.0e9, 1: E_ISO},
        dirichlet=uniaxial_strain_bcs(3.0e-6),
        output_fields=("displacement", "stress", "interface_z"),
    )
    euler = dict(zip(("ax", "ay", "az"), angles, strict=True))
    _aniso_card(cfg, 0, _ti_voigt(), {"input_form": "euler_xyz", **euler})
    manager = _manager(cfg)
    manager.run()
    stress = manager.Stress.to_numpy()
    strain = manager.Strain.to_numpy()
    (pair,) = manager.strategy._mech_op.composite_integrators

    # Pure elements: element 0 is TI, elements 2 and 3 isotropic.
    scale = np.abs(stress).max()
    np.testing.assert_allclose(_sigma_voigt(C0, strain[0]), stress[0], rtol=0, atol=1e-12 * scale)
    for e in (2, 3):
        np.testing.assert_allclose(
            _sigma_voigt(C1, strain[e]), stress[e], rtol=0, atol=1e-12 * scale
        )
    # The rotation couples the axial load into shear: the TI element's shear stress is not small.
    assert np.abs(stress[0][:, 3:]).max() > 1e-3 * np.abs(stress[0][:, 0]).max()

    # Cut element against the oracle (plus phase 0, minus phase 1, z_n = 0).
    b = pair.binding
    assert (b.plus_phase, b.minus_phase) == (0, 1)
    params = resolve_chen2021_params({**WEAK, "eta": WEAK["eta_shape"]})
    z_out = pair.interface_outputs()["interface_z"][0]
    assert z_out.max() > 0.1, z_out  # the step lands on the softening branch
    for gp in range(8):
        eps = _stress_tensor_from_voigt(strain[1, gp])
        ref = solve_local_czm(
            eps,
            C0,
            C1,
            float(b.c_plus[0]),
            1.0 - float(b.c_plus[0]),
            float(b.a_gamma[0]),
            b.normal[0],
            0.0,
            params,
            return_tangent=False,
        )
        assert ref.converged
        ref_v = np.array([ref.stress_bar[i, j] for i, j in _VOIGT])
        np.testing.assert_allclose(stress[1, gp], ref_v, rtol=0, atol=1e-9 * WEAK["t0n"])
        assert z_out[gp] == pytest.approx(ref.z, abs=1e-9)


def _zero_ninety(tmp_path, n_steps, table, phases=(0, 1), extra=None):
    """Column with phase 0 TI at 0 deg (fibre x), phase 1 TI at 90 deg about z (fibre y)."""
    cfg = composite_deck(
        tmp_path,
        phases=phases,
        moduli={0: 100.0e9, 1: 100.0e9, 2: E_ISO},
        nu=0.25,
        dirichlet=uniaxial_strain_bcs({"type": "tabular", "table": table}),
        n_steps=n_steps,
        output_fields=("displacement", "stress", "interface_z"),
    )
    _aniso_card(cfg, 0, _ti_voigt())
    _aniso_card(
        cfg, 1, _ti_voigt(), {"input_form": "axis_angle", "axis": [0, 0, 1], "angle": np.pi / 2}
    )
    if extra:
        extra(cfg)
    return cfg


def test_zero_ninety_patch_follows_the_series_laminate(tmp_path, fresh_taichi_cpu_runtime_per_test):
    """0/90 plies under uniaxial strain along x: exact series laminate with rotated moduli.

    The 90-degree ply has its fibre along global y (``R`` maps material axis 1 to global y), so
    its axial modulus is ``C_xxxx = C^mat_2222`` and its lateral stress ``sigma_yy =
    C^mat_1122 eps_xx``; the 0-degree ply has ``C^mat_1111`` and ``C^mat_2211``. Elastic, below
    the strength: ``U = sigma (Phi + 1/K)``.
    """
    C6 = _ti_voigt()
    C0 = _rotated(C6, np.eye(3))
    C90 = _rotated(C6, _rz(np.pi / 2))
    assert C90[0, 0, 0, 0] == pytest.approx(C6[1, 1], rel=1e-14)  # fibre now along y
    assert C90[1, 1, 1, 1] == pytest.approx(C6[0, 0], rel=1e-14)
    write_specimen(tmp_path, column_labels(6, 2.0 + C))
    U = 1.0e-6
    _manager(_zero_ninety(tmp_path, 1, [[0.0, 0.0], [1.0, U]])).run()
    (fields,) = list(_steps(tmp_path / "out"))
    M0, M90 = C0[0, 0, 0, 0], C90[0, 0, 0, 0]
    Phi = H * (2 / M0 + C / M0 + (1 - C) / M90 + 3 / M90)
    K = WEAK["t0n"] ** 2 / (2 * (1 - WEAK["eta_shape"]) * WEAK["GIc"])
    sigma = U / (Phi + 1 / K)
    assert sigma < WEAK["t0n"]
    stress = fields["stress"]
    np.testing.assert_allclose(stress[..., 0], sigma, rtol=1e-10)
    # Lateral stress of each ply from its own rotated stiffness and strain.
    np.testing.assert_allclose(stress[:2, :, 1], C0[1, 1, 0, 0] * sigma / M0, rtol=1e-10)
    np.testing.assert_allclose(stress[3:, :, 1], C90[1, 1, 0, 0] * sigma / M90, rtol=1e-10)
    np.testing.assert_allclose(stress[[0, 1, 3, 4, 5]][..., 3:], 0.0, atol=1e-9 * sigma)


def test_identity_anisotropic_isotropic_constants_reproduce_the_isotropic_run(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """Both phases as anisotropic cards with isotropic constants and the identity rotation.

    Mode II into softening, so the shear stiffness of the pure elements carries the load (the
    Pattern-1 ``get_Lmat`` of an anisotropic law would halve it). Equal to the isotropic run
    to round-off.
    """
    import shutil

    nu = 0.25
    moduli = {0: 100.0e9, 1: 40.0e9}
    write_specimen(tmp_path, column_labels(6, 2.0 + C))
    table = [[0.0, 0.0], [1.0, 9.0e-6]]
    names = ("displacement", "stress", "interface_z", "interface_s")
    runs = {}
    for name in ("isotropic", "anisotropic"):
        cfg = composite_deck(
            tmp_path,
            nu=nu,
            moduli=moduli,
            dirichlet=simple_shear_bcs({"type": "tabular", "table": table}),
            n_steps=8,
            rtol=1.0e-12,
            output_fields=names,
        )
        if name == "anisotropic":
            identity = {"input_form": "axis_angle", "axis": [1, 2, 3], "angle": 0.0}
            for phase in (0, 1):
                _aniso_card(cfg, phase, _iso_voigt(moduli[phase], nu), identity)
        _manager(cfg).run()
        runs[name] = list(_steps(tmp_path / "out"))
        shutil.rmtree(tmp_path / "out")
    iso, ani = runs["isotropic"], runs["anisotropic"]
    assert max(float(s["interface_z"].max()) for s in iso) > 0.5
    for a, b in zip(ani, iso, strict=True):
        for key in names:
            scale = np.abs(b[key]).max() or 1.0
            np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-11 * scale, err_msg=key)


def test_two_orientations_and_two_pair_laws(tmp_path, fresh_taichi_cpu_runtime_per_test):
    """0/90 plies plus an isotropic phase, each interface with its own Chen card.

    Phases 0 (TI, 0 deg) | 1 (TI, 90 deg) | 2 (isotropic) along x; pair (0, 1) has the weak card,
    pair (1, 2) the stronger one. Elastic prefix with both rotated moduli and both interface
    stiffnesses, peak at the weak card's strength, dissipation its ``Gc``, the other plane
    intact (see test_composite_boxel_route.py for the series argument).
    """
    labels = column_labels(6, 2.0 + C)
    labels[18:] = 2
    write_specimen(tmp_path, labels)
    C6 = _ti_voigt()
    M0, M90 = C6[0, 0], _rotated(C6, _rz(np.pi / 2))[0, 0, 0, 0]
    M2 = _c4(_iso_voigt(E_ISO, 0.25))[0, 0, 0, 0]
    Phi = H * (2 / M0 + C / M0 + (1 - C) / M90 + 1 / M90 + 0.5 / M90 + 0.5 / M2 + 1 / M2)

    def law(card):
        K = card["t0n"] ** 2 / (2 * (1 - card["eta_shape"]) * card["GIc"])
        return K, card["t0n"] / K, 2 * card["GIc"] / card["t0n"]

    K_w, s0, sc = law(WEAK)
    K_m = law(MID)[0]
    t0, G = WEAK["t0n"], WEAK["GIc"]
    U_peak = t0 * (Phi + 1 / K_m) + s0
    table = [[0.0, 0.0], [0.4, U_peak], [0.8, sc], [1.0, 1.1 * sc]]

    def cards(cfg):
        cfg["composite_boxel"]["interface"] = [dict(WEAK, pair=[0, 1]), dict(MID, pair=[2, 1])]

    cfg = _zero_ninety(tmp_path, 20, table, phases=(0, 1, 2), extra=cards)
    manager = _manager(cfg)
    manager.run()
    integrators = {i.binding.region: i for i in manager.strategy._mech_op.composite_integrators}
    assert integrators[4].params.t0n == WEAK["t0n"] and integrators[7].params.t0n == MID["t0n"]

    U, sigma, z_weak, z_mid = [0.0], [0.0], [], []
    for fields in _steps(tmp_path / "out"):
        U.append(float(fields["displacement"][:, 0].max()))
        sigma.append(float(fields["stress"][0, :, 0].mean()))
        z_weak.append(fields["interface_z"][2])
        z_mid.append(fields["interface_z"][4])
    U, sigma = np.asarray(U), np.asarray(sigma)
    np.testing.assert_allclose(sigma[1:5], U[1:5] / (Phi + 1 / K_w + 1 / K_m), rtol=1e-9)
    assert int(np.argmax(sigma)) == 8
    assert sigma.max() == pytest.approx(t0, rel=1e-9)
    assert max(float(z.max()) for z in z_mid) == 0.0
    assert float(z_weak[-1].min()) == pytest.approx(1.0, abs=1e-12)
    work = float(np.sum(0.5 * (sigma[1:] + sigma[:-1]) * np.diff(U)))
    assert work == pytest.approx(G, rel=1.0e-9), (work, G)
