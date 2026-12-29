"""Delamination between two touching plies of the same material: the alternating-label deck.

Two plies with the same stiffness and orientation are written with two phase ids (0 and 1)
whose material cards are identical, so the boundary between them is a pair element and carries
the interface card of pair (0, 1). This works with geometry format version 1 and needs no
route change: it is the workaround available before body labels.

Specimen: a 6 x 1 x 1 column of 1 mm HEX8 elements along x, "ply A" (phase 0) up to
x = 2.75 mm and "ply B" (phase 1) beyond, both E = 70 GPa, nu = 0. Element 2 is cut at
c = 0.75 by a plane normal to x. With the same modulus on both sides the closed form is the
bulk and the interface in series, independent of ``c``:

    U = sigma Phi + s_n,   Phi = 6 h / M,   M = E (1 - nu) / ((1 + nu) (1 - 2 nu)).

The frictionless Chen law peaks at ``sigma = t0`` when ``s_n = s0`` (``U_p = t0 Phi + s0``) and
dissipates ``Gc`` per unit area of the cut plane at full separation.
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
    uniaxial_strain_bcs,
    write_specimen,
)

pytest.importorskip("torch")

from tifem.Sim_managers.config.schema import SimConfig

C = 0.75
E_PLY = 70.0e9
SAME = {0: E_PLY, 1: E_PLY}


def _law(t0, G, eta):
    K = t0**2 / (2.0 * (1.0 - eta) * G)
    return K, t0 / K, 2.0 * G / t0


def _manager(cfg):
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**cfg))


def _steps(out_dir):
    for step in sorted(glob.glob(str(Path(out_dir) / "step_*"))):
        yield {p.stem: np.load(p) for p in Path(step).glob("*.npy")}


def _series_step(U, z_n, Phi, t0, G, eta):
    """(traction, separation, z) of the series closed form at end displacement ``U >= 0``."""
    K, s0, sc = _law(t0, G, eta)
    sig = U / (Phi + 1.0 / ((1.0 - z_n) * K))
    s = sig / ((1.0 - z_n) * K)
    q = s / s0
    zhat = 0.0 if q <= 1.0 else min(1.0, (q - 1.0) / (eta * q))
    if zhat <= z_n:
        return sig, s, z_n
    s = (U - Phi * t0 * sc / (sc - s0)) / (1.0 - Phi * t0 / (sc - s0))
    q = s / s0
    z = min(1.0, (q - 1.0) / (eta * q))
    return t0 * (sc - s) / (sc - s0), s, z


def test_identical_cards_validate_and_bind_one_pair_with_equal_stiffness(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """Two phase ids with the same card pass validation; the pair sees the same C on both sides."""
    from tifem.Sim_managers.allocation.composite_boxel_geometry import composite_pair_bindings

    write_specimen(tmp_path, column_labels(6, 2.0 + C))
    cfg = SimConfig(**composite_deck(tmp_path, moduli=SAME, dirichlet=uniaxial_strain_bcs(0.0)))
    (binding,) = composite_pair_bindings(cfg)
    assert (binding.plus_phase, binding.minus_phase) == (0, 1)
    np.testing.assert_array_equal(binding.C_plus, binding.C_minus)
    manager = _manager(cfg.model_dump())
    manager.run()
    (pair,) = manager.strategy._mech_op.composite_integrators
    assert pair.binding.region == 4


def test_mode_one_path_peaks_at_the_card_strength_and_follows_the_series_form(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """Load to the peak (a step end), into softening, unload, reload past the maximum."""
    write_specimen(tmp_path, column_labels(6, 2.0 + C))
    t0, G, eta = WEAK["t0n"], WEAK["GIc"], WEAK["eta_shape"]
    _K, s0, _sc = _law(t0, G, eta)
    Phi = 6.0 * H / E_PLY
    U_peak = t0 * Phi + s0
    table = [[0.0, 0.0], [0.25, U_peak], [0.5, 2.0 * U_peak], [0.75, U_peak], [1.0, 2.4 * U_peak]]
    cfg = composite_deck(
        tmp_path,
        moduli=SAME,
        dirichlet=uniaxial_strain_bcs({"type": "tabular", "table": table}),
        n_steps=20,
        output_fields=("displacement", "stress", "interface_z", "interface_s"),
    )
    _manager(cfg).run()
    z_n, worst, peak, softened, unloaded = 0.0, 0.0, 0.0, 0, 0
    for fields in _steps(tmp_path / "out"):
        U = float(fields["displacement"][:, 0].max())
        sig, s, z = _series_step(U, z_n, Phi, t0, G, eta)
        stress = fields["stress"][..., 0]
        worst = max(worst, np.abs(stress - sig).max() / t0)
        peak = max(peak, float(stress.max()))
        np.testing.assert_allclose(fields["interface_z"][2], z, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(fields["interface_s"][2, :, 0], s, rtol=1e-10)
        softened += int(z > z_n)
        unloaded += int(z == z_n and z_n > 0.0)
        z_n = z
    assert softened >= 3 and unloaded >= 3, (softened, unloaded)
    # The peak is reached at a step end, so the largest stress is the card strength.
    assert peak == pytest.approx(t0, rel=1.0e-9), (peak, t0)
    assert worst < 1.0e-9, worst


def test_dissipation_at_full_separation_equals_the_fracture_energy(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """Mode I to z = 1: the external work per unit cross-section equals ``Gc``.

    The response is piecewise linear in ``U`` with kinks at ``U_p`` and ``U = sc``, both step
    ends, so the trapezoidal sum is exact up to the solves (1e-10 t0 per step).
    """
    write_specimen(tmp_path, column_labels(6, 2.0 + C))
    t0, G, eta = WEAK["t0n"], WEAK["GIc"], WEAK["eta_shape"]
    _K, s0, sc = _law(t0, G, eta)
    Phi = 6.0 * H / E_PLY
    table = [[0.0, 0.0], [0.25, t0 * Phi + s0], [0.75, sc], [1.0, 8.0e-6]]
    cfg = composite_deck(
        tmp_path,
        moduli=SAME,
        dirichlet=uniaxial_strain_bcs({"type": "tabular", "table": table}),
        n_steps=20,
        output_fields=("displacement", "stress", "interface_z"),
    )
    _manager(cfg).run()
    U, sigma, z = [0.0], [0.0], []
    for fields in _steps(tmp_path / "out"):
        U.append(float(fields["displacement"][:, 0].max()))
        sigma.append(float(fields["stress"][5, :, 0].mean()))
        z.append(float(fields["interface_z"][2].min()))
    U, sigma = np.asarray(U), np.asarray(sigma)
    assert z[-1] == pytest.approx(1.0, abs=1e-12), z
    assert abs(sigma[-1]) < 1.0e-9 * t0, sigma[-1]
    assert float(sigma.max()) == pytest.approx(t0, rel=1.0e-9)
    work = float(np.sum(0.5 * (sigma[1:] + sigma[:-1]) * np.diff(U)))
    assert work == pytest.approx(G, rel=1.0e-9), (work, G)


def test_identical_anisotropic_plies_follow_the_series_form(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """Two 90-degree TI plies (fibre along y) with identical anisotropic cards and orientation.

    Under uniaxial strain along x the bulk modulus in the series form is the global
    ``C_xxxx = C^mat_2222`` (the transverse modulus), and the cut element still peaks at ``t0``.
    """
    E1, E2, nu12, nu23, G12 = 150.0e9, 20.0e9, 0.3, 0.4, 5.0e9
    S = np.zeros((6, 6))
    S[0, 0], S[1, 1], S[2, 2] = 1 / E1, 1 / E2, 1 / E2
    S[0, 1] = S[1, 0] = S[0, 2] = S[2, 0] = -nu12 / E1
    S[1, 2] = S[2, 1] = -nu23 / E2
    S[3, 3] = S[4, 4] = 1 / G12
    S[5, 5] = 2 * (1 + nu23) / E2
    C6 = np.linalg.inv(S)  # Pattern-1, fibre along material axis 1
    write_specimen(tmp_path, column_labels(6, 2.0 + C))
    # The transverse modulus makes the bulk compliant enough that WEAK would snap back
    # (Phi > (sc - s0) / t0); a tougher card keeps the softening branch displacement-stable.
    card = {**WEAK, "GIc": 300.0, "GIIc": 300.0}
    t0, G, eta = card["t0n"], card["GIc"], card["eta_shape"]
    _K, s0, sc = _law(t0, G, eta)
    Phi = 6.0 * H / C6[1, 1]
    assert Phi < (sc - s0) / t0
    U_peak = t0 * Phi + s0
    table = [[0.0, 0.0], [0.5, U_peak], [1.0, 2.0 * U_peak]]
    cfg = composite_deck(
        tmp_path,
        moduli=SAME,
        interface=card,
        dirichlet=uniaxial_strain_bcs({"type": "tabular", "table": table}),
        n_steps=4,
        output_fields=("displacement", "stress", "interface_z"),
    )
    for card in cfg["materials"]:
        card["Elastic"] = {"model": "anisotropic", "C_voigt": C6.tolist(), "rho": 1000.0}
        card["orientation"] = {
            "palette": [{"input_form": "euler_xyz", "ax": 0.0, "ay": 0.0, "az": float(np.pi / 2)}]
        }
    _manager(cfg).run()
    z_n, peak, worst = 0.0, 0.0, 0.0
    for fields in _steps(tmp_path / "out"):
        U = float(fields["displacement"][:, 0].max())
        sig, _s, z = _series_step(U, z_n, Phi, t0, G, eta)
        stress = fields["stress"][..., 0]
        worst = max(worst, np.abs(stress - sig).max() / t0)
        peak = max(peak, float(stress.max()))
        z_n = z
    assert z_n > 0.0
    assert peak == pytest.approx(t0, rel=1.0e-9), (peak, t0)
    assert worst < 1.0e-9, worst
