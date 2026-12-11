"""Chen-2021 interface damage stays irreversible on unloading through ``UnifiedSimManager``.

The deck is an x-laminate of ``N = 6`` voxels: phase 0 (``E0``) fills ``x < 2.75 h``, phase 1
(``E1``) the rest, so voxel 2 is a pair boxel with phase-0 fraction ``f = 0.75`` cut by one
plane of normal ``e_x`` (area density ``a = 1/h``). Poisson's ratio is 0 and every strain
component except ``eps_xx`` is prescribed 0, so each layer is in uniaxial strain with
modulus ``E_j`` and the stress ``sigma = sigma_xx`` is uniform along ``x``.

Closed form. The pair boxel carries the strain ``f sigma/E0 + (1 - f) sigma/E1 + s/h`` with
``s`` the normal opening of the plane, so the mean strain ``eps`` obeys

    N eps = sigma S + s / h,        S = sum_j 1/E_j  (the pair boxel enters as f/E0 + (1-f)/E1).

The interface law (``ticonstit.CohesiveChen2021``, normal opening only) is
``sigma = (1 - z) K s`` with ``z = max(z_n, zhat)``, ``zhat = (q - 1) / (eta q)`` for
``q = s / s0 > 1`` (0 otherwise), ``K = t0^2 / (2 (1 - eta) GIc)`` and ``s0 = t0 / K``.

* Loading (``z = zhat``, ``q > 1``): ``sigma = t0 (q (1 - 1/eta) + 1/eta)``, so
  ``N eps = t0 S / eta + q (t0 S (1 - 1/eta) + s0 / h)``, linear in ``q``. The coefficient of
  ``q`` is positive for this deck (no snap-back), so the softening branch is unique.
* Unloading from the largest damage ``z_max``: ``z`` stays ``z_max`` and the response is
  secant, ``sigma = N eps / (S + 1 / (h (1 - z_max) K))``.

A healing interface instead follows the loading relation on the way down (elastic once
``q < 1``), which is several times stiffer than the secant line.

The mean strain of each step is read back from the solution, so the closed form needs no
assumption about how the tabular schedule maps steps to time. ``solver.fft`` uses the
rotated scheme with the native Nyquist convention: on this even grid the default convention
pins the ``(N/2, 0, 0)`` mode and solves a different, documented problem (see
``tests/integration/wiring/test_nyquist_native_laminate.py``).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nw_capabilities.experimental import ExperimentalOptionWarning
from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager

h5py = pytest.importorskip("h5py")

N = 6
CUT = 2.75
H = 1.0e-3
BLOCK = 4
E0, E1 = 100.0e9, 40.0e9
T0, GC, ETA = 30.0e6, 100.0, 0.99
EPS_MAX = 9.0e-4
N_STEPS = 6
VOIGT = ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")
INTERFACE = {
    "t0n": T0,
    "t0t": T0,
    "GIc": GC,
    "GIIc": GC,
    "eta_shape": ETA,
    "residual": "nonlinear",
}


def _write_laminate(directory: Path) -> dict[str, Any]:
    """Fine labels and the 0|1 pair-closure file of the cut laminate; returns the micro block."""
    from tiprpo.pre.microstructure.composite_boxel_mesh import composite_boxel_geometry

    directory.mkdir(parents=True, exist_ok=True)
    labels = np.ones((N * BLOCK, BLOCK, BLOCK), np.int32)
    labels[: round(CUT * BLOCK)] = 0
    np.savez(directory / "labels.npz", phases=labels)
    geom = composite_boxel_geometry(labels, BLOCK, H)
    vf = geom.grid("phase_fractions")[..., 0]
    normal = geom.grid("normal")
    combimat = np.zeros(vf.shape, np.uint8)
    combimat[vf > 1 - 0.5 / BLOCK] = 1
    combimat[(vf > 1e-6) & (vf < 1 - 1e-6)] = 2
    with h5py.File(directory / "combo_0_to_1.h5", "w") as handle:
        group = handle.create_group("combi")
        group["vol_frac"] = vf.transpose(2, 1, 0)
        group["normal"] = normal.transpose(2, 1, 0, 3)
        group["normal_classic"] = normal.transpose(2, 1, 0, 3)
        group["combimat"] = combimat.transpose(2, 1, 0)
    return {
        "type": "composite_boxel_bundle",
        "params": {
            "phase_ids": [0, 1, 2, 3],
            "fine_phase_labels": {
                "path": str(directory / "labels.npz"),
                "dataset": "phases",
                "axis_order": "xyz",
            },
            "block_shape": [BLOCK] * 3,
            "pair_results": [
                {"plus_phase": 0, "minus_phase": 1, "path": str(directory / "combo_0_to_1.h5")}
            ],
        },
    }


def _deck(tmp_path: Path, *, bulk_damage: bool) -> dict[str, Any]:
    """Load to ``EPS_MAX`` in three steps, then unload to ``EPS_MAX / 4`` in three steps."""
    moduli = (E0, E1, 50.0e9, 60.0e9)
    materials = []
    for i, modulus in enumerate(moduli):
        material: dict[str, Any] = {
            "id": i,
            "type": "Elastic",
            "Elastic": {"E": modulus, "nu": 0.0, "rho": 1.0},
        }
        if bulk_damage:
            # A bulk toughness far above the stored energy keeps the bulk damage at 0 (AT1
            # threshold), so the interface state must match the run without bulk damage.
            material["PF_model"] = {
                "pf_type": "modal_amor",
                "mechanical_degradation": "modal_amor",
                "combo_scalar_fallback": True,
                "params": {
                    "model": "canonical",
                    "Gc": 1.0e12,
                    "ell": H,
                    # the quadratic AT1 law the bulk-damage closure requires
                    "xi": 1.0,
                    "a1": 2.0,
                    "a2": -0.5,
                    "kappa": 1e-4,
                },
            }
        materials.append(material)
    table = [[0.0, 0.0], [0.5, EPS_MAX], [1.0, 0.25 * EPS_MAX]]
    deck: dict[str, Any] = {
        "name": "local_czm_unloading",
        "allow_experimental": True,
        "grid": {"dims": [N, 1, 1], "spacing": H},
        "physics": {"mechanics": {"formulation": "small_strain"}},
        "materials": materials,
        "microstructure": _write_laminate(tmp_path / "laminate"),
        "loading": {
            "control": "strain",
            "components": [
                {
                    "field": f,
                    "value": {"type": "tabular", "table": table} if f == "eps_xx" else 0.0,
                }
                for f in VOIGT
            ],
        },
        "solver": {
            "time": {"total": 1.0, "n_steps": N_STEPS, "dt": 1.0 / N_STEPS},
            "fft": {"backend": "pytorch", "mechanical_scheme": "rotated", "nyquist": "native"},
            "mechanical": {
                "type": "implicit_stag",
                "linear_solver": "cg",
                "rtol": 1e-12,
                "maxiter": 400,
            },
        },
        "composite_boxel": {"interface": dict(INTERFACE)},
        "output": {"directory": str(tmp_path / "out"), "format": "npz", "fields": ["stress"]},
    }
    if bulk_damage:
        deck["physics"]["damage"] = {
            "enabled": True,
            "model": "phase_field",
            "coupling": "staggered",
        }
        deck["solver"]["damage"] = {"phi_solver": {"type": "fista"}}
        deck["composite_boxel"]["interface"]["bulk_coupling"] = "constituent_degradation"
        deck["composite_boxel"]["bulk_pf"] = {"drive": "amor"}
    return deck


def _run(tmp_path: Path, *, bulk_damage: bool) -> dict[str, np.ndarray]:
    """Per accepted step: mean ``eps_xx``, mean ``sigma_xx``, interface ``z`` and ``z_accepted``."""
    manager = UnifiedSimManager(
        config=SimConfig.model_validate(_deck(tmp_path, bulk_damage=bulk_damage))
    )
    bridge = manager._bridge
    (domain,) = bridge.local_czm_domains()
    local = domain.local_czm
    a_gamma = float(np.asarray(local.a_gamma.to_numpy())[0])
    assert a_gamma == pytest.approx(1.0 / H, rel=1e-12)
    rows: dict[str, list[float]] = {"eps": [], "sigma": [], "z": [], "z_accepted": []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalOptionWarning)
        for _result in manager.strategy.execute():
            strain = np.asarray(bridge.sim_data.strain.to_numpy(), dtype=np.float64)
            stress = np.asarray(bridge.sim_data.stress.to_numpy(), dtype=np.float64)
            rows["eps"].append(float(strain[..., 0, 0].mean()))
            rows["sigma"].append(float(stress[..., 0, 0].mean()))
            rows["z"].append(float(np.asarray(local.z.to_numpy())[0]))
            rows["z_accepted"].append(float(np.asarray(local.z_accepted.to_numpy())[0]))
    return {key: np.asarray(values) for key, values in rows.items()}


def _compliance_sum() -> float:
    f = CUT - np.floor(CUT)
    inverse = np.where(np.arange(N) < np.floor(CUT), 1.0 / E0, 1.0 / E1)
    inverse[int(np.floor(CUT))] = f / E0 + (1.0 - f) / E1
    return float(inverse.sum())


def _closed_form(eps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Irreversible response ``(sigma, z)`` along the mean-strain path ``eps``."""
    K = T0**2 / (2.0 * (1.0 - ETA) * GC)
    s0 = T0 / K
    S = _compliance_sum()
    sigma = np.empty_like(eps)
    z = np.empty_like(eps)
    z_max = 0.0
    for i, e in enumerate(eps):
        # Secant (also the intact elastic line while z_max = 0).
        sig = N * e / (S + 1.0 / (H * (1.0 - z_max) * K))
        q = sig / ((1.0 - z_max) * K * s0)
        if q > 1.0 and (q - 1.0) / (ETA * q) > z_max:
            q = (N * e - T0 * S / ETA) / (T0 * S * (1.0 - 1.0 / ETA) + s0 / H)
            z_max = (q - 1.0) / (ETA * q)
            sig = T0 * (q * (1.0 - 1.0 / ETA) + 1.0 / ETA)
        sigma[i] = sig
        z[i] = z_max
    return sigma, z


def _assert_irreversible(rows: dict[str, np.ndarray]) -> None:
    eps = rows["eps"]
    peak = int(np.argmax(eps))
    assert peak == 2 and np.all(np.diff(eps[peak:]) < 0.0), eps
    assert rows["z"][peak] > 0.95, "the deck must damage the interface past the peak"
    # Interface damage never decreases, and the accepted value tracks the step's solution.
    assert np.all(np.diff(rows["z"]) >= 0.0), rows["z"]
    np.testing.assert_array_equal(rows["z_accepted"], rows["z"])
    sigma_cf, z_cf = _closed_form(eps)
    np.testing.assert_allclose(rows["z"], z_cf, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(rows["sigma"], sigma_cf, rtol=1e-7)
    # Unloading is secant: sigma / eps is the same on every unloading step.
    secant = rows["sigma"][peak:] / eps[peak:]
    np.testing.assert_allclose(secant, secant[0], rtol=1e-7)


def test_interface_damage_is_irreversible_without_bulk_damage(tmp_path: Path) -> None:
    _assert_irreversible(_run(tmp_path, bulk_damage=False))


def test_bulk_damage_route_gives_the_same_interface_state(tmp_path: Path) -> None:
    without = _run(tmp_path / "plain", bulk_damage=False)
    with_bulk = _run(tmp_path / "bulk", bulk_damage=True)
    _assert_irreversible(with_bulk)
    np.testing.assert_allclose(with_bulk["z"], without["z"], rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(with_bulk["sigma"], without["sigma"], rtol=1e-7)
