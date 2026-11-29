"""Demo 3 — single-crystal orientation dependence (crystal-plasticity point model).

Feature highlighted:  the FCC crystal-plasticity *point model*
:class:`ticonstit.bricks.CrystalPlasticityBrick` (cycle 2, phase 3).

Twelve {111}⟨110⟩ slip systems, resolved shear τ_s = σ:(mₛ⊗nₛ), a rate-dependent
power-law slip rate γ̇_s, and an implicit Newton solve for the 12 slip increments
per step (with interaction-matrix hardening).  The model is small-strain,
symmetric-Schmid, backstress-free (Phase-3 contract x_s ≡ 0), and — unlike the
Taichi bricks in demos 1-2 — **pure host NumPy** with no Taichi kernels: a single
material point, exactly what a material-point driver or a Gauss-point loop
would call.

The same isochoric uniaxial-strain path is imposed on several crystal
orientations (a crystal→sample rotation ``R`` rotates every mₛ/nₛ at
construction).  Because slip only activates once the *resolved* shear on some
system reaches its CRSS, the macroscopic flow stress depends strongly on
orientation — the hallmark of single-crystal plasticity.

Run:
    uv run python examples/constit/03_single_crystal_orientation.py
"""

# from __future__ import annotations
# %%
import numpy as np

from ticonstit.bricks import (
    FCC_SLIP_SYSTEMS,
    CrystalParams,
    CrystalPlasticityBrick,
    SlipSystem,
)

_E, _NU = 200.0e3, 0.3  # steel-like, MPa
_G0 = 100.0  # slip-system CRSS [MPa]


def bunge_rotation(phi1: float, Phi: float, phi2: float) -> np.ndarray:
    """Bunge ZXZ Euler-angle crystal→sample rotation matrix (degrees in)."""
    p1, P, p2 = np.deg2rad([phi1, Phi, phi2])
    c1, s1, c, s, c2, s2 = (np.cos(p1), np.sin(p1), np.cos(P), np.sin(P), np.cos(p2), np.sin(p2))
    return np.array(
        [
            [c1 * c2 - s1 * s2 * c, s1 * c2 + c1 * s2 * c, s2 * s],
            [-c1 * s2 - s1 * c2 * c, -s1 * s2 + c1 * c2 * c, c2 * s],
            [s1 * s, -c1 * s, c],
        ]
    )


def flow_stress(R: np.ndarray | None, n_steps: int = 25, eps_max: float = 6.0e-3):
    """σ_11 history under an isochoric uniaxial-strain ramp for orientation ``R``."""
    # Rebuild the 12 FCC systems with a readable MPa-scale CRSS (default is the
    # normalized 1.0); geometry is copied, so the default 12×12 interaction
    # matrix still applies.
    systems = [SlipSystem(m=s.m.copy(), n=s.n.copy(), g0=_G0) for s in FCC_SLIP_SYSTEMS]
    params = CrystalParams(E=_E, nu=_NU, gdot0=1.0e-3, n=10.0)
    brick = CrystalPlasticityBrick(systems, params, R=R)

    # Isochoric uniaxial strain: Δε_11 = +d, Δε_22 = Δε_33 = -d/2 (trace-free), so
    # σ_11 is deviatoric and the confined-triaxial dilution of a pure ε_11 path
    # is removed — orientation contrast is not washed out.
    d = eps_max / n_steps
    deps = np.array([d, -0.5 * d, -0.5 * d, 0.0, 0.0, 0.0])

    state = brick.initial_state()
    hist = []
    for _ in range(n_steps):
        sigma, state = brick.integrate(state, deps, dt=1.0)
        assert state["newton_converged"], "slip-increment Newton did not converge"
        hist.append(sigma[0])
    return np.array(hist)


def main() -> None:
    # Three orientations with the tensile (sample-x) axis pointing along distinct
    # crystal directions. (Rotations *about* the loading axis leave the flow
    # stress unchanged, so the Euler triples below deliberately tilt it.)
    orientations = {
        "cube [001] (R=I)": None,
        "phi=(0, 35.26, 45)": bunge_rotation(0.0, 35.26, 45.0),
        "phi=(45, 35.26, 0)": bunge_rotation(45.0, 35.26, 0.0),
    }

    finals = {}
    print(f"{'orientation':>20} | {'sig_11 @ eps=0.6% [MPa]':>24}")
    print("-" * 48)
    for name, R in orientations.items():
        hist = flow_stress(R)
        finals[name] = hist[-1]
        print(f"{name:>20} | {hist[-1]:24.2f}")

    lo, hi = min(finals.values()), max(finals.values())
    contrast = (hi - lo) / hi
    print(
        f"\nOrientation flow-stress contrast at eps_11=0.6%: "
        f"{contrast:.1%}  (min {lo:.1f} MPa → max {hi:.1f} MPa)"
    )
    print(
        "A single isotropic-elastic + isotropic-J2 material would show 0% "
        "contrast; the spread is pure crystallographic (slip-system) anisotropy."
    )
    assert contrast > 0.05, "expected a clear orientation dependence"


if __name__ == "__main__":
    main()

# %%
