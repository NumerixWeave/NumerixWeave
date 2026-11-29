"""Demo 2 — J2 small-strain return map driven by a MechDSL-generated law.

Feature highlighted:  the composable material-point
``@ti.func`` *bricks* in :mod:`ticonstit.bricks.j2_small_strain` and the
per-step *substepping* wrapper in :mod:`ticonstit.bricks.substepping` (cycle 0),
consuming the cycle-2 generated Swift-Voce hardening carrier.

``ticonstit`` builds a behaviour from small reusable "bricks" (an approach also
used by behaviour-generation frameworks such as MFront):
the isotropic-J2 radial return is a chain of pure ``@ti.func`` bricks
(``elastic_predictor`` → ``j2_newton_return`` → ``j2_consistent_tangent``) that
take a *duck-typed* hardening ``law`` — here the generated ``SwiftVoce`` — so the
same return map runs against any registered carrier.  This demo drives a single
Gauss point along a uniaxial-strain tension ramp and prints the stress /
accumulated-plastic-strain history, then shows the substepping brick recovering a
deliberately oversized step.

Run:
    uv run python examples/constit/02_j2_uniaxial_generated_law.py
"""

# NOTE: no ``from __future__ import annotations`` — PEP 563 would stringize the
# ``ti.template()`` kernel annotations and Taichi rejects string type hints.
# %%
import numpy as np
import taichi as ti

from ticonstit.bricks.j2_small_strain import (
    elastic_predictor,
    j2_consistent_tangent,
    j2_newton_return,
)
from ticonstit.bricks.substepping import j2_substepped
from ticonstit.generated.plasticity.swift_voce import SwiftVoce
from ticonstit.MechBase import MechBase

# Steel-like elasticity (Pa) and a rate-independent, isothermal Swift-Voce law.
_E, _NU = 210.0e9, 0.3
_SWIFT = {"sigma0": 250.0e6, "Q_inf": 150.0e6, "b": 12.0, "K": 300.0e6, "n": 0.3}
_MAX_ITER, _TOL, _ARMIJO_ITER, _ARMIJO_ALPHA = 50, 1.0e-4, 10, 0.1


@ti.kernel
def _step(
    C: ti.template(),
    law: ti.template(),
    sig_n: ti.template(),
    d_eps: ti.template(),
    sig_out: ti.template(),
    scal_out: ti.template(),
    mu: ti.f64,
    peeq_n: ti.f64,
):
    """One strain increment: predictor → radial-return Newton (single Gauss pt)."""
    sig_tr, sig_eq_tr, s_tr = elastic_predictor(sig_n[None], C[None], d_eps[None])
    dl, sig_upd, peeq_upd, converged = j2_newton_return(
        sig_tr,
        sig_eq_tr,
        s_tr,
        C[None],
        mu,
        peeq_n,
        1.0,
        300.0,
        1.0,
        law,
        _MAX_ITER,
        _TOL,
        _ARMIJO_ITER,
        _ARMIJO_ALPHA,
    )
    # Touch the consistent tangent too (the global algorithmic derivative), so the
    # demo exercises the full brick chain the FEM/FFT assemblers would call.
    _cep = j2_consistent_tangent(s_tr, sig_eq_tr, C[None], mu, dl, peeq_n, 1.0, 300.0, 1.0, law)
    sig_out[None] = sig_upd
    scal_out[0], scal_out[1] = peeq_upd, (1.0 if converged else 0.0)


@ti.kernel
def _step_substepped(
    C: ti.template(),
    law: ti.template(),
    sig_n: ti.template(),
    d_eps: ti.template(),
    sig_out: ti.template(),
    scal_out: ti.template(),
    mu: ti.f64,
    peeq_n: ti.f64,
):
    """One (possibly oversized) increment through the local-substepping brick."""
    sig_upd, peeq_upd, n_used, converged = j2_substepped(
        sig_n[None],
        d_eps[None],
        peeq_n,
        1.0,
        300.0,
        1.0,
        law,
        C[None],
        mu,
        _MAX_ITER,
        _TOL,
        _ARMIJO_ITER,
        _ARMIJO_ALPHA,
        16,
        2,
    )
    sig_out[None] = sig_upd
    scal_out[0] = peeq_upd
    scal_out[1] = 1.0 if converged else 0.0
    scal_out[2] = ti.cast(n_used, ti.f64)


def main() -> None:
    ti.init(arch=ti.cpu, default_fp=ti.f64)

    mech = MechBase(is_eng=2, ti_type=ti.f64)
    Lmat, _K, shear, _lame = mech.Lmat_E_nu(_E, _NU)
    C_np = Lmat.to_numpy().reshape(6, 6)
    mu = float(shear)
    law = SwiftVoce(_SWIFT)

    C = ti.Matrix.field(6, 6, ti.f64, shape=())
    sig_n = ti.Vector.field(6, ti.f64, shape=())
    d_eps = ti.Vector.field(6, ti.f64, shape=())
    sig_out = ti.Vector.field(6, ti.f64, shape=())
    scal = ti.field(ti.f64, shape=3)
    C.from_numpy(C_np)

    # --- Uniaxial-strain tension: 10 equal Δε_11 steps to ε_11 = 0.05 ----------
    # NOTE: this is uniaxial *strain* (ε_22=ε_33=0), a CONFINED, triaxial stress
    # state — so σ_11 is much larger than the ~250-480 MPa uniaxial-*stress* flow
    # curve R(p) printed by demo 1. The driver is strain-controlled (it applies
    # Δε), so this is the natural path; it is the same one the material-point /
    # constitutive_harness self-check drives. `peeq` growing each step is the
    # plastic-flow signal.
    n_steps, eps_max = 10, 0.05
    d = np.zeros(6)
    d[0] = eps_max / n_steps
    d_eps.from_numpy(d)

    sigma = np.zeros(6)
    peeq = 0.0
    print(f"{'eps_11':>8} | {'sig_11 [MPa]':>12} | {'peeq':>10}")
    print("-" * 38)
    for k in range(1, n_steps + 1):
        sig_n.from_numpy(sigma)
        _step(C, law, sig_n, d_eps, sig_out, scal, mu, peeq)
        assert scal[1] == 1.0, "return map failed to converge"
        sigma = sig_out.to_numpy().reshape(6)
        peeq = float(scal[0])
        print(f"{k * d[0]:8.4f} | {sigma[0] / 1e6:12.2f} | {peeq:10.5f}")

    assert peeq > 0.0, "expected plastic flow over a 5% strain ramp"

    # --- Substepping: one 5% step at once, subdivided internally ---------------
    sig_n.from_numpy(np.zeros(6))
    big = np.zeros(6)
    big[0] = eps_max
    d_eps.from_numpy(big)
    _step_substepped(C, law, sig_n, d_eps, sig_out, scal, mu, 0.0)
    sig_big, peeq_big = sig_out.to_numpy().reshape(6), float(scal[0])
    print(
        f"\nSubstepped single 5% step: sig_11={sig_big[0] / 1e6:.2f} MPa, "
        f"peeq={peeq_big:.5f}, sub-steps used={int(scal[2])}, "
        f"converged={scal[1] == 1.0}"
    )
    # The incremental (elasto-plastic, path-dependent) and substepped one-shot
    # results agree to a few percent — the substepper refines until convergent.
    rel = abs(sig_big[0] - sigma[0]) / abs(sigma[0])
    print(f"relative sig_11 difference vs the 10-step path: {rel:.2%}")


if __name__ == "__main__":
    main()

# %%
