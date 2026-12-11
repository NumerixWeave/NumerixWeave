"""Units of the phase-field residual scale ``a0`` and its effect on the stopping test.

``SimData.compute_pf_residual_scale`` publishes ``a0``, the natural unit of the
projected-gradient stopping test: the bounded minimiser certifies an iterate when
``|x - P_[lb,1](x - g/a0)|_inf < kkt_tol``. ``a0`` is therefore the yardstick, and
its units decide what "converged" means.

The shipped body builds ``a0`` from the carrier coefficient ``Gc / (c_alpha ell)``
(energy per volume) and, on a domain carrying a cohesive record, multiplies it by
``max(gc_scale)``. ``gc_scale = c_alpha ell eta_Gamma G_c / G_Ic`` is an
INTERFACE quantity (``eta_Gamma`` is interfacial area per unit volume, so on a
cut boxel with one interface plane ``gc_scale ~ c_alpha ell / h``) and the
product is ``eta_Gamma G_c``, the smeared interface crack density. That is
CORRECT for those domains: on the smeared-cohesive family ``Params.Gc`` IS
``G_Ic`` and ``phase_coeffs_local`` returns ``a0 = gc_scale Gc/(c_alpha ell)
alpha'(d)`` and ``k0 = gc_scale 2 Gc ell/c_alpha`` (adr_smeared_cohesive.md eq.
1.8: ``rho`` multiplies BOTH legs), so ``eta_Gamma G_c`` is the coefficient the
assembled residual carries there and the bare ``G_Ic/(c_alpha ell)`` is the
coefficient of no term of it. This file measures, on live composite lattices:

* what ``gc_scale`` actually is and how far from 1 it sits;
* that the shipped ``a0`` IS the largest crack-surface coefficient the assembled
  channel-0 residual carries, voxel by voxel, family by family (the contract);
* the ratio between the shipped ``a0`` and a "bulk-only" counterfactual built
  the same way minus the ``gc_scale`` factor -- a hypothetical unit that no
  smeared-cohesive residual term carries, kept here because an earlier reading
  of this file took it for the true yardstick and called the exits it would not
  have certified "premature"; the per-iteration trace against the UNNORMALISED
  gradient shows they are the same iterate judged against a ``max(gc_scale)``
  times tighter tolerance;
* that the ``max`` reduction picks the largest coefficient present, whichever
  family carries it, and the guards: no bulk family at all, and the installed
  bulk ``K_b`` of ``composite_bulk_pf`` (plan chen21 E5), under which the
  channel-0 gradient leg no longer carries ``gc_scale`` and the reduction must
  refuse to serve.

Nothing here changes production behaviour: the counterfactual scale is a
test-local pure function that mirrors the shipped reduction, and the per-iteration
trace is a monkeypatched wrapper around the solver's own natural-map kernel that
calls the real kernel last, so the solver sees exactly the shipped numbers.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi objects below.

import combo_builders
import numpy as np
import pytest
import taichi as ti

from tifft.domains import PHYS_PFF
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    DamageSolverConfig,
    MaterialConfig,
    MechanicalSolverConfig,
    PhiSolverConfig,
)
from tifft.Sim_managers.factories import MaterialFactory
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.material_factory import (
    generate_composite_boxel_runtime_configs,
)
from tifft.Sim_managers.factories.solver_factory import SolverFactory
from tifft.Sim_managers.strategies.sub_solvers import PFFSubSolver
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    assemble_composite_boxel_bundle,
)
from tisolvers.utils.layout import Layout

SPACING = (1.0, 1.0, 1.0)

#: Bulk phase-field block of the four pure phases (AT1, xi=1 -> c_alpha = 8/3).
PURE_PF = {"Gc": 1.0e-3, "ell": 0.5, "xi": 1.0, "a1": 1.0, "a2": 0.0, "kappa": 1.0e-8}

#: Smeared-cohesive composite carrier: the family that owns ``gc_scale``.
#: ``ell/h = 2.5`` at unit spacing, which is the resolved regime a production
#: deck runs in.
COMBO_SMEARED = {
    "model": "smeared_cohesive",
    "Gc": 1.0e-2,
    "ell": 2.5,
    "sigma_n": 5.0,
    "E": 5.0e3,
    "kappa": 1.0e-4,
}

#: Same bulk coefficients, Wu PF-CZM carrier: no cohesive record, so no
#: ``gc_scale`` field. The control arm.
COMBO_WU = {
    "model": "wu_pfczm",
    "Gc": COMBO_SMEARED["Gc"],
    "ell": COMBO_SMEARED["ell"],
    "ft": COMBO_SMEARED["sigma_n"],
    "E": COMBO_SMEARED["E"],
    "kappa": COMBO_SMEARED["kappa"],
}

KKT_TOL = 1.0e-6


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------
def build_bridge(fixture: str, composite_pf: dict) -> SimDataBridge:
    """A live ComBo lattice: four pure AT1 phases plus composite boxel domains."""
    params = combo_builders.params_for_fixture(fixture)
    bundle = assemble_composite_boxel_bundle(params)
    physical = [
        MaterialConfig.model_validate(
            {
                **cfg.model_dump(exclude_none=True),
                "PF_model": {"pf_type": "spall", "params": dict(PURE_PF)},
            }
        )
        for cfg in combo_builders.four_elastic()
    ]
    models = MaterialFactory.create(
        physical,
        composite_materials=generate_composite_boxel_runtime_configs(params.pair_results),
    )
    dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
    mech_cfg = MechanicalSolverConfig(
        type="implicit_stag", linear_solver="cg", preconditioner="none", rtol=1e-10, maxiter=50
    )
    return SimDataBridge(
        grid=GridMetadata(dims=dims, spacing=SPACING, periodic=True),
        materials=models,
        material_configs=physical,
        microstructure_phases=bundle.runtime_material_id,
        gops=GOps(dims, max(models.keys()) + 1, 1.0, freq="Standard", ndim=3, default_fp=ti.f64),
        mech_solver_bundle=SolverFactory.build_mechanical(
            mech_cfg, Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3), dtype=ti.f64
        ),
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=True,
        sim_name="pf_residual_scale_units",
        output_folder="/tmp/tifft_pf_residual_scale_units",
        loading_fn=lambda _step: np.zeros((3, 3), dtype=np.float64),
        composite_bundle=bundle,
        output_field_names=["stress", "strain", "damage_full"],
        composite_pf=composite_pf,
        # This file measures the UNITS of a0/gc_scale, not card admissibility:
        # COMBO_SMEARED is deliberately below the laminate snap-back fence
        # (mode I 0.133, mode II 0.042) and must stay exactly as it is, because
        # the recorded a0 and gc_scale numbers are read off this card.
        snapback_fence="warn",
    )


def bulk_only_residual_scale(sim_data) -> float:
    """A counterfactual unit: ``compute_pf_residual_scale`` minus ``gc_scale``.

    Line for line the shipped reduction -- ``max`` over phase-field domains of the
    carrier coefficient ``Gc / (c_alpha ell)`` of whichever family the carrier
    flags -- with the interface multiplication left out. On a smeared-cohesive
    pair domain this is ``G_Ic / (c_alpha ell)``, which is NOT the coefficient
    of any term of that domain's residual (see the module docstring); it is
    kept as the yardstick an earlier reading mistook for the true one. A pure
    function over the same objects the production reduction reads; it mutates
    nothing.
    """
    scale = 0.0
    for domain in sim_data.domain_manager.domains:
        if not (domain.phys_flags & PHYS_PFF):
            continue
        carrier = sim_data._pf_carrier_for(domain)
        local = 0.0
        for flag, name in (("has_spall", "PF_Spall"), ("has_asb", "PF_ASB")):
            if not getattr(carrier, flag, False):
                continue
            p = getattr(carrier, name).Params
            local = max(local, float(p.Gc) / (float(p.c_alpha) * float(p.ell)))
        scale = max(scale, local)
    return scale


def gc_scale_samples(sim_data) -> np.ndarray:
    """Every per-voxel ``gc_scale`` the residual-scale reduction can see."""
    out = [
        np.asarray(coh.gc_scale.to_numpy(), dtype=np.float64)
        for domain in sim_data.domain_manager.domains
        if (domain.phys_flags & PHYS_PFF)
        and (coh := sim_data._pf_cohesive_for(domain)) is not None
        and getattr(coh, "gc_scale", None) is not None
    ]
    return np.concatenate(out) if out else np.empty(0, dtype=np.float64)


def set_uniform_strain(sim_data, eps: np.ndarray) -> None:
    field = np.zeros((*tuple(sim_data.dims), 3, 3), dtype=np.float64)
    field[...] = eps
    sim_data.strain.from_numpy(field)
    if sim_data.staggered:
        sim_data.strain_nr.from_numpy(field)


def lbfgs_subsolver(bridge: SimDataBridge, *, maxiter: int = 400) -> PFFSubSolver:
    cfg = DamageSolverConfig(
        phi_solver=PhiSolverConfig(type="lbfgs_b", maxiter=maxiter, dtol=1e-14),
        irreversibility="bounds",
        kkt_tol=KKT_TOL,
    )
    bundle = SolverFactory.build_damage(
        cfg.phi_solver, Layout(ndim=3, dims=bridge.sim_data.dims, kind="scalar"), dtype=ti.f64
    )
    sub = PFFSubSolver(bundle, cfg)
    bridge.bind_energy_minimiser(sub, bundle.solver)
    return sub


def trace_load_path(bridge, sub, monkeypatch, *, a0_bulk: float, n_steps: int, eps_max: float):
    """Run a tensile load path, recording both yardsticks at every natural-map evaluation.

    Wraps the minimiser's own natural-map kernel. The counterfactual scale is
    evaluated FIRST and the shipped scale LAST, so the solver's scalar bank is
    left holding exactly the production values and the solve is bit-identical to
    an un-traced one.
    """
    solver = sub.solver
    real_natural_map = solver._natural_map
    mask = bridge.domain_manager.pff_dof_map.voxel_to_dof.to_numpy() >= 0
    trace = []

    def instrumented(x, g, lb, inv_a0, out):
        real_natural_map(x, g, lb, 1.0 / a0_bulk, out)
        kkt_bulk = float(out.to_numpy()[0])
        real_natural_map(x, g, lb, inv_a0, out)
        kkt_shipped = float(out.to_numpy()[0])
        x_np, g_np, lb_np = x.to_numpy(), g.to_numpy(), lb.to_numpy()
        unclamped = x_np - g_np / (1.0 / inv_a0)
        trace.append(
            {
                "kkt_shipped": kkt_shipped,
                "kkt_bulk": kkt_bulk,
                "gradient_inf": float(np.max(np.abs(g_np[mask]))),
                "clamped_fraction": float(
                    np.mean((unclamped[mask] < lb_np[mask]) | (unclamped[mask] > 1.0))
                ),
            }
        )

    monkeypatch.setattr(solver, "_natural_map", instrumented)
    state = bridge.pff_state_provider(0)
    phi, phi_prev = state["phi"], state["phi_prev"]
    steps = []
    for s in range(n_steps):
        eps = np.zeros((3, 3))
        eps[0, 0] = eps_max * (s + 1) / n_steps
        set_uniform_strain(bridge.sim_data, eps)
        bridge.update_history_for_domain()
        first = len(trace)
        out = sub.solve(stress=None, strain=None, phi=phi, phi_prev=phi_prev)
        steps.append(
            {
                "eps_xx": float(eps[0, 0]),
                "stop_reason": out["stop_reason"],
                "iterations": int(out["iterations"]),
                "residual_scale": float(out["residual_scale"]),
                "evaluations": trace[first:],
            }
        )
    return steps


def report_load_path(steps, *, a0_shipped: float, a0_bulk: float, gc: np.ndarray) -> None:
    """Emit the measured evidence table (visible under ``pytest -s``)."""
    print(
        f"\n  a0 shipped {a0_shipped:.6e}  a0 bulk-only {a0_bulk:.6e}  "
        f"ratio {a0_shipped / a0_bulk:.4f}x  kkt_tol {KKT_TOL:.1e}"
    )
    if gc.size:
        print(
            f"  gc_scale over {gc.size} voxels: min {gc.min():.4f} "
            f"median {np.median(gc):.4f} max {gc.max():.4f}"
        )
    print(
        f"  {'eps_xx':>10} {'stop_reason':>16} {'iters':>6} "
        f"{'kkt/a0_shipped':>15} {'kkt/a0_bulk':>13} {'|g|_inf':>11} {'clamped':>8}"
    )
    for s in steps:
        if not s["evaluations"]:
            continue
        last = s["evaluations"][-1]
        verdict = (
            "  <-- below kkt_tol in the shipped unit, not in the counterfactual one"
            if last["kkt_shipped"] < KKT_TOL <= last["kkt_bulk"]
            else ""
        )
        print(
            f"  {s['eps_xx']:>10.3e} {s['stop_reason']:>16} {s['iterations']:>6} "
            f"{last['kkt_shipped']:>15.4e} {last['kkt_bulk']:>13.4e} "
            f"{last['gradient_inf']:>11.4e} {last['clamped_fraction']:>8.2f}{verdict}"
        )


# ---------------------------------------------------------------------------
# what gc_scale is
# ---------------------------------------------------------------------------
def test_gc_scale_is_an_interface_area_density_and_exceeds_one_when_resolved():
    """``gc_scale = c_alpha ell eta_Gamma`` at ``G_c == G_Ic``; ``> 1`` whenever ``ell > h``.

    ``eta_Gamma`` is interface area per unit volume, so the factor carries the
    dimensionless interface resolution ``ell/h``, not any bulk property.
    """
    bridge = build_bridge("multiphase_junction", dict(COMBO_SMEARED))
    gc = gc_scale_samples(bridge.sim_data)
    assert gc.size > 0, "the smeared-cohesive carrier must expose gc_scale"

    c_alpha = np.pi  # Wu PF-CZM crack geometric function (xi = 2)
    eta = gc / (c_alpha * COMBO_SMEARED["ell"])
    # a cut boxel of a unit-spacing lattice carries O(1/h) interface area
    assert np.all(eta > 0.0)
    assert np.all(eta <= np.sqrt(3.0) / SPACING[0] + 1e-12)
    # resolved regime (ell / h = 2.5): every entry is well above one
    assert gc.min() > 1.0
    assert gc.max() == pytest.approx(c_alpha * COMBO_SMEARED["ell"] * eta.max(), rel=1e-12)


def test_shipped_scale_is_the_carrier_coefficient_times_the_interface_factor():
    """``a0`` exceeds the counterfactual by exactly ``max(gc_scale)`` and equals ``eta_Gamma G_Ic``.

    The product is the smeared interface crack density -- energy/area times
    area/volume -- which is the coefficient the pair-boxel residual carries
    (pinned voxel by voxel in
    :func:`test_shipped_scale_is_the_largest_coefficient_the_assembled_residual_carries`).
    """
    bridge = build_bridge("multiphase_junction", dict(COMBO_SMEARED))
    sd = bridge.sim_data
    shipped = sd.compute_pf_residual_scale()
    bulk_only = bulk_only_residual_scale(sd)
    gc = gc_scale_samples(sd)

    assert shipped > bulk_only
    assert shipped / bulk_only == pytest.approx(gc.max(), rel=1e-12)
    # the shipped product collapses to eta_Gamma * G_Ic, the interface crack
    # density the smeared residual is built from (Params.Gc IS G_Ic here)
    assert shipped == pytest.approx(
        gc.max() / (np.pi * COMBO_SMEARED["ell"]) * COMBO_SMEARED["Gc"], rel=1e-12
    )


def test_a_carrier_without_a_cohesive_record_leaves_the_bulk_scale_alone():
    """Control: the Wu PF-CZM carrier owns no ``gc_scale``, so both scales agree."""
    bridge = build_bridge("multiphase_junction", dict(COMBO_WU))
    sd = bridge.sim_data
    assert gc_scale_samples(sd).size == 0
    assert sd.compute_pf_residual_scale() == pytest.approx(bulk_only_residual_scale(sd), rel=1e-15)


# ---------------------------------------------------------------------------
# what the assembled residual carries (the contract of the unit)
# ---------------------------------------------------------------------------
#: A uniform damage level at which both crack geometric derivatives are O(1):
#: AT1 ``alpha'(d) = 1``; Wu / smeared ``alpha'(d) = 2 - 2d = 1.5``.
UNIFORM_D = 0.25


def assembled_crack_surface_coefficient(bridge: SimDataBridge, d: float) -> np.ndarray:
    """Per-voxel crack-surface coefficient measured from the ASSEMBLED channel-0 residual.

    At a uniform ``phi = d`` the gradient leg ``D* diag(k0) D phi`` vanishes and
    with zero History the drive ``s0`` vanishes, so the minimiser's own gradient
    closure (the residual the L-BFGS certificate is evaluated on) returns
    ``g[I] = a0_I(d) = coeff_I * alpha'_I(d)`` with ``alpha'(d) = xi + 2 (1 - xi) d``
    the family's crack geometric derivative. Dividing ``alpha'`` out per domain
    leaves ``coeff_I``, the quantity ``a0`` is supposed to bound. NaN off the
    PFF set.
    """
    sd = bridge.sim_data
    dims = tuple(int(v) for v in sd.dims)
    bridge.pff_state_provider(0)["phi"].fill(d)
    bridge.pff_minimiser_gradient()
    g = np.asarray(bridge._min_g.to_numpy(), dtype=np.float64)
    coeff = np.full(dims, np.nan)
    for domain in sd.domain_manager.domains:
        if not (domain.phys_flags & PHYS_PFF):
            continue
        xi = float(sd._pf_carrier_for(domain).PF_Spall.Params.xi)
        idx = np.unravel_index(domain.voxel_indices.to_numpy().astype(np.int64), dims)
        coeff[idx] = g[idx] / (xi + 2.0 * (1.0 - xi) * d)
    return coeff


def test_shipped_scale_is_the_largest_coefficient_the_assembled_residual_carries():
    """``compute_pf_residual_scale`` equals the lattice maximum of the ASSEMBLED coefficient.

    The contract of the unit, measured rather than read off the formula: every
    pair boxel's residual carries ``gc_scale[k] G_Ic/(c_alpha ell)`` and NO pair
    boxel carries the bare ``G_Ic/(c_alpha ell)``; the pure phases and the
    multiphase carrier carry their own ``Gc/(c_alpha ell)``; the published
    ``a0`` is the largest of them all. Fails the moment a kernel stops carrying
    ``gc_scale`` while the reduction still multiplies it in, or vice versa.
    """
    bridge = build_bridge("multiphase_junction", dict(COMBO_SMEARED))
    sd = bridge.sim_data
    dims = tuple(int(v) for v in sd.dims)
    lbfgs_subsolver(bridge)  # binds channel 0's energy / gradient closures
    coeff = assembled_crack_surface_coefficient(bridge, UNIFORM_D)
    shipped = sd.compute_pf_residual_scale()
    bulk_only = bulk_only_residual_scale(sd)

    assert np.nanmax(coeff) == pytest.approx(shipped, rel=1e-10)
    # the counterfactual is NOT the largest coefficient the residual carries
    assert np.nanmax(coeff) / bulk_only == pytest.approx(gc_scale_samples(sd).max(), rel=1e-10)

    pair_domains = 0
    for domain in sd.domain_manager.domains:
        if not (domain.phys_flags & PHYS_PFF):
            continue
        p = sd._pf_carrier_for(domain).PF_Spall.Params
        base = float(p.Gc) / (float(p.c_alpha) * float(p.ell))
        idx = np.unravel_index(domain.voxel_indices.to_numpy().astype(np.int64), dims)
        c = coeff[idx]
        coh = sd._pf_cohesive_for(domain)
        if coh is None:
            # bulk family: its own Gc/(c_alpha ell), uniform over the domain
            np.testing.assert_allclose(c, base, rtol=1e-10)
            continue
        pair_domains += 1
        # smeared family: gc_scale[k] * G_Ic/(c_alpha ell), slot by slot
        np.testing.assert_allclose(c, coh.gc_scale.to_numpy() * base, rtol=1e-10)
        # ... and the bare G_Ic/(c_alpha ell) is the coefficient of no voxel of it
        assert c.min() > base
    assert pair_domains > 0


def test_scale_refuses_to_serve_while_the_bulk_gradient_coefficient_is_installed():
    """The plan-E5 fence: with ``K_b`` installed the channel-0 gradient leg is bulk.

    ``CompositeBulkPFOperator`` installs the constituent-mixture ``K_b`` through
    ``set_pf_bulk_gradient_coefficient``, which REPLACES the per-domain
    ``Mult_Q`` walk and with it the ``gc_scale`` of the gradient leg. A scale
    still multiplying ``max(gc_scale)`` in would be a unit that residual does
    not carry, so the reduction fails closed until the coefficient is cleared;
    the bulk problem certifies with ``CompositeBulkPFClosure.residual_scale``.
    """
    bridge = build_bridge("multiphase_junction", dict(COMBO_SMEARED))
    sd = bridge.sim_data
    before = sd.compute_pf_residual_scale()
    sd.set_pf_bulk_gradient_coefficient(np.ones(tuple(int(v) for v in sd.dims)))
    try:
        with pytest.raises(RuntimeError, match="bulk phase gradient coefficient"):
            sd.compute_pf_residual_scale()
    finally:
        sd.clear_pf_bulk_gradient_coefficient()
    assert sd.compute_pf_residual_scale() == before


# ---------------------------------------------------------------------------
# what it does to the stopping test
# ---------------------------------------------------------------------------
def test_the_counterfactual_is_a_stricter_tolerance_not_a_different_unit(monkeypatch):
    """Exits certified in the shipped unit but not the counterfactual are the SAME iterate.

    The two yardsticks differ by the CONSTANT factor ``max(gc_scale)``, so a step
    with ``kkt_shipped < kkt_tol <= kkt_bulk`` is one iterate judged against two
    tolerances ``max(gc_scale)`` apart -- and the shipped one is the unit the
    assembled residual carries (the contract test above). Such an exit is
    therefore a correctly certified solve, NOT a premature one; an earlier
    reading of this trace called it premature by taking the counterfactual for
    the true unit. The unnormalised gradient is recorded alongside: it is flat
    across the whole solve, which is what makes the normalisation -- and only
    the normalisation -- responsible for the difference in verdict.
    """
    bridge = build_bridge("multiphase_junction", dict(COMBO_SMEARED))
    sd = bridge.sim_data
    a0_shipped = sd.compute_pf_residual_scale()
    a0_bulk = bulk_only_residual_scale(sd)
    sub = lbfgs_subsolver(bridge)
    steps = trace_load_path(bridge, sub, monkeypatch, a0_bulk=a0_bulk, n_steps=6, eps_max=8.0e-3)

    report_load_path(steps, a0_shipped=a0_shipped, a0_bulk=a0_bulk, gc=gc_scale_samples(sd))

    solved = [s for s in steps if s["evaluations"] and s["iterations"] > 0]
    assert solved, "the load path must drive at least one genuine phase-field solve"
    for s in solved:
        assert s["residual_scale"] == pytest.approx(a0_shipped, rel=1e-15)
        assert s["stop_reason"] == "converged"

    stricter_only = [
        s
        for s in solved
        if s["evaluations"][-1]["kkt_shipped"] < KKT_TOL <= s["evaluations"][-1]["kkt_bulk"]
    ]
    assert stricter_only, (
        "expected at least one step that passes kkt_tol in the shipped unit and would "
        "fail it under the max(gc_scale)-times tighter counterfactual; exits were "
        f"{[(s['evaluations'][-1]['kkt_shipped'], s['evaluations'][-1]['kkt_bulk']) for s in solved]}"
    )

    # the two yardsticks are the same residual in different units: at the exit
    # iterate their ratio is exactly the scale ratio, so no amplification and no
    # extra stalling mechanism hides in the projection
    for s in stricter_only:
        last = s["evaluations"][-1]
        assert last["kkt_bulk"] / last["kkt_shipped"] == pytest.approx(
            a0_shipped / a0_bulk, rel=1e-9
        )

    # the UNNORMALISED residual is flat over the solve: it is not the quantity
    # that decides these exits
    longest = max(solved, key=lambda s: len(s["evaluations"]))
    gradients = [e["gradient_inf"] for e in longest["evaluations"]]
    assert len(gradients) > 10
    assert max(gradients) / min(gradients) < 1.1


def test_the_max_reduction_makes_the_interface_factor_one_sided():
    """A ``gc_scale < 1`` domain cannot lower ``a0`` while another domain carries more.

    ``compute_pf_residual_scale`` reduces with ``max`` over the coefficients the
    domains actually carry. Under-resolved pair boxels (``gc_scale < 1``) carry
    LESS than the un-multiplied multiphase carrier ``G_Ic/(c_alpha ell)`` on this
    lattice, so the latter pins the maximum -- the correct lattice unit -- and
    the pair boxels' smaller coefficient is invisible in ``a0``.
    """
    under_resolved = {**COMBO_SMEARED, "ell": 0.1}  # c_alpha * ell * eta < 1
    bridge = build_bridge("multiphase_junction", under_resolved)
    sd = bridge.sim_data
    gc = gc_scale_samples(sd)
    assert gc.max() < 1.0, "this arm must actually deflate its own domains"
    assert sd.compute_pf_residual_scale() == pytest.approx(bulk_only_residual_scale(sd), rel=1e-15)


# ---------------------------------------------------------------------------
# the guard
# ---------------------------------------------------------------------------
def test_scale_raises_when_no_phase_field_domain_carries_a_bulk_family(monkeypatch):
    """``local`` stays ``0`` for a carrier with no bulk family, and ``0 * max(gc_scale) == 0``.

    With every carrier stripped the reduction produces ``0`` and the positivity
    guard converts it into a ``RuntimeError`` -- it can never return a
    silently-zero yardstick.
    """
    bridge = build_bridge("multiphase_junction", dict(COMBO_SMEARED))
    sd = bridge.sim_data
    for domain in sd.domain_manager.domains:
        if domain.phys_flags & PHYS_PFF:
            carrier = sd._pf_carrier_for(domain)
            monkeypatch.setattr(carrier, "has_spall", False, raising=False)
            monkeypatch.setattr(carrier, "has_asb", False, raising=False)
    with pytest.raises(RuntimeError, match="invalid scale"):
        sd.compute_pf_residual_scale()


def test_the_guard_does_not_prove_the_cohesive_domain_has_a_bulk_family(monkeypatch):
    """The guard is a lattice-wide ``max``, so one bulk-only domain suppresses it.

    Stripping the bulk family from exactly the cohesive-carrying domains leaves the
    reduction positive -- the pure phases still supply the maximum. What a positive
    inflated scale DOES prove is narrower: the domain that supplied the maximum
    carried both a bulk family and a cohesive record, because the two are
    multiplied within one domain.
    """
    bridge = build_bridge("multiphase_junction", dict(COMBO_SMEARED))
    sd = bridge.sim_data
    cohesive_domains = [
        d
        for d in sd.domain_manager.domains
        if (d.phys_flags & PHYS_PFF) and sd._pf_cohesive_for(d) is not None
    ]
    assert cohesive_domains
    for domain in cohesive_domains:
        carrier = sd._pf_carrier_for(domain)
        monkeypatch.setattr(carrier, "has_spall", False, raising=False)
        monkeypatch.setattr(carrier, "has_asb", False, raising=False)
    survived = sd.compute_pf_residual_scale()
    assert survived > 0.0
    # and it is now the un-multiplied pure-phase coefficient
    assert survived == pytest.approx(PURE_PF["Gc"] / ((8.0 / 3.0) * PURE_PF["ell"]), rel=1e-9)
