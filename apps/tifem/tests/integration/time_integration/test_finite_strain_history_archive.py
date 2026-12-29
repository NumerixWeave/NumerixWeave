"""Finite-strain plastic history (``be_t`` / ``ep_t``) carried across real dynamic steps.

The Hencky laws (``log_strain_j2``, ``log_strain_hill``, ``log_strain_associative``) start every
step from the archived ``be_t0`` / ``ep_t0``. A route that does not archive the pair restarts
each step from ``be_t0 = I``, ``ep_t0 = 0``: the stress then answers only the step's own
increment, every step still reports converged, and the plastic strain stays zero.

A single HEX8 has every DOF prescribed (uniaxial strain along z, a displacement ramp on the top
face), so the deformation gradient is the same at every Gauss point and is known each step. The
steps run through ``_advance_execution_step``, the call ``execute`` makes. The reference
integrates the law's own update over the same ``F`` history outside the strategy, carrying the
history from step to step: ``constitutive_numpy`` for the J2 and Hill laws, a single-point kernel
of a separately built behaviour for the associative brick.

A rejected step must leave no trace in the history or in its archive. On implicit dynamics an
unconverged step is rolled back and retried with a smaller dt; a step the law itself refuses
(an inverted element) stops the run on both routes, with the history of the last accepted step.
"""

# No ``from __future__ import annotations``: Taichi reads the kernel argument annotations.
import dataclasses
import gc
import os
from pathlib import Path
from typing import Any

import meshio
import numpy as np
import pytest
import taichi as ti

pytestmark = pytest.mark.slow

L = 0.025
K = 175.0e9
MU = 80.0e9
TAUY = 250.0e6
N_STEPS = 12
# Final axial strain: about six times the uniaxial-strain yield strain tauy / (2 mu).
EZZ = 1.0e-2
# Every step lands on the uncut grid (dt = T / N_STEPS); the explicit CFL limit of this element
# is about 2.5e-6 s, far above the explicit step.
T_TOTAL = {"explicit_dynamic": 1.2e-7, "implicit_dynamic": 1.2e-5}
# The production route hands the behaviour this temperature (ThermalConfig default); the
# associative card below is temperature- and rate-independent (m = k = 0) either way.
ROUTE_TEMPERATURE = 293.15

HEX_NODES = np.array(
    [
        [0.0, 0.0, 0.0],
        [L, 0.0, 0.0],
        [L, L, 0.0],
        [0.0, L, 0.0],
        [0.0, 0.0, L],
        [L, 0.0, L],
        [L, L, L],
        [0.0, L, L],
    ],
    dtype=np.float64,
)
TOP = np.array([4, 5, 6, 7], dtype=np.int32)

HYPERELASTIC_CARDS: dict[str, dict[str, Any]] = {
    "log_strain_j2": {"model": "log_strain_j2", "K": K, "mu": MU, "H": 1.0e9, "tauy0": TAUY},
    "log_strain_hill": {
        "model": "log_strain_hill",
        "K": K,
        "mu": MU,
        "H": 1.0e9,
        "tauy0": TAUY,
        "F": 0.6,
        "G": 0.45,
        "Hc": 0.55,
        "L": 1.7,
        "M": 1.35,
        "N": 1.6,
    },
    "log_strain_associative": {
        "model": "log_strain_associative",
        "K": K,
        "mu": MU,
        "Plastic": {
            "type": "PowerLawModel",
            "sigma0": TAUY,
            "eps0": 1.0e-3,
            "n": 0.1,
            "edot0": 1.0,
            "m": 0.0,
            "k": 0.0,
            "T_melt": 1800.0,
        },
        "max_iter": 60,
        "line_search_steps": 30,
        "rel_tol": 1.0e-13,
        "abs_tol": 1.0e-13,
    },
}

_VOIGT = (np.array([0, 1, 2, 0, 0, 1]), np.array([0, 1, 2, 1, 2, 2]))


@pytest.fixture(scope="module", autouse=True)
def _module_taichi():
    """One f64 CPU runtime per module in the CFG lane the oriented finite-strain routes use.

    The associative brick's tangent pull-back is the surface of the CFG miscompile of lesson
    L126, so the lane is pinned like ``test_finite_strain_dynamics.py`` pins it.
    """
    prev = os.environ.get("TI_CFG_OPTIMIZATION")
    os.environ["TI_CFG_OPTIMIZATION"] = "0"
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)
    yield
    _RUNS.clear()
    if prev is None:
        os.environ.pop("TI_CFG_OPTIMIZATION", None)
    else:
        os.environ["TI_CFG_OPTIMIZATION"] = prev
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)


_MESH_DIR: Path | None = None


@pytest.fixture(scope="module", autouse=True)
def _mesh_dir(tmp_path_factory):
    global _MESH_DIR
    _MESH_DIR = Path(tmp_path_factory.mktemp("fs_hist"))
    meshio.Mesh(
        points=HEX_NODES.copy(),
        cells=[meshio.CellBlock("hexahedron", np.arange(8, dtype=np.int32)[None, :])],
        point_sets={
            "all": np.arange(8, dtype=np.int32),
            "bottom": np.array([0, 1, 2, 3], dtype=np.int32),
            "top": TOP.copy(),
        },
        cell_sets={"0": [np.array([0], dtype=np.int32)]},
    ).write(str(_MESH_DIR / "hex.inp"))
    yield _MESH_DIR


def _material(law: str) -> dict[str, Any]:
    return {
        "id": 0,
        "regions": [0],
        "type": "HyperElastic",
        "HyperElastic": HYPERELASTIC_CARDS[law],
        "Elastic": {"E": 200.0e9, "nu": 0.29, "rho": 7850.0},
    }


def _solver(analysis_type: str) -> dict[str, Any]:
    total = T_TOTAL[analysis_type]
    if analysis_type == "explicit_dynamic":
        return {
            "time": {"total": total, "dt": total / N_STEPS, "cfl_factor": 0.6},
            "mechanical": {"type": "explicit_central_diff"},
        }
    return {
        "time": {"total": total, "n_steps": N_STEPS, "dt": total / N_STEPS},
        "mechanical": {
            "type": "newton_krylov",
            "linear_solver": "cg",
            "preconditioner": "diagonal",
            "rtol": 1.0e-8,
            "atol": 1.0e-10,
            "maxiter": 50,
        },
    }


def _config(
    law: str,
    analysis_type: str,
    *,
    damage: dict[str, Any] | None = None,
    top_value: dict[str, Any] | None = None,
) -> Any:
    from tifem.Sim_managers.config.schema import SimConfig

    assert _MESH_DIR is not None
    if top_value is None:
        top_value = {
            "type": "ramp",
            "start": 0.0,
            "end": EZZ * L,
            "t_start": 0.0,
            "t_end": T_TOTAL[analysis_type],
        }
    material = _material(law)
    physics: dict[str, Any] = {
        "mechanics": {
            "enabled": True,
            "formulation": "total_lagrangian",
            "analysis_type": analysis_type,
        }
    }
    if damage is not None:
        physics["damage"] = damage
        material["PF_model"] = {
            "pf_type": "spall",
            "params": {
                "model": "zhang_spall_pfczm",
                "Gf": 2.7e3,
                "ft": 1.0e9,
                "b": 5.0e-4,
                "volumetric_tangent": "elastic_bulk",
                "kappa": 1.0e-8,
                "eta_d": 1.0e-6,
            },
        }
    return SimConfig(
        name="fs_history_archive",
        allow_pfczm_nonconvex_onset=True,
        mesh={
            "file": str(_MESH_DIR / "hex.inp"),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1.0,
        },
        physics=physics,
        materials=[material],
        boundary_conditions={
            "dirichlet": [
                {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0},
                {"field": "displacement", "region": "bottom", "components": ["z"], "value": 0.0},
                {
                    "field": "displacement",
                    "region": "top",
                    "components": ["z"],
                    "value": top_value,
                },
            ]
        },
        solver=_solver(analysis_type),
        output={
            "directory": str(_MESH_DIR / "results"),
            "frequency": 1000,
            "format": "vtu",
            "fields": ["displacement"],
        },
        optimization={"ti_type": "f64"},
    )


# --------------------------------------------------------------------------- #
# Reference: the law's own update over the F history, history carried.
# --------------------------------------------------------------------------- #
@ti.data_oriented
class _BehaviourPoint:
    """Single-point driver of ``eval_pk1_state_diagnostics`` on a separately built brick."""

    def __init__(self, block: Any) -> None:
        self.block = block
        self.F = ti.Matrix.field(3, 3, ti.f64, shape=())
        self.F_t = ti.Matrix.field(3, 3, ti.f64, shape=())
        self.be_t = ti.Matrix.field(3, 3, ti.f64, shape=())
        self.ep_t = ti.field(ti.f64, shape=())
        self.P = ti.Matrix.field(3, 3, ti.f64, shape=())
        self.be_new = ti.Matrix.field(3, 3, ti.f64, shape=())
        self.ep_new = ti.field(ti.f64, shape=())
        self.converged = ti.field(ti.i32, shape=())

    @ti.kernel
    def _run(self, temperature: ti.f64):
        for _ in range(1):
            state = self.block.state_type(
                F=self.F[None],
                F_t=self.F_t[None],
                be_t=self.be_t[None],
                ep_t=self.ep_t[None],
                dt=ti.f64(1.0),
                temperature=temperature,
                yield_scale=ti.f64(1.0),
            )
            P, _dPdF, be, ep, _tau, _dg, _it, conv, _pl = self.block.eval_pk1_state_diagnostics(
                state, self.block.criterion_params[None]
            )
            self.P[None] = P
            self.be_new[None] = be
            self.ep_new[None] = ep
            self.converged[None] = conv

    def __call__(self, F, F_t, be_t, ep_t):
        self.F.from_numpy(np.asarray(F, dtype=np.float64))
        self.F_t.from_numpy(np.asarray(F_t, dtype=np.float64))
        self.be_t.from_numpy(np.asarray(be_t, dtype=np.float64))
        self.ep_t[None] = float(ep_t)
        self._run(ROUTE_TEMPERATURE)
        assert int(self.converged[None]) == 1, "reference point did not converge"
        return self.P.to_numpy(), self.be_new.to_numpy(), float(self.ep_new[None])


def _reference_update(law: str):
    """``update(F, F_t, be_t, ep_t) -> (P, be, ep)`` of a law built apart from the run."""
    from tifem.Sim_managers.config.schema import MaterialConfig
    from tifem.Sim_managers.factories.material_factory import MaterialFactory

    block = MaterialFactory.create([MaterialConfig(**_material(law))], ti_type=ti.f64)[0]
    if hasattr(block, "constitutive_numpy"):

        def update(F, F_t, be_t, ep_t):
            P, _A, be, ep = block.constitutive_numpy(F, F_t, be_t, ep_t)
            return np.asarray(P), np.asarray(be), float(ep)

        return update
    return _BehaviourPoint(block)


def _voigt(A: np.ndarray) -> np.ndarray:
    return np.asarray(A)[_VOIGT]


class _Reference:
    """The law's own update integrated over the prescribed stretch, history carried."""

    def __init__(self, law: str) -> None:
        self._update = _reference_update(law)
        self._F = np.eye(3)
        self._be = np.eye(3)
        self.ep = 0.0

    def advance(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Step to the stretch of the nodal field ``u``; return Cauchy stress and be (Voigt)."""
        ezz = float(u[TOP, 2].mean()) / L
        # Every DOF is prescribed: the field is the homogeneous uniaxial stretch.
        np.testing.assert_allclose(
            u, np.outer(HEX_NODES[:, 2], [0.0, 0.0, ezz]), rtol=0, atol=1e-15
        )
        F = np.diag([1.0, 1.0, 1.0 + ezz])
        P, self._be, self.ep = self._update(F, self._F, self._be, self.ep)
        self._F = F
        return _voigt(P @ F.T / np.linalg.det(F)), _voigt(self._be)

    def check(self, rec: dict[str, Any], label: str) -> None:
        """Advance to ``rec["u"]`` and compare the recorded stress, be_t and ep_t."""
        sigma, be = self.advance(rec["u"])
        for name, expected, atol in (
            ("stress", sigma, 1.0e-8 * float(np.abs(sigma).max())),
            ("be_t", be, 1.0e-11),
            ("ep_t", np.array([self.ep]), 1.0e-11),
        ):
            got = rec[name].reshape(-1, expected.size)
            np.testing.assert_allclose(
                got,
                np.broadcast_to(expected, got.shape),
                rtol=0,
                atol=atol,
                err_msg=f"{label}: {name}",
            )


# --------------------------------------------------------------------------- #
# Strategy runs, one per (law, route), shared by the tests of the module.
# --------------------------------------------------------------------------- #
_RUNS: dict[tuple[str, str], dict[str, Any]] = {}

HISTORY = ("be_t", "be_t0", "ep_t", "ep_t0")


def _record(sim: Any) -> dict[str, np.ndarray]:
    return {
        "u": sim.Displacement.to_numpy().copy(),
        "stress": sim.Stress.to_numpy().copy(),
        **{name: getattr(sim, name).to_numpy().copy() for name in HISTORY},
    }


def _started_manager(config: Any) -> tuple[Any, Any, Any]:
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mgr = UnifiedSimManager(config=config)
    mgr.strategy.initialize()
    return mgr, mgr.strategy, mgr.components.fe_operators["mechanical"].sim


def _run(law: str, analysis_type: str) -> dict[str, Any]:
    """Step the strategy ``N_STEPS`` times and record the state after each accepted step."""
    key = (law, analysis_type)
    if key in _RUNS:
        return _RUNS[key]
    mgr, strategy, sim = _started_manager(_config(law, analysis_type))
    records = []
    for step in range(N_STEPS):
        result = strategy._advance_execution_step(step)
        strategy._time = result.time
        records.append({"converged": bool(result.converged), **_record(sim)})
    _RUNS[key] = {
        "strategy": strategy,
        "fields": mgr.components.fields,
        "steps": records,
    }
    return _RUNS[key]


CASES = [
    (law, route)
    for route in ("implicit_dynamic", "explicit_dynamic")
    for law in ("log_strain_j2", "log_strain_hill", "log_strain_associative")
]


@pytest.mark.parametrize(("law", "analysis_type"), CASES)
def test_history_carried_across_dynamic_steps_matches_law_update(law, analysis_type):
    """Stress, be_t and ep_t after every step equal the law's update with history carried."""
    steps = _run(law, analysis_type)["steps"]
    reference = _Reference(law)
    for k, rec in enumerate(steps):
        assert rec["converged"], f"step {k + 1} did not converge"
        ezz = float(rec["u"][TOP, 2].mean()) / L
        assert ezz == pytest.approx(EZZ * (k + 1) / N_STEPS, rel=1.0e-12)
        reference.check(rec, f"{law} on {analysis_type}, step {k + 1}")
    # Past yield: the last steps are plastic, so the history the test carries is not trivial.
    assert reference.ep > 1.0e-3
    # Every accepted step is archived: the next one starts from it.
    for rec in steps:
        np.testing.assert_array_equal(rec["be_t0"], rec["be_t"])
        np.testing.assert_array_equal(rec["ep_t0"], rec["ep_t"])


@pytest.mark.parametrize(("law", "analysis_type"), CASES)
def test_history_pairs_are_checkpointed_and_snapshotted(law, analysis_type):
    """The checkpoint set and the step-rollback set name the history and its archive.

    Checkpoints save every allocated field (``FieldSet.field_names``); a rejected or retried
    step restores ``_cutback_state_names``. Neither may alias the archive to its live field.
    """
    run = _run(law, analysis_type)
    names = {"be_t", "be_t0", "ep_t", "ep_t0"}
    fields = run["fields"]
    assert names <= set(fields.field_names)
    assert not names & set(fields.aliases)
    assert names <= set(run["strategy"]._cutback_state_names())


def test_unconverged_implicit_step_restores_history_and_archive_before_its_retry():
    """A plastic step that writes its trial history and is then rejected leaves no trace.

    The solve of one step runs in full and is then reported unconverged, so the cut-back loop
    rolls the step back and retries it at half the dt. The retry must start from the bits of
    the last accepted history, and the accepted steps alone must reproduce the law's update.
    """
    rejected = 7  # zero-based attempt; yield is at about the second step
    _mgr, strategy, sim = _started_manager(_config("log_strain_j2", "implicit_dynamic"))
    solve = strategy._mech_sub.step
    attempts: list[dict[str, Any]] = []

    def solve_and_reject_one(t, dt):
        before = _record(sim)
        result = solve(t, dt)
        attempts.append({"dt": dt, "before": before, "after": _record(sim)})
        if len(attempts) - 1 == rejected:
            metadata = {**(result.metadata or {}), "status": "max_iters"}
            return dataclasses.replace(result, converged=False, metadata=metadata)
        return result

    strategy._mech_sub.step = solve_and_reject_one
    for step in range(N_STEPS):
        result = strategy._advance_execution_step(step)
        strategy._time = result.time

    first, retry = attempts[rejected], attempts[rejected + 1]
    assert retry["dt"] == pytest.approx(0.5 * first["dt"], rel=1.0e-12)
    # The rejected attempt advanced a history that was already plastic.
    assert first["before"]["ep_t0"].min() > 0.0
    assert (first["after"]["ep_t"] > first["before"]["ep_t"]).all()
    for name in HISTORY:
        np.testing.assert_array_equal(retry["before"][name], first["before"][name], err_msg=name)

    reference = _Reference("log_strain_j2")
    for k, attempt in enumerate(attempts):
        if k != rejected:
            reference.check(attempt["after"], f"attempt {k + 1}")
    assert len(attempts) == N_STEPS + 2  # one rejected attempt, one step taken in two halves


@pytest.mark.parametrize("analysis_type", ["implicit_dynamic", "explicit_dynamic"])
def test_step_refused_by_the_law_keeps_the_accepted_history(analysis_type):
    """An inverted element stops the run with the history and archive of the last accepted step.

    The prescribed top face loads the element past yield in six steps and inverts it in the
    seventh. The law refuses that ``F``, which raises instead of reporting an unconverged solve,
    so neither route retries: the implicit one restores its step snapshot, and the ungrouped
    explicit one, which takes none, stops before anything is written to the history.
    """
    accepted = 6
    total = T_TOTAL[analysis_type]
    end = EZZ * L
    table = [
        [0.0, 0.0],
        [0.25 * total, 0.5 * end],
        [0.5 * total, end],
        [(accepted + 1) / N_STEPS * total, -1.5 * L],
        [total, -1.5 * L],
    ]
    _mgr, strategy, sim = _started_manager(
        _config("log_strain_j2", analysis_type, top_value={"type": "tabular", "table": table})
    )
    for step in range(accepted):
        result = strategy._advance_execution_step(step)
        strategy._time = result.time
    before = _record(sim)
    assert before["ep_t"].min() > 1.0e-3

    with pytest.raises(RuntimeError, match="history transaction REJECTED"):
        strategy._advance_execution_step(accepted)

    after = _record(sim)
    for name in HISTORY:
        np.testing.assert_array_equal(after[name], before[name], err_msg=name)
    np.testing.assert_array_equal(after["be_t0"], after["be_t"])
    np.testing.assert_array_equal(after["ep_t0"], after["ep_t"])
    if analysis_type == "implicit_dynamic":
        np.testing.assert_array_equal(after["u"], before["u"])
    else:
        assert strategy._grouped_step_snapshot is None


@pytest.mark.parametrize("solver_approach", ["history", "explicit"])
def test_explicit_phase_field_strategies_refuse_hyperelastic_laws(solver_approach):
    """The schema admits a Hencky card with phase-field damage; the operator factory refuses it.

    Both explicit phase-field strategies (staggered ``history`` and forward Euler ``explicit``)
    read ``Constit.StressModel`` and its PF coupling, which the hyperelastic family does not
    build, so the archive of ``be_t`` / ``ep_t`` is not reachable there.
    """
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    damage = {
        "enabled": True,
        "model": "phase_field",
        "coupling": "staggered",
        "pf_type": "spall",
        "solver_approach": solver_approach,
        "pf_viscosity": 1.0e-6 if solver_approach == "explicit" else 0.0,
    }
    config = _config("log_strain_j2", "explicit_dynamic", damage=damage)
    with pytest.raises(RuntimeError, match="does not compose with a HyperElastic law"):
        UnifiedSimManager(config=config)
