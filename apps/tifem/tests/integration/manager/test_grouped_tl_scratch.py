"""The grouped plastic operators place the TL tangent scratch only on routes that read it.

The C_mat / S_pk2 scratch holds one 6x6 and one 3x3 matrix per Gauss point. Only the
total-Lagrangian tangent assembly with the symmetric or exact tangent reads it, so explicit
dynamics, small strain and the consistent tangent (which has its own dP/dF scratch) build
without it. The runs that prove those routes never read it are the grouped explicit TL and
consistent-tangent integration tests: a kernel touching a missing scratch fails to compile.
"""

import pytest
from _helpers.layered_column import column_manager

from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_SOFT = {
    "type": "PowerLawModel",
    "Elastic": {"E": 2.0e5, "nu": 0.3, "rho": 7800.0},
    "Plastic": {
        "sigma0": 300.0,
        "eps0": 1e-3,
        "n": 0.2,
        "edot0": 1.0,
        "m": 0.02,
        "k": 0.0,
        "T_melt": 1800.0,
    },
    "Thermal": {"specific_heat": 0.5, "QT_factor": 0.9},
}
_HARD = {**_SOFT, "Plastic": {**_SOFT["Plastic"], "sigma0": 800.0}}
_HELD = [
    {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0},
    {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
    {"field": "displacement", "region": "z2", "components": ["z"], "value": 1e-3},
]


def _manager(tmp_path, analysis, formulation, mechanics=None):
    time = {"total": 1e-3, "dt": 1e-3}
    if analysis == "explicit_dynamic":
        time = {"total": 1e-3, "dt": 1e-3, "cfl_factor": 0.8}
    return column_manager(
        tmp_path,
        {7: _SOFT, 101: _HARD},
        (7, 101),
        analysis=analysis,
        formulation=formulation,
        dirichlet=_HELD,
        time=time,
        mechanics=mechanics,
        mechanical=None if analysis == "explicit_dynamic" else {"linear_solver": "gmres"},
    )


@pytest.mark.parametrize(
    ("analysis", "formulation", "mechanics", "scratch"),
    [
        ("explicit_dynamic", "total_lagrangian", None, False),
        ("explicit_dynamic", "small_strain", None, False),
        ("quasi_static", "small_strain", None, False),
        ("quasi_static", "total_lagrangian", {"tl_tangent": "consistent"}, False),
        ("quasi_static", "total_lagrangian", None, True),
    ],
    ids=["explicit_tl", "explicit_small_strain", "quasi_static", "consistent_tl", "symmetric_tl"],
)
def test_tl_scratch_is_placed_only_where_it_is_read(
    tmp_path, analysis, formulation, mechanics, scratch
):
    sim = _manager(tmp_path, analysis, formulation, mechanics)
    op = sim.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator) and len(op.group_operators) == 2
    storage = sim._execution_storage
    integrators = [sub.integrator for sub in op.group_operators]
    if scratch:
        assert storage._tl_scratch is not None
        for integrator in integrators:
            assert integrator._tl_Cmat is storage._tl_scratch.cmat
            assert integrator._tl_Spk2 is storage._tl_scratch.spk2
    else:
        assert storage._tl_scratch is None
        for integrator in integrators:
            assert not hasattr(integrator, "_tl_Cmat") and not hasattr(integrator, "_tl_Spk2")
    consistent = (mechanics or {}).get("tl_tangent") == "consistent"
    assert (storage._tl_pk1_tangent is not None) is consistent
