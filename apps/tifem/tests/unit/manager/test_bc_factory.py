"""TimeDependentBC evaluates constant, ramp, sine and tabular histories; DirichletBCUpdater
writes the evaluated value into the constraint's Taichi ``xD`` field in place."""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti
from taichi.lang import impl
from taichi.lang.field import ScalarField
from taichi.lang.matrix import MatrixField

from tifem.Sim_managers.config.schema import TimeVaryingValue
from tifem.Sim_managers.factories.bc_factory import (
    DirichletBCUpdater,
    TimeDependentBC,
    _write_dirichlet_pairs,
)


class TestTimeDependentBC:
    def test_constant(self):
        bc = TimeDependentBC(bc_type="constant", value=5.0)
        assert bc(0.0) == 5.0
        assert bc(100.0) == 5.0
        assert TimeDependentBC.from_config(3.14)(0.0) == pytest.approx(3.14)

    @pytest.mark.parametrize(
        "t, expected", [(0.0, 2.0), (1.0, 2.0), (3.0, 5.0), (5.0, 8.0), (7.0, 8.0)]
    )
    def test_ramp_interpolates_and_clamps(self, t, expected):
        bc = TimeDependentBC(bc_type="ramp", start=2.0, end=8.0, t_start=1.0, t_end=5.0)
        assert bc(t) == pytest.approx(expected)

    def test_ramp_zero_duration_jumps_to_end(self):
        bc = TimeDependentBC(bc_type="ramp", start=0.0, end=10.0, t_start=1.0, t_end=1.0)
        assert bc(1.0) == 10.0

    @pytest.mark.parametrize("t, expected", [(0.0, 0.0), (0.25, 2.0), (0.5, 0.0)])
    def test_sine(self, t, expected):
        bc = TimeDependentBC(bc_type="sine", amplitude=2.0, frequency=1.0)
        assert bc(t) == pytest.approx(expected, abs=1e-10)

    @pytest.mark.parametrize(
        "t, expected",
        [(-1.0, 2.0), (0.0, 2.0), (0.5, 6.0), (1.0, 10.0), (1.5, 7.5), (2.0, 5.0), (5.0, 5.0)],
    )
    def test_tabular_interpolates_and_clamps(self, t, expected):
        bc = TimeDependentBC(bc_type="tabular", table=[[0.0, 2.0], [1.0, 10.0], [2.0, 5.0]])
        assert bc(t) == pytest.approx(expected)

    def test_tabular_empty_is_zero(self):
        assert TimeDependentBC(bc_type="tabular", table=[])(1.0) == 0.0

    @pytest.mark.parametrize(
        "tv, bc_type, t, expected",
        [
            (
                TimeVaryingValue(type="ramp", start=0.0, end=5.0, t_start=0.0, t_end=1.0),
                "ramp",
                0.5,
                2.5,
            ),
            (TimeVaryingValue(type="cyclic", frequency=2.0, amplitude=3.0), "sine", 0.125, 3.0),
            (
                TimeVaryingValue(type="tabular", table=[[0.0, 0.0], [1.0, 5.0], [2.0, 10.0]]),
                "tabular",
                1.0,
                5.0,
            ),
        ],
    )
    def test_from_config(self, tv, bc_type, t, expected):
        bc = TimeDependentBC.from_config(tv)
        assert bc.bc_type == bc_type
        assert bc(t) == pytest.approx(expected)

    def test_unknown_type_raises(self):
        with pytest.raises(ValueError, match="Unknown BC type"):
            TimeDependentBC(bc_type="unknown")(0.0)


class _ConstraintStub:
    """Stand-in for ``DirichletNodesVector`` exposing only ``xD``."""

    def __init__(self, xD):
        self.xD = xD


def _make_xD(nnodes: int = 10, dim: int = 3):
    xD = ti.Vector.field(dim, ti.f64, shape=(nnodes,))
    xD.fill(0.0)
    return xD


def _assert_only(arr: np.ndarray, expected: dict[tuple[int, int], float]) -> None:
    for (i, c), value in np.ndenumerate(arr):
        assert value == expected.get((i, c), 0.0), f"slot ({i},{c})"


class TestDirichletWrites:
    def test_write_dirichlet_pairs_kernel_writes_only_target_slots(self):
        xD = _make_xD()
        nodes = np.array([0, 2, 2, 5, 9], dtype=np.int32)
        comps = np.array([0, 1, 2, 0, 2], dtype=np.int32)
        vals = np.array([1.0, -2.5, 3.25, 0.5, 7.0], dtype=np.float64)
        n = nodes.shape[0]
        nf, cf, vf = ti.field(ti.i32, n), ti.field(ti.i32, n), ti.field(ti.f64, n)
        nf.from_numpy(nodes)
        cf.from_numpy(comps)
        vf.from_numpy(vals)

        _write_dirichlet_pairs(xD, nf, cf, vf, n)

        _assert_only(xD.to_numpy(), {(int(a), int(b)): v for a, b, v in zip(nodes, comps, vals)})

    def test_updater_writes_the_evaluated_value_in_place(self):
        xD = _make_xD()
        constraint = _ConstraintStub(xD)
        tbc = TimeDependentBC(bc_type="ramp", start=0.0, end=4.0, t_start=0.0, t_end=1.0)
        nodes = np.array([1, 3, 7], dtype=np.int64)
        comps = [0, 2]

        assert DirichletBCUpdater(tbc, constraint, nodes, comps)(0.25) == 1.0

        _assert_only(xD.to_numpy(), {(int(n), c): 1.0 for n in nodes for c in comps})
        assert constraint.xD is xD

    def test_updater_overwrites_on_resolve(self):
        xD = _make_xD()
        tbc = TimeDependentBC(bc_type="ramp", start=0.0, end=10.0, t_start=0.0, t_end=1.0)
        nodes = np.array([4, 8], dtype=np.int64)
        updater = DirichletBCUpdater(tbc, _ConstraintStub(xD), nodes, [1])

        updater(0.1)
        updater(0.7)

        _assert_only(xD.to_numpy(), {(4, 1): 7.0, (8, 1): 7.0})

    @pytest.mark.parametrize(("dtype", "numpy_dtype"), [(ti.f32, np.float32), (ti.f64, np.float64)])
    def test_varying_values_reuse_the_same_device_writer(self, dtype, numpy_dtype, monkeypatch):
        xD = ti.Vector.field(3, dtype, shape=8)
        constraint = _ConstraintStub(xD)
        tbc = TimeDependentBC(bc_type="ramp", start=-0.37, end=1.0 / 3.0, t_end=1.0)
        updater = DirichletBCUpdater(tbc, constraint, np.array([1, 4, 7]), [0, 2])
        values = updater._vals_field
        updater(0.0)
        xD.to_numpy()
        values.to_numpy()
        runtime = impl.get_runtime()
        trees = runtime.prog.get_snode_tree_size()
        compiled = runtime.get_num_compiled_functions()

        def forbid(*args, **kwargs):
            pytest.fail("The varying boundary update accessed host field data or synchronized")

        for t in np.linspace(0.05, 0.95, 11):
            with monkeypatch.context() as patch:
                for cls in (ScalarField, MatrixField):
                    for method in ("to_numpy", "from_numpy", "__getitem__", "__setitem__"):
                        patch.setattr(cls, method, forbid)
                patch.setattr(type(runtime), "sync", forbid)
                value = updater(t)
            assert value == tbc(t)
            _assert_only(
                xD.to_numpy(), {(i, c): numpy_dtype(value) for i in (1, 4, 7) for c in (0, 2)}
            )
            np.testing.assert_array_equal(values.to_numpy(), value)

        assert values is updater._vals_field and xD is constraint.xD
        assert runtime.prog.get_snode_tree_size() == trees
        assert runtime.get_num_compiled_functions() == compiled

    def test_empty_updater_writes_nothing(self):
        xD = _make_xD()
        updater = DirichletBCUpdater(
            TimeDependentBC(value=2.5), _ConstraintStub(xD), np.array([], dtype=np.int32), [0]
        )
        assert updater(1.0) == 2.5
        assert updater._vals_field is None
        _assert_only(xD.to_numpy(), {})

    def test_release_preserves_last_device_value_and_arms_contact_once(self):
        xD = _make_xD()
        constraint = _ConstraintStub(xD)
        constraint.mask = ti.Vector.field(3, ti.i32, shape=10)
        constraint.mask.fill(1)
        calls = []

        class Contact:
            def arm(self):
                calls.append(None)

        tbc = TimeDependentBC(bc_type="ramp", start=0.0, end=2.0, t_end=1.0)
        updater = DirichletBCUpdater(
            tbc, constraint, np.array([2, 5]), [1], release_at=0.5, contact=Contact()
        )
        assert updater(0.5) == 1.0
        assert updater(0.75) == 1.5
        assert updater(1.0) == 2.0
        assert updater.released and len(calls) == 1
        _assert_only(xD.to_numpy(), {(2, 1): 1.0, (5, 1): 1.0})
        np.testing.assert_array_equal(updater._vals_field.to_numpy(), 1.0)
        expected = np.ones((10, 3), dtype=np.int32)
        expected[[2, 5], 1] = 0
        np.testing.assert_array_equal(constraint.mask.to_numpy(), expected)


@pytest.mark.parametrize("value", [[1.0, 2.0], float("nan"), float("inf"), -float("inf")])
def test_heat_flux_rejects_nonfinite_or_nonscalar_input(value):
    from pydantic import ValidationError

    from tifem.Sim_managers.config.schema import LoadBC

    with pytest.raises(ValidationError, match="requires a finite scalar value"):
        LoadBC(type="heat_flux", region="top", value=value)


def test_heat_flux_integrates_constant_inward_load_on_trapezoidal_face():
    from types import SimpleNamespace

    from tifem.Sim_managers.config.schema import LoadBC
    from tifem.Sim_managers.factories.bc_factory import BCContextFactory, _heat_flux_face_load

    base = np.array([[0, 0, 0], [2, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    xyz = np.vstack([base, base + np.array([0, 0, 1])])
    mesh = SimpleNamespace(
        Nnodes=8,
        XYZnp=xyz,
        El_dict={"hexahedron": {"connectivity": np.arange(8).reshape(1, 8)}},
        get_nodes_by_region=lambda _: np.arange(4),
    )
    dofs, loads, faces = _heat_flux_face_load(
        LoadBC(type="heat_flux", region="base", value=12.0), mesh, None
    )
    np.testing.assert_allclose(
        loads[0, np.argsort(dofs[0])], [5.0, 5.0, 4.0, 4.0], rtol=0, atol=1e-13
    )
    assert loads.sum() == pytest.approx(18.0)
    assert faces == ((0, (0, 1, 2, 3)),)

    opposing_loads = [LoadBC(type="heat_flux", region="base", value=v) for v in (12.0, -12.0)]
    config = SimpleNamespace(
        boundary_conditions=SimpleNamespace(dirichlet=[], initial_velocity=[], loads=opposing_loads)
    )
    context, bindings = BCContextFactory.create_heat_flux(config, mesh, None, ti.f64)
    assert context.loads is None
    assert bindings == (("base", faces), ("base", faces))


def test_radiation_planar_quads_require_consistent_corner_orientation():
    from tifem.Sim_managers.factories.bc_factory import _planar_quad_areas

    trapezoid = np.array([[0, 0, 0], [2, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    both_windings = np.stack([trapezoid, trapezoid[::-1]])
    np.testing.assert_allclose(_planar_quad_areas(both_windings, "radiation"), [1.5, 1.5])

    crossed = np.array([[0, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0]], dtype=float)
    concave = np.array([[0, 0, 0], [2, 0, 0], [0.2, 0.2, 0], [0, 1, 0]], dtype=float)
    for invalid in (crossed, concave):
        with pytest.raises(ValueError, match="convex planar face geometry"):
            _planar_quad_areas(invalid[None, ...], "radiation")
