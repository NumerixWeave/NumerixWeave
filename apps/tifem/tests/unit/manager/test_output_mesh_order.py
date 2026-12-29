"""The thermo-mechanical stagger and the explicit GTN strategy write the same GTN fields, in mesh order.

Both read their output through ``_output_fields.mesh_order_numpy``: a Gauss-point field held on a
compact, permuted view (``CompactGPView``) is written by original element, not in storage order,
and the stagger writes the element-deletion state (``frac``, ``is_vanished``, ``ramp_counter``)
the explicit GTN strategy writes.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

NELM, NGP = 3, 2
# Storage row r holds original element PERMUTED_TO_ORIGINAL[r].
PERMUTED_TO_ORIGINAL = np.array([2, 0, 1])


def _field(values):
    import taichi as ti

    values = np.asarray(values)
    dtype = ti.i8 if values.dtype == np.int8 else ti.f64
    field = ti.field(dtype, shape=values.shape)
    field.from_numpy(values)
    return field


def _sim():
    from tifem.Sim_managers.allocation.execution_storage import CompactGPView
    from tifem.Sim_managers.allocation.field_allocator import FieldSet, FieldSetMetadata

    storage = np.array([[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]])
    fields = {
        "PEEQ": _field(storage),
        "VolFrc": _field(storage + 0.5),
        "Fstar": _field(storage + 0.25),
        "Hydro": _field(storage - 1.0),
        "is_vanished": _field(np.array([[0, 1], [0, 0], [2, 2]], dtype=np.int8)),
        "ramp_counter": _field(np.array([[0.0, 50.0], [0.0, 0.0], [49.0, 49.0]])),
        "Frac": _field(np.array([1, 0, 2], dtype=np.int8)),
    }
    view = CompactGPView.from_permuted_map(
        ("PEEQ", "VolFrc", "Fstar", "Hydro"), np.arange(NELM), PERMUTED_TO_ORIGINAL
    )
    metadata = FieldSetMetadata(
        nelm=NELM,
        nnodes=8,
        ngp=NGP,
        nverts=8,
        dim=3,
        field_names=frozenset(fields),
        mode="compact",
    )
    field_set = FieldSet(fields, metadata, [], compact_gp_views={"plasticity": view})
    return SimpleNamespace(fields=field_set, **fields), storage


def _config():
    damage = SimpleNamespace(enabled=True, model="gtn")
    return SimpleNamespace(physics=SimpleNamespace(damage=damage), materials=[])


def _stagger(sim):
    from tifem.Sim_managers.strategies.staggered import StaggeredMultiPhysicsStrategy

    strategy = object.__new__(StaggeredMultiPhysicsStrategy)
    strategy._config = _config()
    strategy._sim = sim
    strategy._coupled_pf = False
    strategy._checked_standalone_thermal = False
    # As __init__ leaves it when no explicit mechanical sub-solver is built (no erosion driver).
    strategy._mech_sub = None
    return strategy


def _explicit_gtn(sim):
    from tifem.Sim_managers.strategies.explicit_dynamic_gtn import ExplicitDynamicGTNStrategy

    strategy = object.__new__(ExplicitDynamicGTNStrategy)
    strategy._mech_op = None
    strategy._config = _config()
    strategy._sim = sim
    return strategy


def test_compact_gauss_point_fields_are_written_by_original_element():
    sim, storage = _sim()
    expected = np.empty_like(storage)
    expected[PERMUTED_TO_ORIGINAL] = storage
    assert not np.array_equal(expected, storage)  # the view really permutes
    for strategy in (_stagger(sim), _explicit_gtn(sim)):
        fields = strategy._get_output_fields()
        np.testing.assert_array_equal(fields["peeq"], expected, err_msg=type(strategy).__name__)
        np.testing.assert_array_equal(fields["volfrc"], expected + 0.5)
        np.testing.assert_array_equal(fields["fstar"], expected + 0.25)


def test_stagger_writes_the_explicit_gtn_fields():
    sim, _storage = _sim()
    stagger = _stagger(sim)._get_output_fields()
    explicit = _explicit_gtn(sim)._get_output_fields()
    gtn_keys = {"volfrc", "frac", "fstar", "is_vanished", "ramp_counter", "hydro", "peeq"}
    assert gtn_keys <= explicit.keys()
    assert gtn_keys <= stagger.keys()
    for key in gtn_keys:
        np.testing.assert_array_equal(stagger[key], explicit[key], err_msg=key)
