"""All pure elements of a composite-boxel run share one elastic integrator and a stiffness table.

Column of test_composite_boxel_restart.py: phases 0 and 1 anisotropic (phase 1 rotated by 90
degrees), phase 2 isotropic, two pair groups. Every pure element must take the row of its own
phase: the anisotropic law's Pattern-2 stiffness, or the isotropic stiffness of its card.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from _helpers.composite_boxel_column import column_labels, write_specimen

pytest.importorskip("torch")

# The restart test's deck and manager builders (tests import in importlib mode: load by path).
_SPEC = importlib.util.spec_from_file_location(
    "_composite_boxel_restart_deck", Path(__file__).with_name("test_composite_boxel_restart.py")
)
R = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(R)

from tifem.Sim_managers.config.schema import SimConfig


def _isotropic_pattern2(E, nu):
    lame = nu * E / ((nu + 1.0) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    C = np.zeros((6, 6))
    C[:3, :3] = lame
    C[np.arange(3), np.arange(3)] = lame + 2.0 * mu
    C[np.arange(3, 6), np.arange(3, 6)] = 2.0 * mu
    return C


def test_pure_elements_share_one_elastic_integrator(tmp_path, fresh_taichi_cpu_runtime_per_test):
    from tifem.FE_integrators.FE_integrator_Disp_CompositeBoxelElastic import (
        CompositeBoxelElasticIntegrator,
    )
    from tifem.FE_integrators.FE_integrator_Disp_Elastic import MechanicalIntegrator
    from tifem.Sim_managers.allocation.composite_boxel_geometry import (
        anisotropic_phase_laws,
        load_geometry,
    )

    labels = column_labels(6, 2.75)
    labels[18:] = 2
    write_specimen(tmp_path, labels)
    cfg = R._deck(tmp_path, "out", {})
    manager = R._manager(cfg)
    op = manager.components.fe_operators["mechanical"]

    integrators = [sub.integrator for sub in op.group_operators]
    # The elastic integrators: every integrator but the pair integrator.
    elastic = [i for i in integrators if i is not op.composite]
    assert len(integrators) == 2 and op.composite in integrators
    assert all(isinstance(i, MechanicalIntegrator) for i in elastic)
    assert len(elastic) == 1
    (integrator,) = elastic
    assert isinstance(integrator, CompositeBoxelElasticIntegrator)

    nelm = int(op.sim.NELM)
    pair = np.zeros(nelm, dtype=bool)
    for group in op.composite_integrators:
        pair[np.asarray(group.binding.element_ids)] = True
    card = integrator._card_of_element.to_numpy()
    assert np.all(card[pair] == -1) and np.all(card[~pair] >= 0)
    assert integrator._owned_count == int((~pair).sum())

    config = SimConfig(**cfg)
    laws = anisotropic_phase_laws(config)
    assert sorted(laws) == [0, 1]
    phase = np.asarray(load_geometry(config).mat_id, dtype=np.int64)
    table = integrator._C_table.to_numpy()
    expected = {p: np.asarray(laws[p].C_pattern2_np) for p in laws}
    expected[2] = _isotropic_pattern2(70.0e9, 0.25)
    # The two anisotropic phases differ (phase 1 is rotated), so a swapped row would fail.
    assert not np.allclose(expected[0], expected[1])
    seen = set()
    for element in np.flatnonzero(~pair):
        p = int(phase[element])
        np.testing.assert_allclose(table[card[element]], expected[p], rtol=1e-15, atol=0.0)
        seen.add(p)
    assert seen == {0, 1, 2}
