"""tifem's composite-boxel points through tifft's own local-CZM record give tifem's state.

tifem runs a laminate column (one element cut at ``c = 0.75`` by a plane normal to x, uniaxial
strain) into softening. At every step the Gauss-point strains of the cut element, its tiprpo
geometry and the committed interface damage are handed to tifft's local-CZM record
(``tifft.domains.local_czm_fields``: interface-card parsing, ``a_gamma``, slot assignment and
device solve), solved there from a cold start. What this shows:

- the two apps parse the same ``composite_boxel.interface`` card into the same law;
- the local solution along this path does not depend on cold against warm start (tifem warm
  starts from the committed jump, the tifft record here starts from zero);
- the column's kinematics and equilibrium hold from tifem's own outputs (stress times the
  interface compliance plus the opening equals the end displacement).

It is not an FFT solve: the FEM-against-FFT comparison is
``test_composite_boxel_tifem_tifft_fft_laminate.py``.
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pytest

ti = pytest.importorskip("taichi")
pytest.importorskip("torch")

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "apps" / "tifem" / "tests"))

from _helpers.composite_boxel_column import (
    WEAK,
    H,
    column_labels,
    composite_deck,
    uniaxial_strain_bcs,
    write_specimen,
)

C = 0.75
E0, E1 = 100.0e9, 40.0e9


@pytest.fixture
def _fresh_taichi():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN, offline_cache=False)
    yield
    gc.collect()
    ti.reset()


def test_tifft_local_record_reproduces_tifem_points_along_softening(tmp_path, _fresh_taichi):
    from ticonstit.utils.elastic_tensor import isotropic_C4_from_Ev
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager
    from tifft.domains.local_czm_fields import (
        build_local_czm_record,
        resolve_interface_law,
        solve_local_czm_record,
    )
    from tifft.Sim_managers.config.schema import CompositeBoxelInterfaceConfig

    _mesh, geom = write_specimen(tmp_path, column_labels(6, 2.0 + C))
    table = [[0.0, 0.0], [1.0, 5.0e-6]]
    raw = composite_deck(
        tmp_path,
        dirichlet=uniaxial_strain_bcs({"type": "tabular", "table": table}),
        n_steps=8,
        output_fields=("displacement",),
    )
    manager = UnifiedSimManager(config=SimConfig(**raw))
    strategy = manager.strategy
    strategy.initialize()
    (pair,) = strategy._mech_op.composite_integrators
    ngp = pair.nGP

    # tifft parses the identical interface card.
    tifft_iface = CompositeBoxelInterfaceConfig(**raw["composite_boxel"]["interface"])
    record = build_local_czm_record(
        np.repeat(geom.normal[2:3], ngp, axis=0),
        np.repeat(geom.a_gamma[2:3], ngp),
        np.full(ngp, geom.c_plus[2]),
        np.full(ngp, 1.0 - geom.c_plus[2]),
        np.zeros(ngp, dtype=np.int32),
        isotropic_C4_from_Ev(E0, 0.0),
        isotropic_C4_from_Ev(E1, 0.0),
        resolve_interface_law(tifft_iface),
    )

    Phi = H * (2 / E0 + C / E0 + (1 - C) / E1 + 3 / E1)
    worst_stress, worst_z, worst_closed = 0.0, 0.0, 0.0
    z_max = 0.0
    for step in range(8):
        z_committed = pair.accepted_damage()[0].copy()
        result = strategy._advance_execution_step(step)
        assert result.converged
        strategy._time = result.time
        strain = manager.Strain.to_numpy()[2]  # (nGP, 6) Voigt, tensorial shear
        eps = np.zeros((ngp, 3, 3))
        for a, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
            eps[:, i, j] = eps[:, j, i] = strain[:, a]
        record.z_accepted.from_numpy(z_committed)
        record.device.eps_record.from_numpy(eps)
        solve_local_czm_record(record, with_tangent=False, use_q_cache=False)
        s_tifft = record.stress_cache.to_numpy()[:, 0, 0]
        s_tifem = manager.Stress.to_numpy()[2, :, 0]
        scale = WEAK["t0n"]
        worst_stress = max(worst_stress, np.abs(s_tifft - s_tifem).max() / scale)
        z_tifem = pair.accepted_damage()[0]
        worst_z = max(worst_z, np.abs(record.z.to_numpy() - z_tifem).max())
        U = float(manager.Displacement.to_numpy()[:, 0].max())
        s_open = float(pair.interface_outputs()["interface_s"][0, :, 0].mean())
        sigma_bar = float(manager.Stress.to_numpy()[..., 0].mean())
        worst_closed = max(worst_closed, abs(sigma_bar * Phi + s_open - U) / U)
        z_max = max(z_max, float(z_tifem.max()))
    assert z_max > 0.9, z_max
    # Measured: stress 3.7e-15 of t0, damage 1.1e-16, closed-form kinematics 1.9e-16 (CPU f64).
    assert worst_stress < 1.0e-10, worst_stress
    assert worst_z < 1.0e-10, worst_z
    assert worst_closed < 1.0e-9, worst_closed
