"""Issue #533: the constrained one-point HEX8 block tangent is rank deficient without hourglass control.

On the N x N x N 00_elastic_smoke block (quarter-symmetry BCs, small strain, tangent at
u = 0), unstabilised reduced integration leaves 4N - 1 near-null modes in the free-DOF
block (lambda < 1e-8 lambda_max, the convention the issue was measured with);
``hourglass_control: deviatoric_fluctuation`` leaves none. The same holds for the algorithmic
J2 tangent of a block yielded in uniaxial strain (power-law material, 8x the yield strain):
plasticity softens the deviatoric response but the elastic stabilisation keeps every
hourglass mode stiff. A config that sets neither ``integration`` nor ``hourglass_control``
gets the full 2x2x2 HEX8 (the default since #533) and no near-null modes.
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti
from _helpers.hpmg_structured_mesh import (
    StructuredHex8Mesh,
    restore_session_taichi,
    smoke_raw_config,
)

from tifem.fe_operators.tangent_csr import assemble_global_tangent_csr

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_NEAR_NULL_RTOL = 1.0e-8
_YIELDED_STRAIN = 1.0e-2  # uniaxial strain e_zz; the yield strain is 250e6 / 200e9 = 1.25e-3
_POWER_LAW = {
    "type": "PowerLawSimp",
    "Plastic": {"sigma0": 250.0e6, "K": 500.0e6, "n": 1.0},
    "Physical": {"cp": 460.0, "taylor_quinney": 0.0},
}


def _free_block_spectrum(
    tmp_path, monkeypatch, n: int, hourglass_control: str | None, yielded: bool = False
) -> np.ndarray:
    """Eigenvalues of the free-DOF block of the constrained tangent at u = 0 (or yielded).

    ``hourglass_control=None`` drops both ``mesh.integration`` and ``mesh.hourglass_control``,
    so the schema defaults decide the element.
    """
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    monkeypatch.setattr(MeshFactory, "create", staticmethod(lambda _config: StructuredHex8Mesh(n)))
    raw = smoke_raw_config(tmp_path, "diagonal", integration="reduced")
    raw["physics"]["mechanics"]["formulation"] = "small_strain"
    if hourglass_control is None:
        del raw["mesh"]["integration"]
        raw["mesh"].pop("hourglass_control", None)
    else:
        raw["mesh"]["hourglass_control"] = hourglass_control
    if yielded:
        raw["materials"][0].update(_POWER_LAW)
    config = SimConfig(**raw)
    if hourglass_control is None:
        assert (config.mesh.integration, config.mesh.hourglass_control) == ("full", "none")
    manager = UnifiedSimManager(config=config)
    mech_op = manager.strategy.components.fe_operators["mechanical"]
    constraints = manager.strategy._get_constraints()
    constraints.apply_state(manager.Displacement, None)
    mask = np.ascontiguousarray(constraints.mask.to_numpy()).reshape(-1).astype(bool)
    if yielded:
        X = manager.position.to_numpy()
        u = np.zeros_like(X)
        u[:, 2] = _YIELDED_STRAIN * X[:, 2]
        manager.Displacement.from_numpy(u)
        manager.dt = 1.0  # quasi-static contract: the return map takes the strain increment
        mech_op.assemble_residual(manager.Displacement, manager, manager.Force)
        assert manager.PEEQ.to_numpy().min() > 0.0  # every Gauss point yielded
    mech_op.update_operator(state=None)
    A = assemble_global_tangent_csr(
        manager.Ktangent.to_numpy(), manager.domain_manager, int(manager.Nnodes), 3
    )
    free = np.flatnonzero(~mask)
    Af = A[free][:, free].toarray()
    return np.linalg.eigvalsh(0.5 * (Af + Af.T))


def _near_null(w: np.ndarray) -> int:
    return int(np.sum(w < _NEAR_NULL_RTOL * w[-1]))


@pytest.fixture
def spectrum(tmp_path):
    with pytest.MonkeyPatch.context() as monkeypatch:
        try:
            yield lambda n, mode, yielded=False: _free_block_spectrum(
                tmp_path, monkeypatch, n, mode, yielded
            )
        finally:
            restore_session_taichi()


def test_unstabilised_reduced_block_reproduces_the_mesh_scaling_null_space(spectrum):
    """Without stabilisation the near-null count is 4N - 1 (N = 2, 3), as recorded in the issue."""
    for n in (2, 3):
        assert _near_null(spectrum(n, "none")) == 4 * n - 1


def test_stabilised_reduced_block_has_no_near_null_modes(spectrum):
    """With deviatoric-fluctuation control the constrained block is positive definite (N = 2, 3, 4)."""
    for n in (2, 3, 4):
        w = spectrum(n, "deviatoric_fluctuation")
        assert _near_null(w) == 0, (n, w[:4])
        assert w[0] > 0.0


def test_yielded_block_spectrum_keeps_the_stabilisation(spectrum):
    """At 8x yield (N = 3) the J2 algorithmic tangent: 4N - 1 near-null modes unstabilised, none stabilised."""
    n = 3  # each manager recompiles after ti.reset (~17 s), so one size
    assert _near_null(spectrum(n, "none", yielded=True)) == 4 * n - 1
    w = spectrum(n, "deviatoric_fluctuation", yielded=True)
    assert _near_null(w) == 0, w[:4]
    assert w[0] > 0.0


def test_default_mesh_config_block_has_no_near_null_modes(spectrum):
    """Issue #533 default: no integration / hourglass key gives a positive-definite block (N = 2, 3)."""
    for n in (2, 3):
        w = spectrum(n, None)
        assert _near_null(w) == 0, (n, w[:4])
        assert w[0] > 0.0
