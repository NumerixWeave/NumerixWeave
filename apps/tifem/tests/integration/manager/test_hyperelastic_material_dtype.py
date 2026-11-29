"""MaterialFactory threads the requested ti_type into every hyperelastic model.

The dtype reaches every state-bundle member, the hardening carrier and the return-map
tolerance band (f64 vs f32).
"""

from __future__ import annotations

import inspect

import pytest
import taichi as ti


def _log_strain_associative_material(material_id: int = 0):
    """A ``log_strain_associative`` material (finite-strain state route)."""
    from tifem.Sim_managers.config.schema import MaterialConfig

    return MaterialConfig(
        id=material_id,
        regions=[1],
        type="Elastic",
        HyperElastic={
            "model": "log_strain_associative",
            "K": 1.6e11,
            "mu": 8.0e10,
            "Plastic": {
                "type": "PowerLawModel",
                "sigma0": 2.0e8,
                "eps0": 1.0e-3,
                "n": 0.2,
                "edot0": 1.0,
                "m": 0.0,
                "k": 0.0,
                "T_melt": 1800.0,
            },
        },
    )


def _carrier_dtypes(block) -> dict[str, object]:
    """Observable Taichi dtypes of a composed finite-strain behaviour's carriers.

    Reads **every** ``state_type`` STRUCT MEMBER — the types Taichi actually
    materializes for the per-Gauss-point state bundle — plus the hardening
    carrier's own ``float_ti``.  Deliberately NOT the call signature: a signature
    check would pass even if ``build_materials`` ignored the argument.

    All seven members are covered, not just the scalars: the three tensor members
    (``F``, ``F_t``, ``be_t``) are ``MatrixType``s whose ``.dtype`` is the element
    type, and a partial census could not rule out MIXED precision inside the
    bundle (f32 scalars beside an f64 deformation gradient), which is a worse
    failure than a uniformly mislabelled struct.
    """
    members = dict(block.state_type.members)
    assert set(members) == {"F", "F_t", "be_t", "ep_t", "dt", "temperature", "yield_scale"}, (
        f"state_type membership changed; the dtype census is no longer total: {sorted(members)}"
    )
    out = {}
    for name, member in members.items():
        # Matrix members expose the element type as ``.dtype``; scalar members
        # ARE the dtype.
        out[f"state.{name}"] = getattr(member, "dtype", member)
    out["hardening.float_ti"] = block.hardening.float_ti
    out["block.float_ti"] = block.float_ti
    return out


def _carrier_tolerances(block) -> dict[str, float]:
    """The return-map convergence tolerances ``ti_type`` also selects.

    ``ti_type`` does not only label the carriers: it drives
    ``ticonstit.bricks.anisotropic_plasticity.default_convergence_tolerances`` /
    ``convergence_tolerance_floor``, i.e. the local Newton solve's ACCEPTANCE
    band.  Carriers and band therefore move TOGETHER off the one argument; an f32
    request that lost ti_type produced a self-consistent f64/f64 pair that
    converged normally — a precision defect, not a convergence one.
    """
    return {
        "rel_tol": block.rel_tol,
        "abs_tol": block.abs_tol,
        "tol_floor": block._tol_floor,
    }


class TestHyperelasticMaterialDtype:
    """MaterialFactory honours the requested ti_type for hyperelastic materials."""

    def test_hyperelastic_materials_receive_the_requested_dtype(self):
        """An f32 sim must not silently get f64 hyperelastic carriers."""
        from tifem.Sim_managers.factories.material_factory import MaterialFactory

        mat = _log_strain_associative_material()
        expected_tolerances = {
            ti.f64: {"rel_tol": 1e-10, "abs_tol": 1e-10},
            ti.f32: {"rel_tol": 1e-5, "abs_tol": 1e-6},
        }
        for requested in (ti.f64, ti.f32):
            block = MaterialFactory.create([mat], ti_type=requested)[0]
            observed = _carrier_dtypes(block)
            assert len(observed) == 9, f"expected a 9-observable census, got {sorted(observed)}"
            for name, dtype in observed.items():
                assert dtype == requested, (
                    f"requested ti_type={requested} but carrier {name} materialized as {dtype}"
                )
            tolerances = _carrier_tolerances(block)
            for name, expected in expected_tolerances[requested].items():
                assert tolerances[name] == pytest.approx(expected, rel=1e-12), (
                    f"requested ti_type={requested} but the return map's "
                    f"{name} is {tolerances[name]} (expected {expected})"
                )
        # The f32 floor is the machine-epsilon guard that makes the band reachable;
        # the f64 floor is far below the f64 band and so never binds.
        f32_floor = _carrier_tolerances(MaterialFactory.create([mat], ti_type=ti.f32)[0])[
            "tol_floor"
        ]
        assert f32_floor == pytest.approx(1.9073486328125e-06, rel=1e-12)
        assert f32_floor > 1e-10, (
            "the f32 floor must exceed the f64 band — this is the CONDITIONAL that makes "
            "moving the band along with the carriers correct: an f64 band paired with f32 "
            "arithmetic would be unreachable. It is not a claim that an f64-carrier "
            "configuration failed to converge; it converged, in f64"
        )

    def test_every_hyperelastic_model_honours_requested_dtype(self):
        """All six hyperelastic models honour the requested dtype through MaterialFactory."""
        from ticonstit.HyperElastic import (
            HyperElasticHGO,
            HyperElasticNeoHookean,
            StVenantKirchhoff,
        )
        from ticonstit.LogStrainHill import LogStrainHill
        from ticonstit.LogStrainJ2 import LogStrainJ2
        from tifem.Sim_managers.config.schema import MaterialConfig
        from tifem.Sim_managers.factories.material_factory import MaterialFactory

        # (1) Every law constructor carries a ti_type knob defaulting to f64.
        for cls in (
            HyperElasticNeoHookean,
            HyperElasticHGO,
            StVenantKirchhoff,
            LogStrainJ2,
            LogStrainHill,
        ):
            params = inspect.signature(cls.__init__).parameters
            assert "ti_type" in params, f"{cls.__name__}.__init__ has no ti_type parameter"
            assert params["ti_type"].default == ti.f64, (
                f"{cls.__name__}.__init__ ti_type default changed from ti.f64"
            )

        # ...and the knob is FUNCTIONAL, not merely present: constructed directly
        # with ti_type=ti.f32 the law really carries f32. So nothing about the law
        # classes blocks dtype threading — any loss would be in the builder.
        direct = {
            "neo_hookean": HyperElasticNeoHookean(mu=8.0e10, kappa=1.6e11, ti_type=ti.f32),
            "stvenant_kirchhoff": StVenantKirchhoff(K=1.6e11, mu=8.0e10, ti_type=ti.f32),
            "log_strain_j2": LogStrainJ2(K=1.6e11, mu=8.0e10, H=1.0e9, tauy0=2.0e8, ti_type=ti.f32),
            "hgo": HyperElasticHGO(
                mu=8.0e10,
                kappa=1.6e11,
                fibers=[{"a0": [1.0, 0.0, 0.0], "k1": 1.0e8, "k2": 2.0}],
                ti_type=ti.f32,
            ),
            "log_strain_hill": LogStrainHill(
                K=1.6e11,
                mu=8.0e10,
                H=1.0e9,
                tauy0=2.0e8,
                coeffs=(0.5, 0.5, 0.5, 1.5, 1.5, 1.5),
                ti_type=ti.f32,
            ),
        }
        for name, law in direct.items():
            assert law.float_ti == ti.f32, (
                f"{name} ignored an explicit ti_type=ti.f32 at construction; the "
                "builder-forwarding check below would then be meaningless"
            )

        # (2) f32 in gives f32 out through the builder, for all five.
        blocks = {
            "neo_hookean": {"model": "neo_hookean", "mu": 8.0e10, "kappa": 1.6e11},
            "stvenant_kirchhoff": {"model": "stvenant_kirchhoff", "K": 1.6e11, "mu": 8.0e10},
            "log_strain_j2": {
                "model": "log_strain_j2",
                "K": 1.6e11,
                "mu": 8.0e10,
                "H": 1.0e9,
                "tauy0": 2.0e8,
            },
            "hgo": {
                "model": "hgo",
                "mu": 8.0e10,
                "kappa": 1.6e11,
                "fibers": [{"a0": [1.0, 0.0, 0.0], "k1": 1.0e8, "k2": 2.0}],
            },
            "log_strain_hill": {
                "model": "log_strain_hill",
                "K": 1.6e11,
                "mu": 8.0e10,
                "H": 1.0e9,
                "tauy0": 2.0e8,
                "F": 0.5,
                "G": 0.5,
                "Hc": 0.5,
                "L": 1.5,
                "M": 1.5,
                "N": 1.5,
            },
        }
        for name, he in blocks.items():
            mat = MaterialConfig(id=0, regions=[1], type="Elastic", HyperElastic=he)
            law = MaterialFactory.create([mat], ti_type=ti.f32)[0]
            assert law.float_ti == ti.f32, (
                f"an f32 request for '{name}' produced float_ti={law.float_ti}. Check "
                "that Mat_Obj_builder._build_hyperelastic forwards ctx.ti_type on every "
                "dispatch branch — a newly added law that does not accept ti_type would "
                "surface here."
            )

        # log_strain_associative must still honour the request alongside the other five.
        fixed = MaterialFactory.create([_log_strain_associative_material()], ti_type=ti.f32)[0]
        assert fixed.float_ti == ti.f32, (
            "log_strain_associative ignored an f32 request; the builder forwarding broke wholesale"
        )
