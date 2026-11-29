"""``LoadingConfig`` component validation and ``MacroDeformationGradientStrategy`` increments.

F-control takes all nine ``F_ij``; the strategy starts from ``barF = I`` and hands
``dbarF = barF_target - barF_prev`` to the mechanics each step.
"""

from __future__ import annotations

import numpy as np
import pytest

from tifft.Sim_managers.config.schema import LoadingComponentEntry, LoadingConfig
from tifft.Sim_managers.strategies.base import StepResult
from tifft.Sim_managers.strategies.macro_deformation_gradient import (
    MacroDeformationGradientStrategy,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_f_config(components: dict[str, float]) -> LoadingConfig:
    """Build a deformation_gradient LoadingConfig from a {field: value} dict."""
    # All 9 F components must be present; caller supplies only the non-identity
    # ones, so we fill the identity defaults first.
    identity_defaults = {
        "F_xx": 1.0,
        "F_xy": 0.0,
        "F_xz": 0.0,
        "F_yx": 0.0,
        "F_yy": 1.0,
        "F_yz": 0.0,
        "F_zx": 0.0,
        "F_zy": 0.0,
        "F_zz": 1.0,
    }
    merged = {**identity_defaults, **components}
    entries = [LoadingComponentEntry(field=k, value=v) for k, v in merged.items()]
    return LoadingConfig(control="deformation_gradient", components=entries)


def _make_strain_config() -> LoadingConfig:
    """Build the canonical 6-component strain LoadingConfig."""
    entries = [
        LoadingComponentEntry(field="eps_xx", value=0.0),
        LoadingComponentEntry(field="eps_yy", value=0.0),
        LoadingComponentEntry(field="eps_zz", value=0.0),
        LoadingComponentEntry(field="eps_xy", value=0.0),
        LoadingComponentEntry(field="eps_yz", value=0.0),
        LoadingComponentEntry(field="eps_zx", value=0.0),
    ]
    return LoadingConfig(control="strain", components=entries)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestMacroDeformationGradientLoading:
    """Deformation-gradient loading config and strategy increments."""

    def test_loading_config_f_control_parsed_with_9_components(self):
        """LoadingConfig with control='deformation_gradient' parses all 9 F components."""
        # Case-3 large shear: F[0,1] = 1.0 (F_xy = 1.0), all others at identity.
        cfg = _make_f_config({"F_xy": 1.0})

        assert cfg.control == "deformation_gradient"
        assert len(cfg.components) == 9

        # Build a field→value map for easy inspection.
        field_map = {e.field: e.value for e in cfg.components}
        assert set(field_map.keys()) == {
            "F_xx",
            "F_xy",
            "F_xz",
            "F_yx",
            "F_yy",
            "F_yz",
            "F_zx",
            "F_zy",
            "F_zz",
        }

        # F_xy (case-3 shear component) must be 1.0.
        assert field_map["F_xy"] == 1.0

        # Diagonal must be identity, remaining off-diagonals zero.
        assert field_map["F_xx"] == 1.0
        assert field_map["F_yy"] == 1.0
        assert field_map["F_zz"] == 1.0
        assert field_map["F_xz"] == 0.0
        assert field_map["F_yx"] == 0.0
        assert field_map["F_yz"] == 0.0
        assert field_map["F_zx"] == 0.0
        assert field_map["F_zy"] == 0.0

        # Incomplete component set must fail at validation time.
        with pytest.raises(Exception, match="missing"):
            LoadingConfig(
                control="deformation_gradient",
                components=[LoadingComponentEntry(field="F_xx", value=1.0)],
            )

        # Extra/unknown fields must also fail.
        all_9 = [
            LoadingComponentEntry(field=k, value=v)
            for k, v in {
                "F_xx": 1.0,
                "F_xy": 0.0,
                "F_xz": 0.0,
                "F_yx": 0.0,
                "F_yy": 1.0,
                "F_yz": 0.0,
                "F_zx": 0.0,
                "F_zy": 0.0,
                "F_zz": 1.0,
            }.items()
        ]
        all_9.append(LoadingComponentEntry(field="eps_xx", value=0.0))
        with pytest.raises(Exception, match="unknown"):
            LoadingConfig(control="deformation_gradient", components=all_9)

    def test_f_control_single_step_applied_as_barf_minus_barf_t(self):
        """Case-3 single large step F[0,1]+=1.0 is applied as (barF - barF_t)."""
        # Target barF for case 3: identity + shear F_xy = 1.0.
        barF_target = np.eye(3, dtype=np.float64)
        barF_target[0, 1] = 1.0  # F[0,1] += 1.0

        received_increments: list[np.ndarray] = []

        def mech_step(step_idx: int, dbarF: np.ndarray, dt: float) -> dict:
            received_increments.append(dbarF.copy())
            return {"converged": True}

        strategy = MacroDeformationGradientStrategy(
            n_steps=1,
            loading_fn=lambda _step: barF_target.copy(),
            mech_step=mech_step,
        )

        results = list(strategy.execute())
        assert len(results) == 1
        assert isinstance(results[0], StepResult)

        # Only one increment was applied.
        assert len(received_increments) == 1
        dbarF = received_increments[0]

        # barF_t at step 0 is the identity (undeformed reference).
        expected_increment = barF_target - np.eye(3)
        np.testing.assert_array_almost_equal(
            dbarF,
            expected_increment,
            decimal=14,
            err_msg=(
                "The macro increment dbarF = barF_target - barF_t must match "
                "the expected (I + e_01) - I = e_01 exactly."
            ),
        )

        # Confirm the off-diagonal shear is 1.0 and everything else is 0.
        assert dbarF[0, 1] == pytest.approx(1.0)
        zero_mask = np.ones((3, 3), dtype=bool)
        zero_mask[0, 1] = False
        assert np.allclose(dbarF[zero_mask], 0.0)

        # Also verify the StepResult carries barF and dbarF diagnostics.
        assert "barF" in results[0].diagnostics
        assert "dbarF" in results[0].diagnostics
        np.testing.assert_array_almost_equal(np.array(results[0].diagnostics["barF"]), barF_target)

    def test_f_control_ramp_schedule_produces_per_step_barf(self):
        """Incremental/ramp schedule produces the right per-step barF."""
        n_steps = 50
        lam_max = 0.5  # final stretch magnitude

        def pure_shear_barF(step_idx: int) -> np.ndarray:
            """Multiplicative pure-shear ramp: barF = diag(1+λ, 1/(1+λ), 1)."""
            lam = lam_max * (step_idx + 1) / n_steps
            F = np.diag([1.0 + lam, 1.0 / (1.0 + lam), 1.0])
            return F

        received_increments: list[np.ndarray] = []

        def mech_step(step_idx: int, dbarF: np.ndarray, dt: float) -> dict:
            received_increments.append(dbarF.copy())
            return {}

        strategy = MacroDeformationGradientStrategy(
            n_steps=n_steps,
            loading_fn=pure_shear_barF,
            mech_step=mech_step,
        )

        results = list(strategy.execute())
        assert len(results) == n_steps

        # Reconstruct cumulative barF from increments and compare.
        barF_cumulative = np.eye(3, dtype=np.float64)
        for step_idx, dbarF in enumerate(received_increments):
            barF_cumulative += dbarF
            expected_barF = pure_shear_barF(step_idx)
            np.testing.assert_array_almost_equal(
                barF_cumulative,
                expected_barF,
                decimal=13,
                err_msg=(
                    f"Cumulative barF at step {step_idx} should match pure_shear_barF({step_idx})."
                ),
            )

        # Verify final step barF values.
        lam_final = lam_max
        assert barF_cumulative[0, 0] == pytest.approx(1.0 + lam_final, rel=1e-12)
        assert barF_cumulative[1, 1] == pytest.approx(1.0 / (1.0 + lam_final), rel=1e-12)
        assert barF_cumulative[2, 2] == pytest.approx(1.0, rel=1e-12)

        # Each step's increment must be the finite diff of the ramp.
        for step_idx in range(n_steps):
            barF_now = pure_shear_barF(step_idx)
            barF_prev = pure_shear_barF(step_idx - 1) if step_idx > 0 else np.eye(3)
            expected_d = barF_now - barF_prev
            np.testing.assert_array_almost_equal(
                received_increments[step_idx],
                expected_d,
                decimal=13,
                err_msg=f"Increment mismatch at step {step_idx}.",
            )

    def test_strain_control_loading_validation(self):
        """Strain control takes exactly the six Voigt components."""
        # 1. Schema parses correctly with 6 Voigt components.
        cfg = _make_strain_config()
        assert cfg.control == "strain"
        assert len(cfg.components) == 6
        field_names = {e.field for e in cfg.components}
        assert field_names == {
            "eps_xx",
            "eps_yy",
            "eps_zz",
            "eps_xy",
            "eps_yz",
            "eps_zx",
        }

        # 2. Missing fields still fail.
        with pytest.raises(Exception, match="missing"):
            LoadingConfig(
                control="strain",
                components=[LoadingComponentEntry(field="eps_xx", value=0.0)],
            )

        # 3. Duplicate fields still fail.
        dupl = [
            LoadingComponentEntry(field="eps_xx", value=0.0),
            LoadingComponentEntry(field="eps_xx", value=0.0),
            LoadingComponentEntry(field="eps_yy", value=0.0),
            LoadingComponentEntry(field="eps_zz", value=0.0),
            LoadingComponentEntry(field="eps_xy", value=0.0),
            LoadingComponentEntry(field="eps_yz", value=0.0),
            LoadingComponentEntry(field="eps_zx", value=0.0),
        ]
        with pytest.raises(Exception, match="duplicate"):
            LoadingConfig(control="strain", components=dupl)

        # 4. Extra fields still fail.
        extra = [
            LoadingComponentEntry(field="eps_xx", value=0.0),
            LoadingComponentEntry(field="eps_yy", value=0.0),
            LoadingComponentEntry(field="eps_zz", value=0.0),
            LoadingComponentEntry(field="eps_xy", value=0.0),
            LoadingComponentEntry(field="eps_yz", value=0.0),
            LoadingComponentEntry(field="eps_zx", value=0.0),
            LoadingComponentEntry(field="F_xx", value=1.0),  # not a Voigt field
        ]
        with pytest.raises(Exception, match="unknown"):
            LoadingConfig(control="strain", components=extra)
