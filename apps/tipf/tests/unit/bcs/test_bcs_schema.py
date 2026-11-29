"""Field-keyed boundary schema: per-face kinds, periodic axis pairing, Dirichlet
value validation and forbidden extra keys."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from tipf.bcs.schema import (
    BCConfig,
    FaceBCConfig,
    FieldBCConfig,
)


def _mixed_field() -> dict:
    return {
        "x_min": {"kind": "dirichlet", "value": [1.0, 0.0, 0.0]},
        "x_max": {"kind": "neumann"},
        "y_min": {"kind": "periodic"},
        "y_max": {"kind": "periodic"},
        "z_min": {"kind": "neumann"},
        "z_max": {"kind": "neumann"},
    }


class TestBoundarySchema:
    @pytest.mark.unit
    def test_structured_binary_and_kks_policies(self) -> None:
        binary = BCConfig(fields={"phis": FieldBCConfig.uniform("periodic", 2)})
        assert binary.fields["phis"].periodic_axes == (0, 1)
        assert binary.fields["phis"].z_min is None

        kks = BCConfig.model_validate(
            {
                "fields": {
                    "phis": _mixed_field(),
                    "c": FieldBCConfig.uniform("neumann", 3).model_dump(),
                }
            }
        )
        assert isinstance(kks.fields["phis"].x_min, FaceBCConfig)
        assert kks.fields["phis"].x_min.value == [1.0, 0.0, 0.0]
        assert kks.fields["c"].x_min.kind == "neumann"

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("factory", "match"),
        [
            (lambda: FaceBCConfig(kind="periodic", extra_key=True), "extra_key"),
            (lambda: FieldBCConfig(x_min={"kind": "neumann"}, north={}), "north"),
            (lambda: BCConfig(fields={}, unexpected=True), "unexpected"),
        ],
    )
    def test_unknown_model_keys_are_forbidden(self, factory, match: str) -> None:
        with pytest.raises(ValidationError, match=match):
            factory()

    @pytest.mark.unit
    def test_periodic_faces_require_axis_pairs(self) -> None:
        with pytest.raises(ValidationError, match="matched axis pairs"):
            FieldBCConfig(
                x_min={"kind": "periodic"},
                x_max={"kind": "neumann"},
            )

        mixed_nonperiodic = FieldBCConfig(
            x_min={"kind": "dirichlet", "value": [0.25]},
            x_max={"kind": "neumann"},
        )
        assert mixed_nonperiodic.periodic_axes == ()

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "payload",
        [
            {"kind": "periodic", "value": [0.0]},
            {"kind": "dirichlet"},
            {"kind": "dirichlet", "value": []},
            {"kind": "dirichlet", "value": 1.0},
            {"kind": "dirichlet", "value": [math.inf]},
            {"kind": "dirichlet", "value": [math.nan]},
        ],
    )
    def test_face_value_rejections(self, payload: dict) -> None:
        with pytest.raises(ValidationError):
            FaceBCConfig.model_validate(payload)
