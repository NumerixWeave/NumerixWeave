"""The ``parallel`` config block: an experimental decomposition and its admission rule.

``parallel.decomposition: x_slab`` needs the run-level opt-in, its knobs need the
decomposition, the device transport ``nccl`` is accepted and listed as an experimental value
of its own, the reserved ``cuda_mpi`` is refused, binary Allen-Cahn and isotropic KKS with
explicit_fd and binary Allen-Cahn with imex_fd and with f64 implicit_fd are admitted, and
every combination without a distributed implementation is refused while the config validates,
naming the reason.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from nw_capabilities.experimental import experimental_options_in_use
from tipf.Sim_managers.config.schema import SimConfig

DEMOS = Path(__file__).resolve().parents[5] / "examples/pf/demos"
BINARY = DEMOS / "05_binary_allen_cahn_mixed_bc_3d/config.yaml"
KKS = DEMOS / "01a_three_phase_liquid_layer_gb_2d/config.yaml"


def _raw(path: Path = BINARY, **parallel: Any) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["parallel"] = {"decomposition": "x_slab", **parallel}
    raw["allow_experimental"] = True
    return raw


def test_default_is_serial_and_not_experimental() -> None:
    raw = yaml.safe_load(BINARY.read_text(encoding="utf-8"))
    cfg = SimConfig.model_validate(raw)
    assert cfg.parallel.decomposition == "none"
    assert experimental_options_in_use(cfg) == ()


def test_x_slab_without_opt_in_names_the_decomposition() -> None:
    raw = _raw()
    del raw["allow_experimental"]
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(raw)
    assert "parallel.decomposition" in str(caught.value)
    assert "allow_experimental: true" in str(caught.value)


def test_x_slab_with_opt_in_is_the_only_experimental_option() -> None:
    cfg = SimConfig.model_validate(_raw(check_halos=True))
    assert cfg.parallel.decomposition == "x_slab"
    assert cfg.parallel.check_halos is True
    assert experimental_options_in_use(cfg) == ("parallel.decomposition",)


@pytest.mark.parametrize(
    "knob", [{"transport": "host"}, {"transport": "nccl"}, {"check_halos": True}]
)
def test_knobs_need_a_decomposition(knob: dict[str, Any]) -> None:
    raw = yaml.safe_load(BINARY.read_text(encoding="utf-8"))
    raw["parallel"] = knob
    raw["allow_experimental"] = True
    with pytest.raises(ValidationError, match="apply only with"):
        SimConfig.model_validate(raw)


def test_reserved_cuda_mpi_transport_is_refused() -> None:
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(_raw(transport="cuda_mpi"))
    message = str(caught.value)
    assert "parallel.transport='cuda_mpi' is reserved" in message
    assert "Use 'auto', 'host', 'nccl' or 'nccl_native'" in message


@pytest.mark.parametrize("path", [BINARY, KKS])
@pytest.mark.parametrize("transport", ["nccl", "nccl_native"])
def test_nccl_transport_is_accepted_and_listed_as_experimental(path: Path, transport: str) -> None:
    cfg = SimConfig.model_validate(_raw(path, transport=transport, check_halos=True))
    assert cfg.parallel.transport == transport
    assert experimental_options_in_use(cfg) == (
        "parallel.decomposition",
        f"parallel.transport={transport!r}",
    )


@pytest.mark.parametrize("transport", ["nccl", "nccl_native"])
def test_nccl_transport_needs_the_opt_in_like_the_decomposition(transport: str) -> None:
    raw = _raw(transport=transport)
    del raw["allow_experimental"]
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(raw)
    assert f"parallel.transport={transport!r}" in str(caught.value)


@pytest.mark.parametrize("transport", ["auto", "host"])
def test_host_memory_transports_are_accepted(transport: str) -> None:
    cfg = SimConfig.model_validate(_raw(transport=transport))
    assert cfg.parallel.transport == transport


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        (
            lambda raw: raw["solver"].update(kind="implicit_fd", implicit={"krylov": "cg"}),
            "solver.implicit.krylov='cg': x_slab runs implicit_fd with 'gmres' and 'fgmres' only",
        ),
        (
            lambda raw: raw["solver"].update(kind="implicit_fd", implicit={"krylov": "bicgstab"}),
            "solver.implicit.krylov='bicgstab'",
        ),
        (
            lambda raw: (
                raw["solver"].update(kind="implicit_fd"),
                raw.setdefault("optimization", {}).update(ti_type="f32"),
            ),
            "optimization.ti_type='f32' with solver.kind='implicit_fd'",
        ),
        (
            lambda raw: raw["physics"].update(mechanical_coupling={"enabled": True}),
            "mechanical driving force",
        ),
    ],
    ids=["implicit_cg", "implicit_bicgstab", "implicit_f32", "mechanical"],
)
def test_unsupported_binary_combinations_are_refused(edit, reason: str) -> None:
    raw = _raw()
    edit(raw)
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(raw)
    assert "x_slab" in str(caught.value)
    assert reason in str(caught.value)


@pytest.mark.parametrize(
    "imex",
    [None, {"linear": "minres", "tol": 1e-9}, {"linear": "gmres"}, {"linear": "fgmres"}],
)
def test_binary_imex_is_admitted_with_every_linear_solver(imex: dict[str, Any] | None) -> None:
    from tipf.parallel.admission import x_slab_refusals

    raw = _raw()
    raw["solver"] = {"kind": "imex_fd"}
    if imex is not None:
        raw["solver"]["imex"] = imex
    cfg = SimConfig.model_validate(raw)
    assert x_slab_refusals(cfg) == ()


@pytest.mark.parametrize("implicit", [None, {"krylov": "gmres"}, {"krylov": "fgmres"}])
def test_binary_f64_implicit_is_admitted(implicit: dict[str, Any] | None) -> None:
    from tipf.parallel.admission import x_slab_refusals

    raw = _raw(check_halos=True)
    raw["solver"] = {"kind": "implicit_fd"}
    if implicit is not None:
        raw["solver"]["implicit"] = implicit
    cfg = SimConfig.model_validate(raw)
    assert cfg.optimization.ti_type == "f64"
    assert x_slab_refusals(cfg) == ()
    # No marker of its own: the decomposition's covers it.
    assert experimental_options_in_use(cfg) == ("parallel.decomposition",)


def test_isotropic_kks_explicit_is_admitted() -> None:
    from tipf.parallel.admission import x_slab_refusals

    cfg = SimConfig.model_validate(_raw(KKS))
    assert cfg.physics.model == "multiphase_kks"
    assert x_slab_refusals(cfg) == ()


def test_kks_imex_is_refused() -> None:
    raw = _raw(KKS)
    raw["solver"]["kind"] = "imex_fd"
    with pytest.raises(ValidationError, match=r"solver\.kind='imex_fd'"):
        SimConfig.model_validate(raw)


@pytest.mark.parametrize(
    "implicit",
    [
        None,
        {"krylov": "fgmres"},
        {"concentration_update": "explicit"},
        {"concentration_update": "subcycled", "subcycle": {"safety": 0.5}},
        {"concentration_update": "linearly_implicit", "concentration_linear": {"tol": 1e-9}},
    ],
)
def test_kks_implicit_is_admitted(implicit: dict[str, Any] | None) -> None:
    from tipf.parallel.admission import x_slab_refusals

    raw = _raw(KKS, check_halos=True)
    raw["solver"]["kind"] = "implicit_fd"
    if implicit is not None:
        raw["solver"]["implicit"] = implicit
    assert x_slab_refusals(SimConfig.model_validate(raw)) == ()


@pytest.mark.parametrize(
    ("implicit", "reason"),
    [
        ({"phi_gate": "live"}, "solver.implicit.phi_gate='live'"),
        ({"lagged_prefactor": False}, "solver.implicit.lagged_prefactor=False"),
        ({"krylov": "bicgstab"}, "solver.implicit.krylov='bicgstab'"),
    ],
)
def test_kks_implicit_options_without_a_distributed_step_are_refused(
    implicit: dict[str, Any], reason: str
) -> None:
    raw = _raw(KKS)
    raw["solver"].update(kind="implicit_fd", implicit=implicit)
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(raw)
    assert reason in str(caught.value)


def test_cubic_anisotropy_with_the_implicit_step_is_refused() -> None:
    raw = _raw(KKS)
    raw["solver"]["kind"] = "implicit_fd"
    raw["physics"]["anisotropy"] = {"kind": "cubic"}
    with pytest.raises(ValidationError, match="anisotropy"):
        SimConfig.model_validate(raw)


def test_kks_mechanical_forcing_is_refused() -> None:
    raw = _raw(KKS)
    raw["physics"]["mechanical_coupling"] = {"enabled": True}
    with pytest.raises(ValidationError, match="mechanical driving force"):
        SimConfig.model_validate(raw)


def test_cubic_anisotropy_is_refused_for_the_binary_model() -> None:
    raw = _raw()
    raw["physics"]["anisotropy"] = {"kind": "cubic", "zeta": 0.05, "angle_deg": 0.0}
    with pytest.raises(ValidationError, match="does not support anisotropy"):
        SimConfig.model_validate(raw)


@pytest.mark.parametrize("file_format", ["npz", "vti"])
def test_both_output_formats_are_admitted(file_format: str) -> None:
    """x_slab writes sharded NPZ dumps or VTI pieces with a .pvti index."""
    from tipf.parallel.admission import x_slab_refusals

    raw = _raw()
    raw["output"]["format"] = file_format
    assert x_slab_refusals(SimConfig.model_validate(raw)) == ()


def test_admission_reasons_are_listed_together() -> None:
    from tipf.parallel.admission import x_slab_refusals

    raw = _raw()
    raw["output"]["format"] = "npz"
    cfg = SimConfig.model_validate(raw)
    assert x_slab_refusals(cfg) == ()
    assert len(x_slab_refusals(cfg, mechanical_provider=True)) == 1
