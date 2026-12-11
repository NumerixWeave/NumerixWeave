"""The ``parallel`` config block: an experimental decomposition and its admission rule.

``parallel.decomposition: x_slab`` needs the run-level opt-in, its knobs need the
decomposition, the device transport ``nccl`` is accepted and listed as an experimental value
of its own, the reserved ``cuda_mpi`` is refused, binary Allen-Cahn and isotropic KKS with
explicit_fd and binary Allen-Cahn with MINRES imex_fd are admitted, and every combination
without a distributed implementation is refused while the config validates, naming the
reason.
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
            lambda raw: raw["solver"].update(kind="imex_fd", imex={"linear": "gmres"}),
            "solver.imex.linear='gmres'",
        ),
        (
            lambda raw: raw["solver"].update(kind="imex_fd", imex={"linear": "fgmres"}),
            "solver.imex.linear='fgmres'",
        ),
        (lambda raw: raw["solver"].update(kind="implicit_fd"), "solver.kind='implicit_fd'"),
        (
            lambda raw: raw["physics"].update(mechanical_coupling={"enabled": True}),
            "mechanical driving force",
        ),
    ],
    ids=["imex_gmres", "imex_fgmres", "implicit", "mechanical"],
)
def test_unsupported_binary_combinations_are_refused(edit, reason: str) -> None:
    raw = _raw()
    edit(raw)
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(raw)
    assert "x_slab" in str(caught.value)
    assert reason in str(caught.value)


@pytest.mark.parametrize("imex", [None, {"linear": "minres"}, {"linear": "minres", "tol": 1e-9}])
def test_binary_minres_imex_is_admitted(imex: dict[str, Any] | None) -> None:
    from tipf.parallel.admission import x_slab_refusals

    raw = _raw()
    raw["solver"] = {"kind": "imex_fd"}
    if imex is not None:
        raw["solver"]["imex"] = imex
    cfg = SimConfig.model_validate(raw)
    assert x_slab_refusals(cfg) == ()


def test_isotropic_kks_explicit_is_admitted() -> None:
    from tipf.parallel.admission import x_slab_refusals

    cfg = SimConfig.model_validate(_raw(KKS))
    assert cfg.physics.model == "multiphase_kks"
    assert x_slab_refusals(cfg) == ()


@pytest.mark.parametrize("kind", ["imex_fd", "implicit_fd"])
def test_kks_without_an_explicit_step_is_refused(kind: str) -> None:
    raw = _raw(KKS)
    raw["solver"]["kind"] = kind
    with pytest.raises(ValidationError, match=f"solver.kind='{kind}'"):
        SimConfig.model_validate(raw)


def test_kks_mechanical_forcing_is_refused() -> None:
    raw = _raw(KKS)
    raw["physics"]["mechanical_coupling"] = {"enabled": True}
    with pytest.raises(ValidationError, match="mechanical driving force"):
        SimConfig.model_validate(raw)


def test_cubic_anisotropy_is_refused() -> None:
    raw = _raw()
    raw["physics"]["anisotropy"] = {"kind": "cubic"}
    with pytest.raises(ValidationError, match="anisotropy"):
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
