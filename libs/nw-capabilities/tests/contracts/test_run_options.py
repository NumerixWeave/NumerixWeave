"""Run options: strict values, rules between fields, and the pointers of their errors."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from nw_capabilities.contracts import MachineFacts, OptionChoice, RunOptions, RunOptionsDescriptor
from nw_capabilities.run_refusals import run_option_diagnostics


def _pointers(payload: dict[str, Any]) -> list[str]:
    with pytest.raises(ValidationError) as raised:
        RunOptions.model_validate(payload)
    return [item.pointer for item in run_option_diagnostics(raised.value.errors())]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"backend": "metal"},
        {"processes": 2},
        {"processes": 2, "launcher": "loopback"},
        {"processes": 2, "backend": "cpu", "launcher": "loopback"},
        {"processes": 2, "backend": "cuda", "launcher": "torchrun", "devices": [3, 1]},
        {"processes": 1, "launcher": "none", "devices": [2]},
    ],
)
def test_consistent_options_validate_as_objects_and_as_json(payload: dict[str, Any]) -> None:
    from_object = RunOptions.model_validate(payload)

    assert RunOptions.model_validate_json(json.dumps(payload)) == from_object
    assert RunOptions.model_validate(from_object.model_dump(mode="json")) == from_object


@pytest.mark.parametrize(
    ("payload", "pointers"),
    [
        ({"processes": "4"}, ["/processes"]),
        ({"processes": True}, ["/processes"]),
        ({"processes": 2.0}, ["/processes"]),
        ({"processes": 0}, ["/processes"]),
        ({"processes": 65}, ["/processes"]),
        ({"backend": "CPU"}, ["/backend"]),
        ({"launcher": "mpiexec"}, ["/launcher"]),
        ({"device": [0]}, ["/device"]),
        ({"devices": []}, ["/devices"]),
        ({"devices": [-1]}, ["/devices"]),
        ({"devices": [1, 1], "processes": 2}, ["/devices"]),
        ({"devices": [0, 1]}, ["/devices", "/processes"]),
        ({"launcher": "loopback"}, ["/launcher", "/processes"]),
        ({"processes": 2, "launcher": "none"}, ["/launcher", "/processes"]),
        ({"processes": 2, "backend": "vulkan"}, ["/backend", "/processes"]),
        ({"processes": 2, "backend": "cuda", "launcher": "loopback"}, ["/launcher", "/backend"]),
        ({"processes": 2, "launcher": "torchrun"}, ["/launcher", "/backend"]),
    ],
)
def test_a_refused_value_is_located(payload: dict[str, Any], pointers: list[str]) -> None:
    assert _pointers(payload) == pointers


def test_an_unavailable_choice_states_a_reason() -> None:
    with pytest.raises(ValidationError, match="must state a reason"):
        OptionChoice(value="cuda", available=False)


def test_a_descriptor_keeps_fields_of_a_newer_minor_version() -> None:
    descriptor = RunOptionsDescriptor.model_validate(
        {
            "app_id": "mockapp",
            "supported": True,
            "machine": {
                "platform": "linux",
                "cpu_count": 4,
                "gpu_count": 0,
                "gpu_source": "none",
                "torch_installed": False,
                "gpu_names": [],
            },
            "queues": ["short"],
        }
    )

    assert descriptor.defaults == RunOptions()
    assert isinstance(descriptor.machine, MachineFacts)
    assert descriptor.machine.tree_stop is False
    dumped = descriptor.model_dump(mode="json")
    assert dumped["queues"] == ["short"]
    assert dumped["machine"]["gpu_names"] == []
