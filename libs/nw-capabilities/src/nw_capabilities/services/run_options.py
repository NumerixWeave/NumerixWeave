"""The run options of each app: asked once, kept, and completed with what the service knows."""

from __future__ import annotations

import threading
from typing import Any

from pydantic import ValidationError

from ..contracts import (
    DiagnosticSource,
    ErrorCode,
    MachineFacts,
    RunOptions,
    RunOptionsDescriptor,
)
from ..discovery import DuplicateProviderIdError
from ..machine import NO_TREE_STOP, gpu_count_error, probe_machine
from ..provider_runtime import (
    ProviderMethodMissing,
    ProviderRuntimeError,
    ProviderRuntimeTimeout,
)
from ..registry import ProviderRegistry, ProviderUnavailableError, UnknownAppError
from ..run_refusals import run_option_diagnostics
from . import (
    ServiceBoundaryError,
    ServicePolicy,
    boundary_error,
    ensure_payload_size,
    provider_timeout_error,
    refusal_error,
)

NO_RUN_OPTIONS = "This app has no run options."


def options_unsupported(app_id: str, reason: str) -> ServiceBoundaryError:
    """The refusal of options for an app that has none."""
    return refusal_error(
        ErrorCode.RUN_OPTIONS_UNSUPPORTED,
        f"{app_id} takes no run options",
        reason or NO_RUN_OPTIONS,
        app_id=app_id,
    )


def read_run_options(value: Any) -> RunOptions | None:
    """The run options in plain JSON data, refused as ``POST /api/runs`` refuses them."""
    if value is None:
        return None
    try:
        return RunOptions.model_validate(value)
    except ValidationError as exception:
        found = run_option_diagnostics(exception.errors(), source=DiagnosticSource.SERVICE)
        raise refusal_error(
            ErrorCode.RUN_OPTIONS_INVALID,
            "the run options are not valid",
            "; ".join(f"{item.pointer or '/'}: {item.message}" for item in found),
            found,
        ) from exception


class RunOptionsService:
    """Descriptors per app.

    An app that cannot describe its options still runs without them, so a missing or failing
    ``run_options()`` gives a descriptor with ``supported: false`` and is never recorded as a
    provider failure. Only an answer is kept; a failure is asked again, and so is a machine
    whose GPUs could not be counted.
    """

    def __init__(self, registry: ProviderRegistry, *, policy: ServicePolicy | None = None) -> None:
        self.registry = registry
        self.policy = policy or ServicePolicy()
        #: ``ProcessSupervisor.tree_stop_supported()``; the service sets it when it starts.
        self.tree_stop = False
        self._descriptors: dict[str, RunOptionsDescriptor] = {}
        self._machine: MachineFacts | None = None
        #: Clients ask for several apps at once; the slow probe then runs once.
        self._probing = threading.Lock()

    def describe(self, app_id: str, *, refresh: bool = False) -> RunOptionsDescriptor:
        """The descriptor for a client."""
        try:
            return self._descriptor(app_id, refresh=refresh)
        except (ProviderRuntimeError, ProviderRuntimeTimeout) as exception:
            return RunOptionsDescriptor(
                app_id=app_id,
                supported=False,
                unsupported_reason=f"This app could not list its run options: {exception}",
            )

    def for_start(self, app_id: str) -> RunOptionsDescriptor:
        """The descriptor for a start with options, which cannot go on without one.

        Raises:
            ServiceBoundaryError: the app has no options, or could not list them this time.
        """
        try:
            descriptor = self._descriptor(app_id)
        except ProviderRuntimeTimeout as exception:
            raise provider_timeout_error(app_id, "run_options", exception) from exception
        except ProviderRuntimeError as exception:
            raise refusal_error(
                ErrorCode.RUN_OPTIONS_UNSUPPORTED,
                f"{app_id} could not list its run options",
                str(exception),
                app_id=app_id,
            ) from exception
        if not descriptor.supported:
            raise options_unsupported(app_id, descriptor.unsupported_reason)
        return descriptor

    def _descriptor(self, app_id: str, *, refresh: bool = False) -> RunOptionsDescriptor:
        descriptor = None if refresh else self._descriptors.get(app_id)
        if descriptor is None:
            descriptor = self._ask(app_id, refresh=refresh)
        return self._with_tree_stop(descriptor)

    def _machine_facts(self, *, refresh: bool) -> MachineFacts:
        """The machine as asked by the service, outside the time budget of a provider call."""
        with self._probing:
            if refresh or self._machine is None or gpu_count_error(self._machine):
                self._machine = probe_machine()
            return self._machine

    def _ask(self, app_id: str, *, refresh: bool) -> RunOptionsDescriptor:
        try:
            target = self.registry.invocation_target(app_id)
        except UnknownAppError as exception:
            raise ServiceBoundaryError(exception.error, 404) from exception
        except ProviderUnavailableError as exception:
            incompatible = exception.error.code == ErrorCode.INCOMPATIBLE_PROVIDER_MAJOR
            raise ServiceBoundaryError(exception.error, 409 if incompatible else 503) from exception
        except DuplicateProviderIdError as exception:
            raise ServiceBoundaryError(exception.error, 409) from exception
        machine = self._machine_facts(refresh=refresh)
        try:
            raw = self.registry.workers.invoke(
                target,
                "run_options",
                (),
                timeout_seconds=self.policy.provider_timeout_seconds,
                start_timeout_seconds=self.policy.provider_start_timeout_seconds,
                directory=self.policy.provider_directory,
                machine=machine,
            )
        except ProviderMethodMissing:
            descriptor = RunOptionsDescriptor(
                app_id=app_id, supported=False, unsupported_reason=NO_RUN_OPTIONS
            )
        else:
            descriptor = self._validated(app_id, raw)
        if descriptor.machine is None or not gpu_count_error(descriptor.machine):
            self._descriptors[app_id] = descriptor
        return descriptor

    def _validated(self, app_id: str, raw: object) -> RunOptionsDescriptor:
        try:
            if not isinstance(raw, RunOptionsDescriptor):
                raise TypeError("run_options() must return RunOptionsDescriptor")
            descriptor = RunOptionsDescriptor.model_validate(
                raw.model_dump(mode="python", round_trip=True, warnings=False)
            )
            if descriptor.app_id != app_id:
                raise ValueError(f"the descriptor names app {descriptor.app_id!r}")
        except (TypeError, ValueError, ValidationError) as exception:
            raise boundary_error(
                "provider_output_invalid",
                f"provider returned an invalid descriptor from run_options(): {exception}",
                status_code=502,
                details={
                    "app_id": app_id,
                    "method": "run_options",
                    "expected_model": "RunOptionsDescriptor",
                },
            ) from exception
        ensure_payload_size(descriptor, policy=self.policy, response=True)
        return descriptor

    def _with_tree_stop(self, descriptor: RunOptionsDescriptor) -> RunOptionsDescriptor:
        """Only the service knows whether it can stop ranks that leave the process group."""
        update: dict[str, object] = {}
        if descriptor.machine is not None:
            update["machine"] = descriptor.machine.model_copy(update={"tree_stop": self.tree_stop})
        if not self.tree_stop:
            update["launchers"] = tuple(
                choice.model_copy(update={"available": False, "unavailable_reason": NO_TREE_STOP})
                if choice.value == "torchrun" and choice.available
                else choice
                for choice in descriptor.launchers
            )
        return descriptor.model_copy(update=update)


__all__ = ["NO_RUN_OPTIONS", "RunOptionsService", "options_unsupported", "read_run_options"]
