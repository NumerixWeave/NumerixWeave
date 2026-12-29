"""Long-lived provider processes behind a killable boundary.

Importing an application takes seconds (Taichi, PyTorch), so every app keeps one worker
process that imports it once and then answers calls. The parent sends only entry-point
identity plus JSON/shared-contract arguments, one request per line; the worker invokes one
allowlisted protocol method and returns one JSON/shared-contract line.

A call that exceeds its time budget kills the worker and waits for it to end, so provider
code cannot keep running after a timeout response; the next call starts a new worker. The
import has its own, longer budget, because it says nothing about the call.

A provider that refuses a document raises an exception with a ``diagnostics`` tuple. That is an
answer about the document, not a fault of the provider, so it returns as data and reaches the
caller as :class:`ProviderRefusal`.
"""

from __future__ import annotations

import base64
import contextlib
import importlib.metadata
import inspect
import io
import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .contracts import (
    AppManifest,
    AuthoringProfile,
    Catalog,
    Diagnostic,
    DocumentEnvelope,
    DocumentSource,
    ErrorCode,
    EvaluationResult,
    MachineFacts,
    MigrationResult,
    OperationRequest,
    OperationResult,
    OperationSpec,
    ParseResult,
    RecognitionCandidate,
    RenderProfile,
    RenderResult,
    RunOptions,
    RunOptionsDescriptor,
    RunSpec,
    SchemaBundle,
    SemanticVersion,
    SourceFormat,
    Template,
    Workflow,
)
from .input_files import provide_usable_folders
from .machine import provide_machine_facts
from .provider import DocumentRefusedError, ProviderRegistration
from .run_refusals import REFUSAL_CODES

#: Budget for importing an application, once per worker process. On a cold disk this takes
#: far longer than any call, and it must not count against the call that came first.
DEFAULT_PROVIDER_START_TIMEOUT_SECONDS = 120.0
#: Bytes of a dead worker's standard error quoted in the failure message.
_STDERR_TAIL_BYTES = 4000
#: How long the workers may take to end when they are asked to, before they are killed.
_END_GRACE_SECONDS = 1.0

_MODEL_TYPES: dict[str, type[BaseModel]] = {
    model.__name__: model
    for model in (
        AppManifest,
        AuthoringProfile,
        Catalog,
        DocumentEnvelope,
        DocumentSource,
        EvaluationResult,
        MigrationResult,
        OperationRequest,
        OperationResult,
        OperationSpec,
        ParseResult,
        RecognitionCandidate,
        RenderResult,
        RunOptions,
        RunOptionsDescriptor,
        RunSpec,
        SchemaBundle,
        SemanticVersion,
        Template,
        Workflow,
    )
}
_ENUM_TYPES: dict[str, type[Enum]] = {enum.__name__: enum for enum in (RenderProfile, SourceFormat)}
_METHOD_ARITY = {
    "authoring_profile": (0,),
    "catalogs": (0,),
    "evaluate": (1,),
    "invoke_operation": (1,),
    "manifest": (0,),
    "migrate": (2,),
    "normalize": (1,),
    "operations": (0,),
    "parse": (2,),
    "prepare_run": (1, 2),
    "recognize": (2,),
    "render": (3,),
    "run_options": (0,),
    "schemas": (0,),
    "templates": (0,),
    "workflows": (0,),
}


@dataclass(frozen=True)
class ProviderInvocationTarget:
    """Importable selected-provider identity copied from installed metadata."""

    app_id: str
    provider_id: str
    entry_point_group: str
    entry_point_name: str
    entry_point_value: str
    distribution_version: str = ""

    def model_dump(self) -> dict[str, str]:
        return {
            "app_id": self.app_id,
            "provider_id": self.provider_id,
            "entry_point_group": self.entry_point_group,
            "entry_point_name": self.entry_point_name,
            "entry_point_value": self.entry_point_value,
        }  # the version only separates workers of a reinstalled provider


class ProviderRuntimeTimeout(TimeoutError):
    """A worker was killed and reaped after exceeding a time budget.

    ``stage`` tells a slow import (``provider-start``) from a slow call (``provider-call``).
    """

    def __init__(self, stage: str, timeout_seconds: float) -> None:
        self.stage = stage
        self.timeout_seconds = timeout_seconds
        super().__init__(f"{stage} exceeded its {timeout_seconds:.3f}s time budget")


class ProviderRuntimeError(RuntimeError):
    """A contained provider or transport failure."""

    def __init__(self, exception_type: str, message: str) -> None:
        self.exception_type = exception_type
        super().__init__(message)


class ProviderLoadError(ProviderRuntimeError):
    """The worker could not import or construct the provider."""


class ProviderRefusal(RuntimeError):
    """The provider works and refuses this document; ``diagnostics`` say why.

    ``code`` is ``document_refused``, or for a run one of
    :data:`nw_capabilities.run_refusals.REFUSAL_CODES`.
    """

    def __init__(
        self,
        message: str,
        diagnostics: tuple[Diagnostic, ...] = (),
        code: str = ErrorCode.RUN_REFUSED,
    ) -> None:
        self.diagnostics = diagnostics
        self.code = code
        super().__init__(message)


class ProviderMethodMissing(RuntimeError):
    """The provider does not implement this optional method, or not with these arguments."""


def _encode_value(value: Any) -> dict[str, Any]:
    if isinstance(value, bytes):
        return {"kind": "bytes", "value": base64.b64encode(value).decode("ascii")}
    if isinstance(value, BaseModel):
        model_name = type(value).__name__
        if model_name not in _MODEL_TYPES:
            raise TypeError(f"unsupported provider contract model {model_name!r}")
        return {
            "kind": "model",
            "type": model_name,
            "value": value.model_dump(mode="json", round_trip=True, warnings=False),
        }
    if isinstance(value, Enum):
        enum_name = type(value).__name__
        if enum_name not in _ENUM_TYPES:
            raise TypeError(f"unsupported provider contract enum {enum_name!r}")
        return {"kind": "enum", "type": enum_name, "value": value.value}
    if isinstance(value, tuple):
        return {"kind": "tuple", "value": [_encode_value(item) for item in value]}
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exception:
        raise TypeError("provider value is not JSON-compatible") from exception
    return {"kind": "json", "value": value}


def _decode_value(payload: dict[str, Any], *, validate_models: bool) -> Any:
    kind = payload.get("kind")
    if kind == "bytes":
        return base64.b64decode(str(payload["value"]), validate=True)
    if kind == "model":
        model_name = str(payload["type"])
        model = _MODEL_TYPES.get(model_name)
        if model is None:
            raise TypeError(f"unsupported provider contract model {model_name!r}")
        value = payload["value"]
        if not isinstance(value, dict):
            raise TypeError(f"serialized {model_name} must be an object")
        if validate_models:
            return model.model_validate(value)
        # Preserve a hostile model_construct() result for the parent boundary
        # validator instead of accepting it in the transport codec.
        return model.model_construct(**value)
    if kind == "enum":
        enum_name = str(payload["type"])
        enum = _ENUM_TYPES.get(enum_name)
        if enum is None:
            raise TypeError(f"unsupported provider contract enum {enum_name!r}")
        return enum(payload["value"])
    if kind == "tuple":
        values = payload["value"]
        if not isinstance(values, list):
            raise TypeError("serialized tuple must be an array")
        return tuple(_decode_value(item, validate_models=validate_models) for item in values)
    if kind == "json":
        return payload.get("value")
    raise TypeError(f"unsupported provider runtime payload kind {kind!r}")


def _probe_environment() -> dict[str, str]:
    environment = os.environ.copy()
    paths = tuple(dict.fromkeys(os.path.abspath(path or os.getcwd()) for path in sys.path))
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    return environment


def _popen_group_options() -> dict[str, Any]:
    if os.name == "posix":
        return {"start_new_session": True}
    if os.name == "nt":  # pragma: no cover - exercised on Windows CI
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {}


def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
    """Kill the worker with everything it started, and reap it."""
    if process.poll() is None:
        if os.name == "posix":
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        elif os.name == "nt":  # pragma: no cover - exercised on Windows CI
            completed = subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if completed.returncode != 0 and process.poll() is None:
                process.kill()
        else:  # pragma: no cover - defensive portability fallback
            process.kill()
    process.wait()


def _end_processes(processes: list[subprocess.Popen[str]]) -> None:
    """Ask workers to end, wait a short time for all of them together, and kill the rest.

    A worker leads its own process group. The whole group is asked and killed, because what a
    worker has started can outlive it.
    """
    if os.name == "posix":
        running = [process for process in processes if process.poll() is None]
        for process in running:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGTERM)
        deadline = time.monotonic() + _END_GRACE_SECONDS
        for process in running:
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=max(0.0, deadline - time.monotonic()))
        for process in running:
            # macOS answers with a permission error when only ended processes are left.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
    for process in processes:
        _terminate_process_tree(process)


class _Worker:
    """One provider process and the thread that reads its replies."""

    def __init__(self, target: ProviderInvocationTarget) -> None:
        # A file instead of a pipe: nobody reads the worker's standard error while it runs,
        # and a full pipe would block it.
        self._stderr = tempfile.TemporaryFile()  # noqa: SIM115 - lives as long as the worker
        self.process = subprocess.Popen(
            [sys.executable, "-m", "nw_capabilities.provider_runtime"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            text=True,
            encoding="utf-8",
            env=_probe_environment(),
            **_popen_group_options(),
        )
        self._replies: queue.SimpleQueue[str | None] = queue.SimpleQueue()
        threading.Thread(target=self._read_replies, name="nw-provider-replies", daemon=True).start()
        self.target = target

    def _read_replies(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            for line in self.process.stdout:
                self._replies.put(line)
        self._replies.put(None)

    def _exchange(
        self, request: dict[str, Any], *, stage: str, timeout_seconds: float
    ) -> dict[str, Any]:
        line = json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False)
        with contextlib.suppress(OSError):  # a dead worker is reported by the reader below
            self.process.stdin.write(line + "\n")
            self.process.stdin.flush()
        try:
            reply = self._replies.get(timeout=timeout_seconds)
        except queue.Empty as exception:
            raise ProviderRuntimeTimeout(stage, timeout_seconds) from exception
        if reply is None:
            raise ProviderRuntimeError("ProviderRuntimeTransportError", self._last_words())
        try:
            payload = json.loads(reply)
        except json.JSONDecodeError as exception:
            raise ProviderRuntimeError("ProviderRuntimeTransportError", str(exception)) from None
        if not isinstance(payload, dict):
            raise ProviderRuntimeError("ProviderRuntimeTransportError", "reply is not an object")
        return payload

    def _last_words(self) -> str:
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.process.wait(timeout=1.0)
        self._stderr.seek(0, os.SEEK_END)
        self._stderr.seek(max(0, self._stderr.tell() - _STDERR_TAIL_BYTES))
        tail = self._stderr.read().decode("utf-8", errors="replace").strip()
        return tail or f"provider process ended with exit code {self.process.poll()}"

    def load(self, *, timeout_seconds: float) -> None:
        """Import the provider in the worker."""
        payload = self._exchange(
            {"target": self.target.model_dump()},
            stage="provider-start",
            timeout_seconds=timeout_seconds,
        )
        if not payload.get("ok"):
            raise ProviderLoadError(
                str(payload.get("exception_type", "ProviderRuntimeError")),
                str(payload.get("message", "provider import failed")),
            )

    def call(
        self,
        method: str,
        args: tuple[Any, ...],
        *,
        timeout_seconds: float,
        directory: Path | None,
        machine: MachineFacts | None,
        folders: tuple[Path, ...],
    ) -> Any:
        payload = self._exchange(
            {
                "method": method,
                "args": [_encode_value(argument) for argument in args],
                "directory": None if directory is None else str(directory),
                "machine": None if machine is None else machine.model_dump(mode="json"),
                "folders": [str(folder) for folder in folders],
            },
            stage="provider-call",
            timeout_seconds=timeout_seconds,
        )
        try:
            if payload.get("ok"):
                return _decode_value(payload["result"], validate_models=False)
            if payload.get("missing"):
                raise ProviderMethodMissing(f"the provider has no {method}() for these arguments")
            if "refusal" in payload:
                refusal = payload["refusal"]
                raise ProviderRefusal(
                    str(refusal["message"]),
                    tuple(Diagnostic.model_validate(item) for item in refusal["diagnostics"]),
                    str(refusal["code"]),
                )
        except (KeyError, TypeError, ValueError) as exception:
            raise ProviderRuntimeError(
                "ProviderRuntimeTransportError", str(exception)
            ) from exception
        raise ProviderRuntimeError(
            str(payload.get("exception_type", "ProviderRuntimeError")),
            str(payload.get("message", "provider runtime failed")),
        )

    @property
    def alive(self) -> bool:
        return self.process.poll() is None

    def stop(self) -> None:
        _terminate_process_tree(self.process)
        for stream in (self.process.stdin, self.process.stdout, self._stderr):
            with contextlib.suppress(OSError, ValueError):
                stream.close()


def _stop_all(workers: set[_Worker]) -> None:
    """End the workers of a pool that nobody uses any more."""
    _end_processes([worker.process for worker in workers])
    while workers:
        workers.pop().stop()


class ProviderWorkerPool:
    """Keep one idle worker per app and start more only while calls overlap.

    A call takes the idle worker, or starts one when it is busy or missing, so a slow call
    never holds up another. Workers start with the environment and working directory of
    this process and do not see later changes to either; a call can name another directory
    to work in. They end with :meth:`close`, with the pool, or on their own when this
    process dies and their input closes.
    """

    def __init__(self) -> None:
        self._idle: dict[str, _Worker] = {}  # by app id
        self._living: set[_Worker] = set()  # the idle and the busy ones
        #: How often the pool was closed. A call that sees another number was closed as well.
        self._closings = 0
        self._ended = False  # closed for good
        self._lock = threading.Lock()
        weakref.finalize(self, _stop_all, self._living)

    def _take(self, target: ProviderInvocationTarget) -> tuple[_Worker | None, int]:
        """The idle worker of an app, if there is one, and the count of closings by now."""
        with self._lock:
            if self._ended:
                raise ProviderRuntimeError(
                    "ProviderRuntimeClosed", "the provider processes were closed for good"
                )
            closings = self._closings
            worker = self._idle.pop(target.app_id, None)
        # The target differs after the app was reinstalled in another version.
        if worker is not None and not (worker.alive and worker.target == target):
            self._retire(worker)
            worker = None
        return worker, closings

    def _start(self, target: ProviderInvocationTarget, closings: int) -> _Worker:
        worker = _Worker(target)
        with self._lock:
            closed = self._closings != closings
            if not closed:
                self._living.add(worker)
        if closed:
            worker.stop()
            raise ProviderRuntimeError(
                "ProviderRuntimeClosed", "the provider processes were closed during this call"
            )
        return worker

    def _give_back(self, worker: _Worker, closings: int) -> None:
        with self._lock:
            surplus: _Worker | None = worker
            if self._closings == closings:
                surplus = self._idle.get(worker.target.app_id)
                self._idle[worker.target.app_id] = worker
        if surplus is not None:
            self._retire(surplus)

    def _retire(self, worker: _Worker) -> None:
        """End a worker that no call uses. Until it has ended, the pool still knows of it."""
        try:
            worker.stop()
        finally:
            with self._lock:
                self._living.discard(worker)

    def invoke(
        self,
        target: ProviderInvocationTarget,
        method: str,
        args: tuple[Any, ...] = (),
        *,
        timeout_seconds: float,
        start_timeout_seconds: float,
        directory: Path | None = None,
        machine: MachineFacts | None = None,
        folders: tuple[Path, ...] = (),
    ) -> Any:
        """Invoke one provider method; on return the call has ended or its worker is dead.

        ``directory`` is where the provider works in this call: it resolves relative paths
        there and keeps its file operations inside. Without it, that is the directory in
        which this process started the worker.

        ``machine`` is what :func:`nw_capabilities.machine.machine_facts` returns to the
        provider in this call, and ``folders`` what
        :func:`nw_capabilities.input_files.usable_folders` returns to it.

        Raises:
            ProviderRefusal: the provider refused the document.
            ProviderMethodMissing: the provider lacks an optional method.
            ProviderRuntimeTimeout: the call or the import exceeded its budget.
            ProviderLoadError: the provider could not be imported.
            ProviderRuntimeError: any other failure of the provider or its process.
        """
        if len(args) not in _METHOD_ARITY.get(method, ()):
            raise ValueError(f"unsupported provider runtime method/arity: {method!r}/{len(args)}")
        worker, closings = self._take(target)
        try:
            if worker is None:
                worker = self._start(target, closings)
                worker.load(timeout_seconds=start_timeout_seconds)
            result = worker.call(
                method,
                args,
                timeout_seconds=timeout_seconds,
                directory=directory,
                machine=machine,
                folders=folders,
            )
        except BaseException as exception:
            # After a refusal or a contained exception the worker waits for the next request.
            # In every other case it may be busy, dead or out of step with the protocol.
            if worker is not None:
                contained = isinstance(exception, ProviderRefusal | ProviderMethodMissing) or (
                    isinstance(exception, ProviderRuntimeError)
                    and not isinstance(exception, ProviderLoadError)
                    and exception.exception_type != "ProviderRuntimeTransportError"
                )
                if contained and worker.alive:
                    self._give_back(worker, closings)
                else:
                    self._retire(worker)
            raise
        self._give_back(worker, closings)
        return result

    def close(self, *, for_good: bool = False) -> None:
        """End every worker, also one that is starting or answering a call.

        Such a call raises :class:`ProviderRuntimeError`. A later call starts a new worker, or
        raises the same error after a close ``for_good``.
        """
        with self._lock:
            self._closings += 1
            self._ended = self._ended or for_good
            living = list(self._living)
            idle = list(self._idle.values())
            self._idle.clear()
        _end_processes([worker.process for worker in living])
        for worker in idle:  # the call of a busy one still reads why it ended, and retires it
            self._retire(worker)


def _selected_registration(target: dict[str, Any]) -> ProviderRegistration:
    entry_point = importlib.metadata.EntryPoint(
        name=str(target["entry_point_name"]),
        value=str(target["entry_point_value"]),
        group=str(target["entry_point_group"]),
    )
    descriptor_factory = entry_point.load()
    if not callable(descriptor_factory):
        raise TypeError("the entry-point target must be a descriptor factory")
    registration = descriptor_factory()
    if not isinstance(registration, ProviderRegistration):
        raise TypeError("the descriptor factory must return ProviderRegistration")
    if registration.app_id != target["app_id"]:
        raise ValueError("runtime registration app id changed after descriptor discovery")
    if registration.descriptor.provider_id != target["provider_id"]:
        raise ValueError("runtime provider id changed after descriptor discovery")
    return registration


def _lacks_run_options(provider: Any, method_name: str, argument_count: int) -> bool:
    """Whether the call needs the optional run options surface and the provider has none."""
    if method_name == "run_options":
        return not callable(getattr(provider, "run_options", None))
    if method_name != "prepare_run" or argument_count < 2:
        return False
    if not callable(getattr(provider, "run_options", None)):
        return True
    try:
        inspect.signature(provider.prepare_run).bind(*range(argument_count))
    except TypeError:
        return True
    return False


def _encode_refusal(method_name: str, exception: Exception) -> dict[str, Any] | None:
    """The refusal ``exception`` carries, or ``None`` when it is an ordinary failure."""
    diagnostics = getattr(exception, "diagnostics", None)
    if not isinstance(diagnostics, tuple) or not all(
        isinstance(item, Diagnostic) for item in diagnostics
    ):
        return None
    if method_name == "prepare_run":
        code = getattr(exception, "code", None)
        code = code if code in REFUSAL_CODES else ErrorCode.RUN_REFUSED
    elif isinstance(exception, DocumentRefusedError):
        code = ErrorCode.DOCUMENT_REFUSED
    else:
        return None
    return {
        "code": code,
        "message": str(exception),
        "diagnostics": [item.model_dump(mode="json", warnings=False) for item in diagnostics],
    }


def _answer(provider: Any, request: dict[str, Any]) -> dict[str, Any]:
    method_name = str(request["method"])
    arguments = request["args"]
    if len(arguments) not in _METHOD_ARITY.get(method_name, ()):
        raise ValueError("provider runtime request names an unsupported method or arity")
    machine = request.get("machine")
    provide_machine_facts(None if machine is None else MachineFacts.model_validate(machine))
    provide_usable_folders(Path(folder) for folder in request.get("folders", ()))
    if _lacks_run_options(provider, method_name, len(arguments)):
        return {"ok": False, "missing": True}
    method = getattr(provider, method_name)
    if not callable(method):
        raise TypeError(f"provider attribute {method_name!r} is not callable")
    decoded = tuple(_decode_value(item, validate_models=True) for item in arguments)
    try:
        result = method(*decoded)
    except Exception as exception:
        refusal = _encode_refusal(method_name, exception)
        if refusal is None:
            raise
        return {"ok": False, "refusal": refusal}
    return {"ok": True, "result": _encode_value(result)}


def _failure(exception: BaseException) -> dict[str, Any]:
    return {"ok": False, "exception_type": type(exception).__name__, "message": str(exception)}


def _serialized(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


@contextlib.contextmanager
def _provider_output_discarded() -> Any:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def _claim_protocol_streams() -> tuple[Any, Any]:
    """Keep the protocol pipes to this module and give provider code the null device.

    Native code (Taichi's logger, mesh readers) writes to the file descriptors directly,
    so replacing ``sys.stdout`` alone would leave its lines in the middle of the replies.
    """
    requests = os.fdopen(os.dup(0), "r", encoding="utf-8")
    replies = os.fdopen(os.dup(1), "w", encoding="utf-8")
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 0)
    os.dup2(null, 1)
    os.close(null)
    return requests, replies


def main() -> int:
    """Serve one provider: load the target of the first line, then answer line by line."""
    requests, replies = _claim_protocol_streams()

    def reply(text: str) -> None:
        replies.write(text + "\n")
        replies.flush()

    first = requests.readline()
    if not first:
        return 0
    try:
        with _provider_output_discarded():
            registration = _selected_registration(json.loads(first)["target"])
            provider = registration.load()
    except BaseException as exception:  # provider boundary also contains SystemExit
        reply(_serialized(_failure(exception)))
        return 1
    reply(_serialized({"ok": True}))
    start = directory = os.getcwd()
    for line in requests:
        try:
            with _provider_output_discarded():
                request = json.loads(line)
                wanted = request["directory"] or start
                if wanted != directory:
                    # Providers read the working directory when they are constructed. Doing
                    # that again is cheap, because the application is already imported.
                    os.chdir(wanted)
                    provider, directory = registration.load(), wanted
                text = _serialized(_answer(provider, request))
        except BaseException as exception:
            text = _serialized(_failure(exception))
        reply(text)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through the parent process
    raise SystemExit(main())


__all__ = [
    "DEFAULT_PROVIDER_START_TIMEOUT_SECONDS",
    "ProviderInvocationTarget",
    "ProviderLoadError",
    "ProviderMethodMissing",
    "ProviderRefusal",
    "ProviderRuntimeError",
    "ProviderRuntimeTimeout",
    "ProviderWorkerPool",
]
