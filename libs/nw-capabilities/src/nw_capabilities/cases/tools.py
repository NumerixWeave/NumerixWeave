"""The case tools: what an assistant, or an engineer in a terminal, can ask of any application.

:class:`CaseTools` holds the behaviour. The assistant server and the command line only pass
arguments in and results out, so both give the same answers. Every result is plain JSON data
and stays below the size that a client shows in one piece.

These tools read. They take a path to a case or an input file, and only below the folders in
:mod:`nw_capabilities.cases.folders`. The tools that write cases are in
:mod:`nw_capabilities.cases.editing`.
"""

from __future__ import annotations

import hashlib
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..contracts import (
    GENERATE_CASE_PREFIX,
    SUMMARIZE_RUN_OPERATION_ID,
    AuthoringPage,
    DocumentSource,
    ErrorEnvelope,
    EvidenceKind,
    JsonPatch,
    OperationRequest,
    OperationResult,
    OperationSafety,
    OperationSpec,
    ProviderState,
    RunOptions,
    SourceFormat,
    Template,
    Workflow,
    apply_workflow_seed,
)
from ..discovery import DuplicateProviderIdError
from ..experimental import opts_in
from ..input_files import folder_files, included_files
from ..process_supervisor import ProcessSupervisor
from ..registry import ProviderRegistry, ProviderUnavailableError, UnknownAppError
from ..services import ServiceBoundaryError, ServicePolicy
from ..services.checks import CaseCheck, CaseCheckService
from ..services.documents import DocumentService
from ..services.operations import OperationService
from ..services.run_options import RunOptionsService, read_run_options
from ..supported_studies import SupportedStudies
from ..tool_list import TOPICS
from .errors import CaseToolError
from .folders import CaseFolder, CaseFolders, resolved_path
from .lock import CASE_NAME, LOCK_NAME, RUNS_FOLDER, ExperimentLock
from .pages import page, shortened
from .schema_fields import fields_at

_FORMATS = {".yaml": SourceFormat.YAML, ".yml": SourceFormat.YAML, ".json": SourceFormat.JSON}
_FINDINGS_SHOWN = 50
#: What makes a folder a run: the configuration that the application was started with.
_CONFIG = "config.yaml"
#: How far below a run its result files stand.
_RESULT_DEPTH = 4


def _tool_error(error: ErrorEnvelope) -> CaseToolError:
    reason = str(error.details.get("reason") or "")
    message = error.message if reason in error.message else f"{error.message}: {reason}"
    return CaseToolError(error.code, message)


@contextmanager
def _service_failures() -> Iterator[None]:
    """Report a failure of the service or of an application as a tool failure."""
    try:
        yield
    except ServiceBoundaryError as exception:
        raise _tool_error(exception.error) from exception
    except (UnknownAppError, ProviderUnavailableError, DuplicateProviderIdError) as exception:
        raise _tool_error(exception.error) from exception


def _values_set(patch: JsonPatch) -> list[dict[str, Any]]:
    """The values that a group of a workflow sets; it has 'add' operations only."""
    return [{"path": operation.path, "value": operation.value} for operation in patch]


def _workflow_facts(workflow: Workflow) -> dict[str, Any]:
    """How a workflow is reached. Members that the application leaves out are left out here."""
    facts: dict[str, Any] = {
        "id": workflow.id,
        "title": workflow.title,
        "description": workflow.description,
        "answers": {question: list(options) for question, options in workflow.answers.items()},
        "needs_experimental_opt_in": opts_in(apply_workflow_seed({}, workflow)),
    }
    for name in ("no_answers_reason", "maturity"):
        if value := getattr(workflow, name, ""):
            facts[name] = value
    return facts


def _file_extensions(operation: OperationSpec) -> tuple[str, ...]:
    filters = (operation.model_extra or {}).get("file_filters") or ()
    return tuple(extension.lower() for item in filters for extension in item["extensions"])


class CaseTools:
    """The tools, for one engineer on one machine.

    ``base`` is where relative paths start. Calls run one at a time: the applications are large,
    and a second process of the same one costs more than it saves.

    ``start_in`` is where the input files of a case are looked for after the folder of the case,
    as in a service that was started there. It comes from
    :func:`nw_capabilities.cases.folders.usable_start_folder`. No tool opens a file there because
    of it. Without it, the listed folder around the case takes its place.
    """

    def __init__(
        self,
        base: Path,
        *,
        folders: CaseFolders | None = None,
        registry: ProviderRegistry | None = None,
        studies: SupportedStudies | None = None,
        start_in: Path | None = None,
    ) -> None:
        self.folders = folders or CaseFolders()
        self.start_in = start_in
        self.base = base.expanduser().resolve()
        self.registry = registry or ProviderRegistry(directory=self.folders.checkout)
        self.studies = studies or SupportedStudies.load()
        self._run_options = RunOptionsService(
            self.registry, policy=ServicePolicy(provider_directory=start_in)
        )
        self._run_options.tree_stop = ProcessSupervisor.tree_stop_supported()
        self._one_at_a_time = threading.RLock()

    def close(self) -> None:
        """End the application processes."""
        self.registry.close()

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        """Hold the applications for one tool, and report their failures as its own."""
        with self._one_at_a_time, _service_failures():
            yield

    # --- Files -------------------------------------------------------------------------------

    def _open(self, path: str) -> tuple[Path, CaseFolder]:
        if not path.strip():
            raise CaseToolError("path_missing", "Give the path of a file.")
        file, folder = self.folders.containing(self.base / os.path.expanduser(path))
        if not file.is_file():
            raise CaseToolError("file_missing", f"{file} is not a file.")
        return file, folder

    def _is_listed(self, path: Path) -> bool:
        try:
            self.folders.containing(path)
        except CaseToolError:
            return False
        return True

    def confirm_listed(self, path: Path, start_in: Path | None = None) -> None:
        """Refuse a path outside the listed folders, and a folder with a link out of them.

        For an input file of a case, ``start_in`` counts as well.
        """

        def usable(place: Path) -> bool:
            if start_in is not None and resolved_path(place).is_relative_to(start_in):
                return True
            return self._is_listed(place)

        if not usable(path):
            self.folders.containing(path)
        place = resolved_path(path)
        if place.is_dir():
            for _, target, allowed in folder_files(place, usable):
                if not allowed:
                    self.folders.containing(target)

    def lock_changes(
        self, lock: ExperimentLock, folder: Path, start_in: Path | None = None
    ) -> list[str]:
        """What differs on disk from what was frozen in ``folder``.

        A path that leads out of the listed folders is refused before anything is read. The
        input files may also stand in ``start_in``.
        """
        self.confirm_listed(folder / CASE_NAME)
        for item in lock.inputs:
            self.confirm_listed(Path(item.path), start_in)
        return lock.changes(folder)

    def policy_for(self, folder: CaseFolder) -> ServicePolicy:
        """Let a provider work in ``folder`` and read the other listed folders."""
        return ServicePolicy(
            allowed_roots=tuple(item.path for item in self.folders.readable()),
            provider_directory=folder.provider_directory,
        )

    def case_policy(self, folder: CaseFolder, start_in: Path | None) -> ServicePolicy:
        """The policy for a case in ``folder`` whose input files may also come from ``start_in``.

        The provider then works in ``start_in``, as in a service that was started there.
        """
        policy = self.policy_for(folder)
        if start_in is None:
            return policy
        return replace(policy, provider_directory=start_in, own_roots=(start_in,))

    def _case(self, path: str) -> tuple[bytes, DocumentSource, ServicePolicy]:
        file, folder = self._open(path)
        source_format = _FORMATS.get(file.suffix.lower())
        if source_format is None:
            raise CaseToolError(
                "format_unknown", f"{file.name} is not a case file: expected .yaml, .yml or .json."
            )
        policy = self.case_policy(folder, self.start_in)
        if file.stat().st_size > policy.max_request_bytes:
            raise CaseToolError("file_too_large", f"{file.name} is too large for a case file.")
        return file.read_bytes(), DocumentSource(format=source_format, path=str(file)), policy

    # --- Applications ------------------------------------------------------------------------

    def _available_apps(self) -> tuple[str, ...]:
        usable = {ProviderState.AVAILABLE, ProviderState.DEGRADED}
        return tuple(item.app_id for item in self.registry.inventory().apps if item.state in usable)

    def _app_of(self, content: bytes, source: DocumentSource, policy: ServicePolicy) -> str:
        """Ask the applications whose case this is, and never guess between two."""
        result = DocumentService(self.registry, policy=policy).recognize(content, source)
        if result.best is None:
            raise CaseToolError(
                "app_unknown",
                "No installed application recognizes this file. Name the application ('app', --app): "
                f"{', '.join(self._available_apps()) or 'none is installed'}.",
            )
        if result.is_ambiguous:
            names = " or ".join(item.app_id for item in result.candidates)
            raise CaseToolError(
                "app_ambiguous",
                f"This file could belong to {names}. Name the application ('app', --app).",
            )
        return result.best.app_id

    def apps_list(self) -> dict[str, Any]:
        """The installed applications, the supported studies and the readable folders."""
        with self.exclusive():
            answer = {
                "apps": [self._app_summary(item) for item in self.registry.inventory().apps],
                "supported_studies": [
                    item.model_dump(mode="json") for item in self.studies.studies
                ],
                "readable_folders": [str(item.path) for item in self.folders.readable()],
                "folder_list": str(self.folders.list_file),
            }
        if self.start_in is not None:
            answer["start_folder"] = {
                "path": str(self.start_in),
                "note": "An input file that is not beside its case is looked for here. This does "
                "not make the folder readable for the tools.",
            }
        return answer

    def _app_summary(self, installed: Any) -> dict[str, Any]:
        summary = {
            "app": installed.app_id,
            "package": installed.provenance.distribution,
            "version": installed.provenance.distribution_version,
        }
        try:
            manifest = self.registry.manifest(installed.app_id)
        except (ProviderUnavailableError, UnknownAppError) as exception:
            return {**summary, "available": False, "reason": exception.error.message}
        return {
            **summary,
            "available": True,
            "title": manifest.title,
            "description": manifest.description,
            "case_format": str(manifest.versions.document_schema),
            "capabilities": {
                item.id: item.maturity.value
                if item.available
                else f"unavailable: {item.unavailable_reason}"
                for item in manifest.capabilities
            },
        }

    def app_describe(self, app: str, topic: str, item: str = "", start: int = 0) -> dict[str, Any]:
        """One page about an application, on one of ``TOPICS``."""
        pages: dict[str, Callable[[str, str], list[Any]]] = {
            "schema": self._schema_page,
            "catalogs": self._catalog_page,
            "templates": self._template_page,
            "questions": self._question_page,
            "workflows": self._workflow_page,
            "inspections": self._inspection_page,
        }
        if topic not in pages:
            raise CaseToolError("topic_unknown", f"'topic' is one of: {', '.join(TOPICS)}.")
        if start < 0:
            raise CaseToolError("start_invalid", "'start' cannot be negative.")
        with self.exclusive():
            return {
                "app": app,
                "topic": topic,
                "item": item,
                **page(pages[topic](app, item), start),
            }

    def _schema_page(self, app: str, pointer: str) -> list[Any]:
        pointer = f"/{pointer.strip('/')}" if pointer.strip("/") else ""
        schemas = self.registry.manifest(app).document_schemas
        current = next(
            bundle
            for bundle in self.registry.schemas(app)
            if schemas and bundle.schema_id == schemas[0].schema_id
        )
        return fields_at(current.root, pointer)

    @staticmethod
    def _one(items: Any, item_id: str, kind: str) -> Any:
        found = next((entry for entry in items if entry.id == item_id), None)
        if found is None:
            raise CaseToolError(
                "item_unknown", f"There is no {kind} {item_id!r}. Leave 'item' out for the list."
            )
        return found

    def _catalog_page(self, app: str, item: str) -> list[Any]:
        catalogs = self.registry.catalogs(app)
        if not item:
            return [
                {
                    "id": entry.id,
                    "title": entry.title,
                    "description": entry.description,
                    "entries": len(entry.entries),
                }
                for entry in catalogs
            ]
        return [
            {
                "value": entry.value,
                "label": entry.label,
                "description": entry.description,
                **({} if entry.available else {"unavailable": entry.unavailable_reason}),
            }
            for entry in self._one(catalogs, item, "catalog").entries
        ]

    def _template_file(self, template: Template) -> Path | None:
        if self.folders.checkout is not None:
            for evidence in template.evidence:
                file = self.folders.checkout / evidence.reference
                if evidence.kind is EvidenceKind.DEMO and file.is_file():
                    return file
        source_file = (template.model_extra or {}).get("source_file")
        if source_file:
            packaged = Path(str(source_file))
            if packaged.is_file():
                return packaged
        return None

    def _templates(self, app: str) -> tuple[Template, ...]:
        return self.registry.templates(app)

    def _generators(self, app: str) -> tuple[OperationSpec, ...]:
        """The templates with parameters: operations that build a case and its input files."""
        return tuple(
            operation
            for operation in OperationService(self.registry).list(app)
            if operation.id.startswith(GENERATE_CASE_PREFIX)
        )

    def _parameters(self, app: str, generator: OperationSpec, pointer: str) -> list[Any]:
        """The fields of a generator's parameters, or of one section of them."""
        reference = generator.input_schema
        for bundle in self.registry.schemas(app):
            if reference is not None and bundle.schema_id == reference.schema_id:
                return fields_at(bundle.root, f"/parameters{pointer}")
        return []

    def _template_page(self, app: str, item: str) -> list[Any]:
        generators = self._generators(app)
        if item.startswith(GENERATE_CASE_PREFIX):
            kind, _, pointer = item.partition("/")
            generator = self._one(generators, kind, "template")
            return self._parameters(app, generator, f"/{pointer}" if pointer else "")
        templates = self._templates(app)
        if item:
            return [self._one(templates, item, "template").body.model_dump(mode="json")]
        return [
            {
                "id": entry.id,
                "title": entry.title,
                "description": entry.description,
                "file": str(self._template_file(entry) or ""),
                **({} if entry.runnable else {"not_runnable": list(entry.diagnostics)}),
            }
            for entry in templates
        ] + [
            {
                "id": entry.id,
                "title": entry.title,
                "description": entry.description,
                "parameters": f"Item {entry.id} lists them, {entry.id}/NAME the fields below one.",
                **({} if entry.available else {"not_runnable": [entry.unavailable_reason]}),
            }
            for entry in generators
        ]

    def _pages_with_questions(self, app: str) -> list[AuthoringPage]:
        views = self.registry.presentation(app).views
        return [page for view in views for page in view.pages if page.questions]

    def _question_page(self, app: str, item: str) -> list[Any]:
        asked = [
            (page, question)
            for page in self._pages_with_questions(app)
            for question in page.questions
        ]
        if item:
            chosen = self._one([question for _, question in asked], item, "question")
            asked = [(page, question) for page, question in asked if question is chosen]
        return [
            {
                "page": page.id,
                "id": question.id,
                "text": question.text,
                "options": [
                    {"id": option.id, "label": option.label, "description": option.description}
                    for option in question.options
                ],
                "questions_unmatched": page.questions_unmatched,
            }
            for page, question in asked
        ]

    def _workflow_page(self, app: str, item: str) -> list[Any]:
        workflows = self.registry.workflows(app)
        if not item:
            return [_workflow_facts(entry) for entry in workflows]
        workflow = self._one(workflows, item, "workflow")
        return [
            _workflow_facts(workflow),
            {"identity": _values_set(workflow.identity)},
            {"starting_values": _values_set(workflow.starting_values)},
            *({"title": step.title, "description": step.description} for step in workflow.steps),
        ]

    def _inspections(self, app: str) -> tuple[OperationSpec, ...]:
        """The operations of ``app`` that read one file."""
        return tuple(
            operation
            for operation in OperationService(self.registry).list(app)
            if operation.safety is OperationSafety.READ_ONLY and _file_extensions(operation)
        )

    def _inspection_page(self, app: str, item: str) -> list[Any]:
        return [
            {
                "title": operation.title,
                "description": operation.description,
                "files": list(_file_extensions(operation)),
                **({} if operation.available else {"unavailable": operation.unavailable_reason}),
            }
            for operation in self._inspections(app)
        ]

    # --- Cases and input files ---------------------------------------------------------------

    def case_check(
        self, path: str, app: str = "", options: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Whether a case can run, started with ``options`` if given, and every finding about it."""
        with self.exclusive():
            chosen = read_run_options(options)
            content, source, policy = self._case(path)
            app = app or self._app_of(content, source, policy)
            check = self._check(app, content, source, policy, chosen)
        return self._check_answer(check, source)

    def _check(
        self,
        app: str,
        content: bytes,
        source: DocumentSource,
        policy: ServicePolicy,
        options: RunOptions | None = None,
    ) -> CaseCheck:
        service = CaseCheckService(
            self.registry, policy=policy, studies=self.studies, run_options=self._run_options
        )
        return service.check(app, content, source, options)

    @staticmethod
    def _check_answer(check: CaseCheck, source: DocumentSource) -> dict[str, Any]:
        found = check.model_dump(mode="json")
        findings = [
            {name: value for name, value in item.items() if value not in ("", None)}
            for item in found["findings"][:_FINDINGS_SHOWN]
        ]
        answer = {
            "app": check.app_id,
            "file": source.path,
            "sha256": check.sha256,
            "ready": check.ready,
            "findings": shortened(findings),
            "inputs": found["inputs"],
            "supported_study": check.supported_study,
        }
        if len(check.findings) > _FINDINGS_SHOWN:
            answer["more_findings"] = len(check.findings) - _FINDINGS_SHOWN
        return answer

    def _case_text(self, path: str, app: str, start: int) -> dict[str, Any]:
        content, source, policy = self._case(path)
        app = app or self._app_of(content, source, policy)
        lines = content.decode("utf-8", errors="replace").splitlines()
        return {
            "app": app,
            "file": source.path,
            "sha256": hashlib.sha256(content).hexdigest(),
            "lines": page(lines, start),
        }

    def resource_inspect(self, path: str, app: str = "", start: int = 0) -> dict[str, Any]:
        """What an application finds in a mesh or voxel file, or the text of a case."""
        if start < 0:
            raise CaseToolError("start_invalid", "'start' cannot be negative.")
        with self.exclusive():
            file, folder = self._open(path)
            suffix = file.suffix.lower()
            if suffix in _FORMATS:
                return self._case_text(path, app, start)
            offers = [
                (name, operation)
                for name in ((app,) if app else self._available_apps())
                for operation in self._inspections(name)
                if suffix in _file_extensions(operation)
            ]
            if not offers:
                raise CaseToolError(
                    "inspection_missing",
                    f"No application can inspect a {suffix or 'nameless'} file.",
                )
            if len({name for name, _ in offers}) > 1:
                names = " and ".join(sorted({name for name, _ in offers}))
                raise CaseToolError(
                    "app_ambiguous",
                    f"{names} can both inspect this file. Name one as the application ('app', --app).",
                )
            for _, included in included_files(file, self._is_listed):
                self.folders.containing(included)
            name, operation = offers[0]
            result = OperationService(self.registry, policy=self.policy_for(folder)).invoke(
                name,
                OperationRequest(
                    app_id=name,
                    operation_id=operation.id,
                    input={"path": str(file)},
                ),
            )
        return {"app": name, "file": str(file), **_shown(result)}

    # --- Results -----------------------------------------------------------------------------

    def result_summarize(self, path: str) -> dict[str, Any]:
        """What a run of a frozen case gave, from the application's own reading of it."""
        with self.exclusive():
            named, _ = self.folders.containing(self.base / os.path.expanduser(path or "."))
            run, others = _run_folder(named)
            run, folder = self.folders.containing(run)
            lock_file = run.parent.parent / LOCK_NAME
            readable = self._is_listed(lock_file)
            lock = ExperimentLock.load(lock_file) if readable and lock_file.is_file() else None
            app = lock.app_id if lock is not None else self._app_of(*self._case(str(run / _CONFIG)))
            if self.start_in is not None:
                # The mesh of the case may stand in the start folder; a result that links there
                # is refused, because the summary shows what it holds.
                self.confirm_listed(run)
            policy = self.case_policy(folder, self.start_in)
            service = OperationService(self.registry, policy=policy)
            if SUMMARIZE_RUN_OPERATION_ID not in {item.id for item in service.list(app)}:
                raise CaseToolError("summary_missing", f"{app} cannot summarize its results yet.")
            result = service.invoke(
                app,
                OperationRequest(
                    app_id=app,
                    operation_id=SUMMARIZE_RUN_OPERATION_ID,
                    input={"path": str(run)},
                ),
            )
        shown = _shown(result)
        if lock is None:
            text = (
                "This run does not stand below a frozen case."
                if readable or not lock_file.is_file()
                else f"{lock_file} is not in a listed folder, so it was not read."
            )
            text += (
                " Nothing shows whether its case, its input files or the version of the "
                "application have changed since."
            )
            shown["notes"].insert(0, text)
            return {"app": app, "run": str(run), "case": "", **shown}
        answer = {"app": app, "run": str(run), "case": lock.frozen_from, **shown}
        revision = hashlib.sha256((run / _CONFIG).read_bytes()).hexdigest()
        if f"sha256:{revision}" != lock.run_revision:
            answer["notes"].insert(
                0, "The configuration in this run folder is not the one that was frozen."
            )
        # The lock file can come from another machine and name any path.
        if self._is_listed(Path(lock.frozen_from)) and (note := lock.original_note()):
            answer["notes"].append(note)
        if others:
            answer["notes"].append(f"This is the latest of {others + 1} runs of the frozen case.")
        return answer


def _run_folder(named: Path) -> tuple[Path, int]:
    """The run that ``named`` means, and how many more the frozen case has.

    ``named`` is the lock file, the folder of the frozen case, its folder of runs, one run, or
    a file or folder that the run has written.
    """
    folder = named.parent if named.is_file() else named
    if named.name != LOCK_NAME:
        for place in (folder, *list(folder.parents)[:_RESULT_DEPTH]):
            if (place / _CONFIG).is_file():
                return place, 0
    runs = folder if folder.name == RUNS_FOLDER else folder / RUNS_FOLDER
    found = [item.parent for item in runs.glob(f"*/{_CONFIG}")]
    if not found:
        raise CaseToolError(
            "run_missing",
            f"No run at or below {folder}. A run is a folder with {_CONFIG} and its results; the "
            "engineer starts one with the command that the freeze of a case returns.",
        )
    return max(found, key=lambda item: item.stat().st_mtime), len(found) - 1


def _shown(result: OperationResult) -> dict[str, Any]:
    """The facts, tables and notes of an inspection, or the reason why there are none."""
    if not result.ok or result.inspection is None:
        reasons = [item.message for item in result.diagnostics]
        if result.error is not None:
            reasons.insert(0, result.error.message)
        raise CaseToolError(
            "inspection_failed", " ".join(dict.fromkeys(reasons)) or "The inspection failed."
        )
    inspection = result.inspection
    notes = [item.message for item in (*inspection.diagnostics, *result.diagnostics)]
    return {
        "facts": [
            {"label": fact.label, "value": fact.value, "unit": fact.unit}
            for fact in inspection.facts
        ],
        "tables": [
            {
                "title": table.title,
                "columns": [column.label for column in table.columns],
                "rows": page(table.rows, limit=10_000),
            }
            for table in inspection.tables
        ],
        "notes": list(dict.fromkeys(notes)),
    }


__all__ = ["CaseTools"]
