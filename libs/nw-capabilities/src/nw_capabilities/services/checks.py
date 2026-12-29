"""One answer to "can this case run?", from everything the provider knows about it.

``evaluate`` alone does not give it: its ``valid`` means that the document has the right
structure, while an unimplemented option or a missing input file only shows up in the support
states and in run preparation. Every client that offers a check uses this service, so they
cannot disagree.
"""

from __future__ import annotations

import hashlib
import os
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from ..contracts import (
    Diagnostic,
    DocumentEnvelope,
    DocumentSource,
    ErrorCode,
    JsonPatch,
    RunOptions,
    Severity,
    SupportState,
    parse_pointer,
)
from ..experimental import OPT_IN_FIELD, asks_for_opt_in, opts_in
from ..input_files import folder_files, included_files
from ..registry import ProviderRegistry
from ..run_refusals import DOCUMENT_SCOPE, RUN_OPTIONS_SCOPE
from ..supported_studies import SupportedStudies
from . import (
    ServiceBoundaryError,
    ServicePolicy,
    ensure_contained_path,
    ensure_contained_source,
)
from .documents import DocumentService
from .run_options import RunOptionsService
from .runs import RunPreparationService


class FindingLevel(str, Enum):
    """What a finding asks of the engineer."""

    #: The case cannot run until this is changed.
    BLOCK = "block"
    #: The case cannot run until the engineer has decided this.
    ASK = "ask"
    #: The case can run; the engineer should know this first.
    WARN = "warn"
    #: An improvement.
    SUGGEST = "suggest"


class CaseFinding(BaseModel):
    model_config = ConfigDict(frozen=True)

    level: FindingLevel
    code: str
    message: str
    #: What ``pointer`` addresses: ``document`` (the authored one) or ``run_options``.
    scope: str = DOCUMENT_SCOPE
    #: The field. Empty when no single field is meant.
    pointer: str = ""
    line: int | None = None
    #: A change that the provider proposes. Nothing has applied it.
    patch: JsonPatch | None = None
    #: The folder to add to the allowed folders, for ``path_outside_allowed_root``.
    folder: str = ""


class CaseInput(BaseModel):
    """One file that the case reads."""

    model_config = ConfigDict(frozen=True)

    pointer: str
    authored: str
    resolved: str
    exists: bool


class CaseCheck(BaseModel):
    """``valid`` means that the structure and the values are right. ``ready`` means that the
    input files are there as well and the application can run the case. Neither means that the
    physics is right."""

    model_config = ConfigDict(frozen=True)

    app_id: str
    sha256: str
    valid: bool
    ready: bool
    findings: tuple[CaseFinding, ...] = ()
    inputs: tuple[CaseInput, ...] = ()
    #: The entry of the supported-studies list that covers this case, or empty.
    supported_study: str = ""


_LEVELS = {
    Severity.ERROR: FindingLevel.BLOCK,
    Severity.WARNING: FindingLevel.WARN,
    Severity.INFO: FindingLevel.SUGGEST,
    Severity.HINT: FindingLevel.SUGGEST,
}
_STOPS = frozenset({FindingLevel.BLOCK, FindingLevel.ASK})
_DOCUMENT_REFUSED = frozenset({ErrorCode.DOCUMENT_REFUSED, ErrorCode.RUN_REFUSED})
_REFUSED = _DOCUMENT_REFUSED | {
    ErrorCode.RUN_OPTIONS_INVALID,
    ErrorCode.RUN_OPTIONS_UNSUPPORTED,
    ErrorCode.RUN_OPTION_UNAVAILABLE,
}


def _is_authored(document: Any, pointer: str) -> bool:
    node = document
    for token in parse_pointer(pointer):
        if isinstance(node, dict) and token in node:
            node = node[token]
        elif isinstance(node, list) and token.isdecimal() and int(token) < len(node):
            node = node[int(token)]
        else:
            return False
    return node is not None


def _start_folder_remark(
    item: CaseInput, source: DocumentSource | None, policy: ServicePolicy
) -> str:
    """What to say of an input that was found in the start folder and not beside the case.

    Empty when there is nothing to say. The providers look beside the case first and then in
    their working directory. A demonstration case may name its files from the top of the
    checkout, so a case below ``examples`` of a checkout gets no remark.
    """
    folder = ensure_contained_source(source, policy=policy)
    if folder is None or not item.exists or Path(item.authored).is_absolute():
        return ""
    start = Path(os.path.realpath(policy.working_directory))
    if (start / "apps").is_dir() and folder.is_relative_to(start / "examples"):
        return ""
    # The expected place is shown as named. Where a link there leads is not told.
    expected = folder / item.authored
    used = Path(item.resolved)
    if used == Path(os.path.realpath(expected)):
        return ""
    if used != Path(os.path.realpath(start / item.authored)):
        return ""
    return (
        f"{item.authored} was not found beside the case. Expected {expected}. The one in the "
        f"start folder {start} is used instead: {used}. Make sure that it is the right one."
    )


class _Findings:
    def __init__(self) -> None:
        self.items: list[CaseFinding] = []

    def add(self, level: FindingLevel, code: str, message: str, **where: Any) -> None:
        self.items.append(CaseFinding(level=level, code=code, message=message, **where))

    def add_diagnostic(self, item: Diagnostic) -> None:
        scope = getattr(item, "scope", DOCUMENT_SCOPE)
        stopped = any(
            (known.scope, known.pointer) == (scope, item.pointer)
            for known in self.items
            if known.pointer and known.level in _STOPS  # a warning must not hide an error
        )
        if stopped and item.severity is Severity.ERROR:
            return  # run preparation repeats what an earlier step said about the field
        level = _LEVELS[item.severity]
        if asks_for_opt_in(item.message):
            level = FindingLevel.ASK
        self.add(
            level,
            item.code,
            item.message,
            scope=scope,
            pointer=item.pointer,
            line=item.span.start_line if item.span is not None else None,
            patch=item.fixes[0].patch if item.fixes else None,
        )

    def add_refusal(self, exception: ServiceBoundaryError) -> None:
        """Turn a refusal of the document or its run options into findings; let others pass."""
        error = exception.error
        if error.code in _REFUSED:
            diagnostics = error.details.get("diagnostics", ())
            for item in diagnostics:
                self.add_diagnostic(Diagnostic.model_validate(item))
            if not diagnostics:
                about_options = error.code not in _DOCUMENT_REFUSED
                self.add(
                    FindingLevel.BLOCK,
                    error.code,
                    str(error.details.get("reason") or error.message),
                    scope=RUN_OPTIONS_SCOPE if about_options else DOCUMENT_SCOPE,
                )
        elif error.code == "path_outside_allowed_root":
            self.add(
                FindingLevel.BLOCK,
                error.code,
                error.message,
                pointer=str(error.details.get("pointer", "")).removeprefix("/authored"),
                folder=str(error.details.get("folder", "")),
            )
        else:
            raise exception

    @property
    def ready(self) -> bool:
        return not any(item.level in _STOPS for item in self.items)


class CaseCheckService:
    """The check behind the HTTP route, the assistant server and the command line.

    ``policy`` holds what differs between them: the allowed folders, the directory in which the
    providers work, and the time limits. ``run_options`` is the service that a start uses.
    """

    def __init__(
        self,
        registry: ProviderRegistry,
        *,
        policy: ServicePolicy | None = None,
        studies: SupportedStudies | None = None,
        run_options: RunOptionsService | None = None,
    ) -> None:
        self._policy = policy or ServicePolicy()
        self._documents = DocumentService(registry, policy=self._policy)
        self._runs = RunPreparationService(registry, policy=self._policy, run_options=run_options)
        self._studies = SupportedStudies.load() if studies is None else studies

    def check(
        self,
        app_id: str,
        content: bytes,
        source: DocumentSource,
        options: RunOptions | None = None,
    ) -> CaseCheck:
        """Check a case, for a start with ``options`` when they are given."""
        findings = _Findings()
        inputs: tuple[CaseInput, ...] = ()
        study = ""
        parsed = self._documents.parse(app_id, content, source)
        for item in parsed.diagnostics:
            findings.add_diagnostic(item)
        valid = False
        if parsed.ok and parsed.document is not None:
            refused = False
            try:
                valid = self._evaluate(app_id, parsed.document, findings)
            except ServiceBoundaryError as exception:
                if exception.error.code != "path_outside_allowed_root":
                    raise
                # No provider is asked about a case with an input that it may not read.
                findings.add_refusal(exception)
                refused = True
            if not refused and not any(item.level is FindingLevel.ASK for item in findings.items):
                inputs, study = self._prepare(app_id, parsed.document, options, findings)
        return CaseCheck(
            app_id=app_id,
            sha256=hashlib.sha256(content).hexdigest(),
            valid=valid,
            ready=valid and findings.ready,
            findings=tuple(findings.items),
            inputs=inputs,
            supported_study=study,
        )

    def _evaluate(self, app_id: str, document: DocumentEnvelope, findings: _Findings) -> bool:
        evaluation = self._documents.evaluate(app_id, document)
        for item in evaluation.diagnostics:
            findings.add_diagnostic(item)
        for fix in evaluation.suggested_fixes:
            message = f"{fix.title}. {fix.description}".strip()
            findings.add(FindingLevel.SUGGEST, "suggested_fix", message, patch=fix.patch)
        for state in evaluation.ui_state:
            # A provider also reports fields that would not apply; only the used ones count.
            if state.state is SupportState.SUPPORTED or not _is_authored(
                document.authored, state.pointer
            ):
                continue
            experimental = state.state is SupportState.EXPERIMENTAL
            findings.add(
                FindingLevel.WARN if experimental else FindingLevel.BLOCK,
                f"option_{state.state.value}",
                state.reason,
                pointer=state.pointer,
            )
        if opts_in(document.authored):
            findings.add(
                FindingLevel.WARN,
                "experimental_options_allowed",
                "This case allows experimental options. They are not covered by the release "
                "tests and may change or be removed.",
                pointer=f"/{OPT_IN_FIELD}",
            )
        return evaluation.valid

    def _may_open(self, file: Path) -> bool:
        try:
            ensure_contained_path(str(file), policy=self._policy)
        except ServiceBoundaryError:
            return False
        return True

    def _confirm_contained(self, item: CaseInput) -> None:
        """Refuse an input outside the allowed folders, and a folder with a link out of them."""
        places = [item.resolved]
        if self._may_open(Path(item.resolved)) and Path(item.resolved).is_dir():
            files = folder_files(Path(item.resolved), self._may_open)
            places += [str(place) for _, place, allowed in files if not allowed]
        for place in places:
            ensure_contained_path(place, policy=self._policy, pointer=item.pointer)

    def _prepare(
        self,
        app_id: str,
        document: DocumentEnvelope,
        options: RunOptions | None,
        findings: _Findings,
    ) -> tuple[tuple[CaseInput, ...], str]:
        try:
            normalized = self._documents.normalize(app_id, document)
        except ServiceBoundaryError as exception:
            findings.add_refusal(exception)
            return (), ""
        resolutions = (normalized.model_extra or {}).get("resource_resolutions", ())
        named = tuple(
            CaseInput.model_validate({key: item[key] for key in CaseInput.model_fields})
            for item in resolutions
        )
        hints = {item["resolved"]: item["hint"] for item in resolutions if item.get("hint")}
        inputs: list[CaseInput] = []
        contained = True
        may_open = self._may_open if self._policy.allowed_roots else None
        waiting = list(named)
        while waiting:
            item = waiting.pop(0)
            if self._policy.allowed_roots:
                try:
                    self._confirm_contained(item)
                except ServiceBoundaryError as exception:
                    findings.add_refusal(exception)
                    contained = False
                    continue
            inputs.append(item)
            if item in named:
                # A mesh can name further files, and those can name more. All of them come here,
                # because their relative names start from the folder of this mesh.
                waiting.extend(
                    CaseInput(
                        pointer=item.pointer,
                        authored=name,
                        resolved=str(file),
                        exists=file.is_file(),
                    )
                    for name, file in included_files(Path(item.resolved), may_open)
                    if str(file) not in {known.resolved for known in (*inputs, *waiting)}
                )
                # The files that a mesh names are never looked for in the start folder.
                remark = _start_folder_remark(item, document.source, self._policy)
                if remark:
                    findings.add(
                        FindingLevel.WARN, "input_from_start_folder", remark, pointer=item.pointer
                    )
            if not item.exists:
                findings.add(
                    FindingLevel.BLOCK,
                    "input_missing",
                    f"The input file {item.authored} does not exist. Expected {item.resolved}. "
                    f"{hints.get(item.resolved, '')}".rstrip(),
                    pointer=item.pointer,
                )
        if contained:  # a provider reads the files that the case names to prepare the run
            try:
                spec = self._runs.prepare_run(app_id, document, options)
            except ServiceBoundaryError as exception:
                findings.add_refusal(exception)
            else:
                for remark in (spec.model_extra or {}).get("diagnostics", ()):
                    findings.add_diagnostic(Diagnostic.model_validate(remark))
        study = self._studies.covering(app_id, normalized.normalized)
        if study is None:
            findings.add(
                FindingLevel.WARN,
                "study_not_listed",
                "The maintainers have not listed this kind of study as supported. Compare the "
                "result with a known answer before you rely on it.",
            )
        return tuple(inputs), study.study if study is not None else ""


__all__ = ["CaseCheck", "CaseCheckService", "CaseFinding", "CaseInput", "FindingLevel"]
