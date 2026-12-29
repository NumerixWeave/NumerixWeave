"""The case tools that write: start a case, change it, and freeze it for a run.

The caller sends a change, never the text of a file. The application checks the changed case
and writes it. Everything is written below ``base``, the folder that the engineer named at
the start. None of the tools starts a run.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..contracts import (
    GENERATE_CASE_PREFIX,
    AuthoringQuestion,
    DocumentBody,
    DocumentEnvelope,
    DocumentSource,
    ErrorCode,
    JsonPatch,
    OperationRequest,
    PatchApplicationError,
    RenderProfile,
    SourceFormat,
    Workflow,
    apply_patch,
    apply_workflow_seed,
    json_equal,
    resolve_pointer,
)
from ..experimental import OPT_IN_FIELD, opts_in
from ..services import ServiceBoundaryError, ServicePolicy
from ..services.checks import CaseCheck, FindingLevel
from ..services.documents import DocumentService
from ..services.operations import OperationService
from ..services.runs import RunPreparationService
from .errors import CaseToolError
from .files import changing, file_sha256, write_whole
from .folders import resolved_path
from .lock import CASE_NAME, LOCK_NAME, ExperimentLock, LockedFile
from .pages import shortened
from .software import installed_packages
from .tools import CaseTools

FROZEN_FOLDER = "frozen"
_COMMENT = re.compile(rb"(^|\s)#", re.MULTILINE)


def _without_opt_in(authored: Any) -> tuple[Any, dict[str, str]]:
    """A template without its opt-in to experimental options, and what the answer says of it.

    The check of the new case then asks the engineer, as for any other case.
    """
    if not opts_in(authored):
        return authored, {}
    note = (
        f"The template allows experimental options. The line '{OPT_IN_FIELD}' was left out of "
        "the new case, because only the engineer adds it."
    )
    return {key: value for key, value in authored.items() if key != OPT_IN_FIELD}, {"note": note}


def _refuse_new_opt_in(before: Any, changed: Any, target: Path, reason: str = "") -> None:
    if opts_in(changed) and not opts_in(before):
        raise CaseToolError(
            "engineer_decides",
            f"Nothing was written: {reason}only the engineer switches on {OPT_IN_FIELD}, by "
            f"adding '{OPT_IN_FIELD}: true' to {target}.",
        )


def _workflow_changes(before: Any, changed: Any, workflow: Workflow) -> dict[str, list[Any]]:
    """The values of the case that a workflow replaces, the ones that it adds, and its starting
    values that it leaves out because the case has other ones. The name of the case is its own and
    is not listed."""
    replaced, added, kept = [], [], []
    starting = {operation.path for operation in workflow.starting_values}
    for operation in (*workflow.identity, *workflow.starting_values):
        old = resolve_pointer(before, operation.path, default=None)
        new = resolve_pointer(changed, operation.path, default=None)
        if operation.path in starting and not json_equal(new, operation.value):
            if operation.path == "/name":
                continue
            kept.append({"path": operation.path, "value": new, "starting_value": operation.value})
        elif json_equal(old, new):
            continue
        elif old is None:
            added.append({"path": operation.path, "value": new})
        else:
            replaced.append({"path": operation.path, "from": old, "to": new})
    return {"replaced": shortened(replaced), "added": shortened(added), "kept": shortened(kept)}


def _remaining(answers: dict[str, str], workflows: Iterable[Workflow]) -> tuple[Workflow, ...]:
    """The workflows that no given answer rules out."""
    return tuple(
        workflow
        for workflow in workflows
        if workflow.answers
        and all(
            question not in answers or answers[question] in options
            for question, options in workflow.answers.items()
        )
    )


def _still_open(
    questions: Iterable[AuthoringQuestion], answers: dict[str, str], remaining: Sequence[Workflow]
) -> list[str]:
    """The unanswered questions whose options do not all leave the same workflows."""

    def left_by(question: str, option: str) -> tuple[str, ...]:
        return tuple(item.id for item in _remaining({question: option}, remaining))

    return [
        question.id
        for question in questions
        if question.id not in answers
        and len({left_by(question.id, option.id) for option in question.options}) > 1
    ]


def _change_first(check: CaseCheck) -> dict[str, Any]:
    """What stands in the way of a workflow that the application refuses for this case."""
    if any(item.level is FindingLevel.ASK for item in check.findings):
        note = "The engineer has to decide first what the findings with level 'ask' name."
        return {"change_first": [], "note": note}
    stops = [item.pointer for item in check.findings if item.level is FindingLevel.BLOCK]
    fields = [pointer for pointer in dict.fromkeys(stops) if pointer]
    return {
        "change_first": fields,
        "note": (
            "The case does not fit this workflow yet. Change first: "
            f"{', '.join(fields) or 'what the findings name'}. The findings say what is wrong. "
            "Use case_patch, and put changes that need each other in one patch, such as the type "
            "of a load and all its components. Then call case_workflow again."
        ),
    }


def _run_command(lock_file: Path) -> str:
    """The command as the engineer types it, with this installation's own program."""
    program = Path(sys.executable).with_name("numerixweave-capabilities")
    words = [str(program) if program.exists() else program.name, "run", str(lock_file)]
    return subprocess.list2cmdline(words) if os.name == "nt" else shlex.join(words)


class CaseEditor(CaseTools):
    """The case tools, with the ones that write below ``base``."""

    def _writable(self, path: str) -> Path:
        """Resolve a path below ``base``, which must itself be in a listed folder."""
        self.folders.containing(self.base)
        target = resolved_path(self.base / os.path.expanduser(path))
        if not target.is_relative_to(self.base) or target == self.base:
            raise CaseToolError(
                "outside_case_folder", f"{target} is not below {self.base}, so it is not written."
            )
        if target.suffix.lower() not in {".yaml", ".yml"}:
            raise CaseToolError("format_unknown", "A case file is written as .yaml.")
        # A hidden folder belongs to a program, such as .git or .github. A name with a line break
        # or a direction mark reads as another name.
        if any(
            part.startswith(".") or not part.isprintable()
            for part in target.relative_to(self.base).parts
        ):
            raise CaseToolError(
                "path_unusable",
                f"{str(target)!r} has a hidden or unprintable part. Choose a plain name.",
            )
        return target

    def _current(self, path: str, sha256: str) -> tuple[Path, bytes, DocumentSource, ServicePolicy]:
        """Read a case that will be changed, if it is still the version the caller read."""
        target = self._writable(path)
        content, source, policy = self._case(str(target))
        self._confirm_version(target, content, sha256)
        return target, content, source, policy

    @staticmethod
    def _confirm_version(target: Path, content: bytes, sha256: str) -> None:
        if sha256.strip().lower() != hashlib.sha256(content).hexdigest():
            raise CaseToolError(
                "case_changed",
                f"{target} is not the version with that sha256, so nothing was written. Check "
                "the case again and use the sha256 from that answer.",
            )

    @staticmethod
    def _confirm_new(target: Path) -> None:
        if target.exists():
            raise CaseToolError("file_exists", f"{target} exists already. Choose another name.")

    def _document(
        self, app: str, content: bytes, source: DocumentSource, policy: ServicePolicy
    ) -> DocumentEnvelope:
        parsed = DocumentService(self.registry, policy=policy).parse(app, content, source)
        if parsed.document is None:
            raise CaseToolError(
                "case_unreadable", " ".join(item.message for item in parsed.diagnostics)
            )
        return parsed.document

    def _text(self, app: str, document: DocumentEnvelope, profile: RenderProfile) -> bytes:
        rendered = DocumentService(self.registry, policy=self._policy_here()).render(
            app, document, profile, SourceFormat.YAML
        )
        return rendered.text.encode("utf-8")

    def _policy_here(self) -> ServicePolicy:
        return self.policy_for(self.folders.containing(self.base)[1])

    # --- case_new ----------------------------------------------------------------------------

    def case_new(
        self, app: str, template: str, path: str, parameters: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Start a case file from one of the application's templates."""
        with self.exclusive():
            target = self._writable(path)
            self._confirm_new(target)
            if template.startswith(GENERATE_CASE_PREFIX):
                return self._generated_case(app, template, target, parameters or {})
            if parameters:
                raise CaseToolError(
                    "parameters_unused",
                    f"Template {template!r} takes no parameters. Change the new case with "
                    "case_patch.",
                )
            chosen = self._one(self._templates(app), template, "template")
            origin = self._template_file(chosen)
            readable_origin = self._readable_template(origin)
            if readable_origin is not None:
                content, source, policy = self._case(str(readable_origin))
                document = self._document(app, content, source, policy)
                authored, note = _without_opt_in(document.authored)
                text = self._text(
                    app, document.model_copy(update={"authored": authored}), RenderProfile.MINIMAL
                )
                inputs = self._check(app, content, source, policy).inputs
                copies = self._input_copies(target, inputs)
                target.parent.mkdir(parents=True, exist_ok=True)
                with changing(target):
                    self._confirm_new(target)
                    for copy, original in copies.items():
                        copy.parent.mkdir(parents=True, exist_ok=True)
                        write_whole(copy, original.read_bytes())
                    write_whole(target, text)
                answer = self.case_check(str(target), app)
                copied = [str(item) for item in copies]
                return {"template": template, "copied_inputs": copied, **note, **answer}
            if not isinstance(chosen.body, DocumentBody):
                raise CaseToolError("template_unusable", f"Template {template!r} has no case file.")
            policy = self._policy_here()
            source = DocumentSource(format=SourceFormat.YAML, path=str(target))
            empty = self._document(app, b"{}", source, policy)
            authored, note = _without_opt_in(chosen.body.document)
            document = empty.model_copy(update={"authored": authored})
            target.parent.mkdir(parents=True, exist_ok=True)
            with changing(target):
                self._confirm_new(target)
                write_whole(target, self._text(app, document, RenderProfile.MINIMAL))
            copied_paths = self._copy_template_inputs(target, origin)
            answer = self.case_check(str(target), app)
        copied = [str(item) for item in copied_paths]
        return {"template": template, "copied_inputs": copied, **note, **answer}

    def _readable_template(self, origin: Path | None) -> Path | None:
        if origin is None:
            return None
        try:
            self.folders.containing(origin)
        except CaseToolError:
            return None
        return origin

    def _copy_template_inputs(self, target: Path, origin: Path | None) -> list[Path]:
        """Copy input files that sit beside a packaged template into the new case folder."""
        if origin is None:
            return []
        origin_dir = origin.parent.resolve()
        copied: list[Path] = []
        checked = self.case_check(str(target))
        for item in checked.get("inputs") or ():
            if item.get("exists"):
                continue
            authored = str(item.get("authored") or "")
            if not authored or Path(authored).is_absolute():
                continue
            source = (origin_dir / authored).resolve()
            if not source.is_file() or not source.is_relative_to(origin_dir):
                continue
            destination = (target.parent / authored).resolve()
            if not destination.is_relative_to(self.base):
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            write_whole(destination, source.read_bytes())
            copied.append(destination)
        return copied

    def _generated_case(
        self, app: str, template: str, target: Path, parameters: dict[str, Any]
    ) -> dict[str, Any]:
        """Let the application build a case with its input files, and write what it returns."""
        generator = self._one(self._generators(app), template, "template")
        policy = self._policy_here()
        target.parent.mkdir(parents=True, exist_ok=True)
        with changing(target):
            self._confirm_new(target)
            result = OperationService(self.registry, policy=policy).invoke(
                app,
                OperationRequest(
                    app_id=app,
                    operation_id=generator.id,
                    input={"path": str(target), "parameters": parameters},
                ),
                allow_side_effects=True,
            )
            if not result.ok:
                raise CaseToolError(
                    "not_generated", result.error.message if result.error else "Nothing was built."
                )
            output = dict(result.output)
            files = [target.parent / name for name in output.pop("files")]
            source = DocumentSource(format=SourceFormat.YAML, path=str(target))
            try:
                empty = self._document(app, b"{}", source, policy)
                authored, note = _without_opt_in(output.pop("authored"))
                document = empty.model_copy(update={"authored": authored})
                write_whole(target, self._text(app, document, RenderProfile.MINIMAL))
            except BaseException:
                for file in files:
                    file.unlink(missing_ok=True)
                raise
        answer = self.case_check(str(target), app)
        built = [str(file) for file in files]
        return {"template": template, "files": built, **output, **note, **answer}

    def _input_copies(self, target: Path, inputs: Any) -> dict[Path, Path]:
        """Where the template's own input files go, so that the new case finds them."""
        copies: dict[Path, Path] = {}
        for item in inputs:
            original = Path(item.resolved)
            copy = (target.parent / item.authored).resolve()
            if not item.exists or not original.is_file() or not copy.is_relative_to(self.base):
                continue  # the check of the new case reports it
            if not self._is_listed(original):
                continue  # a file of the start folder stays there, and the new case finds it
            if copy.exists():
                if file_sha256(copy) != file_sha256(original):
                    raise CaseToolError(
                        "file_exists",
                        f"The template brings its own {item.authored}, and {copy} is a different "
                        "file. Put the case in another folder.",
                    )
                continue
            copies[copy] = original
        return copies

    # --- case_patch --------------------------------------------------------------------------

    def case_patch(
        self, path: str, sha256: str, patch: list[dict[str, Any]], app: str = ""
    ) -> dict[str, Any]:
        """Change a case with a JSON Patch, if it is still the version that the caller read."""
        try:
            operations = JsonPatch.model_validate(patch)
        except ValidationError as exception:
            messages = "; ".join(item["msg"] for item in exception.errors())
            raise CaseToolError("patch_invalid", f"Not a usable JSON Patch: {messages}") from None
        if len(operations) == 0:
            raise CaseToolError("patch_invalid", "The patch is empty.")
        with self.exclusive():
            target, content, source, policy = self._current(path, sha256)
            app = app or self._app_of(content, source, policy)
            document = self._document(app, content, source, policy)
            try:
                changed = apply_patch(document.authored, operations)
            except PatchApplicationError as exception:
                raise CaseToolError("patch_failed", f"Nothing was written: {exception}") from None
            _refuse_new_opt_in(document.authored, changed, target)
            text, check, accepted = self._changed_case(app, document, changed, source, policy)
            answer = self._check_answer(check, source)
            if not accepted:
                return {**answer, "written": False, "sha256": sha256}
            return {**answer, "written": True, **self._replace(target, content, text, sha256)}

    def _changed_case(
        self,
        app: str,
        document: DocumentEnvelope,
        changed: Any,
        source: DocumentSource,
        policy: ServicePolicy,
    ) -> tuple[bytes, CaseCheck, bool]:
        """The text of the changed case, its check, and whether the application accepts it.

        A case that only misses something, such as a block of a material, is accepted: it can be
        written and completed later. Its check still says that it is not ready.
        """
        text = self._text(
            app, document.model_copy(update={"authored": changed}), RenderProfile.MINIMAL
        )
        check = self._check(app, text, source, policy)
        if check.valid:
            return text, check, True
        documents = DocumentService(self.registry, policy=policy)
        parsed = documents.parse(app, text, source)
        if parsed.document is None:
            return text, check, False
        try:
            # The check above reports an input outside the folders; the case can still be written.
            documents.normalize(app, parsed.document, confirm_inputs=False)
        except ServiceBoundaryError as exception:
            if exception.error.code != ErrorCode.DOCUMENT_REFUSED:
                raise
            return text, check, False
        return text, check, True

    def _replace(self, target: Path, content: bytes, text: bytes, sha256: str) -> dict[str, str]:
        """Write the changed case over the version that was read."""
        with changing(target):
            # Another program may have saved the file since it was read.
            self._confirm_version(target, target.read_bytes(), sha256)
            kept = self._keep_comments(target, content)
            write_whole(target, text)
        return {} if kept is None else {"original_with_comments": str(kept)}

    @staticmethod
    def _keep_comments(target: Path, content: bytes) -> Path | None:
        """Save a hand-written file once before its comments are lost to the rewrite."""
        original = target.with_name(f"{target.stem}.original{target.suffix}")
        if original.exists() or not _COMMENT.search(content):
            return None
        write_whole(original, content)
        return original

    # --- case_workflow -----------------------------------------------------------------------

    def case_workflow(
        self,
        path: str,
        sha256: str,
        answers: dict[str, str] | None = None,
        workflow: str = "",
        write: bool = False,
        app: str = "",
    ) -> dict[str, Any]:
        """Show what a workflow changes in a case, and change it when ``write`` is set.

        The check in the answer is about the case as the workflow would leave it.
        """
        if bool(answers) == bool(workflow):
            raise CaseToolError(
                "workflow_unnamed",
                "Give either the answers to the questions of the application or a workflow id.",
            )
        with self.exclusive():
            target, content, source, policy = self._current(path, sha256)
            app = app or self._app_of(content, source, policy)
            document = self._document(app, content, source, policy)
            workflows = self.registry.workflows(app)
            if answers:
                found, undecided = self._workflows_for(app, answers, workflows)
                if undecided:
                    return {
                        "app": app,
                        "file": str(target),
                        "sha256": sha256,
                        "possible": False,
                        "written": False,
                        "matching_workflows": [item.id for item in found],
                        **undecided,
                    }
                chosen = found[0]
            else:
                chosen = self._one(workflows, workflow, "workflow")
            try:
                changed = apply_workflow_seed(document.authored, chosen)
            except PatchApplicationError as exception:
                raise CaseToolError(
                    "workflow_failed", f"Nothing was written: {exception}"
                ) from None
            _refuse_new_opt_in(
                document.authored,
                changed,
                target,
                f"workflow {chosen.id} needs experimental options, and ",
            )
            text, check, accepted = self._changed_case(app, document, changed, source, policy)
            changes = _workflow_changes(document.authored, changed, chosen)
            answer = {
                "workflow": chosen.id,
                "title": chosen.title,
                **changes,
                **self._check_answer(check, source),
                "possible": accepted,
                "written": False,
            }
            if not accepted:
                answer |= _change_first(check)
            if write and accepted and (changes["replaced"] or changes["added"]):
                original = self._replace(target, content, text, sha256)
                return {**answer, "written": True, **original}
        return {**answer, "sha256": sha256}

    def _workflows_for(
        self, app: str, answers: dict[str, str], workflows: Iterable[Workflow]
    ) -> tuple[tuple[Workflow, ...], dict[str, Any]]:
        """The workflows that the answers leave, and what the caller is told when that is not one.

        A question is open only when its answer can still rule a workflow out.
        """
        pages = self._pages_with_questions(app)
        questions = {question.id: question for page in pages for question in page.questions}
        for question_id, option_id in answers.items():
            if question_id not in questions:
                raise CaseToolError(
                    "answer_unknown",
                    f"{app} has no question {question_id!r}. It asks: "
                    f"{', '.join(questions) or 'nothing'}.",
                )
            options = [option.id for option in questions[question_id].options]
            if option_id not in options:
                raise CaseToolError(
                    "answer_unknown",
                    f"Question {question_id!r} has no option {option_id!r}. It has: "
                    f"{', '.join(options)}.",
                )
        found = _remaining(answers, workflows)
        unanswered = _still_open(questions.values(), answers, found)
        if not found:
            asked = [page for page in pages if any(item.id in answers for item in page.questions)]
            text = " ".join(page.questions_unmatched for page in asked)
            return found, {"unanswered": [], "questions_unmatched": text}
        if unanswered:
            note = "The answers do not decide the workflow yet. Ask the questions in 'unanswered'."
            return found, {"unanswered": unanswered, "note": note}
        if len(found) > 1:
            note = "The answers lead to more than one workflow. The engineer has to name one."
            return found, {"unanswered": [], "note": note}
        return found, {}

    # --- case_freeze -------------------------------------------------------------------------

    def case_freeze(self, path: str, sha256: str, app: str = "") -> dict[str, Any]:
        """Write the canonical case and its lock file, and say how the engineer runs it."""
        with self.exclusive():
            target, content, source, policy = self._current(path, sha256)
            app = app or self._app_of(content, source, policy)
            check = self._check(app, content, source, policy)
            answer = self._check_answer(check, source)
            if not check.ready:
                return {**answer, "frozen": False}
            document = self._document(app, content, source, policy)
            canonical = self._text(app, document, RenderProfile.CANONICAL)
            runs = RunPreparationService(self.registry, policy=policy)
            spec = runs.prepare_run(app, self._document(app, canonical, source, policy))
            as_written = runs.prepare_run(app, document)
            if spec.staged_config_revision != as_written.staged_config_revision:
                raise CaseToolError(
                    "freeze_failed",
                    "Nothing was frozen: the canonical text of this case would not run as the "
                    "case itself does. Please report this.",
                )
            lock = ExperimentLock(
                app_id=app,
                package=self._package_name(app),
                package_version=self.registry.invocation_target(app).distribution_version,
                frozen_from=str(target),
                frozen_from_sha256=check.sha256,
                case_sha256=hashlib.sha256(canonical).hexdigest(),
                run_revision=spec.staged_config_revision,
                inputs=tuple(
                    LockedFile(
                        pointer=item.pointer,
                        path=item.resolved,
                        sha256=file_sha256(Path(item.resolved)),
                    )
                    for item in check.inputs
                ),
                start_folder=str(self.start_in) if self.start_in and check.inputs else None,
                packages=installed_packages(),
                warnings=tuple(item.message for item in check.findings),
                frozen_at=datetime.datetime.now(datetime.timezone.utc),
            )
            lock_file = self._write_lock(target, canonical, lock)
        return {
            **answer,
            "frozen": True,
            "lock_file": str(lock_file),
            "run_command": _run_command(lock_file),
        }

    def _package_name(self, app: str) -> str:
        installed = next(item for item in self.registry.inventory().apps if item.app_id == app)
        return installed.provenance.distribution

    def _write_lock(self, target: Path, canonical: bytes, lock: ExperimentLock) -> Path:
        """One folder per frozen version; freezing the same version again changes nothing."""
        identity = lock.model_dump_json(
            exclude={"frozen_at", "warnings"}, exclude_none=True
        ).encode()
        name = f"{target.stem}-{hashlib.sha256(identity).hexdigest()[:12]}"
        # The folder of the frozen cases can be a link that leads elsewhere.
        folder = resolved_path(target.parent / FROZEN_FOLDER / name)
        if not folder.is_relative_to(self.base):
            raise CaseToolError(
                "outside_case_folder", f"{folder} is not below {self.base}, so it is not written."
            )
        lock_file = folder / LOCK_NAME
        self.confirm_listed(lock_file)
        if lock_file.exists() and not self.lock_changes(
            ExperimentLock.load(lock_file), folder, self.start_in
        ):
            return lock_file
        folder.mkdir(parents=True, exist_ok=True)
        write_whole(folder / CASE_NAME, canonical)
        text = lock.model_dump_json(indent=2, exclude_none=True)
        write_whole(lock_file, f"{text}\n".encode())
        return lock_file


__all__ = ["FROZEN_FOLDER", "CaseEditor"]
