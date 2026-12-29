"""A Claude Code hook that keeps an assistant with a shell from starting runs.

The assistant server has no tool that starts a run, but an assistant that can also use a shell
could start one there. ``numerixweave-capabilities guard`` reads the tool call that Claude Code
is about to make from standard input and answers:

* ``deny`` for the ``run`` command, for the command lines of the installed applications, and
  for an edit of the list of readable folders with a file tool;
* ``ask`` for a shell command that names that list, for a script or a one-liner that imports an
  application, and for a command that mentions one of these and cannot be read. The engineer
  then decides;
* nothing for every other call, so Claude Code's own rules decide.

This guards against a run that starts by mistake. It reads the text of a command and is no
security boundary: a program under another name can get past it.
"""

from __future__ import annotations

import json
import os
import re
import shlex
from collections.abc import Iterable, Iterator
from pathlib import Path, PurePath
from typing import Any

from ..discovery import enumerate_provider_entry_points
from .folders import folder_list_file

_COMMAND = "numerixweave-capabilities"
_MODULE = "nw_capabilities"
_SEPARATORS = frozenset(";&|()\n")
#: Programs that only show or search text, so naming a guarded command there is harmless.
_READERS = frozenset(
    [
        "cat",
        "bat",
        "less",
        "more",
        "head",
        "tail",
        "wc",
        "file",
        "stat",
        "ls",
        "rg",
        "grep",
        "egrep",
        "fgrep",
        "find",
        "fd",
        "git",
        "diff",
        "cmp",
        "echo",
        "printf",
        "which",
        "type",
        "man",
    ]
)
#: Options with which a reader starts another program.
_STARTS_A_PROGRAM = frozenset(
    {"-exec", "-execdir", "-ok", "-okdir", "-x", "-X", "--exec", "--exec-batch", "--pre"}
)
_EDITS = frozenset({"Edit", "Write", "MultiEdit", "NotebookEdit"})

_RUN = "Runs are started by the engineer in a terminal, not by an assistant."
_LIST = "Only the engineer changes the list of readable folders."
_SCRIPT = "This may start a simulation. Allow it only if you want that run now."


def _segments(command: str) -> Iterator[list[str]]:
    """The simple commands of a shell line, each as words. Raises ``ValueError``."""
    command = command.replace("\\\n", " ").replace("\n", " ; ").replace("`", " ; ")
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|()")
    lexer.whitespace_split = True
    segment: list[str] = []
    for word in lexer:
        if word and set(word) <= _SEPARATORS:
            if segment:
                yield segment
            segment = []
        else:
            segment.append(word)
    if segment:
        yield segment


def _imports(text: str, modules: Iterable[str]) -> bool:
    names = "|".join(map(re.escape, modules))
    return bool(names) and bool(re.search(rf"(^|[;\n])\s*(from|import)\s+({names})\b", text))


def _starts_an_app(script: Path, apps: tuple[str, ...]) -> bool:
    try:
        return _imports(script.read_text("utf-8", errors="replace"), (_MODULE, *apps))
    except OSError:
        return True  # it exists and cannot be read, so the engineer decides


def _judge_words(words: list[str], apps: tuple[str, ...], directory: Path) -> tuple[str, str]:
    program = PurePath(words[0]).name
    if program in _READERS and _STARTS_A_PROGRAM.isdisjoint(words):
        return "", ""
    for index, word in enumerate(words):
        name = PurePath(word).name.removesuffix(".exe")
        following = words[index + 1 :]
        module = following[0] if word == "-m" and following else ""
        if (name == _COMMAND and "run" in following) or (module == _MODULE and "run" in following):
            return "deny", _RUN
        if module.split(".")[0] in apps:
            return "deny", _RUN
        if word == "-c" and following and _imports(following[0], (_MODULE, *apps)):
            return "ask", _SCRIPT
        if name.endswith(".py"):
            script = directory / word
            if script.is_file() and _starts_an_app(script, apps):
                return "ask", _SCRIPT
        if " " in word:  # the command string of ``bash -c`` and the like
            verdict = judge_command(word, apps, directory)
            if verdict[0]:
                return verdict
    return "", ""


def judge_command(command: str, apps: tuple[str, ...], directory: Path) -> tuple[str, str]:
    """The decision about a shell command and its reason; empty when the hook has no say."""
    if folder_list_file().name in command:
        return "ask", _LIST
    verdicts = []
    if _imports(command, (_MODULE, *apps)):  # a program that the command line itself contains
        verdicts.append(("ask", _SCRIPT))
    try:
        for words in _segments(command):
            if words[0] == "cd" and len(words) > 1:
                directory /= os.path.expanduser(words[1])
            verdicts.append(_judge_words(words, apps, directory))
    except ValueError:
        guarded = (_COMMAND, _MODULE, *apps)
        if any(name in command for name in guarded):
            verdicts.append(("ask", _SCRIPT))
    return max(verdicts, key=lambda item: ("", "ask", "deny").index(item[0]), default=("", ""))


def judge(call: dict[str, Any], apps: tuple[str, ...]) -> tuple[str, str]:
    """The decision about one tool call of Claude Code."""
    values = call.get("tool_input") or {}
    if call.get("tool_name") == "Bash":
        directory = Path(call.get("cwd") or ".")
        return judge_command(str(values.get("command", "")), apps, directory)
    if call.get("tool_name") in _EDITS:
        named = str(values.get("file_path") or values.get("notebook_path") or "")
        target = os.path.join(call.get("cwd") or ".", os.path.expanduser(named))
        if named and os.path.realpath(target) == os.path.realpath(folder_list_file()):
            return "deny", _LIST
    return "", ""


def answer(text: str) -> str:
    """The hook's output for the tool call in ``text``; empty to let Claude Code decide."""
    try:
        apps = tuple(item.name for item in enumerate_provider_entry_points())
        decision, reason = judge(json.loads(text), apps)
    except Exception as exception:
        # Claude Code goes on with the call when a hook fails, so a failure has to be an answer.
        decision, reason = "ask", f"The run guard could not judge this call: {exception}"
    if not decision:
        return ""
    return json.dumps(
        {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": decision,
                "permissionDecisionReason": reason,
            }
        }
    )


__all__ = ["answer", "judge", "judge_command"]
