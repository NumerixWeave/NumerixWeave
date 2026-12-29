"""The case tools as an MCP server, for AI assistants such as Claude Code.

Started with ``numerixweave-capabilities mcp --root <folder>``, it talks to one assistant over
standard input and output. ``--start-in <folder>`` names a second place for input files. It holds
no logic and no list of its own: the tools and the working rules come from
:mod:`nw_capabilities.tool_list`, and every tool calls the function of the same name in
:class:`nw_capabilities.cases.CaseEditor`.

No tool starts a run. That stays with the engineer.
"""

from __future__ import annotations

import inspect
import os
import queue
import signal
import threading
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Annotated, Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from .cases import CaseEditor, CaseToolError
from .tool_list import TOOLS, Argument, Tool, working_rules

INSTRUCTIONS = (
    f"Tools for simulation cases of the installed NumerixWeave applications.\n\n{working_rules()}\n"
)


def _annotations(tool: Tool) -> ToolAnnotations:
    """What a client may decide on, such as asking the engineer before a call."""
    if not tool.writes:
        return ToolAnnotations(read_only_hint=True, open_world_hint=False)
    return ToolAnnotations(
        read_only_hint=False,
        destructive_hint=tool.replaces,
        idempotent_hint=False,
        open_world_hint=False,
    )


def _parameter(argument: Argument) -> inspect.Parameter:
    lowest = 0 if argument.kind == "number" else None
    return inspect.Parameter(
        argument.name,
        inspect.Parameter.KEYWORD_ONLY,
        default=inspect.Parameter.empty if argument.required else argument.default,
        annotation=Annotated[
            argument.annotation, Field(description=argument.description, ge=lowest)
        ],
    )


def _function(tools: CaseEditor, tool: Tool) -> Callable[..., dict[str, Any]]:
    """The method of ``tools``, with the signature from which the SDK makes the input schema."""
    method = getattr(tools, tool.name)

    def call(**values: Any) -> dict[str, Any]:
        try:
            return method(**values)
        except CaseToolError as exception:
            raise ToolError(str(exception)) from exception

    parameters = [_parameter(argument) for argument in tool.arguments]
    call.__name__ = call.__qualname__ = tool.name
    call.__doc__ = tool.description
    call.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        parameters, return_annotation=dict[str, Any]
    )
    call.__annotations__ = {
        **{parameter.name: parameter.annotation for parameter in parameters},
        "return": dict[str, Any],
    }
    return call


def build_server(tools: CaseEditor) -> MCPServer:
    """An MCP server that offers ``tools``."""
    server = MCPServer(
        "numerixweave",
        title="NumerixWeave",
        version=metadata.version("nw-capabilities"),
        instructions=INSTRUCTIONS,
        log_level="WARNING",
    )
    for tool in TOOLS:
        # Without structured output the SDK sends each answer once instead of twice.
        register = server.tool(annotations=_annotations(tool), structured_output=False)
        register(_function(tools, tool))
    return server


def _end_on_signals(tools: CaseEditor) -> None:
    """Let SIGTERM and SIGHUP end the application processes, and then this one.

    The applications run in sessions of their own, so the end of this process does not stop one
    that is busy. The handler only passes the signal on to a waiting thread: the main thread that
    it interrupts may hold any lock. That thread ends the process itself, because a normal exit
    would wait for the thread that reads standard input.
    """
    if os.name != "posix":
        return
    received: queue.SimpleQueue[int] = queue.SimpleQueue()  # its put() is safe in a handler

    def end() -> None:
        number = received.get()
        try:
            tools.registry.close(for_good=True)
        finally:
            os._exit(128 + number)

    threading.Thread(target=end, name="nw-end-on-signal", daemon=True).start()
    for number in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(number) is not signal.SIG_IGN:  # as with nohup
            signal.signal(number, lambda arrived, _frame: received.put(arrived))


def serve(root: Path, *, start_in: Path | None = None) -> None:
    """Serve the tools for the cases in ``root`` until the assistant disconnects.

    ``start_in`` is the start folder of :class:`nw_capabilities.cases.CaseTools`.
    """
    tools = CaseEditor(root, start_in=start_in)
    if not tools.base.is_dir():
        raise CaseToolError("folder_missing", f"{tools.base} is not a folder.")
    tools.folders.containing(tools.base)
    _end_on_signals(tools)
    try:
        build_server(tools).run("stdio")
    finally:
        tools.close()


__all__ = ["INSTRUCTIONS", "build_server", "serve"]
