"""Shared helpers for Taichi ``print_ir`` text dumps (pure stdlib).

A dump is what a process compiled with ``TI_PRINT_IR=1`` writes when stdout and stderr go
to ONE file: every compiler stage logs a title on stderr,

    [I 10/26/26 00:46:32.856 99033006] [ir_printer.cpp:operator()@993] [k_c80_0] Offloaded:

and then prints the IR body on stdout, starting with a ``kernel {`` line at column 0. The
title carries the kernel instance name (``k_c80_0``) and, for the sub-passes of
``simplify``, a ``.simplify`` suffix (``[k_c80_0.simplify] die:``).

Stage sequence that matters here: the ``Offloaded:`` stage and the stages after it print the
whole kernel split into its offloaded tasks (``$N = offloaded ...`` lines) together with the
``global tmp var (offset = N B)`` temporaries that carry values across tasks; then, for each
task, a ``Start offload_to_executable:`` stage begins that task's own pass sequence, printed
as a one-task ``kernel {`` block. The blocks the code generator sees are therefore the LAST
block of every task's sequence, not just the last block of the kernel.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

# Stage title (stderr). Group 1: ``<kernel instance>[.<pass group>]``.
STAGE_TITLE = re.compile(r"\[ir_printer\.cpp:operator\(\)@\d+\] \[([^\]]+)\]")
_STAGE_NAME = re.compile(r"\[ir_printer\.cpp:operator\(\)@\d+\] \[[^\]]+\] ?(.*?):?\s*$")
# ``<type> $N = ...``. ``[^>\n]*`` on purpose: ``[^>]*`` spans lines on a type-less line.
DEFINITION = re.compile(r"^\s*<([^>\n]*)> \$(\d+) = ")
OFFLOADED = re.compile(r"^\s*\$\d+ = offloaded\b ?(.*?)\s*$")
BLOCK_START = "kernel {"
OFFLOAD_TO_EXECUTABLE = "Start offload_to_executable"
_TENSOR_SHAPE = re.compile(r"Tensor \(([\d, ]+)\)")


@dataclass
class Block:
    """One printed ``kernel {`` block: its stage title, running index and body lines."""

    title: str
    stage: str
    index: int
    lines: list[str] = field(repr=False)

    @property
    def kernel(self) -> str:
        """Kernel instance name: the title without its ``.simplify`` pass-group suffix."""
        return kernel_of(self.title)

    @property
    def n_offloaded(self) -> int:
        return sum(1 for line in self.lines if OFFLOADED.match(line))


def kernel_of(title: str) -> str:
    return title.partition(".")[0]


def _lines(source: str | Path | Iterable[str]) -> Iterator[str]:
    if isinstance(source, (str, Path)):
        with open(source, errors="replace") as fh:
            yield from fh
    else:
        yield from source


def iter_blocks(source: str | Path | Iterable[str]) -> Iterator[Block]:
    """Stream the ``kernel {`` blocks of a dump (a path or an iterable of lines), in order.

    A block runs from its ``kernel {`` line (excluded) to the next stage title or the next
    ``kernel {``. Without stage titles (stderr not merged, or a log level above ``info``)
    every block is attributed to ``?``.
    """
    title, stage, block, idx = "?", "", None, 0
    for raw in _lines(source):
        m = STAGE_TITLE.search(raw)
        if m:
            if block is not None:
                yield Block(title, stage, idx, block)
                idx += 1
                block = None
            title = m.group(1)
            n = _STAGE_NAME.search(raw)
            stage = n.group(1) if n else ""
            continue
        if raw.startswith(BLOCK_START):
            if block is not None:
                yield Block(title, stage, idx, block)
                idx += 1
            block = []
            continue
        if block is not None:
            block.append(raw)
    if block is not None:
        yield Block(title, stage, idx, block)


def type_map(lines: Iterable[str]) -> dict[str, str]:
    """``{statement id: type text}`` for every ``<type> $N = `` definition."""
    return {m.group(2): m.group(1) for m in map(DEFINITION.match, lines) if m}


def type_shape(type_text: str) -> tuple[int, ...]:
    """Shape of a value type: ``()`` for a scalar (``f64``), ``(3, 3)`` for ``[Tensor (3, 3) f64]``."""
    m = _TENSOR_SHAPE.search(type_text)
    return tuple(int(d) for d in m.group(1).split(",")) if m else ()


def element_type(type_text: str) -> str:
    """Primitive element type: the last token, ``f64`` for ``[Tensor (3, 3) f64]``."""
    tokens = type_text.strip().strip("[]*").split()
    return tokens[-1] if tokens else "?"


class CodegenBlocks:
    """Collect, per kernel, the blocks the code generator sees (fed one block at a time).

    Before any ``Start offload_to_executable`` stage a kernel has one candidate, its latest
    block. Each ``Start offload_to_executable`` opens a new task whose latest block is kept;
    once a kernel has tasks, its pre-task candidate is dropped.
    """

    def __init__(self) -> None:
        self._units: dict[str, list] = {}

    def add(self, block: Block, payload=None) -> None:
        units = self._units.setdefault(block.kernel, [None])
        if block.stage == OFFLOAD_TO_EXECUTABLE:
            units.append(None)
        units[-1] = (block, payload)

    def result(self) -> dict[str, list]:
        """``{kernel: [(block, payload), ...]}`` in dump order."""
        out = {}
        for kernel, units in self._units.items():
            kept = units[1:] if len(units) > 1 else units
            out[kernel] = [u for u in kept if u is not None]
        return out


def select_post_offload(blocks: Iterable[Block]) -> dict[str, Block]:
    """Per kernel, the post-offload block: the LAST block with the most ``= offloaded`` lines.

    That is the final whole-kernel stage before the per-task ``offload_to_executable``
    sequences (``Simplified III:`` in Taichi 1.7.4), which print one task per block. Kernels
    with no offloaded statement are left out.
    """
    best: dict[str, tuple[int, Block]] = {}
    for block in blocks:
        n = block.n_offloaded
        if n and n >= best.get(block.kernel, (0, None))[0]:
            best[block.kernel] = (n, block)
    return {k: b for k, (_, b) in best.items()}
