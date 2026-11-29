"""Global-temporary layout of the post-offload IR, alignment check and task attribution.

When a kernel body is split into several offloaded tasks, every value that crosses tasks
goes to the global temporary buffer as a ``global tmp var (offset = N B)``. #934 (L497):
in the real hill48 ``diagnostics_kernel`` two ``Tensor (3, 3) f64`` temporaries sat at
offsets 15556 and 15628 (≡ 4 mod 8) after an ``i32`` at 15552; task 0 stored them, task 14
loaded them, and CUDA trapped on the 8-byte access (``CUDA_ERROR_MISALIGNED_ADDRESS``,
confirmed by compute-sanitizer: ``Invalid __global__ write of size 8 bytes ... is
misaligned``); x64 tolerates it.

For each kernel the post-offload block is the last block with the most ``= offloaded``
statements (``ir_text.select_post_offload``). The layout lists its distinct
``(offset, type)`` temporaries and flags those whose offset is not a multiple of their
element size. The task table numbers tasks from 0 in print order, which is Taichi's task
name (``<kernel>_kernel_<k>_<serial|range_for|...>``), the name compute-sanitizer reports.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .ir_text import OFFLOADED, Block, element_type, iter_blocks, select_post_offload, type_shape
from .stores import STORE

# ``<*[Tensor (3, 3) f64]> $N = global tmp var (offset = 15556 B)``; group 1 is the pointee
# type without ``*``/``[]``.
GLOBAL_TMP = re.compile(r"<\*?\[?([^>\n\]]*)\]?> \$(\d+) = global tmp var \(offset = (\d+) B\)")
_DERIVED_PTR = re.compile(r"^\s*<[^>\n]*> \$(\d+) = (?:shift|matrix) ptr \[\$(\d+)\b")
_LOAD = re.compile(r"^\s*<[^>\n]*> \$\d+ = (?:global|local) load \[?\$(\d+)\]?")

ELEMENT_BYTES = {
    "f64": 8,
    "i64": 8,
    "u64": 8,
    "f32": 4,
    "i32": 4,
    "u32": 4,
    "f16": 2,
    "i16": 2,
    "u16": 2,
    "i8": 1,
    "u8": 1,
    "u1": 1,
}


@dataclass(frozen=True)
class Temporary:
    offset: int
    type: str

    @property
    def element_bytes(self) -> int | None:
        return ELEMENT_BYTES.get(element_type(self.type))

    @property
    def size(self) -> int | None:
        eb = self.element_bytes
        return None if eb is None else eb * math.prod(type_shape(self.type))

    @property
    def misaligned(self) -> bool:
        eb = self.element_bytes
        return bool(eb) and self.offset % eb != 0


@dataclass
class Task:
    index: int
    kind: str
    header: str
    stores: dict[Temporary, int] = field(default_factory=dict)
    loads: dict[Temporary, int] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"kernel_{self.index}_{self.kind}"


@dataclass
class OffloadReport:
    kernel: str
    block: Block
    tasks: list[Task]
    layout: list[Temporary]

    @property
    def misaligned(self) -> list[Temporary]:
        return [t for t in self.layout if t.misaligned]

    def users(self, tmp: Temporary) -> tuple[list[int], list[int]]:
        """Indices of the tasks that store and load ``tmp``."""
        return (
            [t.index for t in self.tasks if tmp in t.stores],
            [t.index for t in self.tasks if tmp in t.loads],
        )


def task_kind(header: str) -> str:
    return header.split("(")[0].split()[0] if header.strip() else "serial"


def split_tasks(lines: list[str]) -> list[Task]:
    """Attribute the global-temporary stores and loads of a post-offload block to its tasks.

    A store or load counts for a temporary when it goes through the ``global tmp var``
    statement itself or through a ``shift ptr`` / ``matrix ptr`` derived from it.
    """
    tasks: list[Task] = []
    roots: dict[str, Temporary] = {}
    for line in lines:
        m = OFFLOADED.match(line)
        if m:
            header = m.group(1)
            tasks.append(Task(len(tasks), task_kind(header), header))
            roots = {}
            continue
        if not tasks:
            continue
        task = tasks[-1]
        g = GLOBAL_TMP.search(line)
        if g:
            roots[g.group(2)] = Temporary(int(g.group(3)), g.group(1).strip())
            continue
        d = _DERIVED_PTR.match(line)
        if d and d.group(2) in roots:
            roots[d.group(1)] = roots[d.group(2)]
            continue
        s = STORE.match(line)
        if s and s.group(1) in roots:
            tmp = roots[s.group(1)]
            task.stores[tmp] = task.stores.get(tmp, 0) + 1
            continue
        ld = _LOAD.match(line)
        if ld and ld.group(1) in roots:
            tmp = roots[ld.group(1)]
            task.loads[tmp] = task.loads.get(tmp, 0) + 1
    return tasks


def layout_of(lines: Iterable[str]) -> list[Temporary]:
    """Distinct ``(offset, type)`` global temporaries of a block, by offset."""
    found = set()
    for line in lines:
        g = GLOBAL_TMP.search(line)
        if g:
            found.add((int(g.group(3)), g.group(1).strip()))
    return [Temporary(o, t) for o, t in sorted(found)]


def analyze_block(block: Block) -> OffloadReport:
    return OffloadReport(block.kernel, block, split_tasks(block.lines), layout_of(block.lines))


def analyze_dump(
    source: str | Path | Iterable[str], kernel: str | None = None
) -> list[OffloadReport]:
    """One report per kernel with offloaded tasks (``kernel``: substring filter)."""
    blocks = (b for b in iter_blocks(source) if kernel is None or kernel in b.kernel)
    return [analyze_block(b) for b in select_post_offload(blocks).values()]


def _counts(d: dict[Temporary, int]) -> str:
    return ", ".join(f"{t.offset}:{t.type}" + (f" x{n}" if n > 1 else "") for t, n in d.items())


def format_report(rep: OffloadReport, show_tasks: bool = True) -> str:
    kinds: dict[str, int] = {}
    for t in rep.tasks:
        kinds[t.kind] = kinds.get(t.kind, 0) + 1
    max_off = max((t.offset for t in rep.layout), default=None)
    out = [
        f"kernel {rep.kernel}: post-offload block #{rep.block.index} ({rep.block.stage or '?'}), "
        f"{len(rep.tasks)} offloaded tasks {kinds}, {len(rep.layout)} global temporaries"
        + (f", max offset {max_off} B" if max_off is not None else "")
    ]
    for tmp in rep.layout:
        mark = (
            f"  <-- MISALIGNED ({tmp.offset % tmp.element_bytes} mod {tmp.element_bytes})"
            if tmp.misaligned
            else ""
        )
        out.append(f"  offset {tmp.offset:7d} B  size {tmp.size or '?':>6} B  {tmp.type}{mark}")
    bad = rep.misaligned
    out.append(f"  {len(bad)} temporaries not aligned to their element size")
    for tmp in bad:
        st, ld = rep.users(tmp)
        out.append(f"    {tmp.offset} B {tmp.type}: stored by tasks {st}, loaded by tasks {ld}")
    if show_tasks:
        for t in rep.tasks:
            if t.stores or t.loads:
                out.append(f"  task {t.index:3d} {t.name}  {t.header}".rstrip())
                if t.stores:
                    out.append(f"      stores: {_counts(t.stores)}")
                if t.loads:
                    out.append(f"      loads:  {_counts(t.loads)}")
    return "\n".join(out)
