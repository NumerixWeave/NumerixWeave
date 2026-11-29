"""Find ``local``/``global`` stores whose value SHAPE differs from the slot's pointee shape.

A ``<*f64>`` slot written with a ``Tensor (6) f64`` value is the #909 pattern (L494, L496):
the Python frontend does not check shapes on assignment, the C++ type check only casts
primitives, and the Linux LLVM backend (assertions on) aborts the process with
``StoreInst::AssertOK ... "Ptr must be a pointer to Val type!"``; macOS compiles it.

- Shape mismatch (scalar vs tensor, or two tensor shapes): reported, exit 1.
- Same shape, different dtype (``i32`` into ``*f64``, ``Tensor (3) i32`` into
  ``*[Tensor (3) f64]``): legal in early stages, the type check inserts the cast later;
  counted as ``casts``, informational only.
- Pointer-valued stores (``<*f64>`` into ``<*f64>``): address plumbing of later passes,
  ignored.

By default the blocks the code generator sees are checked (the last block of each task's
``offload_to_executable`` sequence, see ``ir_text``); ``all_stages`` reports the first
stage each mismatch appears in instead. Only the bounded compile lane
(``TI_CFG_OPTIMIZATION=0``) keeps the dead stores the default lane removes (L494).

The regexes are shared, by copy, with the ticonstit-side witness
``libs/ticonstit/tests/unit/gtn/test_gtn_uni_local_store_types.py`` (libs must not import
``tools``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .ir_text import CodegenBlocks, iter_blocks, type_map, type_shape

STORE = re.compile(r"^\s*(?:<[^>\n]*> )?\$\d+ : (?:local|global) store \[\$(\d+) <- \$(\d+)\]")


@dataclass
class StoreReport:
    """Stores of one block: total, shape mismatches, same-shape dtype casts, unresolved."""

    stores: int = 0
    mismatches: list[str] = field(default_factory=list)
    casts: list[str] = field(default_factory=list)
    unresolved: int = 0


def _norm(type_text: str) -> str:
    return type_text.strip().strip("[]")


def store_report(lines: Iterable[str]) -> StoreReport:
    """Classify every ``local``/``global`` store of one kernel block."""
    lines = list(lines)
    types = type_map(lines)
    rep = StoreReport()
    for line in lines:
        m = STORE.match(line)
        if not m:
            continue
        rep.stores += 1
        dest, val = types.get(m.group(1)), types.get(m.group(2))
        if dest is None or val is None:
            rep.unresolved += 1
            continue
        if not dest.startswith("*") or val.startswith("*"):
            continue  # pointer-valued store (or a non-pointer slot): not a value store
        pointee = dest[1:]
        if _norm(pointee) == _norm(val):
            continue
        text = f"{line.strip()}  (slot {dest}, value {val})"
        if type_shape(pointee) != type_shape(val):
            rep.mismatches.append(text)
        else:
            rep.casts.append(text)
    return rep


@dataclass
class KernelStores:
    kernel: str
    blocks: int = 0
    stores: int = 0
    casts: int = 0
    unresolved: int = 0
    mismatches: list[tuple[str, int, str]] = field(default_factory=list)  # (stage, block, text)


@dataclass
class ScanResult:
    n_blocks: int
    kernels: dict[str, KernelStores]

    @property
    def mismatches(self) -> list[tuple[str, str, int, str]]:
        return [(k, s, i, t) for k, ks in self.kernels.items() for s, i, t in ks.mismatches]


def scan_dump(source: str | Path | Iterable[str], all_stages: bool = False) -> ScanResult:
    """Scan a dump. Default: codegen-visible blocks; ``all_stages``: every block, first hit."""
    n_blocks = 0
    kernels: dict[str, KernelStores] = {}
    codegen = CodegenBlocks()
    seen: set[tuple[str, str]] = set()
    for block in iter_blocks(source):
        n_blocks += 1
        rep = store_report(block.lines)
        if all_stages:
            ks = kernels.setdefault(block.kernel, KernelStores(block.kernel))
            ks.blocks += 1
            ks.stores += rep.stores
            ks.casts += len(rep.casts)
            ks.unresolved += rep.unresolved
            for text in rep.mismatches:
                if (block.kernel, text) not in seen:
                    seen.add((block.kernel, text))
                    ks.mismatches.append((block.stage, block.index, text))
        else:
            codegen.add(block, rep)
    if not all_stages:
        for kernel, units in codegen.result().items():
            ks = kernels.setdefault(kernel, KernelStores(kernel))
            for block, rep in units:
                ks.blocks += 1
                ks.stores += rep.stores
                ks.casts += len(rep.casts)
                ks.unresolved += rep.unresolved
                ks.mismatches.extend((block.stage, block.index, t) for t in rep.mismatches)
    return ScanResult(n_blocks, kernels)


def format_result(res: ScanResult, all_stages: bool = False) -> str:
    scope = "all stages (first appearance)" if all_stages else "codegen-visible blocks"
    out = [f"{res.n_blocks} kernel blocks, {len(res.kernels)} kernels; checked: {scope}"]
    for ks in res.kernels.values():
        out.append(
            f"  {ks.stores:6d} stores, {len(ks.mismatches):3d} shape-mismatched, "
            f"{ks.casts:3d} casts, {ks.blocks:3d} blocks  {ks.kernel}"
        )
    bad = res.mismatches
    out.append(f"{len(bad)} shape-mismatched store(s)")
    out += [f"  [{k} | {s} @ block {i}] {t}" for k, s, i, t in bad]
    return "\n".join(out)
